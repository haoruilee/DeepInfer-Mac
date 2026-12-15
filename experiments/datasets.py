"""Benchmark prompts as JSONL for scripts/batch_{single,pipe}.py (PROMPT_FILE=...) and the
in-RAM baseline, one record per line:

  {"id": "gsm8k/17", "dataset": "gsm8k", "kind": "number" | "mcq" | "math" | "code",
   "messages": [{"role": "user", "content": ...}], "answer": ..., ...}

Zero-shot, non-thinking chat prompts that ask for a fixed final-answer format, so that
analysis/score.py can grade them without a judge model. Writes data/<dataset>.jsonl for each
dataset and data/eval_mix.jsonl: every dataset shuffled together with a fixed seed, so that any
contiguous slice (one data-parallel replica's PROMPT_OFFSET range) has the same mix.

  uv pip install datasets          # once
  python experiments/datasets.py [--out experiments/data] [--mmlu-pro 1024] [--only gsm8k,gpqa] [--pool 19000]
  python experiments/datasets.py --only '' --long 4 --long-min-chars 600000     # E7's documents only

GPQA is gated on the Hub: accept its terms and `huggingface-cli login` first, or pass --only to
skip it. --long writes data/long_docs.jsonl (LongBench-v2 contexts) for e7_indexer_real.py.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
MCQ_TAIL = "Think step by step, then finish with a line of the form 'Answer: X', where X is the letter of the correct option."


def _mcq_prompt(question: str, options: list[str]) -> str:
    opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(options))
    return f"{question.strip()}\n\nOptions:\n{opts}\n\n{MCQ_TAIL}"


def gsm8k(limit: int, split: str = "test"):
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    name = "gsm8k" if split == "test" else f"gsm8k_{split}"
    for i, r in enumerate(ds):
        if limit and i >= limit:
            break
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        yield {
            "id": f"{name}/{i}", "dataset": name, "kind": "number", "answer": ans,
            "messages": [{"role": "user", "content": r["question"].strip()
                          + "\n\nSolve step by step, then give the final answer on the last line as 'Answer: <number>'."}],
        }


def mmlu_pro(limit: int, seed: int):
    """A category-stratified subset of `limit` questions (all 12,032 if limit is 0)."""
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: dict[str, list] = {}
    for r in ds:
        by_cat.setdefault(r["category"], []).append(r)
    rng = random.Random(seed)
    picked = []
    if limit:
        total = sum(len(v) for v in by_cat.values())
        for cat in sorted(by_cat):
            rows = by_cat[cat]
            rng.shuffle(rows)
            picked += rows[: max(1, round(limit * len(rows) / total))]
        picked = picked[:limit]
    else:
        picked = [r for cat in sorted(by_cat) for r in by_cat[cat]]
    for r in picked:
        yield {
            "id": f"mmlu_pro/{r['question_id']}", "dataset": "mmlu_pro", "kind": "mcq", "category": r["category"],
            "answer": r["answer"], "n_options": len(r["options"]),
            "messages": [{"role": "user", "content": _mcq_prompt(r["question"], r["options"])}],
        }


def gpqa(seed: int):
    """GPQA Diamond (198), options shuffled with a per-question seed."""
    from datasets import load_dataset

    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    for i, r in enumerate(ds):
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(seed * 100003 + i).shuffle(order)
        yield {
            "id": f"gpqa/{i}", "dataset": "gpqa", "kind": "mcq", "answer": LETTERS[order.index(0)], "n_options": 4,
            "messages": [{"role": "user", "content": _mcq_prompt(r["Question"], [opts[j].strip() for j in order])}],
        }


def math500():
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for r in ds:
        yield {
            "id": f"math500/{r['unique_id']}", "dataset": "math500", "kind": "math", "answer": r["answer"],
            "level": r.get("level"), "subject": r.get("subject"),
            "messages": [{"role": "user", "content": r["problem"].strip()
                          + "\n\nSolve step by step and put the final answer in \\boxed{}."}],
        }


def humaneval():
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    for r in ds:
        yield {
            "id": r["task_id"].lower(), "dataset": "humaneval", "kind": "code", "answer": None,
            "prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"],
            "messages": [{"role": "user", "content": "Complete the following Python function. Reply with the whole "
                          "function, including its signature, in one ```python code block.\n\n```python\n" + r["prompt"] + "```"}],
        }


def long_docs(n: int, min_chars: int):
    """Long real contexts for the indexer study (no answers needed)."""
    from datasets import load_dataset

    ds = load_dataset("THUDM/LongBench-v2", split="train")
    out = 0
    for r in ds:
        ctx = r.get("context") or ""
        if len(ctx) < min_chars:
            continue
        yield {"id": f"longbench_v2/{r['_id']}", "dataset": "long", "kind": "long", "answer": None, "length": r.get("length"),
               "messages": [{"role": "user", "content": ctx + "\n\nSummarize the document above in one paragraph."}]}
        out += 1
        if out >= n:
            break


def write(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for r in recs:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(recs)} records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--only", default="gsm8k,mmlu_pro,gpqa,math500,humaneval")
    ap.add_argument("--mmlu-pro", type=int, default=1024, help="stratified subset size (0 = all)")
    ap.add_argument("--gsm8k", type=int, default=0, help="first N test problems (0 = all 1319)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--long", type=int, default=0, help="also write N long documents")
    ap.add_argument("--long-min-chars", type=int, default=400_000)
    ap.add_argument("--pool", type=int, default=0,
                    help="also write data/pool.jsonl: N throughput prompts (GSM8K train + all of MMLU-Pro, shuffled), "
                         "disjoint from GSM8K test; E1/E2/E4/E6 decode them without grading")
    args = ap.parse_args()

    makers = {
        "gsm8k": lambda: gsm8k(args.gsm8k),
        "mmlu_pro": lambda: mmlu_pro(args.mmlu_pro, args.seed),
        "gpqa": lambda: gpqa(args.seed),
        "math500": math500,
        "humaneval": humaneval,
    }
    mix = []
    for name in [x for x in args.only.split(",") if x]:
        recs = list(makers[name]())
        write(args.out / f"{name}.jsonl", recs)
        mix += recs
    if mix:  # --only '' (e.g. just --long or --pool) leaves an existing eval_mix alone
        random.Random(args.seed).shuffle(mix)
        write(args.out / "eval_mix.jsonl", mix)
        counts: dict[str, int] = {}
        for r in mix:
            counts[r["dataset"]] = counts.get(r["dataset"], 0) + 1
        (args.out / "eval_mix.counts.json").write_text(json.dumps(counts, indent=2))
    if args.long:
        write(args.out / "long_docs.jsonl", list(long_docs(args.long, args.long_min_chars)))
    if args.pool:
        pool = list(gsm8k(0, "train")) + list(mmlu_pro(0, args.seed))
        random.Random(args.seed + 1).shuffle(pool)
        write(args.out / "pool.jsonl", pool[: args.pool])


if __name__ == "__main__":
    main()
