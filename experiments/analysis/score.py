"""Grade generations against experiments/datasets.py records.

Inputs (any mix):
  results/<tag>              token dumps of a run (decoded with --tokenizer, cut at EOS id 1)
  something.jsonl            text generations {"id", "text", ["sample"], ["n_tokens"], ["finished"]}
                             (experiments/api_reference.py, experiments/baseline_harness.py)

  python experiments/analysis/score.py results/e3_dp_greedy [--ref results/api_ref.jsonl] [--exec-code]

Writes <input>/score.json (or <input>.score.json) and a per-sequence score_rows.jsonl:
  per dataset: mean@1 (every sample counts), maj@k and pass@k over a prompt's sibling samples,
  finish rate (EOS within the budget; unfinished rows are graded as they stand), mean output tokens,
  bootstrap 95% CIs over prompts; overall useful-token fraction (tokens up to EOS / decoded tokens);
  with --ref, per-prompt agreement and the paired accuracy difference against the reference.
Code is graded only with --exec-code: it runs model-written Python in a subprocess (isolated mode,
temp dir, timeout), so run it on a machine where that is acceptable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci import bootstrap_mean, paired_bootstrap  # noqa: E402
from common import load_dumps, load_records  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
NUM = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"


# ------------------------------------------------------------------------------ answer extraction


def _num(s: str):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(Fraction(s)) if "/" in s else float(s)
    except (ValueError, ZeroDivisionError):
        return None


def extract_number(text: str):
    tail = re.findall(r"Answer\s*[:：]\s*\**\s*\$?\s*(" + NUM + ")", text, flags=re.I)
    if tail:
        return _num(tail[-1])
    boxed = last_boxed(text)
    if boxed is not None and _num(boxed) is not None:
        return _num(boxed)
    nums = re.findall(NUM, text)
    return _num(nums[-1]) if nums else None


def extract_letter(text: str, n_options: int = 10):
    letters = "ABCDEFGHIJ"[:n_options]
    for pat in (rf"Answer\s*[:：]\s*\**\s*\(?([{letters}])\)?\b", rf"answer is\s*\**\s*\(?([{letters}])\)?\b",
                rf"\\boxed\{{\s*\(?([{letters}])\)?\s*\}}"):
        m = re.findall(pat, text, flags=re.I)
        if m:
            return m[-1].upper()
    m = re.findall(rf"\(([{letters}])\)", text)
    return m[-1] if m else None


def last_boxed(text: str):
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k]
    return None


def norm_math(s: str | None) -> str | None:
    """Light normalisation (an approximation of MATH equivalence; report it as such)."""
    if s is None:
        return None
    s = s.strip().strip("$").rstrip(".")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    for a, b in (("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""), ("dfrac", "frac"),
                 ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", ""), ("\\%", ""), ("%", ""), ("\\$", ""), (" ", "")):
        s = s.replace(a, b)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"^([a-zA-Z]\s*=)", "", s)
    if re.fullmatch(r"\.\d+", s):
        s = "0" + s
    return s


def _math_value(s: str):
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        return float(Fraction(int(m.group(1)), int(m.group(2))))
    return _num(s)


def math_equal(pred: str | None, gold: str) -> bool:
    p, g = norm_math(pred), norm_math(gold)
    if p is None:
        return False
    if p == g:
        return True
    pv, gv = _math_value(p), _math_value(g)
    return pv is not None and gv is not None and abs(pv - gv) <= 1e-6 * max(1.0, abs(gv))


def extract_code(text: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    for b in blocks:
        if f"def {entry_point}" in b:
            return b
    return blocks[0] if blocks else text


def run_code(rec: dict, text: str, timeout: float = 10.0) -> bool:
    code = extract_code(text, rec["entry_point"])
    if f"def {rec['entry_point']}" not in code:
        code = rec["prompt"] + code
    prog = code + "\n\n" + rec["test"] + f"\n\ncheck({rec['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        f.write_text(prog)
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, timeout=timeout,
                               env={"PATH": os.environ.get("PATH", "")})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def grade(rec: dict, text: str, exec_code: bool):
    """-> (prediction as a comparable key, correct or None when not gradable)."""
    kind = rec["kind"]
    if kind == "number":
        p = extract_number(text)
        g = _num(str(rec["answer"]))
        return p, (p is not None and g is not None and abs(p - g) <= 1e-6 * max(1.0, abs(g)))
    if kind == "mcq":
        p = extract_letter(text, rec.get("n_options", 10))
        return p, p == rec["answer"]
    if kind == "math":
        p = last_boxed(text)
        return norm_math(p), math_equal(p, str(rec["answer"]))
    if kind == "code":
        if not exec_code:
            return None, None
        ok = run_code(rec, text)
        return ("pass" if ok else "fail"), ok
    return None, None


# ------------------------------------------------------------------------------ inputs


def rows_from_dumps(d: Path, tokenizer_path: str):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(tokenizer_path).expanduser()))
    dumps = load_dumps(d)
    if not dumps:
        raise SystemExit(f"no token dumps under {d}")
    for job_i, dump in enumerate(dumps):
        ids_of = dump.meta["record_ids"]
        for w, r, pidx, ids, hit in dump.sequences():
            rid = ids_of[pidx] if pidx < len(ids_of) else None
            yield {"job": job_i, "wave": w, "row": r, "id": rid, "sample": f"{job_i}/{w}/{r}",
                   "text": tok.decode(ids, skip_special_tokens=True), "n_tokens": len(ids),
                   "decoded": int(dump.tokens.shape[1] + 1), "finished": bool(hit),
                   "prompt_file": dump.meta.get("prompt_file")}


def rows_from_jsonl(p: Path):
    with p.open(encoding="utf-8") as fp:
        for i, line in enumerate(fp):
            if line.strip():
                r = json.loads(line)
                r.setdefault("sample", str(r.get("sample", i)))
                r.setdefault("finished", True)
                yield r


# ------------------------------------------------------------------------------ aggregation


def aggregate(rows: list[dict], recs: dict[str, dict]) -> dict:
    by_ds: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("correct") is None or r["id"] not in recs:
            continue
        by_ds[recs[r["id"]]["dataset"]][r["id"]].append(r)
    out = {}
    for ds, per in sorted(by_ds.items()):
        mean1, majk, passk = [], [], []
        for rid, samples in per.items():
            c = [bool(s["correct"]) for s in samples]
            mean1.append(float(np.mean(c)))
            passk.append(float(any(c)))
            votes = Counter(s["pred"] for s in samples if s["pred"] is not None)
            if votes:
                top = votes.most_common(1)[0][0]
                majk.append(float(next(s["correct"] for s in samples if s["pred"] == top)))
            else:
                majk.append(0.0)
        k = int(np.median([len(v) for v in per.values()]))
        flat = [s for v in per.values() for s in v]
        res = {"prompts": len(per), "samples_per_prompt": k,
               "mean@1": bootstrap_mean(mean1),
               "finish_rate": round(float(np.mean([s["finished"] for s in flat])), 4),
               "mean_tokens": round(float(np.mean([s.get("n_tokens", 0) for s in flat])), 1)}
        if k > 1:
            res[f"maj@{k}"] = bootstrap_mean(majk)
            res[f"pass@{k}"] = bootstrap_mean(passk)
        out[ds] = res
    return out


def compare(rows: list[dict], ref_rows: list[dict], recs: dict[str, dict]) -> dict:
    """Per-prompt first-sample correctness against a reference run of the same prompts."""
    mine = {}
    for r in rows:
        if r.get("correct") is not None:
            mine.setdefault(r["id"], r)
    theirs = {}
    for r in ref_rows:
        if r.get("correct") is not None:
            theirs.setdefault(r["id"], r)
    out = {}
    by_ds = defaultdict(list)
    for rid in sorted(set(mine) & set(theirs)):
        by_ds[recs[rid]["dataset"]].append(rid)
    for ds, ids in by_ds.items():
        a = np.array([float(mine[i]["correct"]) for i in ids])
        b = np.array([float(theirs[i]["correct"]) for i in ids])
        same_pred = float(np.mean([mine[i]["pred"] == theirs[i]["pred"] for i in ids]))
        out[ds] = {"prompts": len(ids), "ours": round(float(a.mean()), 4), "ref": round(float(b.mean()), 4),
                   "diff_ours_minus_ref": paired_bootstrap(a, b), "same_answer_rate": round(same_pred, 4),
                   "only_ours_correct": int(((a == 1) & (b == 0)).sum()), "only_ref_correct": int(((a == 0) & (b == 1)).sum())}
    return out


def score_input(inp: Path, args) -> tuple[list[dict], dict]:
    rows = list(rows_from_dumps(inp, args.tokenizer) if inp.is_dir() else rows_from_jsonl(inp))
    pf = args.prompts or next((r.get("prompt_file") for r in rows if r.get("prompt_file")), None)
    if not pf:
        raise SystemExit("no prompt file: pass --prompts")
    recs = load_records(pf, REPO)
    for r in rows:
        rec = recs.get(r["id"])
        if rec is None:
            r["pred"], r["correct"] = None, None
            continue
        r["pred"], r["correct"] = grade(rec, r["text"], args.exec_code)
    return rows, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--tokenizer", default=os.environ.get("TOKENIZER", "~/models/dsv41-mac/tokenizer.json"))
    ap.add_argument("--prompts", default="", help="prompt JSONL (default: the one recorded in the dumps)")
    ap.add_argument("--ref", type=Path, default=None, help="reference generations to compare against")
    ap.add_argument("--exec-code", action="store_true")
    ap.add_argument("--merge", type=Path, default=None,
                    help="score all inputs as one run (e.g. the rounds of one E3 pass) -> MERGE.score.json")
    args = ap.parse_args()

    ref_rows = None
    if args.ref is not None:
        ref_rows, _ = score_input(args.ref, args)
    jobs = [(inp, *score_input(inp, args)) for inp in args.inputs]
    if args.merge is not None:
        rows = [r for _, rs, _ in jobs for r in rs]
        recs = {k: v for _, _, rc in jobs for k, v in rc.items()}
        jobs = [(args.merge.with_suffix(".jsonl"), rows, recs)]
    for inp, rows, recs in jobs:
        res = {"input": str(inp), "sequences": len(rows), "by_dataset": aggregate(rows, recs)}
        dec = sum(r.get("decoded", r.get("n_tokens", 0)) for r in rows)
        res["useful_token_fraction"] = round(sum(r.get("n_tokens", 0) for r in rows) / max(1, dec), 4)
        if ref_rows is not None:
            res["vs_ref"] = compare(rows, ref_rows, recs)
        base = inp if inp.is_dir() else inp.with_suffix("")
        out = (base / "score.json") if inp.is_dir() else Path(str(base) + ".score.json")
        out.write_text(json.dumps(res, indent=2))
        rows_path = (base / "score_rows.jsonl") if inp.is_dir() else Path(str(base) + ".score_rows.jsonl")
        with rows_path.open("w", encoding="utf-8") as fp:
            for r in rows:
                fp.write(json.dumps({k: v for k, v in r.items() if k != "text"}, ensure_ascii=False) + "\n")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
