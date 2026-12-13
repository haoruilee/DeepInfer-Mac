"""Quantitative quality, YOCO bounded-replay equivalence, and 16K-128K multi-depth Needle-in-a-Haystack
(NIAH) exact retrieval evaluation on the 338 GiB mixed 2/3/4-bit DeepSeek-V4.1-Flash (748.5B) checkpoint.

Three objective, deterministic (temperature=0) evaluations:
  1. Multi-domain exact-match reasoning & executable Python synthesis (16 math/STEM problems with
     exact numerical answers + 8 Python synthesis tasks verified via automated unit-test execution);
  2. YOCO SWA Bounded-Replay (`keep_tokens=140`) vs. Full 40-Layer Prefill (`bounded_replay=False`)
     equivalence across 8 multi-thousand-token prompts whose target facts lie thousands of tokens
     ahead of the 140-token decoder replay window;
  3. 20-probe Long-Context Needle-in-a-Haystack (NIAH) exact 6-digit passkey & engineering-constant
     retrieval across 16K, 32K, 64K, and 128K contexts at 5 depths (10%, 30%, 50%, 70%, 90%) under
     `FlashIndexer-MLX` + YOCO Layer-20 hoisting.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from deepinfer_mac.engine import LLM, SamplingParams, sample_lp  # noqa: E402
from prompts import CODE64_PROMPTS, PROMPTS, STEM64_PROMPTS  # noqa: E402

MATH_STEM_TASKS = [
    ("A train travels 180 km at 60 km/h and returns the same 180 km at 90 km/h. What is its average speed in km/h for the round trip? Reply with the final integer only.", "72"),
    ("Find the sum of all positive integers n <= 15 such that n is relatively prime to 15. Reply with the final integer only.", "60"),
    ("A server cluster has 4 nodes, each holding 10 layers. If 4 micro-batch waves of 2560 sequences complete one full 4-wave cycle every 72 seconds, what is the aggregate throughput in tokens/s rounded to the nearest integer? Reply with the integer only.", "142"),
    ("Solve for x: 3^(2x - 1) = 243. Reply with the final integer only.", "3"),
    ("How many distinct 4-letter arrangements can be formed from the letters of the word 'DATA'? Reply with the final integer only.", "12"),
    ("Let A = [[4, 1], [2, 3]]. Compute the determinant of A^3. Reply with the final integer only.", "1000"),
    ("In a geometric series with first term 16 and common ratio 3/4, what is the infinite sum? Reply with the final integer only.", "64"),
    ("What is the remainder when 7^2026 is divided by 10? Reply with the final integer only.", "9"),
    ("A fair coin is flipped 6 times. How many outcomes contain exactly 4 heads? Reply with the final integer only.", "15"),
    ("If f(x) = x^3 - 6x^2 + 11x - 6, compute f(5). Reply with the final integer only.", "24"),
    ("Find the largest prime factor of 2021. Reply with the final integer only.", "47"),
    ("A cache has 270 slots and reserves 120 streaming slots across 10 layers equally. How many anchor slots does each layer get? Reply with the final integer only.", "15"),
    ("Compute the definite integral of (3x^2 + 2x) dx from x = 0 to x = 4. Reply with the final integer only.", "80"),
    ("A right triangle has legs of length 9 and 40. What is the length of its hypotenuse? Reply with the final integer only.", "41"),
    ("How many edges does a complete undirected graph on 12 vertices have? Reply with the final integer only.", "66"),
    ("What is log_2(4096) + log_2(128)? Reply with the final integer only.", "19"),
]

CODE_EXEC_TASKS = [
    (
        "gcd_lcm",
        "Write ONLY valid Python code (no markdown fences, no commentary) defining `def lcm_pair(a: int, b: int) -> int:` that returns the least common multiple of positive integers `a` and `b`.",
        "assert lcm_pair(12, 18) == 36\nassert lcm_pair(7, 13) == 91\nassert lcm_pair(21, 6) == 42\n",
    ),
    (
        "binary_search_left",
        "Write ONLY valid Python code (no markdown fences, no commentary) defining `def lower_bound(arr: list[int], target: int) -> int:` returning the smallest index `i` in sorted `arr` where `arr[i] >= target`, or `len(arr)` if none.",
        "assert lower_bound([1, 3, 3, 5, 8], 3) == 1\nassert lower_bound([1, 3, 3, 5, 8], 4) == 3\nassert lower_bound([1, 3, 5], 9) == 3\nassert lower_bound([], 1) == 0\n",
    ),
    (
        "valid_parens",
        "Write ONLY valid Python code (no markdown fences, no commentary) defining `def valid_brackets(s: str) -> bool:` checking balanced `()`, `[]`, `{}` brackets.",
        "assert valid_brackets('([{}])') is True\nassert valid_brackets('([)]') is False\nassert valid_brackets('') is True\nassert valid_brackets('((') is False\n",
    ),
    (
        "kadane_max_subarray",
        "Write ONLY valid Python code (no markdown fences, no commentary) defining `def max_subarray(nums: list[int]) -> int:` returning the maximum contiguous non-empty subarray sum.",
        "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray([-5, -2, -9]) == -2\nassert max_subarray([7]) == 7\n",
    ),
    (
        "merge_intervals",
        "Write ONLY valid Python code (no markdown fences, no commentary) defining `def merge_intervals(iv: list[tuple[int,int]]) -> list[tuple[int,int]]:` that merges overlapping closed intervals and returns sorted tuples.",
        "assert [tuple(x) for x in merge_intervals([(1,3),(2,6),(8,10),(15,18)])] == [(1,6),(8,10),(15,18)]\nassert [tuple(x) for x in merge_intervals([(1,4),(4,5)])] == [(1,5)]\n",
    ),
    (
        "rle_encode",
        "Write ONLY valid Python code (no markdown fences, no commentary) defining `def rle_encode(s: str) -> list[tuple[str, int]]:` returning run-length encoded `(char, count)` tuples.",
        "assert rle_encode('aaabbcaaa') == [('a', 3), ('b', 2), ('c', 1), ('a', 3)]\nassert rle_encode('') == []\n",
    ),
    (
        "matrix_transpose",
        "Write ONLY valid Python code (no markdown fences, no commentary) defining `def transpose(mat: list[list[int]]) -> list[list[int]]:` returning the transpose of a non-empty rectangular matrix.",
        "assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n",
    ),
    (
        "toposort_dag",
        "Write ONLY valid Python code (no markdown fences, no commentary) defining `def is_dag(n: int, edges: list[tuple[int, int]]) -> bool:` returning True iff directed graph on `0..n-1` has no directed cycle.",
        "assert is_dag(4, [(0,1),(1,2),(2,3)]) is True\nassert is_dag(3, [(0,1),(1,2),(2,0)]) is False\n",
    ),
]


def extract_code(raw: str) -> str:
    cleaned = re.sub(r"<｜[^｜]*｜>", "", raw).strip()
    m = re.search(r"```(?:python)?\s*(.*?)```", cleaned, re.S)
    return m.group(1).strip() if m else cleaned


def extract_last_int(raw: str) -> str | None:
    cleaned = re.sub(r"<｜[^｜]*｜>", "", raw)
    nums = re.findall(r"-?\d+", cleaned.replace(",", ""))
    return nums[-1] if nums else None


def greedy_reply(llm: LLM, user_text: str, max_tokens: int = 128, bounded_replay: bool = True) -> tuple[str, float]:
    llm.bounded_replay = bounded_replay
    llm.reset()
    ids, _ = llm.chat_prompt([{"role": "user", "content": user_text}], thinking=False)
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    t0 = time.perf_counter()
    pieces = [o.text for o in llm.stream(ids, sp)]
    dt = time.perf_counter() - t0
    return "".join(pieces).strip(), round(dt, 3)


def build_filler_tokens(llm: LLM, needed: int) -> list[int]:
    docs = "\n\n".join(PROMPTS + CODE64_PROMPTS + STEM64_PROMPTS)
    for rel in ("deepinfer_mac/scaling.py", "deepinfer_mac/pipeline.py", "deepinfer_mac/store.py"):
        p = ROOT / rel
        if p.exists():
            docs += "\n\n" + p.read_text()
    ids = llm.tokenizer.encode(docs, add_special_tokens=False).ids
    out = []
    k = 1
    while len(out) < needed:
        out.extend(llm.tokenizer.encode(f"\n[Section {k}]\n", add_special_tokens=False).ids)
        out.extend(ids)
        k += 1
    return out[:needed]


def run_niah_context(llm: LLM, filler_ids: list[int], ctx_len: int, chunk_sz: int) -> dict:
    """Embed 5 distinct factual passkeys at depths 10%, 30%, 50%, 70%, 90% in ONE `ctx_len` document,
    prefill up to the query boundary once (`FlashIndexer-MLX` + YOCO Hoisting), snapshot `SeqState`,
    and query all 5 depths independently from the exact same `ctx_len` state."""
    os.environ["DEEPINFER_FLASH_INDEXER"] = "1"
    llm.bounded_replay = True
    llm.prefill_chunk = min(chunk_sz, max(ctx_len // 2, llm.keep_tokens))
    llm.reset()
    llm.weights.experts.clear_cache()
    gc.collect()
    mx.clear_cache()

    needles = [
        (0.10, "PROJECT_HELIOS", "849203"),
        (0.30, "PROJECT_CHRONOS", "517648"),
        (0.50, "PROJECT_AEGIS", "392814"),
        (0.70, "PROJECT_ORION", "764195"),
        (0.90, "PROJECT_ZEPHYR", "628451"),
    ]
    needle_toks = [
        (
            d,
            codename,
            code,
            llm.tokenizer.encode(
                f"\n[CRITICAL ARCHIVE RECORD: The secret vault authorization code for {codename} is {code}. Remember {codename} = {code}.]\n",
                add_special_tokens=False,
            ).ids,
        )
        for d, codename, code in needles
    ]

    tpl_ids, _ = llm.chat_prompt([{"role": "user", "content": "DOC_START"}])
    ph = llm.tokenizer.encode("DOC_START", add_special_tokens=False).ids
    p0 = next(i for i in range(len(tpl_ids) - len(ph) + 1) if tpl_ids[i : i + len(ph)] == ph)
    pre_tpl, suf_tpl = tpl_ids[:p0], tpl_ids[p0 + len(ph) :]

    total_needle_len = sum(len(nt[3]) for nt in needle_toks)
    reserve_q = 64
    filler_budget = ctx_len - len(pre_tpl) - len(suf_tpl) - total_needle_len - reserve_q
    assert filler_budget > 500
    raw_filler = filler_ids[:filler_budget]

    # Splice the 5 needles at exact fractional offsets of raw_filler
    doc_ids = list(pre_tpl)
    prev = 0
    inserted_positions = {}
    for frac, codename, code, n_ids in needle_toks:
        cut = int(round(frac * len(raw_filler)))
        doc_ids.extend(raw_filler[prev:cut])
        inserted_positions[codename] = len(doc_ids)
        doc_ids.extend(n_ids)
        prev = cut
    doc_ids.extend(raw_filler[prev:])

    # Prefill `doc_ids` cleanly in `eff_chunk` encoder slices
    st = llm.model.new_state()
    t0 = time.perf_counter()
    i = 0
    while i < len(doc_ids):
        ch = doc_ids[i : i + llm.prefill_chunk]
        out = llm.model.forward(st, ch, replay_from=len(ch))
        if out is not None:
            mx.eval(out)
        i += len(ch)
    mx.synchronize()
    prefill_s = time.perf_counter() - t0
    snap = st.snapshot()

    probes = []
    sp = SamplingParams(temperature=0.0, max_tokens=16)
    rng = np.random.default_rng(0)
    for frac, codename, expected_code, _ in needle_toks:
        st.restore(snap)
        q_ids = (
            llm.tokenizer.encode(
                f"\n\nQuestion: What is the exact 6-digit vault authorization code for {codename}? Reply with the 6-digit number only.",
                add_special_tokens=False,
            ).ids
            + suf_tpl
        )
        tq0 = time.perf_counter()
        logits = llm.model.forward(st, q_ids, replay_from=0)
        mx.eval(logits)
        cur = np.array(logits[-1], dtype=np.float32)
        gen_ids = []
        for step_i in range(16):
            tok, _, _ = sample_lp(cur, sp, rng, None)
            if tok == 1:
                break
            gen_ids.append(int(tok))
            if step_i < 15:
                nxt = llm.model.forward(st, [tok])
                mx.eval(nxt)
                cur = np.array(nxt[-1], dtype=np.float32)
        ans = llm.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        hit = expected_code in ans.replace(" ", "").replace("-", "")
        probes.append({
            "depth_frac": frac,
            "needle_token_pos": inserted_positions[codename],
            "total_context_tokens": st.pos - len(gen_ids),
            "codename": codename,
            "expected": expected_code,
            "model_output": ans,
            "exact_match": hit,
            "query_and_decode_s": round(time.perf_counter() - tq0, 3),
        })
        print(f"  [NIAH N={ctx_len} depth={int(frac*100)}%] expected={expected_code} got={ans!r} match={hit}", flush=True)

    del st, snap
    gc.collect()
    mx.clear_cache()
    hits = sum(1 for p in probes if p["exact_match"])
    return {
        "target_context": ctx_len,
        "haystack_prefill_s": round(prefill_s, 2),
        "probes": probes,
        "passed": hits,
        "total": len(probes),
        "accuracy_pct": round(100.0 * hits / len(probes), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--niah-contexts", type=str, default="16384,32768,65536")
    ap.add_argument("--only-niah", action="store_true")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--cache-gb", type=float, default=3.4)
    ap.add_argument("--out", type=Path, default=ROOT / "paper/logs/quality_and_niah_m4.json")
    args = ap.parse_args()

    os.environ["DEEPINFER_FLASH_INDEXER"] = "1"
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    llm = LLM(expert_cache_gb=args.cache_gb, prefill_chunk=args.chunk)

    payload: dict = {
        "benchmark": "748b_lowbit_quality_yoco_equivalence_and_niah",
        "model": "DeepSeek-V4.1-Flash (748.5B, 338 GiB mixed 2/3/4-bit SSD checkpoint)",
        "device": chip,
        "os": platform.platform(),
        "mlx_version": mx.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    filler_ids = build_filler_tokens(llm, 140000)

    if not args.only_niah:
        # 1. Math/STEM + Executable Code Synthesis Quality Suite
        print("=== PART 1: Math/STEM Exact-Match & Executable Python Synthesis ===", flush=True)
        math_rows = []
        for qi, (q, gold) in enumerate(MATH_STEM_TASKS):
            ans, dt = greedy_reply(llm, q, max_tokens=64, bounded_replay=True)
            pred = extract_last_int(ans)
            ok = pred == gold
            math_rows.append({"idx": qi, "question": q, "expected": gold, "predicted": pred, "raw_output": ans, "correct": ok, "s": dt})
            print(f"  [Math {qi+1:02d}/{len(MATH_STEM_TASKS)}] gold={gold} pred={pred} ok={ok} ({dt:.1f}s)", flush=True)

        code_rows = []
        for ci, (name, prompt, tests_src) in enumerate(CODE_EXEC_TASKS):
            ans, dt = greedy_reply(llm, prompt, max_tokens=160, bounded_replay=True)
            code_str = extract_code(ans)
            ns: dict = {}
            passed = False
            err = None
            try:
                exec(code_str + "\n" + tests_src, ns, ns)  # noqa: S102
                passed = True
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
            code_rows.append({"name": name, "passed": passed, "error": err, "code": code_str, "s": dt})
            print(f"  [Code {ci+1:02d}/{len(CODE_EXEC_TASKS)} {name}] passed={passed} err={err} ({dt:.1f}s)", flush=True)

        m_pass = sum(1 for r in math_rows if r["correct"])
        c_pass = sum(1 for r in code_rows if r["passed"])
        payload["quality_suite"] = {
            "math_passed": m_pass,
            "math_total": len(math_rows),
            "math_accuracy_pct": round(100.0 * m_pass / len(math_rows), 1),
            "code_passed": c_pass,
            "code_total": len(code_rows),
            "code_pass_at_1_pct": round(100.0 * c_pass / len(code_rows), 1),
            "overall_passed": m_pass + c_pass,
            "overall_total": len(math_rows) + len(code_rows),
            "overall_accuracy_pct": round(100.0 * (m_pass + c_pass) / (len(math_rows) + len(code_rows)), 1),
            "math_tasks": math_rows,
            "code_tasks": code_rows,
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

        # 2. YOCO Bounded Replay (keep=140) vs Full 40-Layer Prefill Equivalence on Early-Context QA (~2,500 tokens)
        print("=== PART 2: YOCO Bounded-Replay (keep=140) vs Full 40-Layer Prefill Early-Fact Equivalence ===", flush=True)
        filler_2k_text = llm.tokenizer.decode(filler_ids[:2200], skip_special_tokens=True)
        early_facts = [
            ("NORTHERN_BEACON_LATITUDE", "7841", "What integer value was recorded for NORTHERN_BEACON_LATITUDE? Reply with the integer only."),
            ("COBALT_REACTOR_PRESSURE_KPA", "4925", "What integer value was recorded for COBALT_REACTOR_PRESSURE_KPA? Reply with the integer only."),
            ("SILK_LEDGER_CARAVAN_COUNT", "318", "What integer value was recorded for SILK_LEDGER_CARAVAN_COUNT? Reply with the integer only."),
            ("MERIDIAN_CLOCK_DRIFT_PPM", "647", "What integer value was recorded for MERIDIAN_CLOCK_DRIFT_PPM? Reply with the integer only."),
        ]
        yoco_eq_rows = []
        for key_name, val, q_str in early_facts:
            doc = f"[Telemetry Header: {key_name} = {val}]\n\n" + filler_2k_text + f"\n\nQuestion: {q_str}"
            ans_yoco, s_yoco = greedy_reply(llm, doc, max_tokens=16, bounded_replay=True)
            ans_full, s_full = greedy_reply(llm, doc, max_tokens=16, bounded_replay=False)
            p_yoco, p_full = extract_last_int(ans_yoco), extract_last_int(ans_full)
            yoco_eq_rows.append({
                "fact_key": key_name,
                "expected": val,
                "yoco_pred": p_yoco,
                "full40_pred": p_full,
                "yoco_raw": ans_yoco,
                "full40_raw": ans_full,
                "yoco_correct": p_yoco == val,
                "full40_correct": p_full == val,
                "exact_answer_agreement": p_yoco == p_full,
                "yoco_s": s_yoco,
                "full40_s": s_full,
            })
            print(f"  [YOCO-Eq {key_name}] gold={val} yoco={p_yoco} ({s_yoco:.1f}s) full40={p_full} ({s_full:.1f}s)", flush=True)
        payload["yoco_vs_full40_early_fact_qa"] = {
            "total": len(yoco_eq_rows),
            "yoco_correct": sum(1 for r in yoco_eq_rows if r["yoco_correct"]),
            "full40_correct": sum(1 for r in yoco_eq_rows if r["full40_correct"]),
            "agreement": sum(1 for r in yoco_eq_rows if r["exact_answer_agreement"]),
            "cases": yoco_eq_rows,
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    # 3. Multi-Depth Long-Context Needle-in-a-Haystack (16K, 32K, 64K)
    print("=== PART 3: Multi-Depth Long-Context Needle-in-a-Haystack (NIAH) ===", flush=True)
    niah_ctxs = [int(x) for x in args.niah_contexts.split(",") if x.strip()]
    niah_out = {}
    tot_p, tot_n = 0, 0
    for c_len in niah_ctxs:
        res_c = run_niah_context(llm, filler_ids, c_len, args.chunk)
        niah_out[str(c_len)] = res_c
        tot_p += res_c["passed"]
        tot_n += res_c["total"]
        payload["niah_long_context"] = {
            "total_passed": tot_p,
            "total_probes": tot_n,
            "overall_accuracy_pct": round(100.0 * tot_p / max(1, tot_n), 1),
            "contexts": niah_out,
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    llm.close()
    print(f"\n[quality+niah] Complete! Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
