"""End-to-end 748.5B (338 GiB SSD checkpoint) long-context prefill & exactness A/B benchmark on Apple Silicon.

Compares `DEEPINFER_FLASH_INDEXER=0` (baseline MLX indexer, no YOCO Layer-20 hoisting) against
`DEEPINFER_FLASH_INDEXER=1` (`FlashIndexer-MLX` + YOCO Layer-20 replay-boundary hoisting) on the
real 40-layer DeepSeek-V4.1-Flash checkpoint (`~/models/dsv41-mac`), measuring:
  1. Cold full-checkpoint chunked prefill TTFT (`0 -> N` tokens), per-chunk latency progression,
     NVMe expert GB read, and peak unified memory (`16K, 32K, 64K, 128K`);
  2. Prefix-cached multi-turn / coding-agent append TTFT (`+turn_tokens` appended onto the live
     `N`-token `SeqState`), both for full 40-layer evaluation (`replay_from=None`, exercising all
     8 indexer layers including L24..L36 two-level Metal tensor-core block gathering) and for
     YOCO bounded replay (`keep_tokens=140`);
  3. End-to-end numerical and token exactness (`max |Delta logit|` at position `N-1`, first greedy
     token match, and multi-token greedy decode trajectory match).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from deepinfer_mac.engine import LLM, SamplingParams  # noqa: E402
from prompts import CODE64_PROMPTS, PROMPTS, STEM64_PROMPTS  # noqa: E402


def build_natural_long_tokens(llm: LLM, needed_tokens: int) -> list[int]:
    """Construct a deterministic, high-entropy natural multi-document prompt (multilingual prose,
    systems code across 10 languages, mathematical proofs, and DeepInfer-Mac source files)."""
    sections: list[str] = [
        "# Comprehensive Technical & Multilingual Corpus for Long-Context Evaluation\n\n"
    ]
    all_prompts = PROMPTS + CODE64_PROMPTS + STEM64_PROMPTS
    for idx, p in enumerate(all_prompts):
        sections.append(f"## Document {idx + 1}\n{p}\n\n")
    for rel in [
        "deepinfer_mac/model/model.py",
        "deepinfer_mac/model/flash_indexer_mlx.py",
        "deepinfer_mac/batch.py",
        "deepinfer_mac/pipeline.py",
        "deepinfer_mac/store.py",
        "deepinfer_mac/scaling.py",
        "deepinfer_mac/engine.py",
    ]:
        fp = ROOT / rel
        if fp.exists():
            sections.append(f"## Source File: {rel}\n```python\n{fp.read_text()}\n```\n\n")

    base_text = "".join(sections)
    base_ids = llm.tokenizer.encode(base_text, add_special_tokens=False).ids
    out_ids: list[int] = [0]  # BOS
    chapter = 1
    while len(out_ids) < needed_tokens + 2048:
        hdr = llm.tokenizer.encode(
            f"\n\n=== Volume {chapter}: Extended Systems & Mathematical Reference ===\n\n",
            add_special_tokens=False,
        ).ids
        out_ids.extend(hdr)
        out_ids.extend(base_ids)
        chapter += 1
    return out_ids[: needed_tokens + 2048]


def make_prompt_of_exact_length(llm: LLM, corpus_ids: list[int], total_len: int, suffix_text: str) -> list[int]:
    """Build a chat-formatted prompt of exact length `total_len` tokens ending with `suffix_text`."""
    tpl_ids, _ = llm.chat_prompt([{"role": "user", "content": "PLACEHOLDER_BODY"}])
    ph_ids = llm.tokenizer.encode("PLACEHOLDER_BODY", add_special_tokens=False).ids
    # Locate placeholder span inside template
    pos = 0
    for i in range(len(tpl_ids) - len(ph_ids) + 1):
        if tpl_ids[i : i + len(ph_ids)] == ph_ids:
            pos = i
            break
    prefix_tpl = tpl_ids[:pos]
    suffix_tpl = tpl_ids[pos + len(ph_ids) :]
    question_ids = llm.tokenizer.encode("\n\n" + suffix_text, add_special_tokens=False).ids
    body_budget = total_len - len(prefix_tpl) - len(question_ids) - len(suffix_tpl)
    assert body_budget > 64, f"total_len={total_len} too small for template"
    body = corpus_ids[1 : 1 + body_budget]  # skip leading BOS inside user body
    full = prefix_tpl + body + question_ids + suffix_tpl
    assert len(full) == total_len, f"Expected {total_len}, got {len(full)}"
    return full


def run_one_mode(
    llm: LLM,
    prompt_ids: list[int],
    turn_ids: list[int],
    flash_enabled: bool,
    prefill_chunk: int,
    decode_tokens: int,
) -> dict:
    os.environ["DEEPINFER_FLASH_INDEXER"] = "1" if flash_enabled else "0"
    eff_chunk = max(min(prefill_chunk, max(len(prompt_ids) // 2, llm.keep_tokens)), llm.keep_tokens)
    llm.prefill_chunk = eff_chunk
    llm.reset()
    llm.weights.experts.clear_cache()
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()

    st = llm.model.new_state()
    chunks, i = [], 0
    while len(prompt_ids) - i > eff_chunk:
        cut = min(eff_chunk, len(prompt_ids) - i - llm.keep_tokens)
        chunks.append(prompt_ids[i : i + cut])
        i += cut
    if i < len(prompt_ids):
        chunks.append(prompt_ids[i:])

    io0 = dict(llm.weights.experts.stats)
    chunk_records = []
    logits = None
    t_cold0 = time.perf_counter()
    for ci, ch in enumerate(chunks):
        final = ci == len(chunks) - 1
        replay = max(0, len(ch) - llm.keep_tokens) if final else len(ch)
        tc0 = time.perf_counter()
        cio0 = llm.weights.experts.stats["bytes"]
        out_c = llm.model.forward(st, ch, replay_from=replay, want_hidden=False)
        if out_c is not None:
            mx.eval(out_c)
            logits = out_c
        mx.synchronize()
        tc1 = time.perf_counter()
        cio1 = llm.weights.experts.stats["bytes"]
        chunk_records.append({
            "chunk_idx": ci,
            "tokens": len(ch),
            "end_pos": st.pos,
            "final": final,
            "latency_s": round(tc1 - tc0, 4),
            "expert_gb": round((cio1 - cio0) / 1e9, 3),
        })
    t_cold1 = time.perf_counter()
    assert logits is not None
    last_tok_s = chunk_records[-1]["latency_s"]

    io1 = dict(llm.weights.experts.stats)
    cold_s = t_cold1 - t_cold0
    cold_gb = (io1["bytes"] - io0["bytes"]) / 1e9
    cold_peak_gb = mx.get_peak_memory() / (1 << 30)
    first_logits_np = np.array(logits[-1], dtype=np.float32)

    # Save exact state snapshot right at N tokens (after `last`)
    snap_at_n = st.snapshot()

    # 2a. Multi-turn / coding-agent append (+turn_tokens) with FULL 40-layer evaluation (replay_from=None)
    gc.collect()
    mx.clear_cache()
    t_f0 = time.perf_counter()
    fio0 = llm.weights.experts.stats["bytes"]
    logits_turn_full = llm.model.forward(st, turn_ids, replay_from=None)
    mx.eval(logits_turn_full)
    mx.synchronize()
    t_f1 = time.perf_counter()
    turn_full_s = t_f1 - t_f0
    turn_full_gb = (llm.weights.experts.stats["bytes"] - fio0) / 1e9
    turn_full_last_logit = np.array(logits_turn_full[-1], dtype=np.float32)
    del logits_turn_full

    # 2b. Restore N-token snapshot and test YOCO bounded-replay multi-turn append (+turn_tokens)
    st.restore(snap_at_n)
    gc.collect()
    mx.clear_cache()
    t_y0 = time.perf_counter()
    yio0 = llm.weights.experts.stats["bytes"]
    rep_y = max(0, len(turn_ids) - llm.keep_tokens)
    logits_turn_yoco_last = llm.model.forward(st, turn_ids, replay_from=rep_y)
    mx.eval(logits_turn_yoco_last)
    mx.synchronize()
    t_y1 = time.perf_counter()
    turn_yoco_s = t_y1 - t_y0
    turn_yoco_gb = (llm.weights.experts.stats["bytes"] - yio0) / 1e9
    turn_yoco_last_logit = np.array(logits_turn_yoco_last[-1], dtype=np.float32)
    del logits_turn_yoco_last

    # 3. Restore N-token snapshot and greedy decode `decode_tokens` tokens
    st.restore(snap_at_n)
    sp = SamplingParams(temperature=0.0, max_tokens=decode_tokens, ignore_eos=True)
    rng = np.random.default_rng(0)
    greedy_ids: list[int] = []
    cur_logits = first_logits_np
    t_d0 = time.perf_counter()
    for step_i in range(decode_tokens):
        from deepinfer_mac.engine import sample_lp

        tok, _, _ = sample_lp(cur_logits, sp, rng, None)
        greedy_ids.append(int(tok))
        if step_i < decode_tokens - 1:
            nxt = llm.model.forward(st, [tok])
            mx.eval(nxt)
            cur_logits = np.array(nxt[-1], dtype=np.float32)
    mx.synchronize()
    t_d1 = time.perf_counter()
    greedy_text = llm.tokenizer.decode(greedy_ids, skip_special_tokens=False)

    top5_idx = np.argsort(-first_logits_np)[:5]
    top5 = [(int(i), round(float(first_logits_np[i]), 5)) for i in top5_idx]

    del st, snap_at_n
    llm.reset()
    gc.collect()
    mx.clear_cache()

    return {
        "flash_indexer": flash_enabled,
        "effective_chunk": eff_chunk,
        "cold_prefill_s": round(cold_s, 3),
        "cold_prefill_tok_s": round(len(prompt_ids) / cold_s, 2),
        "cold_expert_gb_read": round(cold_gb, 3),
        "cold_peak_gb": round(cold_peak_gb, 3),
        "last_token_forward_s": round(last_tok_s, 4),
        "chunks": chunk_records,
        "turn_tokens": len(turn_ids),
        "turn_full40_s": round(turn_full_s, 3),
        "turn_full40_tok_s": round(len(turn_ids) / turn_full_s, 2),
        "turn_full40_expert_gb": round(turn_full_gb, 3),
        "turn_yoco_s": round(turn_yoco_s, 3),
        "turn_yoco_tok_s": round(len(turn_ids) / turn_yoco_s, 2),
        "turn_yoco_expert_gb": round(turn_yoco_gb, 3),
        "decode_tokens": decode_tokens,
        "decode_s": round(t_d1 - t_d0, 3),
        "greedy_token_ids": greedy_ids,
        "greedy_text": greedy_text,
        "first_logit_top5": top5,
        "_first_logits": first_logits_np,
        "_turn_full_logits": turn_full_last_logit,
        "_turn_yoco_logits": turn_yoco_last_logit,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", type=str, default="16384,32768,65536,131072")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--turn-tokens", type=int, default=1024)
    ap.add_argument("--decode-tokens", type=int, default=8)
    ap.add_argument("--cache-gb", type=float, default=3.8)
    ap.add_argument("--out", type=Path, default=ROOT / "paper/logs/e2e_long_prefill_m4.json")
    args = ap.parse_args()

    ctx_list = [int(x) for x in args.contexts.split(",") if x.strip()]
    max_ctx = max(ctx_list)

    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())

    print(f"[e2e-prefill] Loading 748.5B LLM (cache_gb={args.cache_gb}, chunk={args.chunk}) on {chip}...", flush=True)
    llm = LLM(expert_cache_gb=args.cache_gb, prefill_chunk=args.chunk)
    corpus_ids = build_natural_long_tokens(llm, max_ctx + args.turn_tokens + 4096)
    turn_text = (
        "\n\nFollow-up engineering review: Given all modules, proofs, and systems measurements above, "
        "derive the exact memory-bandwidth crossover between two-level tensor-core block gathering and "
        "subspace screening, then list the numbered invariants required for zero Top-K mismatches:\n"
    )
    turn_base = llm.tokenizer.encode(turn_text, add_special_tokens=False).ids
    while len(turn_base) < args.turn_tokens:
        turn_base = turn_base + corpus_ids[500 : 500 + (args.turn_tokens - len(turn_base))]
    turn_ids = turn_base[: args.turn_tokens]

    # Quick 256-token JIT warmup so Metal shader / MLX compilation overhead does not pollute the first context
    print("[e2e-prefill] Running 256-token Metal/MLX compile warmup...", flush=True)
    warm_ids = make_prompt_of_exact_length(llm, corpus_ids, 512, "Summarize briefly:")
    for flag in ("0", "1"):
        os.environ["DEEPINFER_FLASH_INDEXER"] = flag
        llm.reset()
        st_w = llm.model.new_state()
        o_w = llm.model.forward(st_w, warm_ids[:256], replay_from=256)
        if o_w is not None:
            mx.eval(o_w)
        o_w2 = llm.model.forward(st_w, warm_ids[256:], replay_from=116)
        mx.eval(o_w2)
        del st_w, o_w2
    llm.reset()
    llm.weights.experts.clear_cache()

    if args.out.exists():
        results = json.loads(args.out.read_text())
        results["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    else:
        results = {
            "benchmark": "e2e_748b_long_context_prefill_ab",
            "model": "DeepSeek-V4.1-Flash (748.5B, 338 GiB mixed 2/3/4-bit SSD checkpoint)",
            "device": chip,
            "ram_gb": round(mem_bytes / (1 << 30), 1),
            "os": platform.platform(),
            "mlx_version": mx.__version__,
            "prefill_chunk": args.chunk,
            "keep_tokens": llm.keep_tokens,
            "expert_cache_gb": args.cache_gb,
            "turn_tokens": args.turn_tokens,
            "decode_tokens": args.decode_tokens,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "contexts": {},
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    question = (
        "Based on all technical chapters, code listings, and mathematical theorems above, "
        "state the three core architectural bottlenecks of running a 750B-class MoE on 24 GB "
        "fanless laptops and give the exact closed-form scaling equation:"
    )

    for ctx in ctx_list:
        print(f"\n================ CONTEXT N = {ctx} ================", flush=True)
        prompt_ids = make_prompt_of_exact_length(llm, corpus_ids, ctx, question)

        print(f"[N={ctx}] Running Mode 1: FlashIndexer-MLX + YOCO Hoisting (DEEPINFER_FLASH_INDEXER=1)...", flush=True)
        fast = run_one_mode(llm, prompt_ids, turn_ids, True, args.chunk, args.decode_tokens)
        print(
            f"  -> Flash: cold={fast['cold_prefill_s']:.2f}s ({fast['cold_prefill_tok_s']:.1f} tok/s, "
            f"{fast['cold_expert_gb_read']:.1f} GB SSD, peak {fast['cold_peak_gb']:.2f} GiB), "
            f"turn_full40={fast['turn_full40_s']:.2f}s, turn_yoco={fast['turn_yoco_s']:.2f}s, "
            f"greedy={fast['greedy_token_ids']}",
            flush=True,
        )

        print(f"[N={ctx}] Running Mode 0: Baseline MLX (DEEPINFER_FLASH_INDEXER=0)...", flush=True)
        base = run_one_mode(llm, prompt_ids, turn_ids, False, args.chunk, args.decode_tokens)
        print(
            f"  -> Base : cold={base['cold_prefill_s']:.2f}s ({base['cold_prefill_tok_s']:.1f} tok/s, "
            f"{base['cold_expert_gb_read']:.1f} GB SSD, peak {base['cold_peak_gb']:.2f} GiB), "
            f"turn_full40={base['turn_full40_s']:.2f}s, turn_yoco={base['turn_yoco_s']:.2f}s, "
            f"greedy={base['greedy_token_ids']}",
            flush=True,
        )

        max_logit_diff = float(np.max(np.abs(fast.pop("_first_logits") - base.pop("_first_logits"))))
        max_turn_full_diff = float(np.max(np.abs(fast.pop("_turn_full_logits") - base.pop("_turn_full_logits"))))
        max_turn_yoco_diff = float(np.max(np.abs(fast.pop("_turn_yoco_logits") - base.pop("_turn_yoco_logits"))))

        g_fast, g_base = fast["greedy_token_ids"], base["greedy_token_ids"]
        exact_prefix = 0
        for a_id, b_id in zip(g_fast, g_base):
            if a_id == b_id:
                exact_prefix += 1
            else:
                break

        nonfinal_fast = [c["latency_s"] for c in fast["chunks"] if not c["final"]]
        nonfinal_base = [c["latency_s"] for c in base["chunks"] if not c["final"]]
        last_enc_spd = (nonfinal_base[-1] / nonfinal_fast[-1]) if nonfinal_fast and nonfinal_base else 1.0

        summary = {
            "context_tokens": ctx,
            "baseline_mlx": base,
            "flash_indexer_mlx": fast,
            "comparison": {
                "cold_ttft_speedup_x": round(base["cold_prefill_s"] / fast["cold_prefill_s"], 4),
                "cold_ttft_saved_s": round(base["cold_prefill_s"] - fast["cold_prefill_s"], 3),
                "cold_ssd_saved_gb": round(base["cold_expert_gb_read"] - fast["cold_expert_gb_read"], 3),
                "cold_peak_ram_saved_gb": round(base["cold_peak_gb"] - fast["cold_peak_gb"], 3),
                "last_nonfinal_chunk_speedup_x": round(last_enc_spd, 4),
                "turn_full40_speedup_x": round(base["turn_full40_s"] / fast["turn_full40_s"], 4),
                "turn_full40_saved_s": round(base["turn_full40_s"] - fast["turn_full40_s"], 3),
                "turn_yoco_speedup_x": round(base["turn_yoco_s"] / fast["turn_yoco_s"], 4),
                "turn_yoco_saved_s": round(base["turn_yoco_s"] - fast["turn_yoco_s"], 3),
                "first_token_exact_match": g_fast[0] == g_base[0],
                "greedy_exact_match_tokens": exact_prefix,
                "greedy_total_tokens": args.decode_tokens,
                "greedy_all_exact_match": g_fast == g_base,
                "max_abs_first_logit_diff": round(max_logit_diff, 6),
                "max_abs_turn_full40_logit_diff": round(max_turn_full_diff, 6),
                "max_abs_turn_yoco_logit_diff": round(max_turn_yoco_diff, 6),
            },
        }
        print(f"[N={ctx}] COMPARISON: {json.dumps(summary['comparison'], indent=2)}", flush=True)
        results["contexts"][str(ctx)] = summary
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    llm.close()
    print(f"\n[e2e-prefill] Saved complete results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
