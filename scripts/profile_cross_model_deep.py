"""Deep Micro-Architectural Operator, Memory-Hierarchy, PMU Energy, and MoE Routing Profiler
for non-DeepSeek Dense (`Qwen3-14B-4bit`) and Sparse MoE (`Qwen3-30B-A3B-4bit`) checkpoints.

Produces three publication-grade profiling suites per model on a dedicated 24 GB Apple Silicon node:
  1. `prefill_operator_breakdown`: Synchronized per-operator latency (ms and %) across L in {64, 512, 2048}
     covering Embedding dequant, RMSNorm, GQA QKV+QKNorm+RoPE, Causal SDPA+O-proj, MoE Router,
     NVMe Slab I/O wait, Quantized SwiGLU FFN / 1D-sorted gather_qmm, and LM Head.
  2. `decode_batch_and_energy_sweep`: Per-operator decode breakdown + Apple PMU board power (W, J/tok,
     kWh/1M tok) + IOAccelerator GPU utilization % + IOBlockStorageDriver physical NAND read/write bytes
     + MoE routing skew/entropy/Gini/coupon-collector verification across B in {1, 16, 64, 256}.
  3. `unified_memory_pressure_io_ablation`: True >24 GB out-of-core unified-memory collision test
     (12.5 GiB active wired GQA KV working set + out-of-core weight streaming) comparing OS `mmap` vs.
     buffered `preadv` (page cache on) vs. zero-copy `F_NOCACHE` `preadv` unified-memory slabs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from deepinfer_mac import format as F  # noqa: E402
from deepinfer_mac import scaling as SC  # noqa: E402
from deepinfer_mac.store import ExpertStore  # noqa: E402
from hw_profiler import HardwareProfiler, analyze_moe_routing_histogram  # noqa: E402
from qwen_slab_engine import (  # noqa: E402
    MmapExpertReader,
    QwenSlabModel,
    WaveKVState,
    _qwen_moe_group_ffn,
    build_qwen_prompts,
    load_tokenizer,
    prefill_stage_batch,
    step_stage_wave,
)


def _sync_ms(t0: float, *arrs) -> tuple[float, float]:
    if arrs:
        mx.eval(*arrs)
    now = time.perf_counter()
    return (now - t0) * 1000.0, now


def profile_prefill_operators(slab_dir: Path, cache_gb: float, lengths: list[int]) -> dict:
    os.environ["DEEPINFER_CACHE_POLICY"] = "cycle"
    os.environ["DEEPINFER_PAGE_CACHE"] = "0"
    os.environ["STORE_LOOP_CUT"] = "1"
    ExpertStore.POLICY = "cycle"
    ExpertStore.PAGE_CACHE = False
    ExpertStore.LOOP_CUT = True

    tok = load_tokenizer(slab_dir)
    model = QwenSlabModel(slab_dir, cache_gb=cache_gb, io_mode="fnocache")
    a = model.a
    results = {}

    for L in lengths:
        prompt_ids = build_qwen_prompts(tok, 1, target_len=L)[0]
        if hasattr(model.store, "clear_cache"):
            model.store.clear_cache()

        hw = HardwareProfiler(interval_s=0.25).start()
        acc = {
            "embed_ms": 0.0,
            "rmsnorm_ms": 0.0,
            "gqa_qkv_qknorm_rope_ms": 0.0,
            "gqa_sdpa_oproj_ms": 0.0,
            "moe_router_topk_ms": 0.0,
            "nvme_io_wait_ms": 0.0,
            "ffn_qmm_ms": 0.0,
            "lm_head_ms": 0.0,
        }
        t_wall0 = time.perf_counter()
        t0 = time.perf_counter()
        h = model.embed(prompt_ids)
        dt, t0 = _sync_ms(t0, h)
        acc["embed_ms"] += dt

        for i in range(a.n_layers):
            lay = model.layers[i]
            nxt = model.layers.get(i + 1)
            hn = mx.fast.rms_norm(h, lay.in_norm, a.rms_norm_eps)
            dt, t0 = _sync_ms(t0, hn)
            acc["rmsnorm_ms"] += dt

            at = lay.attn
            q = at.q_proj(hn).reshape(1, L, a.n_heads, a.head_dim)
            q = mx.fast.rms_norm(q, at.q_norm, a.rms_norm_eps).transpose(0, 2, 1, 3)
            k = at.k_proj(hn).reshape(1, L, a.n_kv_heads, a.head_dim)
            k = mx.fast.rms_norm(k, at.k_norm, a.rms_norm_eps).transpose(0, 2, 1, 3)
            v = at.v_proj(hn).reshape(1, L, a.n_kv_heads, a.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, a.head_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, a.head_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=0)
            dt, t0 = _sync_ms(t0, q, k, v)
            acc["gqa_qkv_qknorm_rope_ms"] += dt

            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=at.scale, mask="causal" if L > 1 else None)
            o = at.o_proj(o.transpose(0, 2, 1, 3).reshape(L, a.n_heads * a.head_dim))
            h = h + o
            dt, t0 = _sync_ms(t0, h)
            acc["gqa_sdpa_oproj_ms"] += dt

            hf = mx.fast.rms_norm(h, lay.post_norm, a.rms_norm_eps)
            dt, t0 = _sync_ms(t0, hf)
            acc["rmsnorm_ms"] += dt

            w_before = model.store.stats["wait_s"]
            if not a.is_moe:
                if nxt is not None:
                    nxt.issue_readahead([0])
                slab, slots = model.store.get_slots(lay.key, [0])
                io_ms = (model.store.stats["wait_s"] - w_before) * 1000.0
                acc["nvme_io_wait_ms"] += io_ms
                t0 = time.perf_counter()
                p1, p3, p2 = slab.proj("w1"), slab.proj("w3"), slab.proj("w2")
                s = slots[0]
                g = mx.quantized_matmul(hf, p1[0][s], p1[1][s], p1[2][s], transpose=True, group_size=F.GROUP, bits=p1[3])
                u = mx.quantized_matmul(hf, p3[0][s], p3[1][s], p3[2][s], transpose=True, group_size=F.GROUP, bits=p3[3])
                act = (nn.silu(g) * u).astype(hf.dtype)
                fo = mx.quantized_matmul(act, p2[0][s], p2[1][s], p2[2][s], transpose=True, group_size=F.GROUP, bits=p2[3])
                h = h + fo
                dt, t0 = _sync_ms(t0, h)
                acc["ffn_qmm_ms"] += dt
            else:
                w_rt, idx_rt = lay.route(hf)
                idx_np = np.array(idx_rt).astype(np.int64)
                dt, t0 = _sync_ms(t0, w_rt)
                acc["moe_router_topk_ms"] += dt
                fo, _ = lay.ffn_forward(hf, next_layer=nxt)
                h = h + fo
                mx.eval(h)
                now = time.perf_counter()
                io_ms = (model.store.stats["wait_s"] - w_before) * 1000.0
                tot_ffn_ms = (now - t0) * 1000.0
                acc["nvme_io_wait_ms"] += io_ms
                acc["ffn_qmm_ms"] += max(0.0, tot_ffn_ms - io_ms)
                t0 = now

        lg = model.head(mx.fast.rms_norm(h[-1:], model.norm, a.rms_norm_eps)).astype(mx.float32)
        dt, _ = _sync_ms(t0, lg)
        acc["lm_head_ms"] += dt
        wall_s = time.perf_counter() - t_wall0
        hw_sum = hw.stop()

        tot_ms = max(1e-6, sum(acc.values()))
        pct = {k.replace("_ms", "_pct"): round(100.0 * v / tot_ms, 2) for k, v in acc.items()}
        results[str(L)] = {
            "context_tokens": L,
            "wall_s": round(wall_s, 3),
            "prefill_tok_s": round(L / wall_s, 2),
            "operators_ms": {k: round(v, 2) for k, v in acc.items()},
            "operators_pct": pct,
            "peak_gib": round(mx.get_peak_memory() / (2**30), 3),
            "hw_profile": hw_sum,
        }
        print(
            f"[prefill-prof L={L:4d}] {wall_s:.2f}s ({L/wall_s:.1f} tok/s) | "
            f"GQA={pct['gqa_qkv_qknorm_rope_pct']+pct['gqa_sdpa_oproj_pct']:.1f}% "
            f"NVMe_wait={pct['nvme_io_wait_pct']:.1f}% FFN={pct['ffn_qmm_pct']:.1f}%",
            flush=True,
        )

    model.close()
    gc.collect()
    mx.clear_cache()
    return results


def profile_decode_batches(slab_dir: Path, cache_gb: float, batches: list[int], steps: int = 8) -> dict:
    os.environ["DEEPINFER_CACHE_POLICY"] = "cycle"
    os.environ["DEEPINFER_PAGE_CACHE"] = "0"
    os.environ["STORE_LOOP_CUT"] = "1"
    ExpertStore.POLICY = "cycle"
    ExpertStore.PAGE_CACHE = False
    ExpertStore.LOOP_CUT = True

    tok = load_tokenizer(slab_dir)
    model = QwenSlabModel(slab_dir, cache_gb=cache_gb, io_mode="fnocache")
    a = model.a
    out = {}

    for B in batches:
        n_p = min(B, 16)
        while B % n_p != 0:
            n_p -= 1
        prompts = build_qwen_prompts(tok, n_p, target_len=32)
        flat_ids = [tid for p in prompts for tid in p]
        lens = [len(p) for p in prompts]
        h0 = model.embed(flat_ids)
        h_out, seq_kvs, _ = prefill_stage_batch(model, h0, lens)
        offs = np.cumsum([0] + lens).tolist()
        last_idx = mx.array([offs[m + 1] - 1 for m in range(n_p)], dtype=mx.int32)
        lg0 = model.head(mx.fast.rms_norm(h_out[last_idx], model.norm, a.rms_norm_eps)).astype(mx.float32)
        mx.eval(lg0)
        rep = B // n_p
        cur_toks = []
        for m in range(n_p):
            s_ids = mx.random.categorical(mx.broadcast_to(lg0[m : m + 1], (rep, lg0.shape[-1])))
            cur_toks.extend(np.array(s_ids, dtype=np.int32).tolist())
        del h0, h_out, lg0

        ws = WaveKVState(a, seq_kvs, [rep] * n_p, 0, a.n_layers, max_new=steps + 4, ragged=False)
        seq_kvs.clear()
        if a.is_moe:
            for lay in model.layers.values():
                if lay.routing_counts is not None:
                    lay.routing_counts.fill(0)

        # 1 warmup step
        hd_w = step_stage_wave(model, ws, model.embed(cur_toks))
        mx.eval(hd_w)
        del hd_w

        acc = {
            "embed_ms": 0.0,
            "rmsnorm_ms": 0.0,
            "gqa_qkv_qknorm_rope_ms": 0.0,
            "gqa_sdpa_oproj_ms": 0.0,
            "moe_router_topk_ms": 0.0,
            "nvme_io_wait_ms": 0.0,
            "ffn_qmm_ms": 0.0,
            "lm_head_ms": 0.0,
        }
        st0 = dict(model.store.stats)
        hw = HardwareProfiler(interval_s=0.3).start()
        step_dts = []

        for _ in range(steps):
            ts_step = time.perf_counter()
            t0 = ts_step
            hd = model.embed(cur_toks)
            dt, t0 = _sync_ms(t0, hd)
            acc["embed_ms"] += dt

            for i in range(a.n_layers):
                lay = model.layers[i]
                nxt = model.layers.get(i + 1)
                lay.issue_readahead(ws.last_ids.get(lay.key, [0] if not a.is_moe else None))
                hn = mx.fast.rms_norm(hd, lay.in_norm, a.rms_norm_eps)
                dt, t0 = _sync_ms(t0, hn)
                acc["rmsnorm_ms"] += dt

                at = lay.attn
                p = int(ws.pos)
                q = at.q_proj(hn).reshape(B, 1, a.n_heads, a.head_dim)
                q = mx.fast.rms_norm(q, at.q_norm, a.rms_norm_eps).transpose(0, 2, 1, 3)
                k = at.k_proj(hn).reshape(B, 1, a.n_kv_heads, a.head_dim)
                k = mx.fast.rms_norm(k, at.k_norm, a.rms_norm_eps).transpose(0, 2, 1, 3)
                v = at.v_proj(hn).reshape(B, 1, a.n_kv_heads, a.head_dim).transpose(0, 2, 1, 3)
                q = mx.fast.rope(q, a.head_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=p)
                k = mx.fast.rope(k, a.head_dim, traditional=False, base=a.rope_theta, scale=1.0, offset=p)
                ws.k_cache[i][:, :, p : p + 1, :] = k.astype(mx.bfloat16)
                ws.v_cache[i][:, :, p : p + 1, :] = v.astype(mx.bfloat16)
                dt, t0 = _sync_ms(t0, q, ws.k_cache[i], ws.v_cache[i])
                acc["gqa_qkv_qknorm_rope_ms"] += dt

                o = mx.fast.scaled_dot_product_attention(
                    q, ws.k_cache[i][:, :, : p + 1, :], ws.v_cache[i][:, :, : p + 1, :], scale=at.scale
                )
                o = at.o_proj(o.transpose(0, 2, 1, 3).reshape(B, a.n_heads * a.head_dim))
                hd = hd + o
                dt, t0 = _sync_ms(t0, hd)
                acc["gqa_sdpa_oproj_ms"] += dt

                hf = mx.fast.rms_norm(hd, lay.post_norm, a.rms_norm_eps)
                dt, t0 = _sync_ms(t0, hf)
                acc["rmsnorm_ms"] += dt

                w_before = model.store.stats["wait_s"]
                if not a.is_moe:
                    if nxt is not None:
                        nxt.issue_readahead([0])
                    slab, slots = model.store.get_slots(lay.key, [0])
                    io_ms = (model.store.stats["wait_s"] - w_before) * 1000.0
                    acc["nvme_io_wait_ms"] += io_ms
                    t0 = time.perf_counter()
                    p1, p3, p2 = slab.proj("w1"), slab.proj("w3"), slab.proj("w2")
                    s = slots[0]
                    g = mx.quantized_matmul(hf, p1[0][s], p1[1][s], p1[2][s], transpose=True, group_size=F.GROUP, bits=p1[3])
                    u = mx.quantized_matmul(hf, p3[0][s], p3[1][s], p3[2][s], transpose=True, group_size=F.GROUP, bits=p3[3])
                    act = (nn.silu(g) * u).astype(hf.dtype)
                    fo = mx.quantized_matmul(act, p2[0][s], p2[1][s], p2[2][s], transpose=True, group_size=F.GROUP, bits=p2[3])
                    hd = hd + fo
                    dt, t0 = _sync_ms(t0, hd)
                    acc["ffn_qmm_ms"] += dt
                else:
                    w_rt, idx_rt = lay.route(hf)
                    _ = np.array(idx_rt)
                    dt, t0 = _sync_ms(t0, w_rt)
                    acc["moe_router_topk_ms"] += dt
                    nxt_ids = ws.last_ids.get(nxt.key) if nxt is not None else None
                    fo, _ = lay.ffn_forward(hf, last_ids=ws.last_ids, next_layer=nxt, next_ids=nxt_ids)
                    hd = hd + fo
                    mx.eval(hd)
                    now = time.perf_counter()
                    io_ms = (model.store.stats["wait_s"] - w_before) * 1000.0
                    tot_ffn_ms = (now - t0) * 1000.0
                    acc["nvme_io_wait_ms"] += io_ms
                    acc["ffn_qmm_ms"] += max(0.0, tot_ffn_ms - io_ms)
                    t0 = now

            ws.advance()
            hn_end = mx.fast.rms_norm(hd, model.norm, a.rms_norm_eps)
            parts = []
            for r0 in range(0, B, 128):
                parts.append(mx.random.categorical(model.head(hn_end[r0 : r0 + 128]).astype(mx.float32)))
                mx.eval(parts[-1])
            nxt_tok = mx.concatenate(parts)
            dt, _ = _sync_ms(t0, nxt_tok)
            acc["lm_head_ms"] += dt
            cur_toks = np.array(nxt_tok, dtype=np.int32).tolist()
            step_dts.append(time.perf_counter() - ts_step)

        hw_sum = hw.stop()
        st1 = dict(model.store.stats)
        bytes_read = st1["bytes"] - st0["bytes"]
        tok_gen = B * steps
        tok_s = tok_gen / sum(step_dts)
        bw = hw_sum["power_and_thermal"]["board_watts_mean"]
        j_tok = round(bw / tok_s, 4) if bw > 0 else None
        per_step_ms = {k: round(v / steps, 2) for k, v in acc.items()}
        tot_ms = max(1e-6, sum(per_step_ms.values()))
        pct = {k.replace("_ms", "_pct"): round(100.0 * v / tot_ms, 2) for k, v in per_step_ms.items()}

        moe_info = {}
        if a.is_moe:
            # Per-step active experts vs theoretical coupon collector 1 - (1 - k/E)^B
            hist = np.stack([model.layers[i].routing_counts for i in sorted(model.layers)], axis=0)
            moe_info = analyze_moe_routing_histogram(hist, a.top_k)
            moe_info["theoretical_coupon_collector_fraction_at_B"] = round(
                SC.expected_expert_fraction(float(B), a.n_experts, a.top_k), 4
            )

        out[str(B)] = {
            "batch_rows": B,
            "prompts": n_p,
            "steps": steps,
            "tok_s_sync_profiled": round(tok_s, 2),
            "step_latency_mean_s": round(float(np.mean(step_dts)), 3),
            "mb_flash_per_token": round((bytes_read / 1e6) / tok_gen, 2),
            "gb_flash_per_step": round((bytes_read / 1e9) / steps, 3),
            "board_watts_mean": bw,
            "joules_per_token": j_tok,
            "kwh_per_1m_tokens": round((j_tok * 1e6) / 3.6e6, 4) if j_tok is not None else None,
            "operators_per_step_ms": per_step_ms,
            "operators_pct": pct,
            "hw_profile": hw_sum,
            "moe_routing_profile": moe_info,
        }
        print(
            f"[decode-prof B={B:3d}] {tok_s:6.2f} tok/s | {j_tok} J/tok | {(bytes_read/1e6)/tok_gen:6.1f} MB/tok | "
            f"GQA={pct['gqa_qkv_qknorm_rope_pct']+pct['gqa_sdpa_oproj_pct']:.1f}% "
            f"NVMe_wait={pct['nvme_io_wait_pct']:.1f}% FFN={pct['ffn_qmm_pct']:.1f}%",
            flush=True,
        )
        del ws
        gc.collect()
        mx.clear_cache()

    model.close()
    return out


def profile_unified_memory_pressure_io(slab_dir: Path, cache_gb: float, pin_kv_gib: float = 12.0) -> dict:
    """Compare OS `mmap` vs Buffered `preadv` (`PAGE_CACHE=1`) vs Zero-Copy `F_NOCACHE` `preadv`
    while holding a `pin_kv_gib` active wired Metal KV working set on a 24 GB Apple Silicon node."""
    tok = load_tokenizer(slab_dir)
    prompts = build_qwen_prompts(tok, 16, target_len=32)
    flat_ids = [tid for p in prompts for tid in p]
    lens = [len(p) for p in prompts]
    rows = 128
    steps = 6

    # Allocate active wired Metal working set as 2D [rows_256mb, 134217728] bf16 tensor (avoids int32 1D axis overflow)
    n_blocks_256mb = max(1, int(round(pin_kv_gib * 4.0)))
    pinned_kv = mx.ones((n_blocks_256mb, 128 * 1024 * 1024), dtype=mx.bfloat16)
    mx.eval(pinned_kv)
    actual_pin_gib = n_blocks_256mb * 0.25
    print(f"[um-pressure] Wired {actual_pin_gib:.2f} GiB active Metal working set; testing 3 I/O regimes ...", flush=True)

    configs = [
        ("os_mmap", "mmap", "lru", True),
        ("buffered_preadv_pagecache", "fnocache", "lru", True),
        ("zerocopy_fnocache_slab", "fnocache", "cycle", False),
    ]
    results = {}

    for label, io_mode, policy, page_cache in configs:
        os.environ["DEEPINFER_CACHE_POLICY"] = policy
        os.environ["DEEPINFER_PAGE_CACHE"] = "1" if page_cache else "0"
        os.environ["STORE_LOOP_CUT"] = "1" if policy == "cycle" else "0"
        ExpertStore.POLICY = policy
        ExpertStore.PAGE_CACHE = page_cache
        ExpertStore.LOOP_CUT = policy == "cycle"

        model = QwenSlabModel(slab_dir, cache_gb=cache_gb, io_mode=io_mode)
        hw = HardwareProfiler(interval_s=0.3).start()
        t_pf0 = time.perf_counter()
        h0 = model.embed(flat_ids)
        h_out, seq_kvs, _ = prefill_stage_batch(model, h0, lens)
        offs = np.cumsum([0] + lens).tolist()
        last_idx = mx.array([offs[m + 1] - 1 for m in range(16)], dtype=mx.int32)
        lg0 = model.head(mx.fast.rms_norm(h_out[last_idx], model.norm, model.a.rms_norm_eps)).astype(mx.float32)
        # Touch `pinned_kv` across blocks so macOS keeps those Metal pages wired in unified memory
        pin_touch = mx.sum(pinned_kv[:, 0]).astype(mx.float32) * 0.0
        lg0 = lg0 + pin_touch
        mx.eval(lg0)
        ttft_s = time.perf_counter() - t_pf0

        rep = rows // 16
        cur_toks = []
        for m in range(16):
            s_ids = mx.random.categorical(mx.broadcast_to(lg0[m : m + 1], (rep, lg0.shape[-1])))
            cur_toks.extend(np.array(s_ids, dtype=np.int32).tolist())
        del h0, h_out, lg0

        ws = WaveKVState(model.a, seq_kvs, [rep] * 16, 0, model.a.n_layers, max_new=steps + 4, ragged=False)
        seq_kvs.clear()

        step_dts = []
        for k in range(steps):
            ts = time.perf_counter()
            hd = step_stage_wave(model, ws, model.embed(cur_toks))
            hn = mx.fast.rms_norm(hd, model.norm, model.a.rms_norm_eps)
            nxt = mx.random.categorical(
                model.head(hn).astype(mx.float32) + mx.sum(pinned_kv[:, k]).astype(mx.float32) * 0.0
            )
            mx.eval(nxt)
            cur_toks = np.array(nxt, dtype=np.int32).tolist()
            step_dts.append(time.perf_counter() - ts)

        hw_sum = hw.stop()
        tok_s = (rows * len(step_dts)) / sum(step_dts)
        model.close()
        del ws
        gc.collect()
        mx.clear_cache()

        results[label] = {
            "io_mode": io_mode,
            "page_cache": page_cache,
            "pinned_active_kv_gib": pin_kv_gib,
            "slab_budget_gib": cache_gb,
            "ttft_s": round(ttft_s, 3),
            "decode_tok_s": round(tok_s, 2),
            "step_p50_s": round(float(np.percentile(step_dts, 50)), 3),
            "step_p95_s": round(float(np.percentile(step_dts, 95)), 3),
            "hw_profile": hw_sum,
        }
        vm = hw_sum["unified_memory_vm"]
        nand = hw_sum["nand_io"]
        print(
            f"  [{label}] TTFT={ttft_s:.2f}s decode={tok_s:.2f} tok/s | "
            f"UBC_after={vm['file_backed_ubc_after_gib']:.2f} GiB (delta {vm['file_backed_ubc_delta_gib']:+.2f}) | "
            f"comp_after={vm['compressor_after_gib']:.2f} GiB | NAND_write={nand['physical_write_mb']:.1f} MB",
            flush=True,
        )

    del pinned_kv
    gc.collect()
    mx.clear_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slab_dir")
    ap.add_argument("--cache-gb", type=float, default=0.85)
    ap.add_argument("--pin-kv-gib", type=float, default=11.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    slab_dir = Path(args.slab_dir)
    t0 = time.perf_counter()
    doc = {
        "slab_dir": str(slab_dir),
        "cache_gb": args.cache_gb,
        "prefill_operator_breakdown": profile_prefill_operators(slab_dir, args.cache_gb, [64, 512, 2048]),
        "decode_batch_and_energy_sweep": profile_decode_batches(slab_dir, args.cache_gb, [1, 16, 64, 256], steps=8),
        "unified_memory_pressure_io_ablation": profile_unified_memory_pressure_io(
            slab_dir, args.cache_gb, pin_kv_gib=args.pin_kv_gib
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(doc, indent=2))
    print(f"=== WROTE DEEP PROFILE -> {args.out} in {doc['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
