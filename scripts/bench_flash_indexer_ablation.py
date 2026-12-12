"""5-Stage Component Ablation for FlashIndexer-MLX / DoSA-Metal on Apple Silicon.

Decomposes the end-to-end 8-layer DeepSeek-V4.1-Flash Indexer speedup and exactness (`0` Top-K mismatches)
at 64K, 128K, and 256K token contexts into each concrete mechanism:
  0. baseline_mlx: Exhaustive _index_block (BF16 GEMM + fused head sum + int64 argpartition/sort + dense bool mask)
  1. slc_radix_dense: +Causal slab trimming & 16K SLC-resident tiling + 2-pass 16-bit BF16 threadgroup Radix Top-K
  2. two_level_gathered: +Compact int32 [Q, 2048] candidate blocks (8 MB vs 512 MB-2 GB bool mask) & simdgroup_bfloat8x8 gathered block scorer on L24..L36
  3. full_dosa_metal: +100%-GPU Certified DoSA-Metal (BF16 pre-rounding floor tau_pre + Vote-Carried HOT seed + simd_ballot compaction + slab-0 guard)
  4. yoco_hoisted_encoder_chunk: Non-final YOCO prefill chunk (L02, L08, L14, L20 -> hoisting L20 to replay boundary)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from deepinfer_mac.model.flash_indexer_mlx import (
    SLAB_QUERIES,
    _dense_slab,
    blocks_to_bool_mask,
    run_flash_indexer,
    score_candidate_blocks_topk,
)
from deepinfer_mac.model.model import Args, Attention, CompressorState, Growable, Shared, rms_norm
from deepinfer_mac.model.ops import fp4_act_quant, rope_tail
from scripts.bench_flash_indexer import detect_gpu_peak_tflops, run_baseline_indexer


def run_slc_radix_only(attn: Attention, q: mx.array, w: mx.array, visible: mx.array, index_k: mx.array, T: int, sh: Shared):
    """Stage 1: Causal trimming + 16K SLC tiling + 16-bit BF16 Radix Top-K (dense bool mask for L24..L36, no DoSA)."""
    a = attn.a
    L = q.shape[0]
    vis32 = visible.astype(mx.int32)
    q_bf, w_bf = q.astype(mx.bfloat16), w.astype(mx.bfloat16)
    outs, cbs = [], []
    mx.eval(vis32)
    for b0 in range(0, L, SLAB_QUERIES):
        b1 = min(L, b0 + SLAB_QUERIES)
        vis_s = vis32[b0:b1]
        T_s = min(T, max(0, int(vis_s[-1].item())))
        cand_slice = sh.candidates[b0:b1] if (attn.uses_candidates and sh.candidates is not None) else None
        idx, cb = _dense_slab(
            q_bf[b0:b1], w_bf[b0:b1], vis_s, index_k[:T_s], a.index_topk,
            attn.is_candidate_source, a.candidate_topk_blocks, a.candidate_block_size,
            attn.uses_candidates, cand_slice,
        )
        if attn.is_candidate_source and cb is not None:
            if cb.shape[1] < a.candidate_topk_blocks:
                cb = mx.concatenate([cb, mx.full((b1 - b0, a.candidate_topk_blocks - cb.shape[1]), -1, dtype=mx.int32)], axis=-1)
            cbs.append(cb)
            mx.eval(idx, cb)
        else:
            mx.eval(idx)
        outs.append(idx)
    if attn.is_candidate_source and cbs:
        all_cb = cbs[0] if len(cbs) == 1 else mx.concatenate(cbs, axis=0)
        sh.candidate_blocks = all_cb
        sh.candidates = blocks_to_bool_mask(all_cb, T, a.candidate_block_size)
        mx.eval(sh.candidates)
    res = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
    mx.eval(res)
    return res


def run_two_level_gathered_no_dosa(attn: Attention, q: mx.array, w: mx.array, visible: mx.array, index_k: mx.array, T: int, sh: Shared):
    """Stage 2: Stage 1 + Compact int32 candidate blocks & simdgroup_bfloat8x8 gathered scorer on L24..L36 (no DoSA)."""
    a = attn.a
    L = q.shape[0]
    vis32 = visible.astype(mx.int32)
    q_bf, w_bf = q.astype(mx.bfloat16), w.astype(mx.bfloat16)
    if attn.uses_candidates and getattr(sh, "candidate_blocks", None) is not None:
        outs = []
        for b0 in range(0, L, SLAB_QUERIES):
            b1 = min(L, b0 + SLAB_QUERIES)
            idx = score_candidate_blocks_topk(
                q_bf[b0:b1], w_bf[b0:b1], index_k, sh.candidate_blocks[b0:b1], vis32[b0:b1], a.index_topk
            )
            mx.eval(idx)
            outs.append(idx)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)

    outs, cbs = [], []
    mx.eval(vis32)
    for b0 in range(0, L, SLAB_QUERIES):
        b1 = min(L, b0 + SLAB_QUERIES)
        vis_s = vis32[b0:b1]
        T_s = min(T, max(0, int(vis_s[-1].item())))
        idx, cb = _dense_slab(
            q_bf[b0:b1], w_bf[b0:b1], vis_s, index_k[:T_s], a.index_topk,
            attn.is_candidate_source, a.candidate_topk_blocks, a.candidate_block_size,
            False, None,
        )
        if attn.is_candidate_source and cb is not None:
            if cb.shape[1] < a.candidate_topk_blocks:
                cb = mx.concatenate([cb, mx.full((b1 - b0, a.candidate_topk_blocks - cb.shape[1]), -1, dtype=mx.int32)], axis=-1)
            cbs.append(cb)
            mx.eval(idx, cb)
        else:
            mx.eval(idx)
        outs.append(idx)
    if attn.is_candidate_source and cbs:
        sh.candidate_blocks = cbs[0] if len(cbs) == 1 else mx.concatenate(cbs, axis=0)
        sh.candidates = None
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/dsv41-mac")
    ap.add_argument("--capture", default="")
    ap.add_argument("--contexts", default="65536,131072,262144")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--out", default="paper/logs/flash_indexer_ablation_m4.json")
    ns = ap.parse_args()

    root = Path(ns.model).expanduser()
    args = Args.from_dict(json.loads((root / "inference_config.json").read_text()))
    brand, gpu_cores, peak_tflops = detect_gpu_peak_tflops()
    cap = np.load(ns.capture) if (ns.capture and Path(ns.capture).exists()) else None
    embed_mm = np.memmap(root / "embed.bf16", dtype=np.uint16, mode="r").reshape(-1, args.dim)
    rng = np.random.default_rng(42)

    attns, norms = {}, {}
    for lid in args.index_source_layers:
        d = mx.load(str(root / "dense" / f"L{lid:02d}.safetensors"))
        attns[lid] = Attention(args, lid, d)
        norms[lid] = d["attn_norm.weight"]
        mx.eval(norms[lid])

    Q = ns.chunk
    tok_ids = rng.integers(100, 15000, size=max(Q, 2048), dtype=np.int64)
    x_emb = mx.array(np.ascontiguousarray(embed_mm[tok_ids])).view(mx.bfloat16)
    mx.eval(x_emb)

    k_chol = {}
    for src_lid in (2, 20):
        r = attns[src_lid].ratio
        if cap is not None and f"L{src_lid}_k_pre" in cap:
            kp = cap[f"L{src_lid}_k_pre"].astype(np.float64)
        else:
            h_s = rms_norm(x_emb, norms[src_lid], args.norm_eps)
            ct = CompressorState(r, Growable(512), Growable(128))
            lat = attns[src_lid]._compress(h_s, ct)
            kp_mx = rms_norm(attns[src_lid].i_wk(lat), attns[src_lid].i_k_norm, args.norm_eps)
            mx.eval(kp_mx)
            kp = np.array(kp_mx.astype(mx.float32)).astype(np.float64)
        sinks = kp[:16].astype(np.float32)
        mu = kp[16:].mean(axis=0)
        L_c = np.linalg.cholesky(np.cov(kp[16:], rowvar=False) + 1e-6 * np.eye(128))
        k_chol[r] = (sinks, mu, L_c, attns[src_lid])

    out_report = {
        "device": brand,
        "gpu_cores": gpu_cores,
        "peak_bf16_tflops": peak_tflops,
        "chunk_queries": Q,
        "stages_description": {
            "0_baseline_mlx": "Exhaustive MLX _index_block (BF16 GEMM + fused head reduction + int64 argpartition/sort + dense bool mask)",
            "1_slc_radix_dense": "+Causal slab trimming & 16K SLC tiling + 2-pass 16-bit BF16 threadgroup Radix Top-K (still dense bool mask on L24..36)",
            "2_two_level_gathered": "+Compact int32 [Q, 2048] candidate blocks (8 MB vs up to 1 GB bool mask) & simdgroup_bfloat8x8 gathered block scorer on L24..36",
            "3_full_dosa_metal": "+100%-GPU Certified DoSA-Metal (BF16 pre-rounding floor tau_pre + Vote-Carried HOT seed + simd_ballot compaction + adaptive slab-0 guard)",
            "4_yoco_hoisted_nonfinal_chunk": "Non-final YOCO prefill chunk (L02, L08, L14 only; Layer 20 Indexer + 384-expert MoE hoisted to replay boundary)",
        },
        "contexts": {},
    }

    for N_tok in [int(x) for x in ns.contexts.split(",") if x.strip()]:
        keys_by_r = {}
        for r, (sinks, mu, L_c, src_attn) in k_chol.items():
            T = N_tok // r
            body = (mu[None, :] + rng.standard_normal((T - 16, 128)) @ L_c.T).astype(np.float32)
            k_cat = mx.concatenate([mx.array(sinks), mx.array(body)], axis=0)
            k_q = fp4_act_quant(rope_tail(k_cat, src_attn.rope.cos_sin(mx.arange(T) * r), 64)).astype(mx.bfloat16)
            mx.eval(k_q)
            keys_by_r[r] = k_q

        # Build authentic per-layer q, w, visible
        qw_by_l = {}
        for lid in args.index_source_layers:
            at = attns[lid]
            r = at.ratio
            T = N_tok // r
            pos = mx.arange(N_tok - Q, N_tok)
            if cap is not None and f"L{lid}_q_raw" in cap:
                qr_cap = cap[f"L{lid}_q_raw"]
                w_cap = cap[f"L{lid}_w"]
                reps = (Q + qr_cap.shape[0] - 1) // qr_cap.shape[0]
                qr_mx = mx.array(np.tile(qr_cap, (reps, 1, 1))[:Q]).astype(mx.bfloat16)
                w_mx = mx.array(np.tile(w_cap, (reps, 1))[:Q]).astype(mx.bfloat16)
            else:
                h = rms_norm(x_emb[:Q], norms[lid], args.norm_eps)
                qr_mx = rms_norm(at.i_wq_b(rms_norm(at.i_wq_a(h), at.i_wq_a_norm, args.norm_eps)), at.i_q_norm, args.norm_eps).reshape(
                    Q, args.index_n_heads, args.index_head_dim
                )
                w_mx = at.i_weights(h) * (args.index_n_heads**-0.5)
            q_q = fp4_act_quant(rope_tail(qr_mx, at.rope.cos_sin(pos), 64)).astype(mx.bfloat16)
            vis = ((pos + 1) // r).astype(mx.int32)
            mx.eval(q_q, w_mx, vis)
            qw_by_l[lid] = (q_q, w_mx, vis, T)

        # Warmup all 4 runners once
        for runner in (run_baseline_indexer, run_slc_radix_only, run_two_level_gathered_no_dosa, run_flash_indexer):
            sh_w = Shared()
            for lid in (2, 20, 24):
                q_q, w_mx, vis, T = qw_by_l[lid]
                _ = runner(attns[lid], q_q[-32:], w_mx[-32:], vis[-32:], keys_by_r[attns[lid].ratio], T, sh_w)

        stages_ms = {"0_baseline_mlx": {}, "1_slc_radix_dense": {}, "2_two_level_gathered": {}, "3_full_dosa_metal": {}}
        ref_idx = {}
        mismatches = {"1_slc_radix_dense": 0, "2_two_level_gathered": 0, "3_full_dosa_metal": 0}

        for s_name, runner in (
            ("0_baseline_mlx", run_baseline_indexer),
            ("1_slc_radix_dense", run_slc_radix_only),
            ("2_two_level_gathered", run_two_level_gathered_no_dosa),
            ("3_full_dosa_metal", run_flash_indexer),
        ):
            if s_name == "3_full_dosa_metal":
                os.environ["DEEPINFER_DOSA_MIN_KEYS"] = "65536"
            else:
                os.environ.pop("DEEPINFER_DOSA_MIN_KEYS", None)
            sh = Shared()
            for lid in args.index_source_layers:
                q_q, w_mx, vis, T = qw_by_l[lid]
                t0 = time.perf_counter()
                out_idx = runner(attns[lid], q_q, w_mx, vis, keys_by_r[attns[lid].ratio], T, sh)
                mx.eval(out_idx)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                stages_ms[s_name][str(lid)] = round(dt_ms, 2)
                arr = np.sort(np.array(out_idx), axis=-1)
                if s_name == "0_baseline_mlx":
                    ref_idx[lid] = arr
                else:
                    mismatches[s_name] += int(np.sum(arr != ref_idx[lid]))
            del sh
            mx.clear_cache()

        tot = {k: round(sum(v.values()), 2) for k, v in stages_ms.items()}
        enc_base = round(sum(stages_ms["0_baseline_mlx"][str(l)] for l in (2, 8, 14, 20)), 2)
        enc_hoist = round(sum(stages_ms["3_full_dosa_metal"][str(l)] for l in (2, 8, 14)), 2)
        cand_mask_mb_base = round((Q * (N_tok // 1) * 1) / (1024 * 1024), 2)  # bool [Q, T]
        cand_ids_mb_flash = round((Q * args.candidate_topk_blocks * 4) / (1024 * 1024), 2)  # int32 [Q, 2048]

        ctx_rec = {
            "per_layer_ms": stages_ms,
            "total_8layer_ms": tot,
            "speedup_over_baseline": {k: round(tot["0_baseline_mlx"] / tot[k], 2) for k in tot},
            "L02_unmasked_ms": {k: stages_ms[k]["2"] for k in stages_ms},
            "L24_36_cand_sum_ms": {k: round(sum(stages_ms[k][str(l)] for l in (24, 28, 32, 36)), 2) for k in stages_ms},
            "yoco_nonfinal_chunk_ms": {
                "baseline_L02_08_14_20_ms": enc_base,
                "hoisted_dosa_L02_08_14_ms": enc_hoist,
                "speedup": round(enc_base / enc_hoist, 2),
            },
            "candidate_state_memory_mb": {
                "baseline_dense_bool_mb": cand_mask_mb_base,
                "compact_block_ids_mb": cand_ids_mb_flash,
                "memory_reduction_x": round(cand_mask_mb_base / cand_ids_mb_flash, 1),
            },
            "topk_mismatches_across_all_8_layers": mismatches,
        }
        out_report["contexts"][str(N_tok)] = ctx_rec
        print(f"N={N_tok:,}: 8-layer totals (ms) = {tot} | speedups = {ctx_rec['speedup_over_baseline']} | L02 = {ctx_rec['L02_unmasked_ms']} | mismatches = {mismatches}")

    out_path = Path(ns.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_report, indent=2) + "\n")
    print(f"Saved ablation report to {out_path}")


if __name__ == "__main__":
    main()
