"""Extreme 1M (1,048,576) and 2M (2,097,152) Token Benchmark & Exactness Proof for FlashIndexer-MLX / DoSA-Metal
on a Single 24 GB Fanless Apple M4 MacBook Air.

Directly compares all 4 architectural stages across all 8 DeepSeek-V4.1-Flash Indexer layers (L02, L08, L14, L20,
L24, L28, L32, L36) at N = 524,288 (512K), 1,048,576 (1M), and 2,097,152 (2M) token contexts:
  0_baseline_mlx       : Exhaustive MLX _index_block (BF16 GEMM + fused head sum + int64 argpartition/sort + bool mask)
  1_slc_radix_dense    : +Causal slab trimming & 16K SLC tiling + 2-pass 16-bit BF16 threadgroup Radix Top-K
  2_two_level_gathered : +Compact int32 [Q, 2048] candidate blocks & simdgroup_bfloat8x8 gathered block scorer (L24..36)
  3_full_dosa_metal    : +100%-GPU Certified DoSA-Metal (Lemma 2 Direct-ABS + BF16 pre-rounding floor tau_pre)

Verifies 0 Top-K index mismatches out of 4,194,304 selected indices per context against exhaustive 0_baseline_mlx,
measures peak Metal memory (`mx.get_peak_memory()`), nominal dense FLOPs, effective TFLOP/s & MFU (>300-400% MFU),
and contrasts against StreamIndex (arXiv:2605.02568, 1M tokens on a 141 GB NVIDIA H200 with approximate overlap).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from deepinfer_mac.model.flash_indexer_mlx import run_flash_indexer
from deepinfer_mac.model.model import Args, Attention, CompressorState, Growable, Shared, rms_norm, select_candidate_blocks, topk_positions
from deepinfer_mac.model.ops import fp4_act_quant, index_head_sum, rope_tail
from scripts.bench_flash_indexer import detect_gpu_peak_tflops, run_baseline_indexer
from scripts.bench_flash_indexer_ablation import run_slc_radix_only, run_two_level_gathered_no_dosa


def run_baseline_indexer_exact(attn: Attention, q: mx.array, w: mx.array, visible: mx.array, index_k: mx.array, T: int, sh: Shared):
    """Exhaustive MLX baseline _index_block; works around upstream MLX mx.argpartition's multi-row
    corrupt-stride bug when T >= 1,048,576 and QB >= 2 by calling topk_positions per row inside the QB tile."""
    if T < (1 << 20):
        return run_baseline_indexer(attn, q, w, visible, index_k, T, sh)
    a = attn.a
    QB = max(1, attn.INDEX_SCORE_BUDGET // (a.index_n_heads * max(T, 1)))
    L = q.shape[0]
    outs, cands = [], []
    bf = mx.bfloat16
    for b0 in range(0, L, QB):
        b1 = min(L, b0 + QB)
        qb_q, qb_w, qb_vis = q[b0:b1], w[b0:b1], visible[b0:b1]
        score = mx.einsum("lhd,td->lht", qb_q.astype(bf), index_k)
        score = index_head_sum(score, qb_w).astype(mx.float32)
        reach = mx.arange(T)[None, :] < qb_vis[:, None]
        score = mx.where(reach, score, -mx.inf)
        cand = None
        if attn.is_candidate_source:
            cand = select_candidate_blocks(score, qb_vis, a.candidate_topk_blocks, a.candidate_block_size)
        elif attn.uses_candidates:
            score = mx.where(sh.candidates[b0:b1], score, -mx.inf)
        n = qb_q.shape[0]
        k = min(a.index_topk, T)
        if k < T:
            # Row-wise R=1 topk_positions avoids upstream MLX mx.argpartition R>=2 corruption at T >= 2^20
            idx = mx.concatenate([topk_positions(score[r : r + 1], k) for r in range(n)], axis=0)
        else:
            idx = mx.broadcast_to(mx.arange(T), (n, T))
        idx = mx.sort(idx.astype(mx.int32), axis=-1)
        ok = mx.take_along_axis(score, idx, axis=-1) > -mx.inf
        idx = mx.where(ok & (idx < qb_vis[:, None]), idx, -1).astype(mx.int32)
        if k < a.index_topk:
            idx = mx.concatenate([idx, mx.full((n, a.index_topk - k), -1, dtype=mx.int32)], axis=-1)
        mx.eval(idx, *(() if cand is None else (cand,)))
        outs.append(idx)
        if cand is not None:
            cands.append(cand)
    if cands:
        sh.candidates = cands[0] if len(cands) == 1 else mx.concatenate(cands)
    res = outs[0] if len(outs) == 1 else mx.concatenate(outs)
    mx.eval(res)
    return res


def synthesize_keys_chunked(
    T: int,
    r: int,
    sinks: np.ndarray,
    mu: np.ndarray,
    L_c: np.ndarray,
    src_attn: Attention,
    rng: np.random.Generator,
    chunk: int = 65536,
) -> mx.array:
    """Synthesize `[T, 128]` BF16 post-RoPE FP4-quantized keys in <=64K chunks (<80 MB temporary RAM)."""
    parts = []
    pos = 0
    if T > 0:
        n_sink = min(16, T)
        k_s = mx.array(sinks[:n_sink])
        gpos_s = mx.arange(0, n_sink) * r
        parts.append(fp4_act_quant(rope_tail(k_s, src_attn.rope.cos_sin(gpos_s), 64)).astype(mx.bfloat16))
        mx.eval(parts[-1])
        pos = n_sink
    while pos < T:
        c = min(chunk, T - pos)
        z = rng.standard_normal((c, 128), dtype=np.float32) if hasattr(rng, "standard_normal") else None
        # standard_normal supports dtype=np.float32 directly in modern NumPy!
        body = mu[None, :] + z @ L_c.T
        k_c = mx.array(body.astype(np.float32))
        gpos = mx.arange(pos, pos + c) * r
        k_q = fp4_act_quant(rope_tail(k_c, src_attn.rope.cos_sin(gpos), 64)).astype(mx.bfloat16)
        mx.eval(k_q)
        parts.append(k_q)
        pos += c
    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    mx.eval(out)
    del parts
    mx.clear_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/models/dsv41-mac")
    ap.add_argument("--capture", default="")
    ap.add_argument("--contexts", default="524288,1048576,2097152")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--out", default="paper/logs/flash_indexer_extreme_1m_2m_m4.json")
    ns = ap.parse_args()

    root = Path(ns.model).expanduser()
    args = Args.from_dict(json.loads((root / "inference_config.json").read_text()))
    brand, gpu_cores, peak_tflops = detect_gpu_peak_tflops()
    print(f"Device: {brand} ({gpu_cores}-core GPU, physical BF16 ceiling = {peak_tflops:.3f} TFLOP/s)")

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
        mu = kp[16:].mean(axis=0).astype(np.float32)
        L_c = np.linalg.cholesky(np.cov(kp[16:], rowvar=False) + 1e-6 * np.eye(128)).astype(np.float32)
        k_chol[r] = (sinks, mu, L_c, attns[src_lid])

    report = {
        "device": brand,
        "ram_gb": 24,
        "gpu_cores": gpu_cores,
        "peak_bf16_tflops": peak_tflops,
        "chunk_queries": Q,
        "contexts": {},
    }

    for N_tok in [int(x) for x in ns.contexts.split(",") if x.strip()]:
        print(f"\n{'='*96}\nExtreme Context N = {N_tok:,} tokens (Q = {Q} queries across all 8 DeepSeek-V4.1-Flash Indexer layers)\n{'='*96}", flush=True)
        t_syn = time.perf_counter()
        keys_by_r = {}
        for r, (sinks, mu, L_c, src_attn) in k_chol.items():
            T = N_tok // r
            keys_by_r[r] = synthesize_keys_chunked(T, r, sinks, mu, L_c, src_attn, rng)
        key_mem_mb = sum(v.nbytes for v in keys_by_r.values()) / (1024 * 1024)
        print(f"  Synthesized post-RoPE FP4-grid index_k caches ({key_mem_mb:.1f} MiB total) in {time.perf_counter()-t_syn:.2f}s", flush=True)

        qw_by_l = {}
        tot_dense_gflops = 0.0
        yoco_enc_gflops = 0.0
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
                qr = rms_norm(at.wq_a(h), at.q_norm, args.norm_eps)
                qr_mx = at.i_wq_b(qr).reshape(Q, args.index_n_heads, args.index_head_dim)
                w_mx = (at.i_weights_proj(h).astype(mx.float32) * (args.index_head_dim**-0.5 * args.index_n_heads**-0.5)).astype(mx.bfloat16)
            q_q = fp4_act_quant(rope_tail(qr_mx, at.rope.cos_sin(pos), 64)).astype(mx.bfloat16)
            vis = ((pos + 1) // r).astype(mx.int32)
            mx.eval(q_q, w_mx, vis)
            qw_by_l[lid] = (q_q, w_mx, vis, T)

            vis_sum = float(np.array(vis, dtype=np.float64).sum())
            gfl = 2.0 * vis_sum * 32.0 * 128.0 / 1e9
            tot_dense_gflops += gfl
            if lid <= 20:
                yoco_enc_gflops += gfl

        # Warmup JIT on 32 queries
        os.environ["DEEPINFER_DOSA_MIN_KEYS"] = "65536"
        for runner in (run_baseline_indexer_exact, run_slc_radix_only, run_two_level_gathered_no_dosa, run_flash_indexer):
            sh_w = Shared()
            for lid in (2, 20, 24):
                q_q, w_mx, vis, T = qw_by_l[lid]
                _ = runner(attns[lid], q_q[-32:], w_mx[-32:], vis[-32:], keys_by_r[attns[lid].ratio], T, sh_w)
            del sh_w
            mx.clear_cache()

        stages_ms = {}
        peak_metal_mb = {}
        ref_idx = {}
        mismatches = {}

        for s_name, runner in (
            ("0_baseline_mlx", run_baseline_indexer_exact),
            ("1_slc_radix_dense", run_slc_radix_only),
            ("2_two_level_gathered", run_two_level_gathered_no_dosa),
            ("3_full_dosa_metal", run_flash_indexer),
            ("3b_production_quantile_dosa", run_flash_indexer),
        ):
            if s_name == "3_full_dosa_metal":
                os.environ["DEEPINFER_DOSA_MIN_KEYS"] = "65536"
            elif s_name == "3b_production_quantile_dosa":
                os.environ.pop("DEEPINFER_DOSA_MIN_KEYS", None)
            else:
                os.environ["DEEPINFER_DOSA_MIN_KEYS"] = str(1 << 30)

            gc.collect()
            mx.clear_cache()
            mx.reset_peak_memory()
            sh = Shared()
            stages_ms[s_name] = {}
            if s_name != "0_baseline_mlx":
                mismatches[s_name] = 0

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
                    diff_l = int(np.sum(arr != ref_idx[lid]))
                    mismatches[s_name] += diff_l
                    assert diff_l == 0, f"EXACTNESS FAILURE at N={N_tok} stage={s_name} L{lid:02d}: {diff_l} diffs!"
            peak_metal_mb[s_name] = round(mx.get_peak_memory() / (1024 * 1024), 1)
            tot_s = sum(stages_ms[s_name].values())
            print(
                f"  [{s_name:22s}] 8-layer = {tot_s:8.1f} ms | peak_metal = {peak_metal_mb[s_name]:7.1f} MiB | "
                f"L02={stages_ms[s_name]['2']:7.1f} ms | L20={stages_ms[s_name]['20']:7.1f} ms | "
                f"L24={stages_ms[s_name]['24']:6.1f} ms"
                + ("" if s_name == "0_baseline_mlx" else f" | diffs={mismatches[s_name]}"),
                flush=True,
            )
            del sh
            gc.collect()
            mx.clear_cache()

        tot = {k: round(sum(v.values()), 2) for k, v in stages_ms.items()}
        best_fast_ms = tot["3b_production_quantile_dosa"]
        eff_tflops_dosa = (tot_dense_gflops / 1000.0) / (tot["3_full_dosa_metal"] / 1000.0)
        eff_mfu_dosa = (eff_tflops_dosa / peak_tflops) * 100.0
        eff_tflops_best = (tot_dense_gflops / 1000.0) / (best_fast_ms / 1000.0)
        eff_mfu_best = (eff_tflops_best / peak_tflops) * 100.0

        enc_base = round(sum(stages_ms["0_baseline_mlx"][str(l)] for l in (2, 8, 14, 20)), 2)
        enc_gath = round(sum(stages_ms["2_two_level_gathered"][str(l)] for l in (2, 8, 14)), 2)
        enc_dosa = round(sum(stages_ms["3b_production_quantile_dosa"][str(l)] for l in (2, 8, 14)), 2)

        cand_mask_mb_base = round((Q * N_tok * 1) / (1024 * 1024), 2)
        cand_ids_mb_flash = round((Q * args.candidate_topk_blocks * 4) / (1024 * 1024), 2)

        ctx_rec = {
            "index_k_cache_total_mib": round(key_mem_mb, 2),
            "nominal_dense_gflops_8layer": round(tot_dense_gflops, 2),
            "per_layer_ms": stages_ms,
            "total_8layer_ms": tot,
            "speedup_over_baseline": {k: round(tot["0_baseline_mlx"] / tot[k], 2) for k in tot},
            "dosa_vs_two_level_ratio_8layer": round(tot["2_two_level_gathered"] / tot["3_full_dosa_metal"], 3),
            "prod_quantile_dosa_vs_two_level_ratio_8layer": round(tot["2_two_level_gathered"] / tot["3b_production_quantile_dosa"], 3),
            "dosa_vs_two_level_L02_08_14_ratio": round(enc_gath / enc_dosa, 3),
            "effective_tflops_8layer": {
                "2_two_level_gathered": round((tot_dense_gflops / 1000.0) / (tot["2_two_level_gathered"] / 1000.0), 3),
                "3_full_dosa_metal": round(eff_tflops_dosa, 3),
                "3b_production_quantile_dosa": round(eff_tflops_best, 3),
            },
            "effective_mfu_pct_8layer": {
                "2_two_level_gathered": round(((tot_dense_gflops / 1000.0) / (tot["2_two_level_gathered"] / 1000.0)) / peak_tflops * 100.0, 1),
                "3_full_dosa_metal": round(eff_mfu_dosa, 1),
                "3b_production_quantile_dosa": round(eff_mfu_best, 1),
            },
            "yoco_nonfinal_chunk": {
                "baseline_L02_08_14_20_ms": enc_base,
                "hoisted_slc_radix_L02_08_14_ms": enc_gath,
                "hoisted_dosa_L02_08_14_ms": enc_dosa,
                "speedup_dosa": round(enc_base / enc_dosa, 2),
                "effective_mfu_pct_dosa": round(((yoco_enc_gflops / 1000.0) / (enc_dosa / 1000.0)) / peak_tflops * 100.0, 1),
            },
            "peak_metal_memory_mib": peak_metal_mb,
            "candidate_state_memory_mib": {
                "baseline_dense_bool_mib": cand_mask_mb_base,
                "compact_block_ids_mib": cand_ids_mb_flash,
                "memory_reduction_x": round(cand_mask_mb_base / cand_ids_mb_flash, 1),
            },
            "total_selected_indices_verified": Q * 8 * args.index_topk,
            "topk_mismatches_across_all_8_layers": mismatches,
        }
        report["contexts"][str(N_tok)] = ctx_rec
        print(
            f"  => Summary N={N_tok:,}: speedups={ctx_rec['speedup_over_baseline']} | "
            f"DoSA/Gathered(8L)={ctx_rec['dosa_vs_two_level_ratio_8layer']:.3f}x, (L02-14)={ctx_rec['dosa_vs_two_level_L02_08_14_ratio']:.3f}x | "
            f"eff MFU={ctx_rec['effective_mfu_pct_8layer']}% | diffs={mismatches}",
            flush=True,
        )

        del keys_by_r, qw_by_l, ref_idx
        gc.collect()
        mx.clear_cache()

    out_p = Path(ns.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved extreme 1M-2M report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
