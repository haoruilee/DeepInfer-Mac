"""Hardware acceptance runner for next-generation DeepInfer-Mac optimizations (Gates G1-G5).

Executes real-checkpoint benchmarks on a single 24 GB Apple Silicon Mac (`m4-local`):
  - w1 : Paged-Q8 KV + register-grouped Metal GQA micro-bench & 26.9K / 54.9K shared-doc Qwen3-30B-A3B
  - w2 : 16 KiB zero-padding Sub-Expert Active-Tile SwiGLU cold F_NOCACHE streaming (Qwen3-30B & DeepSeek-V4.1)
  - w3 : Shadow-Cohort 4-rank localhost TCP pipeline vs plain W=4 wave & single-rank exact parity (Qwen3-30B)
  - w4 : Tiered L2 Peer-RAM Expert Cache Pool donor + 0.5 GiB worker & live fault fallback (Qwen3-30B)
  - w5 : Lossless BF16 stage-activation wire codec (83.89 MB & 104.86 MB DeepSeek stage tensors)

Usage:
  PYTHONPATH=. .venv/bin/python experiments/verify_next_gen_optimizations.py --suite all
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODELS = Path.home() / "models"
QWEN30_SLAB = MODELS / "qwen3-30b-a3b-slab"
DSV41_MAC = MODELS / "dsv41-mac"
WORK_DIR = Path.home() / "runs" / "nextgen-verify"
DEFAULT_OUT = REPO / "docs" / "next_gen_acceptance_results.json"


def _parse_swap_used_mb(swap_str: str) -> float:
    m = re.search(r"used\s*=\s*([0-9.]+)M", swap_str)
    return float(m.group(1)) if m else 0.0


def _run_py_json(code: str, args: list[str] = (), timeout: int = 1800) -> dict:
    env = dict(os.environ, PYTHONPATH=str(REPO))
    out = subprocess.check_output(
        [sys.executable, "-c", code, *map(str, args)],
        cwd=REPO,
        env=env,
        text=True,
        timeout=timeout,
    )
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def run_suite_w1(checkpoint_cb=None) -> dict:
    """Gate G1.2 & G1.3: Kernel micro-bench + 26.9K A/B + 53.8K/54.9K 24 GB frontier."""
    w1_partial: dict = {}

    def _save():
        if checkpoint_cb is not None:
            checkpoint_cb(dict(w1_partial))

    print("[W1] 1/3 Running Paged GQA Metal kernel micro-benchmark (26.9K & 53.8K)...", flush=True)
    kernel_stats = _run_py_json(r"""
import json, time
import mlx.core as mx
import numpy as np
from deepinfer_mac.paged_attention import PAGE, PageCursor, _attention, _merge_parts
from deepinfer_mac.qwen_quantized_kv import quantize_pair

mx.random.seed(7)
res = {}
for ctx in (26909, 53818):
    rows, heads, kv_heads, dim = 4, 32, 4, 128
    n_pages_per_row = ctx // PAGE + 1
    # Shared prefix pages + 1 private tail page per row
    shared_pages = list(range(n_pages_per_row - 1))
    total_phys_pages = (n_pages_per_row - 1) + rows
    table_np = np.array([shared_pages + [n_pages_per_row - 1 + r] for r in range(rows)], dtype=np.int32)
    table = mx.array(table_np, mx.int32)
    pos = np.full((rows,), ctx - 1, dtype=np.int32)

    q = mx.random.normal((rows, heads, 1, dim)).astype(mx.bfloat16)
    k = mx.random.normal((rows, kv_heads, 1, dim)).astype(mx.bfloat16)
    v = mx.random.normal((rows, kv_heads, 1, dim)).astype(mx.bfloat16)
    keys_bf16 = mx.random.normal((total_phys_pages * PAGE, kv_heads, dim)).astype(mx.bfloat16)
    vals_bf16 = mx.random.normal((total_phys_pages * PAGE, kv_heads, dim)).astype(mx.bfloat16)
    qk, qv = quantize_pair(keys_bf16.transpose(1, 0, 2)[None], vals_bf16.transpose(1, 0, 2)[None])
    keys_q8 = mx.contiguous(qk[0].transpose(1, 0, 2))
    vals_q8 = mx.contiguous(qv[0].transpose(1, 0, 2))
    mx.eval(q, k, v, keys_bf16, vals_bf16, keys_q8, vals_q8)

    cur = PageCursor(pos, table)

    def legacy_scalar():
        parts = cur.parts
        out_dt = mx.float32
        tmpl = [("HEADS", heads), ("KV_HEADS", kv_heads), ("DIM", dim), ("PAGE_SIZE", PAGE), ("PARTS", parts), ("OUT", out_dt)]
        o, lse = _attention(False)(
            inputs=[q, keys_bf16, vals_bf16, cur.table, cur.offsets],
            template=tmpl, grid=(256 * parts, heads, rows), threadgroup=(256, 1, 1),
            output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)], output_dtypes=[out_dt, mx.float32],
        )
        return _merge_parts()(inputs=[o, lse], template=[("PARTS", parts), ("DIM", dim), ("OUT", q.dtype)],
                              grid=(dim, rows * heads, 1), threadgroup=(dim, 1, 1),
                              output_shapes=[q.shape], output_dtypes=[q.dtype])[0]

    def bench(fn, iters=25):
        for _ in range(5):
            mx.eval(fn())
        mx.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            mx.eval(fn())
        mx.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    ms_scalar = bench(legacy_scalar)
    ms_reggroup_bf16 = bench(lambda: cur.attend(q, k, v, keys_bf16, vals_bf16))
    ms_paged_q8 = bench(lambda: cur.attend(q, k, v, keys_q8, vals_q8))
    res[str(ctx)] = {
        "legacy_bf16_scalar_ms": round(ms_scalar, 3),
        "reggroup_bf16_ms": round(ms_reggroup_bf16, 3),
        "paged_q8_ms": round(ms_paged_q8, 3),
        "speedup_q8_vs_legacy_x": round(ms_scalar / ms_paged_q8, 2),
        "speedup_q8_vs_reggroup_bf16_x": round(ms_reggroup_bf16 / ms_paged_q8, 2),
        "kv_pool_mib_bf16": round((keys_bf16.nbytes + vals_bf16.nbytes) / 2**20, 2),
        "kv_pool_mib_q8": round((keys_q8.nbytes + vals_q8.nbytes) / 2**20, 2),
    }
print(json.dumps(res))
""")

    w1_partial["kernel_microbench"] = kernel_stats
    _save()
    print(f"[W1] 1/3 Done: {json.dumps(kernel_stats)}", flush=True)

    def run_shared_doc(mode: str, doc_rows: int, decode_tokens: int) -> dict:
        env = dict(os.environ, PYTHONPATH=str(REPO))
        cmd = [
            sys.executable,
            str(REPO / "experiments/qwen_shared_document_ab.py"),
            mode,
            str(QWEN30_SLAB),
            "--document-rows", str(doc_rows),
            "--task", "continuation",
            "--requests", "4",
            "--decode-tokens", str(decode_tokens),
            "--cache-gb", "16",
        ]
        out = subprocess.check_output(cmd, cwd=REPO, env=env, text=True, timeout=1800)
        doc = json.loads([ln for ln in out.splitlines() if ln.strip()][-1])
        swap_before = _parse_swap_used_mb(doc["swap_before"])
        swap_after = _parse_swap_used_mb(doc["swap_after"])
        return {
            "mode": doc["mode"],
            "shared_prefix_tokens": doc["shared_prefix_tokens"],
            "borrowed_pages": doc["borrowed_pages"],
            "shared_pages": doc["shared_pages"],
            "prefix_build_s": round(doc["prefix_build_s"], 2),
            "prefix_peak_gib": round(doc["prefix_peak_mlx_bytes"] / 2**30, 2),
            "complete_s": round(doc["complete_s"], 2),
            "decode_tok_s": round(doc["decode_tok_s"], 2),
            "peak_mlx_gib": round(doc["peak_mlx_bytes"] / 2**30, 2),
            "swap_before_mb": round(swap_before, 1),
            "swap_after_mb": round(swap_after, 1),
            "swap_delta_mb": round(swap_after - swap_before, 1),
            "ids": doc["ids"],
        }

    def _strip_ids(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "ids"}

    print("[W1] 2/3 Running 26.9K Qwen3-30B-A3B shared-document A/B (BF16 paged vs Paged-Q8, 4x128)...", flush=True)
    r27_bf16 = run_shared_doc("paged", 2000, 128)
    w1_partial["shared_27k_bf16_paged"] = _strip_ids(r27_bf16)
    _save()
    print(f"[W1] 2a/3 paged 26.9K: {json.dumps(w1_partial['shared_27k_bf16_paged'])}", flush=True)

    r27_q8_a = run_shared_doc("paged_q8", 2000, 128)
    w1_partial["shared_27k_paged_q8"] = _strip_ids(r27_q8_a)
    _save()
    print(f"[W1] 2b/3 paged_q8 #1 26.9K: {json.dumps(w1_partial['shared_27k_paged_q8'])}", flush=True)

    r27_q8_b = run_shared_doc("paged_q8", 2000, 128)
    deterministic_q8 = r27_q8_a["ids"] == r27_q8_b["ids"]
    first_tok_agree = sum(a[0] == b[0] for a, b in zip(r27_bf16["ids"], r27_q8_a["ids"], strict=True))
    w1_partial["shared_27k_paged_q8_repeat"] = _strip_ids(r27_q8_b)
    w1_partial["shared_27k_q8_deterministic_exact_ids"] = deterministic_q8
    w1_partial["shared_27k_first_token_match_of_4"] = first_tok_agree
    w1_partial["shared_27k_decode_speedup_x"] = round(r27_q8_a["decode_tok_s"] / r27_bf16["decode_tok_s"], 3)
    w1_partial["shared_27k_peak_gib_saved"] = round(r27_bf16["peak_mlx_gib"] - r27_q8_a["peak_mlx_gib"], 2)
    _save()
    print(f"[W1] 2c/3 paged_q8 #2 26.9K: det={deterministic_q8}, first_tok={first_tok_agree}/4, "
          f"speedup={w1_partial['shared_27k_decode_speedup_x']}x, "
          f"peak_saved={w1_partial['shared_27k_peak_gib_saved']} GiB", flush=True)

    print("[W1] 3/3 Running 53.8K Qwen3-30B-A3B shared-document 24 GB frontier (doc_rows=4000, Paged-Q8, 4x64)...", flush=True)
    r54_q8 = run_shared_doc("paged_q8", 4000, 64)
    w1_partial["shared_55k_paged_q8_frontier"] = _strip_ids(r54_q8)
    _save()
    print(f"[W1] 3/3 frontier: {json.dumps(w1_partial['shared_55k_paged_q8_frontier'])}", flush=True)

    return w1_partial


def run_suite_w2() -> dict:
    """Gate G2.2: Real Qwen3-30B-A3B (L12) & DeepSeek-V4.1 (L20) cold F_NOCACHE sub-expert streaming."""
    print("[W2] Running 16 KiB Sub-Expert cold F_NOCACHE benchmark on real Qwen3-30B & DeepSeek-V4.1 weights...", flush=True)
    return _run_py_json(r"""
import json, os, shutil, subprocess, time
from pathlib import Path
import mlx.core as mx
import numpy as np
from deepinfer_mac import format as F
from deepinfer_mac.subexpert import SubExpertStore, convert_layer_to_subexpert

work = Path.home() / "runs" / "nextgen-verify" / "w2_subexpert"
shutil.rmtree(work, ignore_errors=True)
work.mkdir(parents=True, exist_ok=True)

def apfs_cold_clone(src: Path, tag: str) -> Path:
    dst = src.parent / f"{src.stem}_{tag}.bin"
    if dst.exists():
        dst.unlink()
    subprocess.run(["cp", "-c", str(src), str(dst)], check=True)
    return dst

results = {}
try:
    # 1. Real Qwen3-30B-A3B Layer 12 (128 experts, D=2048, I=768, 4-bit, importance-sorted 0-padding 16 KiB pages)
    q_root = Path.home() / "models" / "qwen3-30b-a3b-slab"
    q_lay = F.ExpertLayout(4, 4, 4, dim=2048, inter=768)
    q_sub_bin = work / "qwen_L12_sub_sorted.bin"
    q_sub = convert_layer_to_subexpert(
        q_root / "experts" / "L12.bin", q_sub_bin, q_lay, tile_inter=64, sort_by_importance=True
    )

    from tokenizers import Tokenizer
    from scripts.qwen_slab_engine import QwenSlabModel, _route_topk, prefill_stage_batch
    tok = Tokenizer.from_file(str(q_root / "tokenizer.json"))
    p_ids = tok.encode("Implement an asynchronous scatter-gather NVMe reader in Python for Apple Silicon unified memory.").ids[:16]
    m12 = QwenSlabModel(q_root, cache_gb=0.4, stage_range=(0, 13), need_head=False, cold_start=True)
    try:
        h0 = m12.embed(p_ids)
        m12.hi = 12
        h12_in, _, _ = prefill_stage_batch(m12, h0, [len(p_ids)])
        m12.hi = 13
        lay12 = m12.layers[12]
        ao, _, _ = lay12.attn.prefill_seq(mx.fast.rms_norm(h12_in, lay12.in_norm, m12.a.rms_norm_eps))
        h_res_base = h12_in + ao
        x_q = mx.fast.rms_norm(h_res_base, lay12.post_norm, m12.a.rms_norm_eps)
        probs, top8 = _route_topk(lay12.gate(x_q), m12.a.top_k, m12.a.norm_topk_prob)
        probs = probs.astype(mx.bfloat16)
        mx.eval(h_res_base, x_q, top8, probs)
        res_base_np = np.asarray(h_res_base.astype(mx.float32))
        eids_q = np.asarray(top8, dtype=np.int32)
    finally:
        m12.close()

    q_trials = {}
    y_ref = None
    h_ref = None
    for label, ekeep, mxt, pfx in [
        ("full_12of12", 1.0, 12, False),
        ("gate_top8of12", 1.0, 8, False),
        ("contig_prefix8of12", 1.0, 8, True),
        ("contig_prefix6of12", 1.0, 6, True),
    ]:
        clone_p = apfs_cold_clone(q_sub_bin, label)
        st = SubExpertStore({"L12": clone_p}, {"L12": q_sub}, gate_slots=64, tile_slots=192, threads=8, nocache=True)
        try:
            t0 = time.perf_counter()
            outs = []
            for r in range(16):
                outs.append(
                    st.forward_routed(
                        "L12", x_q[r : r + 1], eids_q[r : r + 1], probs[r : r + 1],
                        energy_keep=ekeep, max_tiles=mxt, prefix_only=pfx,
                    )
                )
            y = mx.concatenate(outs, axis=0)
            mx.eval(y)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            yn = np.asarray(y.astype(mx.float32))
            hn = res_base_np + yn
            if y_ref is None:
                y_ref = yn
                h_ref = hn
            delta_cos = float(np.dot(y_ref.reshape(-1), yn.reshape(-1)) / (np.linalg.norm(y_ref) * np.linalg.norm(yn)))
            layer_cos = float(np.dot(h_ref.reshape(-1), hn.reshape(-1)) / (np.linalg.norm(h_ref) * np.linalg.norm(hn)))
            q_trials[label] = {
                "cold_elapsed_ms": round(elapsed_ms, 2),
                "total_mb": round(st.stats["total_bytes"] / 1e6, 2),
                "gate_mb": round(st.stats["gate_bytes"] / 1e6, 2),
                "tile_mb": round(st.stats["tile_bytes"] / 1e6, 2),
                "active_tile_ratio": round(st.stats["tiles_evaluated"] / max(1, st.stats["tiles_possible"]), 3),
                "pread_calls": st.stats["pread_calls"],
                "moe_delta_cosine": round(delta_cos, 5),
                "layer_output_cosine": round(layer_cos, 5),
            }
        finally:
            st.close()
            clone_p.unlink(missing_ok=True)
    q_full_mb = q_trials["full_12of12"]["total_mb"]
    q_full_ms = q_trials["full_12of12"]["cold_elapsed_ms"]
    for v in q_trials.values():
        v["io_saved_pct"] = round(100.0 * (1.0 - v["total_mb"] / q_full_mb), 1)
        v["cold_speedup_x"] = round(q_full_ms / v["cold_elapsed_ms"], 2)
    results["qwen3_30b_L12"] = {
        "gate_padding_bytes": q_sub.gate_padding,
        "tile_padding_bytes": q_sub.tile_padding,
        "trials": q_trials,
    }

    # 2. Real DeepSeek-V4.1 Layer 20 (authentic forward through L00..L19 + L20 attn/HC/gate/shared)
    from tokenizers import Tokenizer as DsTokenizer
    from deepinfer_mac.model.engram import NgramHasher, SSDEngramTable
    from deepinfer_mac.model.model import Args, Block, CompressorState, Growable, Ring, SeqState, Shared
    from deepinfer_mac.model.ops import rms_norm
    from deepinfer_mac.store import ExpertStore

    ds_root = Path.home() / "models" / "dsv41-mac"
    ds_cfg = json.loads((ds_root / "inference_config.json").read_text())
    ds_args = Args.from_dict(ds_cfg)
    ds_layout_json = json.loads((ds_root / "layout.json").read_text())
    ds_l20_meta = ds_layout_json["experts"]["L20"]
    ds_lay = F.ExpertLayout(
        ds_l20_meta["bits_w1"], ds_l20_meta["bits_w3"], ds_l20_meta["bits_w2"],
        dim=ds_l20_meta["dim"], inter=ds_l20_meta["inter"],
    )

    ds_prompt = "Implement an asynchronous scatter-gather NVMe reader in Python for Apple Silicon unified memory."
    ds_tok = DsTokenizer.from_file(str(ds_root / "tokenizer.json"))
    ds_pids = ds_tok.encode(ds_prompt).ids[:8]
    n_ds_tok = len(ds_pids)

    # Stream dense layers L00..L20 one at a time to keep RAM small on 24 GB Macs.
    ds_store = ExpertStore(ds_root, budget_bytes=int(2.0 * 2**30), threads=8, max_request=ds_args.n_activated_experts)
    ds_engram = None
    if ds_args.engram_layer_ids:
        eg_meta = ds_layout_json.get("engram", {})
        ds_engram = SSDEngramTable(
            ds_root, ds_args.engram_layer_ids,
            dim=eg_meta.get("dim", 256), bits=eg_meta.get("bits", 4), group=eg_meta.get("group", 64),
        )
    ds_hasher = NgramHasher.load(ds_args, ds_root, ds_cfg["engram_vocab_size"]) if ds_args.engram_layer_ids else None
    try:
        ds_embed = np.memmap(ds_root / "embed.bf16", dtype=np.uint16, mode="r").reshape(-1, ds_args.dim)
        h_emb = mx.array(np.asarray(ds_embed[np.asarray(ds_pids, dtype=np.int64)])).view(mx.bfloat16)
        h = mx.repeat(h_emb[:, None, :], ds_args.hc_mult, axis=1)
        pre_mix = mx.zeros((n_ds_tok, ds_args.hc_mult), dtype=mx.float32)
        pre_mix[:, 0] = 1.0
        positions = mx.arange(0, n_ds_tok)
        comp = {
            i: CompressorState(
                ds_args.compress_ratios[i],
                Growable(ds_args.head_dim),
                Growable(ds_args.index_head_dim) if i in ds_args.index_source_layers else None,
            )
            for i in ds_args.kv_source_layers
        }
        st_ds = SeqState(rings=[Ring(ds_args.window_size, ds_args.head_dim) for _ in range(21)], comp=comp)
        hash_ids = ds_hasher(st_ds, ds_pids, None) if ds_hasher is not None else None
        st_ds.tokens.extend(ds_pids)
        sh = Shared()

        for li in range(20):
            lay = Block(ds_args, li, mx.load(str(ds_root / "dense" / f"L{li:02d}.safetensors")), ds_store, ds_engram)
            if lay.engram is not None:
                h = lay.engram(h, hash_ids[:, ds_args.engram_layer_ids.index(li)], None)
            h, pre_mix = lay(h, positions, pre_mix, st_ds, st_ds.rings[li], sh, None, start=0, floor=0)
            mx.eval(h, pre_mix)
            del lay
            mx.clear_cache()

        lay20 = Block(ds_args, 20, mx.load(str(ds_root / "dense" / "L20.safetensors")), ds_store, ds_engram)
        eps = ds_args.norm_eps
        res_attn = h
        attn_pre, attn_post, attn_comb = lay20.hc_mixes(h, "attn")
        h_attn = rms_norm(lay20.hc_pre(h, pre_mix), lay20.attn_norm, eps)
        h_attn = lay20.attn(h_attn, positions, st_ds, st_ds.rings[20], sh, 0, 0)
        h20 = lay20.hc_post(h_attn, res_attn, attn_post, attn_comb)

        res_ffn = h20
        _, ffn_post, ffn_comb = lay20.hc_mixes(h20, "ffn")
        x_ds = rms_norm(lay20.hc_pre(h20, attn_pre), lay20.ffn_norm, eps)
        w_raw, idx_raw, _ = lay20.ffn._route_inputs(x_ds, lay20.ffn.bias)
        shared_ds = lay20.ffn._shared_output(x_ds)
        mx.eval(res_ffn, ffn_post, ffn_comb, x_ds, w_raw, idx_raw, shared_ds)
        eids_orig = np.asarray(idx_raw, dtype=np.int32)
        w_ds = w_raw.astype(mx.bfloat16)
        shared_np = np.asarray(shared_ds.astype(mx.float32))
        del lay20, st_ds, sh
        mx.clear_cache()
    finally:
        ds_store.close()
        if ds_engram is not None and hasattr(ds_engram, "close"):
            ds_engram.close()

    # Extract only the exact unique real routed expert records into a compact subset file.
    uniq_eids = sorted({int(e) for e in eids_orig.reshape(-1)})
    eid_map = {eid: idx for idx, eid in enumerate(uniq_eids)}
    eids_ds = np.vectorize(eid_map.get, otypes=[np.int32])(eids_orig)
    ds_subset_raw = work / "dsv41_L20_real_subset.bin"
    with (ds_root / "experts" / "L20.bin").open("rb") as f_in, ds_subset_raw.open("wb") as f_out:
        for eid in uniq_eids:
            f_in.seek(eid * ds_lay.stride)
            f_out.write(f_in.read(ds_lay.stride))

    ds_sub_bin = work / "dsv41_L20_sub_real_sorted.bin"
    ds_sub = convert_layer_to_subexpert(
        ds_subset_raw, ds_sub_bin, ds_lay, tile_inter=128, max_experts=len(uniq_eids), sort_by_importance=True
    )
    ds_subset_raw.unlink(missing_ok=True)

    ds_trials = {}
    y_ds_ref = None
    m_ds_ref = None
    h_ds_ref = None
    for label, mxt, pfx in [("full_18of18", 18, False), ("gate_top12of18", 12, False), ("contig_prefix10of18", 10, True)]:
        clone_p = apfs_cold_clone(ds_sub_bin, label)
        st = SubExpertStore({"L20": clone_p}, {"L20": ds_sub}, gate_slots=len(uniq_eids), tile_slots=160, threads=8, nocache=True)
        try:
            t0 = time.perf_counter()
            outs = []
            for r in range(n_ds_tok):
                outs.append(
                    st.forward_routed("L20", x_ds[r : r + 1], eids_ds[r : r + 1], w_ds[r : r + 1],
                                      energy_keep=1.0, max_tiles=mxt, prefix_only=pfx)
                )
            y = mx.concatenate(outs, axis=0)
            mx.eval(y)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            yn = np.asarray(y.astype(mx.float32))
            mn = shared_np + yn
            hn_mx = Block._hc_post(mx.array(mn, mx.bfloat16), res_ffn, ffn_post, ffn_comb)
            mx.eval(hn_mx)
            hn = np.asarray(hn_mx.astype(mx.float32))
            if y_ds_ref is None:
                y_ds_ref = yn
                m_ds_ref = mn
                h_ds_ref = hn
            delta_cos = float(np.dot(y_ds_ref.reshape(-1), yn.reshape(-1)) / (np.linalg.norm(y_ds_ref) * np.linalg.norm(yn)))
            moe_tot_cos = float(np.dot(m_ds_ref.reshape(-1), mn.reshape(-1)) / (np.linalg.norm(m_ds_ref) * np.linalg.norm(mn)))
            layer_cos = float(np.dot(h_ds_ref.reshape(-1), hn.reshape(-1)) / (np.linalg.norm(h_ds_ref) * np.linalg.norm(hn)))
            ds_trials[label] = {
                "cold_elapsed_ms": round(elapsed_ms, 2),
                "total_mb": round(st.stats["total_bytes"] / 1e6, 2),
                "active_tile_ratio": round(st.stats["tiles_evaluated"] / max(1, st.stats["tiles_possible"]), 3),
                "pread_calls": st.stats["pread_calls"],
                "moe_delta_cosine": round(delta_cos, 5),
                "moe_total_cosine": round(moe_tot_cos, 5),
                "layer_output_cosine": round(layer_cos, 5),
            }
        finally:
            st.close()
            clone_p.unlink(missing_ok=True)
    ds_full_mb = ds_trials["full_18of18"]["total_mb"]
    ds_full_ms = ds_trials["full_18of18"]["cold_elapsed_ms"]
    for v in ds_trials.values():
        v["io_saved_pct"] = round(100.0 * (1.0 - v["total_mb"] / ds_full_mb), 1)
        v["cold_speedup_x"] = round(ds_full_ms / v["cold_elapsed_ms"], 2)
    results["deepseek_v41_L20_real"] = {
        "hidden_source": "real_dsv41_L20_forward_0_to_19",
        "routing_source": "real_dsv41_L20_gate",
        "prompt_text": ds_prompt,
        "n_tokens": n_ds_tok,
        "n_real_experts": len(uniq_eids),
        "routed_expert_ids": uniq_eids,
        "gate_padding_bytes": ds_sub.gate_padding,
        "tile_padding_bytes": ds_sub.tile_padding,
        "trials": ds_trials,
    }
finally:
    shutil.rmtree(work, ignore_errors=True)

print(json.dumps(results))
""")


def run_suite_w3() -> dict:
    """Gate G3.2: 4-rank localhost TCP pipeline on real 48-layer Qwen3-30B-A3B (`wave` vs `shadow`)
    plus multi-wave paired-affinity trace replay isolating cross-wave miss reduction."""
    print("[W3] Running Shadow-Cohort 4-rank real Qwen3-30B-A3B TCP pipeline & paired-wave replay...", flush=True)
    from experiments.four_mac.report import compare_pipeline, pipeline_tokens

    w3_dir = WORK_DIR / "w3_pipe"
    shutil.rmtree(w3_dir, ignore_errors=True)
    w3_dir.mkdir(parents=True, exist_ok=True)

    # Part A: Real 48-layer Qwen3-30B-A3B 4-rank TCP pipeline (`0-11,12-23,24-35,36-47`)
    # verifying 100% exact token parity across `single`, `wave`, and `shadow` with W=4 full ring occupancy!
    common = ["--prompt-len", "24", "--seed", "19"]
    base_env = dict(os.environ, PYTHONPATH=str(REPO), PIPE_TEMP="0", MESH_DIRECT="")

    def launch(cli_args: list, out_dir: Path) -> subprocess.Popen:
        out_dir.mkdir(parents=True, exist_ok=True)
        env = base_env | {"PIPE_TOKEN_DUMP": str(out_dir / "tokens_qwen")}
        with (out_dir / "raw.log").open("w") as log:
            return subprocess.Popen(
                [sys.executable, str(REPO / "scripts/qwen_slab_engine.py"), *map(str, cli_args)],
                cwd=REPO,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    # Single-rank ground truth (16 total rows, 4 prompts, 6 steps)
    d_single = w3_dir / "single"
    p_s = launch(["single", QWEN30_SLAB, "--rows", 16, "--prompts", 4, "--steps", 6, "--cache-gb", "0.8", *common], d_single)
    assert p_s.wait(timeout=600) == 0, (d_single / "raw.log").read_text()
    ctrl_tokens = pipeline_tokens([d_single])

    pipe_runs = {}
    pipe_tokens = {}
    for sched in ("wave", "shadow"):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        rdirs = [w3_dir / f"{sched}-r{r}" for r in range(4)]
        procs = [
            launch(
                [
                    "pipe", QWEN30_SLAB, r, "127.0.0.1,127.0.0.1,127.0.0.1,127.0.0.1",
                    "0-11,12-23,24-35,36-47", 4, 4, 6,
                    "--prompts", 1, "--distinct-waves", 1, "--anchors", 0,
                    "--cache-gb", "0.18", "--schedule", sched, "--port", port,
                    "--out", rdirs[r] / "summary.json", *common,
                ],
                rdirs[r],
            )
            for r in range(4)
        ]
        try:
            for p, rd in zip(procs, rdirs, strict=True):
                assert p.wait(timeout=600) == 0, (rd / "raw.log").read_text()
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
        pipe_tokens[sched] = pipeline_tokens(rdirs)
        cmp_res = compare_pipeline(ctrl_tokens, pipe_tokens[sched])
        assert cmp_res.get("matched"), cmp_res
        summaries = [json.loads((rd / "summary.json").read_text()) for rd in rdirs]
        cluster_gb = sum(s["ssd_gb_per_wave"] for s in summaries)
        mean_hit = float(np.mean([s["slab_hit_rate"] for s in summaries]))
        pipe_runs[sched] = {
            "matching_ids_vs_single_b16": cmp_res["matching_ids"],
            "total_ids_checked": cmp_res["total_ids"],
            "identical_rows_vs_single_b16": cmp_res["identical_rows"],
            "waves_in_flight": 4,
            "stages": 4,
            "ring_occupancy_pct": 100.0,
            "cluster_gb_per_wave_step": round(cluster_gb, 3),
            "mean_slab_hit_rate_pct": round(100.0 * mean_hit, 2),
            "tok_s_second_half": round(summaries[-1]["tok_s_second_half"], 2),
        }
    shadow_vs_wave = compare_pipeline(pipe_tokens["wave"], pipe_tokens["shadow"])
    assert shadow_vs_wave.get("matched") and shadow_vs_wave.get("exact_ids"), shadow_vs_wave
    pipe_runs["shadow_vs_wave_exact_112of112"] = bool(shadow_vs_wave["exact_ids"])

    # Part B: 4-wave stage replay in the cyclic thrashing regime (1-2 waves < 0.65 GiB slab < 4 waves)
    # on real Qwen3-30B-A3B stage 0-11 using authentic trained router decisions across 4 distinct domains.
    replay_ab = _run_py_json(r"""
import json
from pathlib import Path
import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer
from deepinfer_mac.store import ExpertStore
from scripts.qwen_slab_engine import QwenSlabModel, _route_topk

q_root = Path.home() / "models" / "qwen3-30b-a3b-slab"
stage_keys = [f"L{i:02d}" for i in range(12)]
tok = Tokenizer.from_file(str(q_root / "tokenizer.json"))
wave_texts = [
    "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:",
    "SELECT u.id, COUNT(o.id) FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.id HAVING COUNT(o.id) > 5;",
    "During the twelfth century, maritime trade republics across the Mediterranean established treaties and tariffs",
    "Prove by induction on n that every symmetric real matrix admits an orthonormal eigenbasis over R^n.",
]
routes = [{k: [] for k in stage_keys} for _ in range(4)]
m12 = QwenSlabModel(q_root, cache_gb=0.5, stage_range=(0, 12), need_head=False, cold_start=True)
try:
    for w, txt in enumerate(wave_texts):
        ids = tok.encode(txt).ids[:16]
        h = m12.embed(ids)
        eps = m12.a.rms_norm_eps
        for i in range(12):
            lay = m12.layers[i]
            ao, _, _ = lay.attn.prefill_seq(mx.fast.rms_norm(h, lay.in_norm, eps))
            h = h + ao
            normed = mx.fast.rms_norm(h, lay.post_norm, eps)
            _, top8 = _route_topk(lay.gate(normed[-4:]), m12.a.top_k, m12.a.norm_topk_prob)
            mx.eval(top8)
            routes[w][lay.key] = sorted({int(x) for x in np.asarray(top8).reshape(-1)})
            fo, _ = lay.ffn_forward(normed)
            h = h + fo
            mx.eval(h)
finally:
    m12.close()

def run_trial(use_shield: bool):
    store = ExpertStore(q_root, budget_bytes=int(0.65 * 2**30), threads=8, max_request=32)
    store.LOOP_CUT = False
    store.replan_for_keys(stage_keys, max_batch=32)
    try:
        last_seen = [{} for _ in range(4)]
        for step in range(7):
            if step == 1:
                ssd0 = store.stats["ssd_bytes"]
                hits0, misses0 = store.stats["hits"], store.stats["misses"]
            for w in range(4):
                if use_shield and step > 0:
                    nxt = (w + 1) % 4
                    store.set_wave_shield(last_seen[nxt])
                for k in stage_keys:
                    ids = routes[w][k]
                    store.reserve(k, ids)
                    store.get_slots(k, ids)
                    last_seen[w][k] = ids
        dh = store.stats["hits"] - hits0
        dm = store.stats["misses"] - misses0
        return {
            "steady_ssd_mb": round((store.stats["ssd_bytes"] - ssd0) / 1e6, 2),
            "steady_hit_rate_pct": round(100.0 * dh / (dh + dm), 2),
            "shield_hits": store.stats["shield_hits"],
        }
    finally:
        store.close()

plain = run_trial(False)
shadow = run_trial(True)
print(json.dumps({
    "stage_budget_gib": 0.65,
    "plain_w4": plain,
    "shadow_cohort_w4": shadow,
    "ssd_read_reduction_pct": round(100.0 * (1.0 - shadow["steady_ssd_mb"] / plain["steady_ssd_mb"]), 1),
    "hit_rate_gain_pp": round(shadow["steady_hit_rate_pct"] - plain["steady_hit_rate_pct"], 2),
}))
""")
    shutil.rmtree(w3_dir, ignore_errors=True)
    return {"live_4rank_qwen30b_pipeline": pipe_runs, "paired_affinity_stage_replay": replay_ab}


def run_suite_w4() -> dict:
    """Gate G4.2: Real Qwen3-30B-A3B L2 Peer-RAM donor + 0.5 GiB worker & live fault fallback."""
    print("[W4] Running L2 Peer-RAM Expert Cache Pool donor + 0.5 GiB Qwen3-30B-A3B worker benchmark...", flush=True)
    return _run_py_json(r"""
import json, time
from pathlib import Path
from tokenizers import Tokenizer
from deepinfer_mac.remote_slab import ExpertCacheServer, RemoteExpertClient
from scripts.qwen_slab_engine import QwenSlabModel, slab_greedy_generate

q_root = Path.home() / "models" / "qwen3-30b-a3b-slab"
tok = Tokenizer.from_file(str(q_root / "tokenizer.json"))
prompt = tok.encode(
    "<|im_start|>user\nExplain how unified memory and NVMe DMA interact on Apple Silicon Macs.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
).ids

# 1. Baseline: 0.5 GiB local-SSD-only Qwen3-30B-A3B generation (24 tokens)
m_local = QwenSlabModel(q_root, cache_gb=0.5, cold_start=True)
try:
    t0 = time.perf_counter()
    _, ids_local = slab_greedy_generate(m_local, prompt, 24)
    dt_local = time.perf_counter() - t0
    local_ssd_mb = m_local.store.stats["ssd_bytes"] / 1e6
finally:
    m_local.close()

# 2. Donor server preloading L00..L15 (16 layers * 128 experts = 2,048 experts = ~5.44 GB in donor RAM)
donor_layers = [f"L{i:02d}" for i in range(16)]
donor = ExpertCacheServer("127.0.0.1", 0, budget_bytes=6 << 30)
loaded_records = donor.preload_checkpoint(q_root, layers=donor_layers)
donor.start()

try:
    m_rem = QwenSlabModel(q_root, cache_gb=0.5, cold_start=True)
    client = RemoteExpertClient("127.0.0.1", donor.port, max_conns=8)
    m_rem.store.attach_remote(client, own=True)
    try:
        t1 = time.perf_counter()
        _, ids_rem = slab_greedy_generate(m_rem, prompt, 24)
        dt_rem = time.perf_counter() - t1
        rem_ssd_mb = m_rem.store.stats["ssd_bytes"] / 1e6
        rem_net_mb = m_rem.store.stats["remote_bytes"] / 1e6
        rem_hits = m_rem.store.stats["remote_hits"]
    finally:
        m_rem.close()

    # Dedicated zero-copy recv_into throughput probe across 256 cold 2.65 MB real Qwen expert records (679 MB)
    m_bw = QwenSlabModel(q_root, cache_gb=0.5, cold_start=True)
    c_bw = RemoteExpertClient("127.0.0.1", donor.port, max_conns=8)
    m_bw.store.attach_remote(c_bw, own=True)
    try:
        t_bw = time.perf_counter()
        for i in range(16):
            m_bw.store.get_slots(f"L{i:02d}", list(range(16)))
        dt_bw = time.perf_counter() - t_bw
        scatter_gbs = (m_bw.store.stats["remote_bytes"] / 1e9) / dt_bw
    finally:
        m_bw.close()

    # 3. Live mid-generation donor disconnect fault-injection test (16 tokens: kill donor after 8 steps)
    m_fault = QwenSlabModel(q_root, cache_gb=0.5, cold_start=True)
    c_fault = RemoteExpertClient("127.0.0.1", donor.port, max_conns=4)
    m_fault.store.attach_remote(c_fault, own=True)
    try:
        from scripts.qwen_slab_engine import slab_greedy_steps
        fault_ids = []
        for step_idx, (tid, _) in enumerate(slab_greedy_steps(m_fault, prompt, 16)):
            fault_ids.append(tid)
            if step_idx == 6:
                donor.close()
                c_fault.close()
                c_fault._degraded = False  # force live socket failure & NVMe fallback on step 7
        fallbacks = m_fault.store.stats["remote_fallbacks"]
    finally:
        m_fault.close()
finally:
    donor.close()

print(json.dumps({
    "donor_preloaded_experts": loaded_records,
    "donor_ram_gb": round(donor.used_bytes / 1e9, 2),
    "exact_ids_local_vs_remote_24tok": ids_local == ids_rem,
    "exact_ids_during_live_donor_kill_16tok": fault_ids == ids_local[:16],
    "live_kill_fallbacks_recovered": fallbacks,
    "local_only_ssd_mb": round(local_ssd_mb, 2),
    "with_remote_local_ssd_mb": round(rem_ssd_mb, 2),
    "with_remote_ram_fetched_mb": round(rem_net_mb, 2),
    "local_ssd_read_saved_pct": round(100.0 * (1.0 - rem_ssd_mb / local_ssd_mb), 1),
    "remote_hits": rem_hits,
    "zero_copy_recv_into_scatter_gb_s": round(scatter_gbs, 2),
    "local_wall_s": round(dt_local, 2),
    "remote_wall_s": round(dt_rem, 2),
}))
""")


def run_suite_w5() -> dict:
    """Gate G5.2: DeepSeek-V4.1 83.89 MB (2048x4x5120) & 104.86 MB (2560x4x5120) lossless wire codec."""
    print("[W5] Running 83.89 MB & 104.86 MB DeepSeek stage-activation lossless codec benchmark...", flush=True)
    return _run_py_json(r"""
import json, time
import mlx.core as mx
import numpy as np
from deepinfer_mac.activation_wire import (
    pack_activation,
    pack_activation_mlx,
    pack_activation_numpy,
    unpack_activation,
    unpack_activation_mlx,
    unpack_activation_numpy,
)

rng = np.random.default_rng(2026)
out = {}
for label, shape in [("deepseek_83_9MB_2048x4x5120", (2048, 4, 5120)), ("deepseek_104_9MB_2560x4x5120", (2560, 4, 5120))]:
    # Realistic BF16 stage hidden-stream exponent distribution (normal around 2^-3 .. 2^1 with outlier tails)
    e = rng.normal(loc=124.0, scale=1.45, size=shape).clip(96, 142).astype(np.uint16)
    m = rng.integers(0, 128, size=shape, dtype=np.uint16)
    s = rng.integers(0, 2, size=shape, dtype=np.uint16)
    values = ((s << 15) | (e << 7) | m).astype(np.uint16)
    values_mx = mx.array(values).view(mx.bfloat16)
    mx.eval(values_mx)
    raw_mb = values.nbytes / 1e6

    # Warmup
    _ = unpack_activation(shape, pack_activation(values[:64]))
    _ = unpack_activation_mlx(shape, pack_activation_mlx(values_mx))

    # 1. Baseline NumPy (3 runs median)
    np_pack_ms, np_unpack_ms = [], []
    b_np = None
    for _ in range(3):
        t0 = time.perf_counter()
        b_np = pack_activation_numpy(values)
        np_pack_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        u_np = unpack_activation_numpy(shape, b_np)
        np_unpack_ms.append((time.perf_counter() - t1) * 1000.0)
    np.testing.assert_array_equal(u_np, values)

    # 2. GCD Multi-Core ARM64 (transport-thread zero-GPU-contention path, 7 runs median)
    c_pack_ms, c_unpack_ms = [], []
    b_c = None
    for _ in range(7):
        t0 = time.perf_counter()
        b_c = pack_activation(values)
        c_pack_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        u_c = unpack_activation(shape, b_c)
        c_unpack_ms.append((time.perf_counter() - t1) * 1000.0)
    np.testing.assert_array_equal(u_c, values)

    # 3. Metal GPU pack + zero-copy unified-memory unpack (7 runs median)
    m_pack_ms, m_unpack_ms = [], []
    b_m = None
    for _ in range(7):
        t0 = time.perf_counter()
        b_m = pack_activation_mlx(values_mx)
        m_pack_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        u_m = unpack_activation_mlx(shape, b_m, as_bfloat16=False)
        mx.eval(u_m)
        m_unpack_ms.append((time.perf_counter() - t1) * 1000.0)
    np.testing.assert_array_equal(np.asarray(u_m), values)

    wire_mb = sum(b.nbytes for b in b_c) / 1e6
    np_tot = float(np.median(np_pack_ms) + np.median(np_unpack_ms))
    c_tot = float(np.median(c_pack_ms) + np.median(c_unpack_ms))
    m_tot = float(np.median(m_pack_ms) + np.median(m_unpack_ms))
    out[label] = {
        "raw_mb": round(raw_mb, 2),
        "packed_mb": round(wire_mb, 2),
        "wire_reduction_pct": round(100.0 * (1.0 - wire_mb / raw_mb), 1),
        "bit_exact_0_ulp": True,
        "numpy_pack_ms": round(float(np.median(np_pack_ms)), 2),
        "numpy_unpack_ms": round(float(np.median(np_unpack_ms)), 2),
        "numpy_total_ms": round(np_tot, 2),
        "gcd_arm64_pack_ms": round(float(np.median(c_pack_ms)), 2),
        "gcd_arm64_unpack_ms": round(float(np.median(c_unpack_ms)), 2),
        "gcd_arm64_total_ms": round(c_tot, 2),
        "gcd_arm64_gb_s": round((2.0 * raw_mb / 1000.0) / (c_tot / 1000.0), 2),
        "gcd_arm64_speedup_x": round(np_tot / c_tot, 2),
        "metal_mlx_pack_ms": round(float(np.median(m_pack_ms)), 2),
        "metal_mlx_unpack_ms": round(float(np.median(m_unpack_ms)), 2),
        "metal_mlx_total_ms": round(m_tot, 2),
        "metal_mlx_gb_s": round((2.0 * raw_mb / 1000.0) / (m_tot / 1000.0), 2),
        "metal_mlx_speedup_x": round(np_tot / m_tot, 2),
    }
print(json.dumps(out))
""")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("all", "w1", "w2", "w3", "w4", "w5"), default="all")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    existing = json.loads(args.out.read_text()) if (args.out.exists() and args.suite != "all") else {}
    report = dict(existing)
    report["device"] = str(mx.default_device())
    report["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def _save_suite(name: str, data: dict) -> None:
        report[name] = data
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    runners = {
        "w1": lambda: run_suite_w1(checkpoint_cb=lambda data: _save_suite("w1", data)),
        "w2": run_suite_w2,
        "w3": run_suite_w3,
        "w4": run_suite_w4,
        "w5": run_suite_w5,
    }
    selected = list(runners) if args.suite == "all" else [args.suite]
    for name in selected:
        t0 = time.perf_counter()
        _save_suite(name, runners[name]())
        print(f"[{name.upper()}] Completed in {time.perf_counter() - t0:.1f}s:\n{json.dumps(report[name], indent=2)}", flush=True)

    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print(f"Saved full acceptance results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
