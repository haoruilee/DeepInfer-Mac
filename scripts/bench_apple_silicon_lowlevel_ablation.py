"""Low-level Apple Silicon Unified-Memory Storage, Kernel, and KV-Format Micro-Ablation
on the real 338 GiB DeepSeek-V4.1-Flash checkpoint (24 GB M4 MacBook Air).

Evaluates three foundational mechanisms distinguishing DeepInfer-Mac from mmap-based
(Prima.cpp / llama.cpp) and unbatched/unfused MLX implementations:
  1. Unified-Memory Out-of-Core Expert Storage Path (44+ GB cold expert stream > 24 GB RAM
     alongside a realistic 10.5 GiB active model+KV working set):
       - OS mmap fault + slab load (Prima.cpp / llama.cpp paradigm)
       - OS Unified Buffer Cache buffered preadv (without F_NOCACHE)
       - Zero-copy F_NOCACHE preadv into pre-wired MLX unified-memory slabs (DeepInfer-Mac)
  2. Unified-Memory Batched MoE Execution at B=2560 (15,360 token-expert pairs/layer):
       - Per-expert unfused dispatch (BT_GATHER_QMM=0)
       - Fused mx.gather_qmm without slot sorting (sorted_indices=False)
       - 1D counting-sort slot-ordered mx.gather_qmm (sorted_indices=True, DeepInfer-Mac)
  3. Unified-Memory Batched MLA/YOCO Attention & Algebraic Lossless Block-Scaled FP8 KV Ring at B=2560:
       - BF16 full-window masked attention (5.24 MB/seq)
       - Block-scaled lossless FP8 full-window masked attention (2.79 MB/seq, exact round-trip)
       - Block-scaled lossless FP8 + 16-aligned active-key compaction + hoisted wo_b (DeepInfer-Mac)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import json
import mmap
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepinfer_mac import LLM  # noqa: E402
from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac import format as F  # noqa: E402
from deepinfer_mac.model.model import Shared, _swiglu_c  # noqa: E402
from deepinfer_mac.model.ops import act_quant  # noqa: E402
from deepinfer_mac.store import F_NOCACHE, Slab  # noqa: E402

OUT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper" / "logs" / "apple_silicon_lowlevel_ablation_m4.json"
MODEL_ROOT = Path(os.environ.get("DEEPINFER_MODEL_PATH", str(Path.home() / "models" / "dsv41-mac"))).expanduser()


def read_vm_stat() -> dict[str, float]:
    out = subprocess.check_output(["vm_stat"], text=True)
    page = int(out.split("page size of")[1].split()[0])
    kv: dict[str, int] = {}
    for ln in out.splitlines()[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            v_clean = v.strip().rstrip(".")
            if v_clean.isdigit():
                kv[k.strip()] = int(v_clean)
    to_gb = lambda pages: round(pages * page / 1e9, 3)  # noqa: E731
    return {
        "free_gb": to_gb(kv.get("Pages free", 0) + kv.get("Pages speculative", 0)),
        "active_gb": to_gb(kv.get("Pages active", 0)),
        "inactive_gb": to_gb(kv.get("Pages inactive", 0)),
        "wired_gb": to_gb(kv.get("Pages wired down", 0)),
        "file_backed_gb": to_gb(kv.get("File-backed pages", 0)),
        "compressor_occupied_gb": to_gb(kv.get("Pages occupied by compressor", 0)),
        "pageins": kv.get("Pageins", 0),
        "swapouts": kv.get("Swapouts", 0),
    }


def _preadv_exact(fd: int, bufs: list[memoryview], off: int, want: int) -> None:
    cur_bufs = list(bufs)
    while want > 0:
        n = os.preadv(fd, cur_bufs, off)
        if n <= 0:
            raise IOError(f"preadv short/EOF at {off}")
        off += n
        want -= n
        while cur_bufs and n >= len(cur_bufs[0]):
            n -= len(cur_bufs[0])
            cur_bufs.pop(0)
        if cur_bufs and n:
            cur_bufs[0] = cur_bufs[0][n:]


def run_storage_path_ablation() -> dict:
    print("=== Part 1: Unified-Memory Out-of-Core Expert Storage Path Ablation ===", flush=True)
    meta = json.loads((MODEL_ROOT / "layout.json").read_text())["experts"]
    layer_keys = sorted(k for k in meta if k.startswith("L"))
    layouts = {
        k: F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v.get("dim", F.DIM), v.get("inter", F.INTER))
        for k, v in meta.items() if k in layer_keys
    }
    paths = {k: MODEL_ROOT / "experts" / f"{k}.bin" for k in layer_keys}
    uniq_layouts = sorted(set(layouts.values()), key=lambda x: (x.bits_w1, x.bits_w3, x.bits_w2))
    # Allocate one 64-slot unified-memory MLX slab per distinct bit-width layout (~2.6 GiB total)
    slabs_by_lay = {lay: Slab(lay, 64, 16) for lay in uniq_layouts}
    slabs = {k: slabs_by_lay[layouts[k]] for k in layer_keys}

    # Hold a realistic 9.5 GiB resident unified-memory tensor working set (modeling stage dense weights + 4-wave KV rings)
    resident_hold = mx.ones((9500, 1024 * 256), dtype=mx.uint32)  # ~9.5 GiB
    xq_probe = mx.ones((128, 1, F.DIM), dtype=mx.bfloat16)
    rhs_probe = mx.array(np.repeat(np.arange(64, dtype=np.uint32), 2))
    mx.eval(resident_hold, xq_probe, rhs_probe)

    # Disjoint cold expert slices across the 384 routed experts of every layer (~44.5 GB per mode > 24 GB RAM!)
    mode_ranges = [
        ("zero_copy_fnocache_preadv", (0, 64), (64, 128)),
        ("buffered_pagecache_preadv", (128, 192), (192, 256)),
        ("os_mmap_fault_copy", (256, 320), (320, 384)),
    ]

    results = {}
    pool = ThreadPoolExecutor(8, thread_name_prefix="io-abl")
    try:
        for mode_name, r_sweep0, r_sweep1 in mode_ranges:
            gc.collect()
            mx.clear_cache()
            time.sleep(1.0)
            vm_before = read_vm_stat()
            rss_before_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)

            fds: dict[str, int] = {}
            mmaps: dict[str, mmap.mmap] = {}
            for k in layer_keys:
                fd = os.open(paths[k], os.O_RDONLY)
                if mode_name == "zero_copy_fnocache_preadv":
                    fcntl.fcntl(fd, F_NOCACHE, 1)
                fds[k] = fd
                if mode_name == "os_mmap_fault_copy":
                    mmaps[k] = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)

            pad_bufs = [bytearray(F.ALIGN) for _ in range(64)]
            layer_ms = []
            total_bytes = 0
            t_total0 = time.perf_counter()

            for sweep_rng in (r_sweep0, r_sweep1):
                e_ids = list(range(sweep_rng[0], sweep_rng[1]))
                for k in layer_keys:
                    lay = layouts[k]
                    slab = slabs[k]
                    pad = lay.stride - lay.nbytes
                    t_l0 = time.perf_counter()

                    if mode_name in ("zero_copy_fnocache_preadv", "buffered_pagecache_preadv"):
                        fd = fds[k]

                        def _load_slot(slot_e: tuple[int, int]):
                            sl_i, eid = slot_e
                            iovs = slab.iovecs(sl_i)
                            if pad:
                                iovs = iovs + [memoryview(pad_bufs[sl_i])[:pad]]
                            _preadv_exact(fd, iovs, eid * lay.stride, lay.stride)

                        list(pool.map(_load_slot, enumerate(e_ids)))
                    else:
                        mm = mmaps[k]

                        def _mmap_slot(slot_e: tuple[int, int]):
                            sl_i, eid = slot_e
                            base = eid * lay.stride
                            pos = base
                            for iov in slab.iovecs(sl_i):
                                nb = len(iov)
                                iov[:] = mm[pos : pos + nb]
                                pos += nb

                        list(pool.map(_mmap_slot, enumerate(e_ids)))

                    # GPU Metal unified-memory consumption of all 64 newly streamed expert slots
                    q1 = slab.proj("w1")
                    g_out = mx.gather_qmm(xq_probe, *q1[:3], rhs_indices=rhs_probe,
                                          transpose=True, group_size=64, bits=q1[3], sorted_indices=True)
                    mx.eval(g_out)
                    layer_ms.append((time.perf_counter() - t_l0) * 1e3)
                    total_bytes += len(e_ids) * lay.stride

            wall_s = time.perf_counter() - t_total0
            vm_after = read_vm_stat()
            rss_after_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)

            for mm in mmaps.values():
                mm.close()
            for fd in fds.values():
                try:
                    fcntl.fcntl(fd, F_NOCACHE, 1)
                except OSError:
                    pass
                os.close(fd)

            arr_ms = np.array(layer_ms, dtype=np.float64)
            results[mode_name] = {
                "layers_streamed": len(layer_ms),
                "experts_per_layer": 64,
                "total_bytes_gb": round(total_bytes / 1e9, 3),
                "wall_s": round(wall_s, 3),
                "effective_gbps": round((total_bytes / 1e9) / wall_s, 3),
                "mean_layer_ms": round(float(arr_ms.mean()), 2),
                "p50_layer_ms": round(float(np.median(arr_ms)), 2),
                "p95_layer_ms": round(float(np.percentile(arr_ms, 95)), 2),
                "p99_layer_ms": round(float(np.percentile(arr_ms, 99)), 2),
                "vm_before": vm_before,
                "vm_after": vm_after,
                "file_backed_delta_gb": round(vm_after["file_backed_gb"] - vm_before["file_backed_gb"], 3),
                "compressor_delta_gb": round(vm_after["compressor_occupied_gb"] - vm_before["compressor_occupied_gb"], 3),
                "swapouts_delta": int(vm_after["swapouts"] - vm_before["swapouts"]),
                "maxrss_before_gib": round(rss_before_gb, 3),
                "maxrss_after_gib": round(rss_after_gb, 3),
            }
            print(f"  [{mode_name}] {total_bytes/1e9:.2f} GB in {wall_s:.2f}s ({total_bytes/1e9/wall_s:.2f} GB/s), "
                  f"p95={np.percentile(arr_ms,95):.1f}ms, file_cache_delta={results[mode_name]['file_backed_delta_gb']:+.2f} GB, "
                  f"compressor_delta={results[mode_name]['compressor_delta_gb']:+.2f} GB", flush=True)
    finally:
        pool.shutdown(wait=True)
        del resident_hold, slabs, slabs_by_lay
        gc.collect()
        mx.clear_cache()

    base_s = results["os_mmap_fault_copy"]["wall_s"]
    buf_s = results["buffered_pagecache_preadv"]["wall_s"]
    noc_s = results["zero_copy_fnocache_preadv"]["wall_s"]
    results["summary"] = {
        "fnocache_speedup_over_mmap_x": round(base_s / noc_s, 3),
        "fnocache_speedup_over_pagecache_x": round(buf_s / noc_s, 3),
    }
    return results


def _unsorted_batch_ffn(xr, rhs, wk, limit, p1, p3, p2):
    g = mx.gather_qmm(xr, *p1[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p1[3], sorted_indices=False)
    u = mx.gather_qmm(xr, *p3[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p3[3], sorted_indices=False)
    h = act_quant((wk * _swiglu_c(g, u, limit)).astype(xr.dtype))
    o = mx.gather_qmm(h, *p2[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p2[3], sorted_indices=False)
    return o.reshape(-1, o.shape[-1]).astype(mx.float32)


def run_moe_and_attention_micro_ablations() -> dict:
    print("=== Part 2 & 3: Batched MoE & MLA/YOCO Attention Unified-Memory Kernel Ablations ===", flush=True)
    llm = LLM(expert_cache_gb=3.8)
    model = llm.model
    seq_pos = 64
    st_single, _, _, _ = llm._prefill(list(range(100, 100 + seq_pos)), False)
    kv_sources = {
        i for i, blk in enumerate(model.layers)
        if blk.attn.is_kv_source or blk.attn.is_index_source or blk.attn.is_candidate_source
    }
    keep_layers = kv_sources | {0, 4, 10, 24, 39}
    for i in range(len(model.layers)):
        if i not in keep_layers:
            model.layers[i] = None
        else:
            pass
    for i in range(len(st_single.rings)):
        if i not in keep_layers:
            st_single.rings[i].kv = None
    model.head = None
    model.w.experts.replan_for_keys(["L10", "L39"])
    gc.collect()
    mx.clear_cache()

    B = 2560
    topk = 6
    rng = np.random.default_rng(42)

    moe_res = {}
    for li, label, n_act, grp_sz in (
        (10, "L10_mixed_2_3_bit", 120, 24),
        (39, "L39_4_bit", 120, 24),
    ):
        ffn = model.layers[li].ffn
        st = ffn.experts
        active_experts = np.arange(n_act, dtype=np.int64)
        probs = 1.0 / (np.arange(1, n_act + 1, dtype=np.float64) ** 0.75)
        probs /= probs.sum()
        idx_np = np.stack([rng.choice(active_experts, size=topk, replace=False, p=probs) for _ in range(B)], axis=0)
        groups = [active_experts[g0 : g0 + grp_sz].tolist() for g0 in range(0, n_act, grp_sz)]
        # Pre-populate all n_act experts into the replanned unified-memory slab so zero SSD I/O confounds kernel timing
        for grp in groups:
            st.get_slots(ffn.key, grp)

        x = mx.random.normal((B, F.DIM)).astype(mx.bfloat16) * 0.05
        xq = act_quant(x)
        w = mx.softmax(mx.random.normal((B, topk)).astype(mx.float32), axis=-1).astype(mx.bfloat16)
        y0 = mx.zeros((B, F.DIM), dtype=mx.float32)
        mx.eval(x, xq, w, y0)
        lim_arr = mx.array(ffn.a.swiglu_limit, dtype=mx.float32)

        def run_unfused():
            y = y0
            for grp in groups:
                y = ffn._experts_into(y, x, xq, w, idx_np, grp)
            mx.eval(y)
            return y

        def run_unsorted_qmm():
            y = y0
            flat_e = idx_np.reshape(-1)
            slot_lut = np.full(ffn.n_routed, -1, dtype=np.int64)
            for grp in groups:
                slab, slots = st.get_slots(ffn.key, grp)
                slot_lut[:] = -1
                slot_lut[np.asarray(grp, dtype=np.int64)] = np.asarray(slots, dtype=np.int64)
                mapped = slot_lut[flat_e]
                pair_pos = np.flatnonzero(mapped >= 0)  # raw token-major order (unsorted slots!)
                pair_slots = mapped[pair_pos].astype(np.uint32)
                rows_np = (pair_pos // topk).astype(np.int32)
                cols_np = (pair_pos % topk).astype(np.int32)
                r = mx.array(rows_np)
                rhs = mx.array(pair_slots)
                xr = xq[r][:, None, :]
                wk = w[r, mx.array(cols_np)].astype(mx.float32)[:, None, None]
                o = _unsorted_batch_ffn(xr, rhs, wk, lim_arr, slab.proj("w1"), slab.proj("w3"), slab.proj("w2"))
                y = y.at[r].add(o)
            mx.eval(y)
            return y

        def run_sorted_1d_qmm():
            y = BT._moe_rows(ffn, x, xq, w, idx_np, y0)
            mx.eval(y)
            return y

        # Warmup & numerical check
        out_unfused = run_unfused()
        out_unsorted = run_unsorted_qmm()
        out_sorted = run_sorted_1d_qmm()
        diff_sorted_vs_unsorted = float(mx.abs(out_sorted - out_unsorted).max().item())
        diff_sorted_vs_unfused = float(mx.abs(out_sorted - out_unfused).max().item())

        timings = {}
        for vname, fn in (
            ("per_expert_unfused", run_unfused),
            ("gather_qmm_unsorted", run_unsorted_qmm),
            ("gather_qmm_1d_slot_sorted", run_sorted_1d_qmm),
        ):
            for _ in range(2):
                fn()
            dts = []
            for _ in range(10):
                t0 = time.perf_counter()
                fn()
                dts.append((time.perf_counter() - t0) * 1e3)
            timings[vname] = {
                "mean_ms": round(float(np.mean(dts)), 2),
                "std_ms": round(float(np.std(dts)), 2),
            }

        moe_res[label] = {
            "batch_rows": B,
            "active_experts": n_act,
            "slab_slots_after_replan": st.slabs[ffn.key].slots,
            "token_expert_pairs": B * topk,
            "timings": timings,
            "speedup_sorted_over_unfused_x": round(timings["per_expert_unfused"]["mean_ms"] / timings["gather_qmm_1d_slot_sorted"]["mean_ms"], 3),
            "speedup_sorted_over_unsorted_x": round(timings["gather_qmm_unsorted"]["mean_ms"] / timings["gather_qmm_1d_slot_sorted"]["mean_ms"], 3),
            "max_abs_diff_sorted_vs_unsorted": round(diff_sorted_vs_unsorted, 5),
            "max_abs_diff_sorted_vs_unfused": round(diff_sorted_vs_unfused, 5),
        }
        print(f"  [MoE {label}] unfused={timings['per_expert_unfused']['mean_ms']:.1f}ms -> "
              f"unsorted_qmm={timings['gather_qmm_unsorted']['mean_ms']:.1f}ms -> "
              f"1d_sorted_qmm={timings['gather_qmm_1d_slot_sorted']['mean_ms']:.1f}ms "
              f"({moe_res[label]['speedup_sorted_over_unfused_x']:.2f}x over unfused, "
              f"{moe_res[label]['speedup_sorted_over_unsorted_x']:.2f}x over unsorted)", flush=True)

    # Part 3: MLA & YOCO Sliding-Window KV Format (BF16 vs Algebraic Lossless Block-Scaled FP8) + Active-Key Compaction
    at4 = model.layers[4].attn
    kv_real = st_single.rings[4].kv[:seq_pos]
    mx.eval(kv_real)
    codes_rt, scales_rt = BT._fp8_encode(kv_real)
    kv_decoded = BT._fp8_decode(codes_rt, scales_rt)
    mx.eval(kv_decoded)
    fp8_roundtrip_max_abs_diff = float(mx.abs(kv_real.astype(mx.float32) - kv_decoded.astype(mx.float32)).max().item())

    bs_bf16 = BT.BatchState(model, st_single, B, max_new=32, fp8=False, layers=sorted(keep_layers))
    bs_fp8 = BT.BatchState(model, st_single, B, max_new=32, fp8=True, layers=sorted(keep_layers))

    per_layer_bf16_bytes = bs_bf16.ring_kv[4].nbytes / B
    per_layer_fp8_bytes = (bs_fp8.ring_kv[4].nbytes + bs_fp8.ring_scale[4].nbytes) / B
    kv40_bf16_mb_per_seq = round(40 * per_layer_bf16_bytes / 1e6, 3)
    kv40_fp8_mb_per_seq = round(40 * per_layer_fp8_bytes / 1e6, 3)

    x_b = mx.random.normal((B, F.DIM)).astype(mx.bfloat16) * 0.05
    mx.eval(x_b)

    # Build exact upstream Shared snapshots before L04 and before L24 by running all upstream KV/index/candidate sources
    bs_src = BT.BatchState(model, st_single, B, max_new=32, fp8=True, layers=sorted(kv_sources))
    sh_cur = Shared()
    sh_before: dict[int, tuple] = {}
    for s_li in range(25):
        if s_li in (4, 24):
            sh_before[s_li] = (sh_cur.comp, sh_cur.index_k, sh_cur.candidates, sh_cur.topk)
        if s_li in kv_sources:
            _ = BT._attention(model.layers[s_li].attn, x_b, seq_pos, bs_src, s_li, sh_cur)
            if sh_cur.topk is not None:
                mx.eval(sh_cur.topk)
    gc.collect()
    mx.clear_cache()

    attn_res = {
        "fp8_algebraic_roundtrip_max_abs_diff": fp8_roundtrip_max_abs_diff,
        "kv_ring_40layer_bf16_mb_per_seq": kv40_bf16_mb_per_seq,
        "kv_ring_40layer_fp8_mb_per_seq": kv40_fp8_mb_per_seq,
        "kv_ring_memory_reduction_pct": round(100.0 * (1.0 - kv40_fp8_mb_per_seq / kv40_bf16_mb_per_seq), 2),
        "stage_4wave_10layer_kv_gib_at_b2560": {
            "bf16": round(4 * 2560 * 10 * per_layer_bf16_bytes / (1024**3), 3),
            "fp8": round(4 * 2560 * 10 * per_layer_fp8_bytes / (1024**3), 3),
        },
        "stage_4wave_10layer_kv_gib_at_b3328": {
            "bf16": round(4 * 3328 * 10 * per_layer_bf16_bytes / (1024**3), 3),
            "fp8": round(4 * 3328 * 10 * per_layer_fp8_bytes / (1024**3), 3),
        },
        "layers": {},
    }

    orig_active = BT.ACTIVE_ATTN
    try:
        for li, ltag in ((4, "L04_MLA_full"), (24, "L24_YOCO_shared_KV")):
            at = model.layers[li].attn
            comp_in, ik_in, cand_in, topk_in = sh_before[li]
            layer_timings = {}
            outs_ref = {}
            for mode_k, bs_obj, act_flag in (
                ("bf16_full_window", bs_bf16, False),
                ("fp8_lossless_full_window", bs_fp8, False),
                ("fp8_lossless_active_compacted", bs_fp8, True),
            ):
                BT.ACTIVE_ATTN = act_flag
                orig_tail_kv = bs_obj.comp[li].tail_kv if at.is_kv_source else None
                orig_tail_sc = bs_obj.comp[li].tail_score if at.is_kv_source else None
                orig_n = bs_obj.comp[li].n if at.is_kv_source else 0
                orig_ik_n = bs_obj.comp[li].ik_n if (at.is_kv_source and bs_obj.comp[li].ik is not None) else 0

                def _call():
                    bs_obj.ring_pos[li][:seq_pos] = np.arange(seq_pos, dtype=np.int32)
                    bs_obj.ring_pos[li][seq_pos:] = -1
                    sh = Shared()
                    sh.comp, sh.index_k, sh.candidates, sh.topk = comp_in, ik_in, cand_in, topk_in
                    if at.is_kv_source:
                        bs_obj.comp[li].n = orig_n
                        if bs_obj.comp[li].ik is not None:
                            bs_obj.comp[li].ik_n = orig_ik_n
                        bs_obj.comp[li].tail_kv = orig_tail_kv
                        bs_obj.comp[li].tail_score = orig_tail_sc
                    o = BT._attention(at, x_b, seq_pos, bs_obj, li, sh)
                    mx.eval(o)
                    return o

                outs_ref[mode_k] = _call()
                _call()
                dts = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    _call()
                    dts.append((time.perf_counter() - t0) * 1e3)
                layer_timings[mode_k] = {
                    "mean_ms": round(float(np.mean(dts)), 2),
                    "std_ms": round(float(np.std(dts)), 2),
                }

            diff_fp8_vs_bf16 = float(mx.abs(outs_ref["fp8_lossless_full_window"].astype(mx.float32)
                                            - outs_ref["bf16_full_window"].astype(mx.float32)).max().item())
            diff_active_vs_full = float(mx.abs(outs_ref["fp8_lossless_active_compacted"].astype(mx.float32)
                                               - outs_ref["fp8_lossless_full_window"].astype(mx.float32)).max().item())
            attn_res["layers"][ltag] = {
                "batch_rows": B,
                "active_window_tokens": seq_pos + 1,
                "window_capacity": model.a.window_size,
                "timings": layer_timings,
                "speedup_active_fp8_over_full_fp8_x": round(
                    layer_timings["fp8_lossless_full_window"]["mean_ms"] / layer_timings["fp8_lossless_active_compacted"]["mean_ms"], 3
                ),
                "speedup_active_fp8_over_full_bf16_x": round(
                    layer_timings["bf16_full_window"]["mean_ms"] / layer_timings["fp8_lossless_active_compacted"]["mean_ms"], 3
                ),
                "max_abs_diff_fp8_vs_bf16": round(diff_fp8_vs_bf16, 6),
                "max_abs_diff_active_vs_full": round(diff_active_vs_full, 6),
            }
            print(f"  [Attn {ltag}] bf16_full={layer_timings['bf16_full_window']['mean_ms']:.1f}ms, "
                  f"fp8_full={layer_timings['fp8_lossless_full_window']['mean_ms']:.1f}ms, "
                  f"fp8_active={layer_timings['fp8_lossless_active_compacted']['mean_ms']:.1f}ms "
                  f"({attn_res['layers'][ltag]['speedup_active_fp8_over_full_fp8_x']:.2f}x, "
                  f"fp8_diff={diff_fp8_vs_bf16:.5f})", flush=True)
    finally:
        BT.ACTIVE_ATTN = orig_active

    return {"batched_moe_kernels": moe_res, "attention_and_kv_ring": attn_res}


def main():
    t0 = time.perf_counter()
    part1 = run_storage_path_ablation()
    part23 = run_moe_and_attention_micro_ablations()
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": "Apple M4 MacBook Air (24 GB Unified Memory, fanless)",
        "checkpoint": str(MODEL_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "unified_memory_storage_ablation": part1,
        **part23,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved complete low-level Apple Silicon ablation to {OUT_PATH} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
