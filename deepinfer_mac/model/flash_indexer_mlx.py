"""FlashIndexer-MLX / DoSA-Metal: Certified exact long-context sparse-attention indexer for Apple Silicon.

Combines four exact, zero-approximation accelerations on Apple M3/M4 Metal + Unified Memory:
  1. Causal Slab Trimming & SLC-Resident Key Tiling: trims unreachable causal keys per query slab
     and keeps intermediate score tiles inside Apple Silicon's System-Level Cache (SLC).
  2. Compact Two-Level Candidate-Block Selection & Hardware `simdgroup_bfloat8x8` Gathered Block Scan:
     Layer 20 emits compact sorted `int32 [L, <=2048]` candidate block IDs directly via a fused Metal
     block-max + 16-bit BF16 monotone radix Top-K kernel; Layers 24, 28, 32, 36 score only those
     active 8-key blocks on BF16 tensor cores (4x fewer FLOPs at 64K, 8x at 128K, 16x at 256K).
  3. GPU Certified DoSA Filter-and-Refine (`FilterRefineTopK` adapted to BF16 Eq. (6) on Metal):
     - Vote-Carried HOT Seed (sink + local window + anchor/previous-slab top-voted keys; distinct-block
       HOT keys in Layer 20 simultaneously certify both Top-512 keys and Top-2048 8-key blocks).
     - Fused Metal Direct-ABS + Multi-Anchor NNLS + 128-Thread Exact Hypercube Certificate Planner
       with rigorous BF16 pre-rounding threshold floor `tau_pre` (solves the 64.75 * 0.31640625
       BF16 double-rounding counterexample with zero heuristic slack).
     - Fused Metal Screen-and-Compact + Hardware `simdgroup_bfloat8x8` Key-Level Gathered Refinement
       with automatic exact dense fallback for any overflow/unadmitted row.
  4. Warp-Private 16-bit BF16 Monotone Radix Top-K: replaces 64-bit `int64` `mx.argpartition` + `mx.sort`
     with a 2-pass 256-bin threadgroup radix select that preserves exact `(bf16_score, -position)` tie
     order and emits sorted ascending `int32` indices directly.

Direct-ABS certificate decomposition and filter-refine pipeline concepts are inspired by DoSA /
FlashIndexer (Copyright (c) 2025 DeepSeek, MIT Notice for Direct-ABS arithmetic); all MLX and Apple
Metal `simdgroup_matrix` kernels here are clean-room implementations for DeepInfer-Mac.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache

import mlx.core as mx

from .ops import index_head_sum

_METAL_HEADER = """
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>
using namespace metal;

inline ushort bf16_to_monotone_key(ushort b) {
    if ((b & 0x7FFF) > 0x7F80) b = 0xFF80;       // NaN -> -inf
    else if (b == 0x8000) b = 0x0000;            // -0.0 -> +0.0
    return (b >= 0x8000) ? (ushort)(0xFFFF - b) : (ushort)(b | 0x8000);
}

inline float bf16_bits_to_float(ushort b) {
    return as_type<float>((uint)b << 16);
}

inline ushort float_to_bf16_rne(float x) {
    return as_type<ushort>(static_cast<bfloat>(x));
}

inline float prev_bf16_pre_threshold_metal(ushort u) {
    // Exact FP32 pre-rounding floor tau_pre such that bf16_rne(S_fp32) >= tau  ==>  S_fp32 > tau_pre.
    if ((u & 0x7FFF) >= 0x7F80 || u == 0xFF7F) return -INFINITY;
    ushort b_clean = (u == 0x8000) ? (ushort)0x0000 : u;
    // Cover both IEEE-754 subnormals and Metal FTZ BF16/FP32 rounding without FP32 subnormal flush:
    if ((b_clean & 0x7F80) == 0) return as_type<float>(0x80800002u); // ulp_down_2(-2^-126), normal FP32
    if (b_clean == 0x0080) return 0.0f;                              // tau = +2^-126 -> 0.0f < (1-2^-8)*2^-126
    ushort prev_b = ((b_clean & 0x8000) == 0) ? (ushort)(b_clean - 1) : (ushort)(b_clean + 1);
    float tau_f = bf16_bits_to_float(b_clean);
    float prev_f = bf16_bits_to_float(prev_b);
    float mid = ((b_clean & 0x7F80) < 0x7F00) ? (0.5f * (tau_f + prev_f)) : (0.5f * tau_f + 0.5f * prev_f);
    // Step down 2 FP32 ULPs so FP32 screen rounding at the boundary can never false-drop.
    uint bits = as_type<uint>(mid);
    bits = (mid > 0.0f) ? (bits - 2u) : (bits + 2u);
    return as_type<float>(bits);
}

// One thread per position; low 16 bits count strict winners, high bits ties.
// All 128 threads maintain the same stream cursor and remaining tie budget.
inline int ordered_slot(uint flag, uint tid, threadgroup uint* counts,
                        thread uint& written, thread uint& ties) {
    uint sg = tid >> 5;
    uint prefix = simd_prefix_exclusive_sum(flag);
    uint count = simd_sum(flag);
    if ((tid & 31) == 0) counts[sg] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0;
    for (uint g = 0; g < 4; ++g) {
        uint v = counts[g];
        if (g < sg) prefix += v;
        total += v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tie_rank = prefix >> 16;
    int dest = -1;
    if (flag == 1u || (flag && tie_rank < ties))
        dest = int(written + (prefix & 65535u) + min(ties, tie_rank));
    uint used = min(ties, total >> 16);
    written += (total & 65535u) + used;
    ties -= used;
    return dest;
}
"""


# ------------------------------------------------------------------------------
# 1. Warp-Private 16-bit BF16 Monotone Radix Top-K (2-byte alignment safe!)
# ------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _radix_topk_kernel(banded: bool = False, stage: str = ""):
    """Exact BF16 monotone radix Top-K.

    `banded=True` (PR #22, opt-in `DEEPINFER_RADIX_BANDS=1`) uses 2-bank high-byte
    histograms, 4 contiguous per-SIMD-group bands, and 128-key tile max skipping
    (up to 512 full tiles/group) while preserving exact `(bf16_score, -pos)` order.
    For bounded partitions we carry each winner in one uint: its exact
    monotone key and 16-bit position within the slice. The final scan knows
    which slice owns slot j (j // K), even when the last slice is short.
    """
    name = "flash_radix_topk_bf16_banded" if banded else "flash_radix_topk_bf16"
    prefix = f"constexpr bool banded = {str(banded).lower()};\n"
    if stage:
        name += "_" + stage
        prefix += f"#define RADIX_{stage.upper()} 1\n"
    src = """
        uint r = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;                          // 0..3
        int K = K_param[0];
        int T = scores_shape[1];

        #if defined(RADIX_PACK)
        int parts = K_param[1], width = K_param[2];
        int start = int(r % parts) * width;
        auto row = scores + size_t(r / parts) * T + start;
        T = min(width, T - start);
        int vis = clamp((int)visible[r / parts], 0, scores_shape[1]) - start;
        vis = clamp(vis, 0, T);
        auto key_at = [&](int j) { return bf16_to_monotone_key(as_type<ushort>(row[j])); };
        auto emit = [&](size_t slot, int j, ushort key) {
            out[slot] = (uint(key) << 16) | uint(j);
        };
        #elif defined(RADIX_MERGE)
        int vis = T, width = K_param[2];
        auto row = scores + size_t(r) * T;
        auto key_at = [&](int j) { return ushort(row[j] >> 16); };
        auto emit = [&](size_t slot, int j, ushort key) {
            out[slot] = key > 0x007F ? (j / K) * width + int(row[j] & 65535u) : -1;
        };
        #else
        int vis = min(T, max(0, (int)visible[r]));
        auto row = scores + size_t(r) * T;
        auto key_at = [&](int j) { return bf16_to_monotone_key(as_type<ushort>(row[j])); };
        auto emit = [&](size_t slot, int j, ushort key) {
            out[slot] = key > 0x007F ? j : -1;
        };
        #endif

        // Two counters per high byte reduce contention on concentrated
        // scores. The low pass needs just one and reuses the spare storage.
        constexpr uint banks = banded ? 2 : 1;
        threadgroup uint whist[4][256 * banks];
        threadgroup uint sc[3];
        threadgroup uint sg_counts[4];

        if (T <= K) {
            for (int i = (int)tid; i < K; i += 128)
                emit((size_t)r * K + i, i, i < vis ? key_at(i) : 0x007F);
            return;
        }

        int invis = T - vis;
        for (uint i = tid; i < 256 * banks; i += 128) {
            whist[0][i] = (i == 0) ? (uint)invis : 0u;
            whist[1][i] = 0u;
            whist[2][i] = 0u;
            whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // With bands each SIMD group owns consecutive positions, so the four
        // private histograms suffice to compute exact exclusive band prefixes.
        uint lane = tid & 31u;
        int span = banded ? ((vis + 511) / 512) * 128 : vis;
        int lo = banded ? min(vis, (int)sg * span) : 0;
        int end = min(vis, lo + span);
        int end4 = end & ~3;
        int offset = (int)(banded ? lane : tid);
        int stride = banded ? 32 : 128;
        auto counts = (threadgroup atomic_uint*)&whist[sg][lane & (banks - 1)];
        for (int j = lo + offset * 4; j < end4; j += stride * 4) {
            ushort k0 = key_at(j);
            ushort k1 = key_at(j + 1);
            ushort k2 = key_at(j + 2);
            ushort k3 = key_at(j + 3);
            atomic_fetch_add_explicit(counts + (k0 >> 8) * banks, 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(counts + (k1 >> 8) * banks, 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(counts + (k2 >> 8) * banks, 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(counts + (k3 >> 8) * banks, 1u, memory_order_relaxed);
        }
        for (int j = max(lo, end4) + offset; j < end; j += stride) {
            ushort key = key_at(j);
            atomic_fetch_add_explicit(counts + (key >> 8) * banks, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (banded) {
            for (uint i = lane; i < 256; i += 32)
                whist[sg][2 * i] += whist[sg][2 * i + 1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // One SIMD group scans descending bins in 32-bin stripes.
        if (sg == 0) {
            uint skipped = 0;
            for (uint stripe = 0; stripe < 8; ++stripe) {
                uint bin = 255 - stripe * 32 - tid;
                uint digit = bin * banks;
                uint n = whist[0][digit] + whist[1][digit] + whist[2][digit] + whist[3][digit];
                uint before = skipped + simd_prefix_exclusive_sum(n);
                if (before < (uint)K && before + n >= (uint)K) {
                    sc[0] = bin; sc[1] = before;
                }
                skipped += simd_sum(n);
                if (skipped >= (uint)K) break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint hi_star = sc[0], gt_hi = sc[1];
        uint above_hi = 0;
        if (banded) {
            for (uint b = hi_star + 1 + lane; b < 256; b += 32) above_hi += whist[sg][b * banks];
            above_hi = simd_sum(above_hi);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = tid; i < 256; i += 128) {
            whist[0][i] = (hi_star == 0u && i == 0x7Fu) ? (uint)invis : 0u;
            whist[1][i] = 0u;
            whist[2][i] = 0u;
            whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reuse the upper 256 uints of each expanded histogram for maxima of up
        // to 512 whole 128-key tiles per group. Partial/excess tiles scan normally.
        auto peaks = (threadgroup ushort*)(whist[sg] + 256);
        int full = banded ? lo + min(512 * 128, (end - lo) & ~127) : 0;
        for (int base = lo; base < full; base += 128) {
            int j = base + (int)lane * 4;
            ushort peak = 0;
            for (int u = 0; u < 4; ++u) {
                ushort key = key_at(j + u);
                peak = max(peak, key);
                if ((uint)(key >> 8) == hi_star)
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][key & 0xFF], 1u, memory_order_relaxed);
            }
            peak = simd_max(peak);
            if (lane == 0) peaks[(base - lo) >> 7] = peak;
        }
        for (int j = full + offset * 4; j < end4; j += stride * 4) {
            for (int u = 0; u < 4; u++) {
                ushort key = key_at(j + u);
                if ((uint)(key >> 8) == hi_star) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][key & 0xFF], 1u, memory_order_relaxed);
                }
            }
        }
        for (int j = max(lo, end4) + offset; j < end; j += stride) {
            ushort key = key_at(j);
            if ((uint)(key >> 8) == hi_star) {
                atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][key & 0xFF], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // One SIMD group scans descending bins in 32-bin stripes.
        if (sg == 0) {
            uint skipped = gt_hi;
            for (uint stripe = 0; stripe < 8; ++stripe) {
                uint bin = 255 - stripe * 32 - tid;
                uint n = whist[0][bin] + whist[1][bin] + whist[2][bin] + whist[3][bin];
                uint before = skipped + simd_prefix_exclusive_sum(n);
                if (before < (uint)K && before + n >= (uint)K) {
                    sc[2] = (hi_star << 8) | bin; sc[1] = (uint)K - before;
                }
                skipped += simd_sum(n);
                if (skipped >= (uint)K) break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort key_star = (ushort)sc[2];
        ushort neg_inf_key = 0x007F;
        int scan_limit = (key_star > neg_inf_key) ? vis : max(vis, K);

        // A negative-infinity cutoff includes padding; preserve its original scan.
        if (banded && key_star > neg_inf_key) {
            uint low_star = (uint)key_star & 255u;
            uint count_lo = 0;
            for (uint b = low_star + 1 + lane; b < 256; b += 32) count_lo += whist[sg][b];
            uint above = above_hi + simd_sum(count_lo);
            uint equal = whist[sg][low_star];
            threadgroup uint2 ranges[4];
            if (lane == 0) ranges[sg] = uint2(above, equal);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint2 prefix = 0;
            for (uint g = 0; g < sg; ++g) prefix += ranges[g];
            uint used = min(sc[1], prefix.y);
            uint written = prefix.x + used, ties = sc[1] - used;
            uint goal = written + above + min(ties, equal);
            for (int tile = lo; tile < end && written < goal; tile += 128) {
                // Equality still matters because the earliest ties win.
                if (tile < full && peaks[(tile - lo) >> 7] < key_star) continue;
                for (int base = tile; base < min(end, tile + 128); base += 32) {
                    int j = base + (int)lane;
                    ushort key = j < end ? key_at(j) : neg_inf_key;
                    uint flag = key > key_star ? 1u : key == key_star ? 65536u : 0u;
                    if (!simd_any(flag != 0u)) continue;
                    uint prior = simd_prefix_exclusive_sum(flag);
                    uint total = simd_sum(flag);
                    uint rank = prior >> 16;
                    if (flag == 1u || (flag && rank < ties)) {
                        uint dest = written + (prior & 65535u) + min(ties, rank);
                        emit((size_t)r * K + dest, j, key);
                    }
                    uint take = min(ties, total >> 16);
                    written += (total & 65535u) + take;
                    ties -= take;
                }
            }
            return;
        }

        // Pack strict winners and ties into separate 16-bit counters.
        // Each tile has at most 128 entries, so neither field can carry.
        uint written = 0, ties = sc[1];
        for (int base = 0; base < scan_limit; base += 128) {
            int j = base + (int)tid;
            ushort key = j < vis ? key_at(j) : neg_inf_key;
            uint flag = j >= scan_limit ? 0u : key > key_star ? 1u : key == key_star ? 65536u : 0u;
            int dest = ordered_slot(flag, tid, sg_counts, written, ties);
            if (dest >= 0 && dest < K)
                emit((size_t)r * K + dest, j, key);
            if (written >= (uint)K) break;
        }
        if (written < (uint)K) {
            for (int i = written + (int)tid; i < K; i += 128) emit((size_t)r * K + i, 0, neg_inf_key);
        }
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=["scores", "visible", "K_param"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=prefix + src,
    )


@lru_cache(maxsize=None)
def _radix_topk_scan4_kernel():
    """Issue #12 comment #7 (holyeng): 4 positions per thread (512 positions per prefix-sum round).

    Preserves exact `(bf16_score, -global_position)` tie-breaking, ascending output order,
    NaN/-inf handling, and `-1` padding. Opt-in via `DEEPINFER_RADIX_SCAN4=1`.
    """
    src = """
        uint r = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;                          // 0..3
        int T = scores_shape[1];
        int vis = min(T, max(0, (int)visible[r]));
        int K = K_param[0];

        threadgroup uint whist[4][256];
        threadgroup uint sc[3];
        threadgroup uint sg_counts[4];

        if (T <= 0) {
            for (int i = (int)tid; i < K; i += 128) out[(size_t)r * K + i] = -1;
            return;
        }
        auto row = scores + (size_t)r * T;
        if (T <= K) {
            for (int i = (int)tid; i < K; i += 128) {
                int val = -1;
                if (i < vis) {
                    ushort b = as_type<ushort>(row[i]);
                    if ((b & 0x7FFF) <= 0x7F80 && b != 0xFF80) val = i;
                }
                out[(size_t)r * K + i] = val;
            }
            return;
        }

        int invis = T - vis;
        for (uint i = tid; i < 256; i += 128) {
            whist[0][i] = (i == 0) ? (uint)invis : 0u;
            whist[1][i] = 0u;
            whist[2][i] = 0u;
            whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int vis4 = vis & ~3;
        for (int j = (int)tid * 4; j < vis4; j += 128 * 4) {
            ushort k0 = bf16_to_monotone_key(as_type<ushort>(row[j]));
            ushort k1 = bf16_to_monotone_key(as_type<ushort>(row[j + 1]));
            ushort k2 = bf16_to_monotone_key(as_type<ushort>(row[j + 2]));
            ushort k3 = bf16_to_monotone_key(as_type<ushort>(row[j + 3]));
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][k0 >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][k1 >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][k2 >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][k3 >> 8], 1u, memory_order_relaxed);
        }
        for (int j = vis4 + (int)tid; j < vis; j += 128) {
            ushort key = bf16_to_monotone_key(as_type<ushort>(row[j]));
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][key >> 8], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            uint skipped = 0;
            for (uint stripe = 0; stripe < 8; ++stripe) {
                uint bin = 255 - stripe * 32 - tid;
                uint n = whist[0][bin] + whist[1][bin] + whist[2][bin] + whist[3][bin];
                uint before = skipped + simd_prefix_exclusive_sum(n);
                if (before < (uint)K && before + n >= (uint)K) {
                    sc[0] = bin; sc[1] = before;
                }
                skipped += simd_sum(n);
                if (skipped >= (uint)K) break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint hi_star = sc[0], gt_hi = sc[1];
        for (uint i = tid; i < 256; i += 128) {
            whist[0][i] = (hi_star == 0u && i == 0x7Fu) ? (uint)invis : 0u;
            whist[1][i] = 0u;
            whist[2][i] = 0u;
            whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = (int)tid * 4; j < vis4; j += 128 * 4) {
            for (int u = 0; u < 4; u++) {
                ushort key = bf16_to_monotone_key(as_type<ushort>(row[j + u]));
                if ((uint)(key >> 8) == hi_star) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][key & 0xFF], 1u, memory_order_relaxed);
                }
            }
        }
        for (int j = vis4 + (int)tid; j < vis; j += 128) {
            ushort key = bf16_to_monotone_key(as_type<ushort>(row[j]));
            if ((uint)(key >> 8) == hi_star) {
                atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][key & 0xFF], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            uint skipped = gt_hi;
            for (uint stripe = 0; stripe < 8; ++stripe) {
                uint bin = 255 - stripe * 32 - tid;
                uint n = whist[0][bin] + whist[1][bin] + whist[2][bin] + whist[3][bin];
                uint before = skipped + simd_prefix_exclusive_sum(n);
                if (before < (uint)K && before + n >= (uint)K) {
                    sc[2] = (hi_star << 8) | bin; sc[1] = (uint)K - before;
                }
                skipped += simd_sum(n);
                if (skipped >= (uint)K) break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ushort key_star = (ushort)sc[2];
        ushort neg_inf_key = 0x007F;
        int scan_limit = (key_star > neg_inf_key) ? vis : max(vis, K);

        // Scan 4 consecutive positions per thread -> 512 positions per prefix-sum round.
        // Each tile holds at most 512 strict and 512 tie entries, well below 65536.
        uint written = 0, ties = sc[1];
        for (int base = 0; base < scan_limit; base += 512) {
            int j0 = base + (int)tid * 4;
            ushort kk[4];
            uchar st[4];
            uint s_cnt = 0u, t_cnt = 0u;
            for (int u = 0; u < 4; ++u) {
                int j = j0 + u;
                ushort key = j < vis ? bf16_to_monotone_key(as_type<ushort>(row[j])) : neg_inf_key;
                kk[u] = key;
                if (j >= scan_limit) {
                    st[u] = 0;
                } else if (key > key_star) {
                    st[u] = 1; s_cnt++;
                } else if (key == key_star) {
                    st[u] = 2; t_cnt++;
                } else {
                    st[u] = 0;
                }
            }
            uint flag = s_cnt | (t_cnt << 16);
            uint prefix = simd_prefix_exclusive_sum(flag);
            uint sg_tot = simd_sum(flag);
            if ((tid & 31) == 31) sg_counts[sg] = prefix + flag;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint total = 0u;
            for (uint g = 0; g < 4; ++g) {
                uint v = sg_counts[g];
                if (g < sg) prefix += v;
                total += v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint s_before = prefix & 65535u;
            uint t_before = prefix >> 16;
            for (int u = 0; u < 4; ++u) {
                if (st[u] == 1) {
                    uint dest = written + s_before + min(ties, t_before);
                    if (dest < (uint)K) out[(size_t)r * K + dest] = kk[u] > neg_inf_key ? (j0 + u) : -1;
                    s_before++;
                } else if (st[u] == 2) {
                    if (t_before < ties) {
                        uint dest = written + s_before + t_before;
                        if (dest < (uint)K) out[(size_t)r * K + dest] = kk[u] > neg_inf_key ? (j0 + u) : -1;
                    }
                    t_before++;
                }
            }
            uint used = min(ties, total >> 16);
            written += (total & 65535u) + used;
            ties -= used;
            if (written >= (uint)K) break;
        }
        if (written < (uint)K) {
            for (int i = written + (int)tid; i < K; i += 128) out[(size_t)r * K + i] = -1;
        }
    """
    return mx.fast.metal_kernel(
        name="flash_radix_topk_scan4_bf16",
        input_names=["scores", "visible", "K_param"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


def _masked_scores(scores: mx.array, valid: mx.array) -> mx.array:
    # Metal BF16 where flushes subnormals even on the unmasked branch (#45).
    # Keep the bits up to radix selection; 0xff80 is the BF16 -inf sentinel.
    return mx.where(valid, scores.view(mx.uint16), mx.array(0xFF80, mx.uint16)).view(mx.bfloat16)


def _winner_scores(scores: mx.array, ids: mx.array) -> mx.array:
    return _masked_scores(mx.take_along_axis(scores, mx.maximum(ids, 0), axis=1), ids >= 0)


def _merge_radix_winners(scores_bf16: mx.array, ids: mx.array, k: int, target_w: int) -> mx.array:
    # The slices and their IDs are ordered. This preserves the global tie break.
    rows, count = ids.shape
    winners = _winner_scores(scores_bf16, ids)
    selected = radix_topk_sorted(winners, mx.full((rows,), count, mx.int32), k, target_w)
    return mx.where(selected < 0, -1, mx.take_along_axis(ids, mx.maximum(selected, 0), axis=1))


def _packed_radix_topk(scores: mx.array, visible: mx.array, k: int) -> mx.array:
    """Two Metal passes, four bytes per survivor, no padded matrix or random score gather.

    Uses the contiguous partitions of #45 and two-stage selection of #28.
    Each global winner is among its own slice's first K in score/position order.
    Source-ordered emission and exactly K slots per slice preserve global ties.
    """
    rows, n = scores.shape
    parts = min(16, (n + 8191) // 8192) if rows <= 8 else 8
    width = (n + parts - 1) // parts
    assert k <= width <= 65536
    params = mx.array([k, parts, width], mx.int32)
    packed = _radix_topk_kernel(True, "pack")(
        inputs=[scores, visible, params],
        grid=(rows * parts * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, parts * k)], output_dtypes=[mx.uint32],
    )[0]
    return _radix_topk_kernel(True, "merge")(
        inputs=[packed, visible, params],
        grid=(rows * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, k)], output_dtypes=[mx.int32],
    )[0]


def _packed_radix_enabled(rows: int, keys: int) -> bool:
    m4 = os.environ.get("DEEPINFER_M4_RADIX_SPLIT") == "1"
    m4_pro = rows <= 8 and os.environ.get("DEEPINFER_M4_PRO_SHORT_RADIX") == "1"
    m2 = os.environ.get("DEEPINFER_M2_MAX_RADIX_SPLIT") == "1"
    # PR #59 exercised only long slabs up to 16 queries on M5 Pro. Keep
    # score generation independent: changing the dot order can change the 512th winner.
    m5_pro = rows <= 16 and keys >= 131072 and os.environ.get("DEEPINFER_M5_PRO_RADIX_SPLIT") == "1"
    if not (m4 or m4_pro or m2 or m5_pro) or not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    chip = mx.device_info().get("device_name")
    return ((m4 and chip == "Apple M4") or (m4_pro and chip == "Apple M4 Pro")
            or (m2 and chip == "Apple M2 Max") or (m5_pro and chip == "Apple M5 Pro"))


def radix_topk_sorted(scores_bf16: mx.array, visible: mx.array, k: int, pad_to: int | None = None) -> mx.array:
    """Exact sorted ascending Top-K indices matching `topk_positions` + `sort` + `-1` invalid padding."""
    R, T = scores_bf16.shape
    target_w = pad_to if pad_to is not None else k
    k_eff = min(k, T)
    if k_eff <= 0:
        return mx.full((R, target_w), -1, dtype=mx.int32)
    scan4 = os.environ.get("DEEPINFER_RADIX_SCAN4") == "1"
    bands = os.environ.get("DEEPINFER_RADIX_BANDS") == "1"
    if (
        not (scan4 or bands) and 1 <= R <= 32 and k_eff == 512
        and (32768 if R <= 8 else 131072) <= T <= 262272
        and scores_bf16.dtype == mx.bfloat16
        and _packed_radix_enabled(R, T)
    ):
        idx = _packed_radix_topk(scores_bf16, visible.astype(mx.int32), k_eff)
    elif R <= 8 and T >= 32768 and k_eff <= 512:
        # Small decode batches (R <= 8) otherwise serialize histogram passes
        # on only 1..8 threadgroups. Partition along the key axis so every
        # global winner survives its contiguous slice in global ID order.
        parts = min(32 if R <= 4 else 16, (T + 8191) // 8192)
        width = (T + parts - 1) // parts
        offsets = mx.arange(parts, dtype=mx.int32) * width
        limits = mx.clip(mx.minimum(visible.astype(mx.int32), T)[:, None] - offsets, 0, width)
        padded = mx.pad(scores_bf16, [(0, 0), (0, parts * width - T)]) if T % parts else scores_bf16
        local = radix_topk_sorted(padded.reshape(R * parts, width), limits.reshape(-1), k_eff)
        local = local.reshape(R, parts, k_eff)
        ids = mx.where(local < 0, -1, local + offsets[None, :, None]).reshape(R, -1)
        return _merge_radix_winners(scores_bf16, ids, k_eff, target_w)

    else:
        banded = bands and R >= 16 and 16384 <= T <= 524288 and k_eff <= 512
        kern = _radix_topk_scan4_kernel() if scan4 else _radix_topk_kernel(banded)
        idx = kern(
            inputs=[scores_bf16, visible.astype(mx.int32), mx.array([k_eff], dtype=mx.int32)],
            grid=(R * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(R, k_eff)],
            output_dtypes=[mx.int32],
        )[0]
    if k_eff < target_w:
        idx = mx.concatenate([idx, mx.full((R, target_w - k_eff), -1, dtype=mx.int32)], axis=-1)
    return idx


# ------------------------------------------------------------------------------
# 2. Layer-20 Fast 8-Key Block-Max Kernel + Compact Candidate-Block Selection
# ------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _block_max_kernel():
    src = """
        uint b = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        int T = scores_shape[1];
        int blk = block_param[0];
        int nb = (T + blk - 1) / blk;
        if ((int)b >= nb) return;

        int vis = max(0, (int)visible[r]);
        int last_blk = (vis > 0) ? ((vis - 1) / blk) : -1;
        int k0 = (int)b * blk;
        if (k0 >= vis) {
            out[(size_t)r * nb + b] = as_type<bfloat>((ushort)0xFF80); // -inf
            return;
        }
        if ((int)b == last_blk) {
            out[(size_t)r * nb + b] = as_type<bfloat>((ushort)0x7F80); // +inf, forced active as in select_candidate_blocks
            return;
        }
        auto row = scores + (size_t)r * T;
        int k_end = min(min(k0 + blk, vis), T);
        ushort best_key = 0x007F; // -inf monotone key
        ushort best_bits = 0xFF80;
        for (int j = k0; j < k_end; j++) {
            ushort bits = as_type<ushort>(row[j]);
            ushort mk = bf16_to_monotone_key(bits);
            if (mk > best_key) {
                best_key = mk;
                best_bits = (bits == 0x8000) ? (ushort)0x0000 : bits;
            }
        }
        out[(size_t)r * nb + b] = as_type<bfloat>(best_bits);
    """
    return mx.fast.metal_kernel(
        name="flash_block_max_bf16",
        input_names=["scores", "visible", "block_param"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


def select_candidate_block_ids(scores_bf16: mx.array, visible: mx.array, topk_blocks: int, block: int = 8) -> mx.array:
    """Return sorted ascending `int32 [R, min(topk_blocks, nb)]` active block IDs (-1 padded)."""
    R, T = scores_bf16.shape
    nb = (T + block - 1) // block
    if nb == 0:
        return mx.full((R, 0), -1, dtype=mx.int32)
    blk_scores = _block_max_kernel()(
        inputs=[scores_bf16, visible.astype(mx.int32), mx.array([block], dtype=mx.int32)],
        grid=(nb, R, 1),
        threadgroup=(min(256, max(32, ((nb + 31) // 32) * 32)), 1, 1),
        output_shapes=[(R, nb)],
        output_dtypes=[mx.bfloat16],
    )[0]
    vis_nb = mx.minimum(nb, mx.maximum(0, (visible.astype(mx.int32) + block - 1) // block))
    k_blk = min(topk_blocks, nb)
    return radix_topk_sorted(blk_scores, vis_nb, k_blk)


def blocks_to_bool_mask(block_ids: mx.array, T: int, block: int = 8) -> mx.array:
    """Expand compact `int32 [R, k_blk]` block IDs to legacy `bool [R, T]` mask when needed."""
    R = block_ids.shape[0]
    nb = (T + block - 1) // block
    if nb == 0:
        return mx.zeros((R, 0), dtype=mx.bool_)
    keep = mx.zeros((R, nb + 1), dtype=mx.bool_)
    if block_ids.shape[1] > 0:
        valid = (block_ids >= 0) & (block_ids < nb)
        safe = mx.where(valid, block_ids, nb)
        keep = mx.put_along_axis(keep, safe, mx.ones_like(valid), axis=-1)
    return mx.repeat(keep[:, :nb], block, axis=-1)[:, :T]


# ------------------------------------------------------------------------------
# 3. Hardware `simdgroup_bfloat8x8` Fused Gathered Candidate-Block Scorer (L24..36)
# ------------------------------------------------------------------------------


def _wide_reduce() -> bool:
    """Opt-in DEEPINFER_BLOCK_WIDE_REDUCE=1: `_score_blocks_kernel` and the two kernels of PR #20's `recompute`
    compute the BF16-rounded head terms of a key block on all 32 lanes of their SIMD group instead of 8, then add
    them in the same order. Same operations, same bits. On a base M1 that stage is a third of the block scorer,
    which gets 17% faster (paper/logs/m1-16-index-pressure).
    """
    return os.environ.get("DEEPINFER_BLOCK_WIDE_REDUCE") == "1"


def _simd_unroll() -> bool:
    """Opt-in DEEPINFER_SIMD_UNROLL=1: the L20 block-maxima kernel and PR #27's four-block scorer mark their loops over
    the 4x4 array of SIMD-group accumulators `#pragma clang loop unroll(full)`, as `_m4_max_dense_kernel` does.
    Same operations in the same order, same bits. Unmarked, both kernels run about 20 times slower on a base M1
    (paper/logs/m1-16-index-pressure).
    """
    return os.environ.get("DEEPINFER_SIMD_UNROLL") == "1"


# `UNROLL4` stands before every loop of four in those two kernels: nothing by default, the pragma with the option.
_UNROLL4 = ("#define UNROLL4\n", '#define UNROLL4 _Pragma("clang loop unroll(full)")\n')


@lru_cache(maxsize=8)
def _score_blocks_kernel(dense=False, aligned=False, wide=False):
    src = """
        #if DENSE
        uint blk_group = threadgroup_position_in_grid.x / q_shape[0];
        uint r = threadgroup_position_in_grid.x % q_shape[0];
        #else
        uint blk_group = threadgroup_position_in_grid.x; // 32 blocks (256 keys) per threadgroup
        uint r = threadgroup_position_in_grid.y;
        #endif
        uint tid = thread_position_in_threadgroup.x;     // 0..127
        uint sg = tid >> 5;                              // 0..3
        uint lane = tid & 31;                            // 0..31

        int T = k_shape[0];
        #if DENSE
        int NB = (T + 7) / 8;
        #else
        int NB = blocks_shape[1];
        #endif
        int vis = visible[r];

        threadgroup bfloat q_sh[32 * 128];
        threadgroup float w_sh[32];
        threadgroup float dots_sh[4][32 * 8];
        #if !ALIGNED
        threadgroup bfloat k_tail[4][8 * 128];
        #endif

        const device bfloat* q_row = q + (size_t)r * (32 * 128);
        for (uint i = tid * 8; i < 32 * 128; i += 128 * 8) {
            *reinterpret_cast<threadgroup uint4*>(q_sh + i) = *reinterpret_cast<const device uint4*>(q_row + i);
        }
        if (tid < 32) {
            w_sh[tid] = static_cast<float>(w[r * 32 + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sub = 0; sub < 8; sub++) {
            int b_idx = (int)(blk_group * 32 + sg * 8 + sub);
            if (b_idx >= NB) break;
            #if DENSE
            int blk_id = b_idx;
            #else
            int blk_id = blocks[(size_t)r * NB + b_idx];
            #endif
            device bfloat* out_ptr = out + ((size_t)r * NB + b_idx) * 8;
            if (blk_id < 0 || blk_id * 8 >= vis) {
                if (lane < 8) out_ptr[lane] = as_type<bfloat>((ushort)0xFF80);
                continue;
            }
            int k_base = blk_id * 8;
            const device bfloat* k_ptr = k + (size_t)k_base * 128;

            simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
            if (ALIGNED || k_base + 8 <= T) {
                for (int d = 0; d < 128; d += 8) {
                    simdgroup_bfloat8x8 a0, a1, a2, a3, b_mat;
                    simdgroup_load(a0, q_sh + 0 * 128 + d, 128);
                    simdgroup_load(a1, q_sh + 8 * 128 + d, 128);
                    simdgroup_load(a2, q_sh + 16 * 128 + d, 128);
                    simdgroup_load(a3, q_sh + 24 * 128 + d, 128);
                    simdgroup_load(b_mat, k_ptr + d, 128, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
                    simdgroup_multiply_accumulate(acc2, a2, b_mat, acc2);
                    simdgroup_multiply_accumulate(acc3, a3, b_mat, acc3);
                }
            }
            #if !ALIGNED
            else {
                for (uint idx = lane; idx < 8 * 128; idx += 32) {
                    int kk = k_base + (int)(idx >> 7);
                    int dd = (int)(idx & 127);
                    k_tail[sg][idx] = (kk < T) ? k[(size_t)kk * 128 + dd] : static_cast<bfloat>(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int d = 0; d < 128; d += 8) {
                    simdgroup_bfloat8x8 a0, a1, a2, a3, b_mat;
                    simdgroup_load(a0, q_sh + 0 * 128 + d, 128);
                    simdgroup_load(a1, q_sh + 8 * 128 + d, 128);
                    simdgroup_load(a2, q_sh + 16 * 128 + d, 128);
                    simdgroup_load(a3, q_sh + 24 * 128 + d, 128);
                    simdgroup_load(b_mat, k_tail[sg] + d, 128, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
                    simdgroup_multiply_accumulate(acc2, a2, b_mat, acc2);
                    simdgroup_multiply_accumulate(acc3, a3, b_mat, acc3);
                }
            }
            #endif
            simdgroup_store(acc0, dots_sh[sg] + 0 * 8, 8);
            simdgroup_store(acc1, dots_sh[sg] + 8 * 8, 8);
            simdgroup_store(acc2, dots_sh[sg] + 16 * 8, 8);
            simdgroup_store(acc3, dots_sh[sg] + 24 * 8, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #if WIDE
            // Lane = key + 8 * head group: each lane rounds 8 of the block's 256 head terms, in place.
            {
                uint key8 = lane & 7u;
                uint h0 = (lane >> 3) * 8u;
                for (uint j = 0; j < 8; j++) {
                    uint idx = (h0 + j) * 8u + key8;
                    float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][idx]));
                    dots_sh[sg][idx] = static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h0 + j]));
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #endif

            if (lane < 8) {
                int key_pos = k_base + (int)lane;
                if (key_pos >= vis || key_pos >= T) {
                    out_ptr[lane] = as_type<bfloat>((ushort)0xFF80);
                } else {
                    float sum_acc = 0.0f;
                    for (int h = 0; h < 32; h++) {
                        #if WIDE
                        sum_acc += dots_sh[sg][h * 8 + lane];
                        #else
                        float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][h * 8 + lane]));
                        sum_acc += static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h]));
                        #endif
                    }
                    out_ptr[lane] = static_cast<bfloat>(sum_acc);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    """
    return mx.fast.metal_kernel(
        name=f"flash_score_{'dense' if dense else 'blocks'}_{int(aligned)}{'_wide' if wide else ''}",
        input_names=["q", "w", "k"] + ([] if dense else ["blocks"]) + ["visible"],
        output_names=["out"],
        header=f"#define DENSE {int(dense)}\n#define ALIGNED {int(aligned)}\n#define WIDE {int(wide)}\n"
               + _METAL_HEADER,
        source=src,
    )


def _dense_block_scores(q, w, keys, visible):
    """Keep the score's head reduction in each Metal group, with no [R,H,T] scratch."""
    n = len(keys)
    blocks = (n + 7) // 8
    groups = (blocks + 31) // 32
    return _score_blocks_kernel(dense=True, aligned=n % 8 == 0, wide=_wide_reduce())(
        inputs=[q, w, keys, visible.astype(mx.int32)],
        grid=(groups * len(q) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(len(q), blocks * 8)], output_dtypes=[mx.bfloat16])[0][:, :n]


@lru_cache(maxsize=1)
def _m4_pro_max8_kernel():
    """Reduce 32 keys to four BF16 maxima, without the L20 forced last block."""
    return mx.fast.metal_kernel(
        name="flash_m4_pro_max8", input_names=["qt", "w", "k", "visible"], output_names=["out"],
        header=_METAL_HEADER,
        source="""
            uint r = threadgroup_position_in_grid.x, start = threadgroup_position_in_grid.y * 32;
            uint lane = thread_index_in_simdgroup;
            device bfloat* dst = out + (size_t)r * ((k_shape[0] / 32) * 4) + start / 8;
            if (start < 512 || int(start) >= visible[r]) {
                if (lane < 4) dst[lane] = as_type<bfloat>(ushort(0xff80));
                return;
            }

            // K @ Q^T. Only Q is transposed, once per slab, so both operands have unit inner stride.
            simdgroup_float8x8 acc[4][4];
            #pragma clang loop unroll(full)
            for (int h = 0; h < 4; ++h) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) acc[h][j] = simdgroup_float8x8(0.0f);
            }
            #pragma clang loop unroll_count(4)
            for (int d = 0; d < 128; d += 8) {
                simdgroup_bfloat8x8 keys[4];
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    simdgroup_load(keys[j], k + (size_t)(start + j * 8) * 128 + d, 128);
                simdgroup_bfloat8x8 heads[4];
                #pragma clang loop unroll(full)
                for (int h = 0; h < 4; ++h)
                    simdgroup_load(heads[h], qt + (size_t)(r * 128 + d) * 32 + h * 8, 32);
                #pragma clang loop unroll(full)
                for (int h = 0; h < 4; ++h) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[h][j], keys[j], heads[h], acc[h][j]);
                }
            }
            threadgroup float tile[32 * 32];
            #pragma clang loop unroll(full)
            for (int h = 0; h < 4; ++h) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    simdgroup_store(acc[h][j], tile + h * 256 + j * 8, 32, ulong2(0), true);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sum = 0.0f;
            for (int h = 0; h < 32; ++h) {
                float dot = float(bfloat(tile[h * 32 + lane]));
                sum += float(bfloat(max(dot, 0.0f) * float(w[r * 32 + h])));
            }
            ushort code = int(start + lane) < visible[r]
                ? bf16_to_monotone_key(as_type<ushort>(bfloat(sum))) : ushort(0x007f);
            #pragma clang loop unroll(full)
            for (ushort step = 1; step < 8; step *= 2)
                code = max(code, simd_shuffle_xor(code, step));
            if ((lane & 7u) == 0) {
                ushort bits = (code & 0x8000) ? (code ^ 0x8000) : ushort(~code);
                dst[lane >> 3] = as_type<bfloat>(bits);
            }
        """,
    )


def _m4_pro_max8_topk(q: mx.array, w: mx.array, vis: mx.array, keys: mx.array) -> mx.array:
    """Screen complete SLC tiles and keep MLX's dot-product order on the final tile."""
    rows = len(q)
    n = len(keys) // SLC_KEY_TILE * SLC_KEY_TILE
    vis = vis.astype(mx.int32)
    if not n:
        return radix_topk_sorted(_dense_slc_scores(q, w, keys), vis, 512)
    nb = n // 8
    # A row-contiguous view can start at +2 B. mx.array can reuse that buffer
    # for a temporary. Gather whole rows into fresh storage before vector loads.
    q = mx.take(q, mx.arange(rows), axis=0)
    full = mx.take(keys, mx.arange(n), axis=0)
    maxima = _m4_pro_max8_kernel()(
        inputs=[mx.contiguous(q.transpose(0, 2, 1)), w, full, vis],
        grid=(rows * 32, nb // 4, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, nb)], output_dtypes=[mx.bfloat16],
    )[0]
    # A dropped block has 512 distinct keys ahead of it, including ties by lower ID.
    # Preserve the first 512 keys for short visibility and padding, as in #20.
    winners = radix_topk_sorted(maxima, mx.full((rows,), nb, mx.int32), 512)
    prefix = mx.broadcast_to(mx.arange(64, dtype=mx.int32)[None, :], (rows, 64))
    blocks = mx.concatenate([prefix, winners], axis=1)
    scores = _gathered_scores(q, w, full, blocks, vis)
    if n < len(keys):
        # Like #31, preserve even a 32-aligned remainder at its original width. A
        # different reduction can decide rank 512. Never screen or rescore it.
        tail = _dense_slc_scores(q, w, keys[n:])
        valid = mx.arange(n, len(keys), dtype=mx.int32)[None, :] < vis[:, None]
        scores = mx.concatenate([scores, _masked_scores(tail, valid)], axis=1)
        ids = mx.arange(nb, (len(keys) + 7) // 8, dtype=mx.int32)
        blocks = mx.concatenate([blocks, mx.broadcast_to(ids[None, :], (rows, len(ids)))], axis=1)
    return _candidate_topk_from_scores(scores, blocks, 512)


@lru_cache(maxsize=4)
def _dense32_kernel(single: bool, packed_q: bool):
    """PR #26 (wangruiping): share a 32-key tile. M2 Max can prepack the query fragments."""
    name = "flash_m4_short_dense32" if single else "flash_m4_max_dense32"
    if packed_q:
        name = "flash_m2_max_short_packed_q" if single else "flash_m2_max_packed_q"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["q", "w", "k", "visible"], output_names=["out"],
        header=_METAL_HEADER + f"\n#define QUERY_GROUPS {1 if single else 4}\n#define PACKED_Q {int(packed_q)}\n",
        source="""
            uint row = thread_position_in_grid.x / 32;
            uint sg = thread_position_in_threadgroup.x / 32;
            uint lane = thread_position_in_threadgroup.x % 32;
            uint col = threadgroup_position_in_grid.y * 32;
            const device auto* qr = q + (size_t)row * 32 * 128;
            const device bfloat* kt = k + (size_t)col * 128;
            threadgroup float dots[QUERY_GROUPS][32 * 32];
            simdgroup_float8x8 acc[4][4];
            #pragma clang loop unroll(full)
            for (int h = 0; h < 4; ++h) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) acc[h][j] = simdgroup_float8x8(0.0f);
            }
            #pragma clang loop unroll_count(2)
            for (int d = 0; d < 128; d += 8) {
                simdgroup_bfloat8x8 b[4];
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    simdgroup_load(b[j], kt + j * 8 * 128 + d, 128, ulong2(0, 0), true);
                #pragma clang loop unroll(full)
                for (int h = 0; h < 4; ++h) {
                    #if PACKED_Q
                    simdgroup_float8x8 a;
                    simdgroup_load(a, qr + (d / 8 * 4 + h) * 64, 8);
                    #else
                    simdgroup_bfloat8x8 a;
                    simdgroup_load(a, qr + h * 8 * 128 + d, 128);
                    #endif
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[h][j], a, b[j], acc[h][j]);
                }
            }
            #pragma clang loop unroll(full)
            for (int h = 0; h < 4; ++h) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    simdgroup_store(acc[h][j], dots[sg] + h * 8 * 32 + j * 8, 32);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // Match the two BF16 roundings and head order of the block scorer.
            float total = 0.0f;
            #if PACKED_Q
            #pragma clang loop unroll(full)
            #endif
            for (int h = 0; h < 32; ++h) {
                float x = float(bfloat(dots[sg][h * 32 + lane]));
                total += float(bfloat(max(x, 0.0f) * float(w[row * 32 + h])));
            }
            out[(size_t)row * k_shape[0] + col + lane] =
                int(col + lane) < visible[row] ? bfloat(total) : as_type<bfloat>((ushort)0xFF80);
        """,
    )


def _dense32_scores(
    q: mx.array, w: mx.array, keys: mx.array, visible: mx.array, *, single: bool = False, packed_q: bool = False,
) -> mx.array:
    """Use one SIMD group (4 KiB scratch) for short batches, including odd row counts."""
    rows, n = len(q), len(keys)
    groups = 1 if single else 4
    assert rows % groups == 0 and n % 32 == 0
    if packed_q:
        # Each query is reused across n/32 tiles. Widen once and make each [8 heads, 8 features]
        # fragment contiguous in the order consumed by the MMA loop. Keep the large key slab in BF16.
        q = q.astype(mx.float32).reshape(rows, 4, 8, 16, 8).transpose(0, 3, 1, 2, 4).reshape(q.shape)
        w = w.astype(mx.float32)
    return _dense32_kernel(single, packed_q)(
        inputs=[q, w, keys, visible.astype(mx.int32)],
        grid=(rows * 32, n // 32, 1), threadgroup=(32 * groups, 1, 1),
        output_shapes=[(rows, n)], output_dtypes=[mx.bfloat16],
    )[0]


def _m4_max_dense_scores(
    q: mx.array, w: mx.array, keys: mx.array, visible: mx.array, *, single: bool = False,
) -> mx.array:
    return _dense32_scores(q, w, keys, visible, single=single)


def _m2_max_dense_scores(q: mx.array, w: mx.array, keys: mx.array, visible: mx.array) -> mx.array:
    # Visibility trimming can leave a short final tile. Keep its original einsum shape and
    # rounding instead of padding (and copying) the full key slab. Radix applies visibility.
    n = len(keys)
    if n % 32 == 0:
        return _dense32_scores(q, w, keys, visible, packed_q=True)
    split = n - n % SLC_KEY_TILE
    prefix = _dense32_scores(q, w, keys[:split], visible, packed_q=True)
    tail = _dense_slc_scores(q, w, keys[split:])
    return mx.concatenate([prefix, tail], axis=1)


@lru_cache(maxsize=2)
def _l20_block_scores_kernel(unroll: bool = False):
    """xieshubin2020 (Issue #12): 4 SIMD groups share a 32-key tile, storing only 8-key maxima."""
    src = """
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint r = threadgroup_position_in_grid.x * 4 + sg;
        if (r >= (uint)q_shape[0]) return;
        uint start = threadgroup_position_in_grid.y * 32;
        int vis = visible[r];
        device bfloat* dst = out + (size_t)r * (keys_shape[0] / 8) + start / 8;
        threadgroup float dots[4][32 * 32];
        if (int(start) >= vis) {
            if (lane < 4) dst[lane] = as_type<bfloat>(ushort(0xff80));
            return;
        }

        simdgroup_float8x8 acc[4][4];
        UNROLL4 for (uint i = 0; i < 4; ++i)
            UNROLL4 for (uint j = 0; j < 4; ++j)
                acc[i][j] = simdgroup_float8x8(0.0f);
        for (uint d = 0; d < 128; d += 8) {
            simdgroup_bfloat8x8 ks[4];
            UNROLL4 for (uint j = 0; j < 4; ++j)
                simdgroup_load(ks[j], keys + (size_t)(start + j * 8) * 128 + d, 128, ulong2(0), true);
            UNROLL4 for (uint i = 0; i < 4; ++i) {
                simdgroup_bfloat8x8 qs;
                simdgroup_load(qs, q + (size_t)(r * 32 + i * 8) * 128 + d, 128);
                UNROLL4 for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], qs, ks[j], acc[i][j]);
            }
        }
        UNROLL4 for (uint i = 0; i < 4; ++i)
            UNROLL4 for (uint j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], dots[sg] + i * 256 + j * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Match _score_blocks_kernel BF16 roundings and head order.
        float sum = 0.0f;
        #pragma unroll
        for (uint h = 0; h < 32; ++h) {
            float dot = float(bfloat(dots[sg][h * 32 + lane]));
            sum += float(bfloat(max(dot, 0.0f) * float(w[r * 32 + h])));
        }
        ushort key = bf16_to_monotone_key(as_type<ushort>(bfloat(sum)));
        for (ushort step = 4; step; step >>= 1)
            key = max(key, simd_shuffle_xor(key, step));
        if ((lane & 7u) == 0) {
            int pos = int(start + lane);
            ushort bits = (key & 0x8000) ? (key ^ 0x8000) : ushort(~key);
            // Match _block_max_kernel: force global last_blk to +inf, invisible to -inf.
            if (pos >= vis) bits = 0xff80;
            else if (pos + 8 >= vis) bits = 0x7f80;
            dst[lane >> 3] = as_type<bfloat>(bits);
        }
    """
    return mx.fast.metal_kernel(
        name="flash_l20_block_scores" + "_unrolled" * unroll, input_names=["q", "w", "keys", "visible"],
        output_names=["out"], header=_UNROLL4[unroll] + _METAL_HEADER, source=src,
    )


def _m5_candidate_shape(q, w, k, visible):
    return (
        os.environ.get("DEEPINFER_M5_CANDIDATES") == "1"
        and os.environ.get("DEEPINFER_DENSE_MODE", "auto") == "auto"
        and 128 <= len(q) <= 256 and 32768 <= len(k) <= 524288 and len(k) % 32 == 0
        and q.shape[1:] == (32, 128) and w.shape == q.shape[:2] and k.shape[1:] == (128,)
        and q.dtype == w.dtype == k.dtype == mx.bfloat16 and visible.shape == (len(q),)
        and mx.metal.is_available() and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == "Apple M5"
    )


def _m5_l20_certified(q, w, vis, keys):
    from . import _m5_candidates as m5

    vis = vis.astype(mx.int32)
    maxima = m5.maxima(q, w, keys, vis, _METAL_HEADER)
    limits = mx.clip((vis + 7) // 8, 0, len(keys) // 8)
    blocks = radix_topk_sorted(maxima, limits, 2048)
    # xieshubin2020 (#12): each outranking block contributes at least one better
    # token, except the forced last block. Re-select 512 + 1 by score: blocks
    # above are in position order. Pad with invalid IDs for four-block gathers.
    refine = radix_topk_sorted(maxima, limits, 513, pad_to=516)
    scores = m5.gather(q, w, keys, refine, vis)
    return _candidate_topk_from_scores(scores, refine, 512), blocks


def _l20_block_first(
    q: mx.array, w: mx.array, vis: mx.array, keys: mx.array,
    topk: int = 512, cand_topk_blocks: int = 2048,
) -> tuple[mx.array, mx.array]:
    """Exact L20 dual output without materializing the full `[R, T]` token score matrix.

    Requires `cand_topk_blocks >= topk + 1` and `cand_block_size == 8` so every Top-K
    winner lies in the first `topk + 1` selected blocks (accounting for forced `last_blk`).
    """
    rows, nb = len(q), len(keys) // 8
    vis = vis.astype(mx.int32)
    maxima = _l20_block_scores_kernel(_simd_unroll())(
        inputs=[q, w, keys, vis], grid=(((rows + 3) // 4) * 128, nb // 4, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, nb)], output_dtypes=[mx.bfloat16],
    )[0]
    blocks = radix_topk_sorted(maxima, mx.clip((vis + 7) // 8, 0, nb), cand_topk_blocks, pad_to=cand_topk_blocks)
    return score_candidate_blocks_topk(q, w, keys, blocks, vis, topk), blocks


@lru_cache(maxsize=4)
def _gather_four_blocks_kernel(partial: bool = False, unroll: bool = False):
    """PR #27 (Neutize): score four independent 8-key blocks with one SIMD group and 4 KiB scratch."""
    return mx.fast.metal_kernel(
        name="flash_gather_four_blocks" + "_tail" * partial + "_unrolled" * unroll,
        input_names=["q", "w", "k", "blocks", "visible"],
        output_names=["out"],
        header=f"#define PARTIAL {int(partial)}\n" + _UNROLL4[unroll] + _METAL_HEADER,
        source="""
            uint r = threadgroup_position_in_grid.y;
            uint lane = thread_position_in_threadgroup.x;
            uint base = r * blocks_shape[1] + threadgroup_position_in_grid.x * 4;
            uint nkeys = k_shape[0];
            uint nblocks = (nkeys + (PARTIAL ? 7 : 0)) / 8;
            uint ids[4];
            UNROLL4 for (int j = 0; j < 4; j++) ids[j] = uint(blocks[base + j]);

            const device bfloat* query = q + (size_t)r * 32 * 128;
            simdgroup_float8x8 dots[4][4];
            UNROLL4 for (int h = 0; h < 4; h++)
                UNROLL4 for (int j = 0; j < 4; j++) dots[h][j] = simdgroup_float8x8(0.0f);
            for (int d = 0; d < 128; d += 8) {
                simdgroup_bfloat8x8 heads[4], keys;
                UNROLL4 for (int h = 0; h < 4; h++)
                    simdgroup_load(heads[h], query + h * 8 * 128 + d, 128);
                UNROLL4 for (int j = 0; j < 4; j++) {
                    uint block = ids[j] < nblocks ? ids[j] : 0;
                    // Read the final eight whole rows, even when only 1..7 of them belong to this block.
                    uint first = PARTIAL ? min(block * 8, nkeys - 8) : block * 8;
                    simdgroup_load(keys, k + (size_t)first * 128 + d, 128, ulong2(0, 0), true);
                    UNROLL4 for (int h = 0; h < 4; h++)
                        simdgroup_multiply_accumulate(dots[h][j], heads[h], keys, dots[h][j]);
                }
            }

            threadgroup float tile[32 * 32];
            UNROLL4 for (int h = 0; h < 4; h++)
                UNROLL4 for (int j = 0; j < 4; j++)
                    simdgroup_store(dots[h][j], tile + h * 8 * 32 + j * 8, 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint block = ids[lane / 8];
            uint pos = block * 8 + lane % 8;
            // Undo the left shift only for real keys. Even masked lanes must read inside the tile.
            uint col = lane;
            if (PARTIAL && block + 1 == nblocks && pos < nkeys)
                col += nblocks * 8 - nkeys;
            float sum = 0.0f;
            for (int h = 0; h < 32; h++) {
                float dot = float(bfloat(tile[h * 32 + col]));
                sum += float(bfloat(max(dot, 0.0f) * float(w[r * 32 + h])));
            }
            bool valid = block < nblocks && (!PARTIAL || pos < nkeys) && int(pos) < visible[r];
            out[base * 8 + lane] = valid ? bfloat(sum) : as_type<bfloat>((ushort)0xFF80);
        """,
    )


def _gathered_scores(q: mx.array, w: mx.array, k: mx.array, blocks: mx.array, visible: mx.array) -> mx.array:
    """Opt in to M5 candidate scoring or four-block M4/M4 Pro gather."""
    R, NB = blocks.shape
    if R == len(q) and NB == 2048 and blocks.dtype == mx.int32 and _m5_candidate_shape(q, w, k, visible):
        from . import _m5_candidates as m5

        certified, q, k = m5.checked_inputs(q, k)
        if certified:
            return m5.gather(q, w, k, blocks, visible.astype(mx.int32))
    short = 1 <= R <= 8 and len(k) > 20480 and os.environ.get("DEEPINFER_M4_GATHER") == "1"
    prefill = (16 <= R <= 256 and len(k) >= 16384 and len(k) % 8 == 0
               and os.environ.get("DEEPINFER_M4_PRO_GATHER") == "1")
    four_blocks = (
        (short or prefill) and NB == 2048 and len(k) <= 262272
        and q.shape == (R, 32, 128) and w.shape == (R, 32) and k.shape[1:] == (128,)
        and q.dtype == w.dtype == k.dtype == mx.bfloat16
        and blocks.dtype == mx.int32 and visible.shape == (R,)
        and mx.metal.is_available() and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == ("Apple M4" if short else "Apple M4 Pro")
    )
    if four_blocks:
        kernel = _gather_four_blocks_kernel(partial=len(k) % 8 != 0, unroll=_simd_unroll())
        width, threads = NB * 8, 32
    else:
        kernel = _score_blocks_kernel(aligned=len(k) % 8 == 0, wide=_wide_reduce())
        width, threads = ((NB + 31) // 32) * 128, 128
    return kernel(
        inputs=[q, w, k, blocks, visible.astype(mx.int32)],
        grid=(width, R, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(R, NB * 8)],
        output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(maxsize=1)
def _candidate_positions():
    """Map compact winners to global keys without intermediate block/offset arrays."""
    return mx.fast.metal_kernel(
        name="dosa_candidate_positions",
        input_names=["blocks", "local_ids"],
        output_names=["positions"],
        source="""
            uint i = thread_position_in_grid.x;
            int key = local_ids[i];
            if (key < 0) positions[i] = -1;
            else {
                uint row = i / local_ids_shape[1];
                int block = blocks[row * blocks_shape[1] + (key >> 3)];
                positions[i] = block * 8 + (key & 7);
            }
        """)


def score_candidate_blocks_topk(
    q: mx.array, w: mx.array, k: mx.array, blocks: mx.array, visible: mx.array, topk: int
) -> mx.array:
    """Exact Top-K over sorted ascending 8-key candidate blocks [R, NB] using BF16 tensor cores."""
    R, NB = blocks.shape
    if NB == 0:
        return mx.full((R, topk), -1, dtype=mx.int32)
    sc_local = _gathered_scores(q, w, k, blocks, visible)
    return _candidate_topk_from_scores(sc_local, blocks, topk)


def _candidate_topk_from_scores(sc_local, blocks, topk):
    # The last candidate block may have fewer than eight scores.
    rows, width = sc_local.shape
    vis_local = mx.full((rows,), width, dtype=mx.int32)
    local_idx = radix_topk_sorted(sc_local, vis_local, topk, pad_to=topk)
    return _candidate_positions()(
        inputs=[blocks, local_idx], grid=(rows * topk, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[local_idx.shape], output_dtypes=[mx.int32])[0]


# ------------------------------------------------------------------------------
# 4. GPU Certified DoSA-Metal Filter-and-Refine (L02, L08, L14, L20)
# ------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _key_l2_norm_kernel():
    src = """
        uint t = thread_position_in_grid.x;
        int T = k_shape[0];
        if ((int)t >= T) return;
        const device bfloat* row = k + (size_t)t * 128;
        float s = 0.0f;
        for (int d = 0; d < 128; d++) {
            float v = static_cast<float>(row[d]);
            s = fma(v, v, s);
        }
        // Upward safety factor (1 + 2^-18) guarantees rho[t] >= true Euclidean ||k_t||_2
        rho[t] = sqrt(s) * 1.000004f;
    """
    return mx.fast.metal_kernel(
        name="flash_key_rho_f32",
        input_names=["k"],
        output_names=["rho"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _seed_tau_kernel():
    """Extract exact K-th largest BF16 score on visible HOT keys per query -> tau_pre [R] + admit_seed [R]."""
    src = """
        uint r = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;
        int S = hot_scores_shape[1];
        int vis = visible[r];
        int K = K_param[0];

        threadgroup uint whist[4][256];
        threadgroup uint hist[256];
        threadgroup uint sc[4];

        for (uint i = tid; i < 256; i += 128) {
            whist[0][i] = 0u; whist[1][i] = 0u; whist[2][i] = 0u; whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device ushort* row = reinterpret_cast<const device ushort*>(hot_scores) + (size_t)r * S;
        uint local_valid = 0u;
        for (int j = (int)tid; j < S; j += 128) {
            int kid = hot_keys[j];
            if (kid >= 0 && kid < vis) {
                ushort mk = bf16_to_monotone_key(row[j]);
                if (mk > 0x007F) {
                    local_valid++;
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][mk >> 8], 1u, memory_order_relaxed);
                }
            }
        }
        whist[sg][0] += 0u; // keep compiler happy
        uint sg_valid = simd_sum(local_valid);
        if ((tid & 31) == 0) sc[sg] = sg_valid;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tot_valid = sc[0] + sc[1] + sc[2] + sc[3];
        if ((int)tot_valid < K) {
            if (tid == 0) {
                tau_pre[r] = -INFINITY;
                seed_ok[r] = (uchar)0;
            }
            return;
        }

        for (uint i = tid; i < 256; i += 128) {
            hist[i] = whist[0][i] + whist[1][i] + whist[2][i] + whist[3][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint cum = 0, hi_star = 0;
            for (int h = 255; h >= 0; h--) {
                uint c = hist[h];
                if (cum + c >= (uint)K) { hi_star = (uint)h; break; }
                cum += c;
            }
            sc[0] = hi_star;
            sc[1] = cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint hi_star = sc[0], gt_hi = sc[1];
        for (uint i = tid; i < 256; i += 128) {
            whist[0][i] = 0u; whist[1][i] = 0u; whist[2][i] = 0u; whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = (int)tid; j < S; j += 128) {
            int kid = hot_keys[j];
            if (kid >= 0 && kid < vis) {
                ushort mk = bf16_to_monotone_key(row[j]);
                if (mk > 0x007F && (uint)(mk >> 8) == hi_star) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][mk & 0xFF], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 256; i += 128) {
            hist[i] = whist[0][i] + whist[1][i] + whist[2][i] + whist[3][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint cum = gt_hi, lo_star = 0;
            for (int l = 255; l >= 0; l--) {
                uint c = hist[l];
                if (cum + c >= (uint)K) { lo_star = (uint)l; break; }
                cum += c;
            }
            ushort mk_star = (ushort)((hi_star << 8) | lo_star);
            // Invert monotone key back to BF16 bit pattern!
            ushort bf_bits = (mk_star >= 0x8000) ? (ushort)(mk_star & 0x7FFF) : (ushort)(0xFFFF - mk_star);
            float tp = prev_bf16_pre_threshold_metal(bf_bits);
            tau_pre[r] = tp;
            seed_ok[r] = isfinite(tp) ? (uchar)1 : (uchar)0;
        }
    """
    return mx.fast.metal_kernel(
        name="flash_seed_tau_bf16",
        input_names=["hot_scores", "hot_keys", "visible", "K_param"],
        output_names=["tau_pre", "seed_ok"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _plan_dosa_kernel():
    """100%-GPU Metal Direct-ABS + Multi-Anchor NNLS + 128-Thread Exact Hypercube Certificate Planner.
    1 threadgroup (128 threads, tid = d = 0..127) plans 1 query row in ~0.4 microseconds!"""
    src = """
        uint r = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..127 (also feature index d!)
        uint sg = tid >> 5;                          // 0..3

        constexpr int P_anc = P - 2;
        int S_samp = k_sample_shape[0];

        threadgroup float q_sh[32][128];   // 16 KB
        threadgroup float V_sh[16][128];   // 8 KB (up to 16 omitted positive heads; overflow uses L2 norm)
        threadgroup float w_sh[32];
        threadgroup float strength_sh[32];
        threadgroup int votes_sh[32];
        threadgroup int anc_ids[P_anc];
        threadgroup int pos_anc_slots[P_anc];
        threadgroup int omit_ids[32];
        threadgroup float G_A[P_anc][P_anc];
        threadgroup float rhs_sh[P_anc];
        threadgroup float beta_sh[P_anc];
        threadgroup float sg_red[4];
        threadgroup float2 sg_pair[4];
        threadgroup float scalars[16];     // [0]=gg, [1]=eps_r, [2]=s_scale, [3]=err_norm, ...
        threadgroup int counts_sh[8];      // [0]=n_anc, [1]=n_pos_anc, [2]=n_omit, [3]=valid, [4]=lead_neg

        // 1. Load q[r, 32, 128] and w[r, 32]
        const device bfloat* q_row = q + (size_t)r * (32 * 128);
        for (int h = 0; h < 32; h++) {
            q_sh[h][tid] = static_cast<float>(q_row[h * 128 + tid]);
        }
        if (tid < 32) {
            w_sh[tid] = static_cast<float>(w[r * 32 + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Per-head strength and sign votes for negative heads.
        if (tid < 32) {
            int h = (int)tid;
            float n2 = 0.0f;
            bool ok = isfinite(w_sh[h]);
            for (int d = 0; d < 128; d++) {
                float v = q_sh[h][d];
                ok = ok && isfinite(v);
                n2 = fma(v, v, n2);
            }
            strength_sh[h] = ok ? ( fabs(w_sh[h]) * sqrt(max(n2, 0.0f)) ) : -1.0f;
            int pv = 0;
            for (int s = 0; w_sh[h] < 0.0f && s < S_samp; s++) {
                const device bfloat* ks = k_sample + (size_t)s * 128;
                float dot_s = 0.0f;
                for (int d = 0; d < 128; d++) {
                    dot_s = fma(q_sh[h][d], static_cast<float>(ks[d]), dot_s);
                }
                if (dot_s > 0.0f) pv++;
            }
            votes_sh[h] = pv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Head partition on thread 0 (32 elements -> ~100 cycles)
        if (tid == 0) {
            bool all_ok = (seed_ok[r] != 0);
            int pos_list[32], neg_list[32];
            int n_pos = 0, n_neg = 0;
            float sum_str = 0.0f, sum_abs_w = 0.0f;
            for (int h = 0; h < 32; h++) {
                if (strength_sh[h] < 0.0f) all_ok = false;
                sum_str += max(strength_sh[h], 0.0f);
                sum_abs_w += fabs(w_sh[h]);
                if (w_sh[h] > 0.0f) pos_list[n_pos++] = h;
                else if (w_sh[h] < 0.0f) neg_list[n_neg++] = h;
            }
            if (!all_ok || n_pos == 0) {
                counts_sh[3] = 0;
            } else {
                counts_sh[3] = 1;
                // Sort pos_list descending by strength
                for (int i = 0; i < n_pos; i++) {
                    for (int j = i + 1; j < n_pos; j++) {
                        if (strength_sh[pos_list[j]] > strength_sh[pos_list[i]]) {
                            int tmp = pos_list[i]; pos_list[i] = pos_list[j]; pos_list[j] = tmp;
                        }
                    }
                }
                int n_anc = 0, n_omit = 0;
                if (n_pos <= P_anc) {
                    for (int i = 0; i < n_pos; i++) anc_ids[n_anc++] = pos_list[i];
                    int rem = P_anc - n_pos;
                    if (rem > 0 && n_neg > 0) {
                        float neg_prio[32];
                        for (int i = 0; i < n_neg; i++) {
                            int h = neg_list[i];
                            int mv = min(votes_sh[h], S_samp - votes_sh[h]);
                            neg_prio[i] = strength_sh[h] * ((float)mv + 0.25f);
                        }
                        for (int i = 0; i < n_neg; i++) {
                            for (int j = i + 1; j < n_neg; j++) {
                                if (neg_prio[j] > neg_prio[i]) {
                                    float tp = neg_prio[i]; neg_prio[i] = neg_prio[j]; neg_prio[j] = tp;
                                    int th = neg_list[i]; neg_list[i] = neg_list[j]; neg_list[j] = th;
                                }
                            }
                        }
                        int take = min(rem, n_neg);
                        for (int i = 0; i < take; i++) anc_ids[n_anc++] = neg_list[i];
                    }
                } else {
                    for (int i = 0; i < P_anc; i++) anc_ids[n_anc++] = pos_list[i];
                    for (int i = P_anc; i < n_pos; i++) omit_ids[n_omit++] = pos_list[i];
                }
                // Sort anc_ids ascending
                for (int i = 0; i < n_anc; i++) {
                    for (int j = i + 1; j < n_anc; j++) {
                        if (anc_ids[j] < anc_ids[i]) {
                            int t = anc_ids[i]; anc_ids[i] = anc_ids[j]; anc_ids[j] = t;
                        }
                    }
                }
                int n_pos_anc = 0;
                for (int i = 0; i < n_anc; i++) {
                    if (w_sh[anc_ids[i]] > 0.0f) pos_anc_slots[n_pos_anc++] = i;
                }
                counts_sh[0] = n_anc;
                counts_sh[1] = n_pos_anc;
                counts_sh[2] = n_omit;
                // gamma_sum32 = 36 * 2^-24 = 2.1457672e-6f; eta_bf = 2^-133 = 9.18355e-41f
                scalars[0] = 2.26f * 1e-6f * sum_str;
                scalars[1] = 1e-7f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* q_scr_row = q_scr + ((size_t)r * P) * 128;
        device float* we_row = w_exact + (size_t)r * P_anc;
        device float* wc_row = w_cone + (size_t)r * P_anc;

        // Zero outputs first
        for (int p = 0; p < P; p++) q_scr_row[p * 128 + tid] = static_cast<bfloat>(0.0f);
        if (tid < (uint)P_anc) {
            we_row[tid] = 0.0f;
            wc_row[tid] = 0.0f;
        }
        if (tid == 0) {
            c_scale[r] = 0.0f;
            u_scale[r] = 0.0f;
            g_rho[r] = 0.0f;
            eps_floor[r] = 0.0f;
            admit[r] = (uchar)counts_sh[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (counts_sh[3] == 0) return;

        int n_anc = counts_sh[0];
        int n_pos_anc = counts_sh[1];
        int n_omit = counts_sh[2];

        // Write anchor vectors & exact weights
        for (int a = 0; a < n_anc; a++) {
            int h = anc_ids[a];
            q_scr_row[a * 128 + tid] = static_cast<bfloat>(q_sh[h][tid]);
        }
        if (tid < (uint)n_anc) {
            we_row[tid] = w_sh[anc_ids[tid]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rigorous IEEE constants
        const float u_bf = 0.00390625f;              // 2^-8
        const float gamma_dot = 7.748604e-6f;        // 130 * 2^-24
        const float alpha_pos = 1.0078360f;          // (1 + 2^-8)^2 * (1 + gamma_dot) rounded up
        const float alpha_cone = 1.0117885f;         // alpha_pos / (1 - 2^-8) rounded up
        const float alpha_neg = 0.9883190f;          // (1 - 2^-8)^3 * (1 - gamma_dot) rounded down

        if (n_omit > 0) {
            // Build positive-anchor Gram matrix G_A[n_pos_anc, n_pos_anc] cooperatively (tid = d = 0..127!)
            for (int i = 0; i < n_pos_anc; i++) {
                int hi = anc_ids[pos_anc_slots[i]];
                float qi = q_sh[hi][tid];
                for (int j = i; j < n_pos_anc; j++) {
                    int hj = anc_ids[pos_anc_slots[j]];
                    float prod = qi * q_sh[hj][tid];
                    float s_sg = simd_sum(prod);
                    if ((tid & 31) == 0) sg_red[sg] = s_sg;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) {
                        float tot = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
                        G_A[i][j] = tot;
                        G_A[j][i] = tot;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            int n_store = min(n_omit, 16);
            for (int m = 0; m < n_omit; m++) {
                int h = omit_ids[m];
                float qh_d = q_sh[h][tid];
                for (int j = 0; j < n_pos_anc; j++) {
                    int hj = anc_ids[pos_anc_slots[j]];
                    float s_sg = simd_sum(qh_d * q_sh[hj][tid]);
                    if ((tid & 31) == 0) sg_red[sg] = s_sg;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) rhs_sh[j] = sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid == 0) {
                    for (int j = 0; j < n_pos_anc; j++) beta_sh[j] = 0.0f;
                    for (int it = 0; it < 6; it++) {
                        for (int j = 0; j < n_pos_anc; j++) {
                            float dot_gb = 0.0f;
                            for (int k_i = 0; k_i < n_pos_anc; k_i++) {
                                if (k_i != j) dot_gb = fma(G_A[j][k_i], beta_sh[k_i], dot_gb);
                            }
                            float denom = max(G_A[j][j], 1e-27f);
                            beta_sh[j] = max(0.0f, (rhs_sh[j] - dot_gb) / denom);
                        }
                    }
                    float wh = w_sh[h];
                    for (int j = 0; j < n_pos_anc; j++) {
                        if (beta_sh[j] > 0.0f) {
                            int sl = pos_anc_slots[j];
                            wc_row[sl] = (wc_row[sl] + alpha_cone * wh * beta_sh[j]) * 1.000002f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Coordinate d = tid of residual v_m = alpha_pos * w_h * (q_h - sum_j beta_j * A_j)
                float proj_d = 0.0f;
                for (int j = 0; j < n_pos_anc; j++) {
                    proj_d = fma(beta_sh[j], q_sh[anc_ids[pos_anc_slots[j]]][tid], proj_d);
                }
                float v_d = alpha_pos * w_sh[h] * (qh_d - proj_d);
                if (m < 16) {
                    V_sh[m][tid] = v_d;
                } else {
                    // Fallback L2 norm addition if > 16 omitted heads
                    float s_sg = simd_sum(v_d * v_d);
                    if ((tid & 31) == 0) sg_red[sg] = s_sg;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) scalars[0] += 0.5001f * sqrt(max(sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3], 0.0f));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Slot P - 2: Linear center vector c_exact[d] = 0.5 * sum_{m < n_store} V_sh[m][d]
            float ce_d = 0.0f;
            for (int m = 0; m < n_store; m++) ce_d += V_sh[m][tid];
            ce_d *= 0.5f;

            float amax_sg = simd_max(fabs(ce_d));
            if ((tid & 31) == 0) sg_red[sg] = amax_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float vmax = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));
                scalars[2] = (vmax > 1e-30f) ? exp2(floor(log2(vmax))) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sc_c = scalars[2];
            if (sc_c > 0.0f) {
                bfloat bq = static_cast<bfloat>(ce_d / sc_c);
                q_scr_row[(P - 2) * 128 + tid] = bq;
                float vq_d = sc_c * static_cast<float>(bq);
                float diff_d = vq_d - ce_d;
                float err_sg = simd_sum(diff_d * diff_d);
                float mag_sg = simd_sum(vq_d * vq_d);
                if ((tid & 31) == 0) sg_pair[sg] = float2(err_sg, mag_sg);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float2 totals = sg_pair[0] + sg_pair[1] + sg_pair[2] + sg_pair[3];
                    float err_tot = sqrt(max(totals.x, 0.0f));
                    float mag_tot = sqrt(max(totals.y, 0.0f));
                    c_scale[r] = sc_c;
                    scalars[0] += err_tot * 1.002f + (u_bf + gamma_dot) * mag_tot * 1.002f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // 128-Thread Exact Hypercube Maximum over first m_cube = min(n_store, 8) omitted residuals!
            int m_cube = min(n_store, 8);
            uint n_pat = 1u << (uint)(m_cube - 1);
            float my_norm = 0.0f;
            if (tid < n_pat) {
                uint mask = (tid << 1) | 1u;
                float n2 = 0.0f;
                for (int d = 0; d < 128; d++) {
                    float acc_d = 0.0f;
                    for (int m = 0; m < m_cube; m++) {
                        float sgn = ((mask >> m) & 1u) ? 1.0f : -1.0f;
                        acc_d += sgn * V_sh[m][d];
                    }
                    n2 = fma(acc_d, acc_d, n2);
                }
                my_norm = 0.5f * sqrt(max(n2, 0.0f));
            }
            float hmax_sg = simd_max(my_norm);
            if ((tid & 31) == 0) sg_red[sg] = hmax_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                scalars[0] += max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3])) * 1.0002f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Any extra residuals 8 .. n_store - 1 add 0.5 * ||V_sh[m]||_2
            for (int m = 8; m < n_store; m++) {
                float vd = V_sh[m][tid];
                float s_sg = simd_sum(vd * vd);
                if ((tid & 31) == 0) sg_red[sg] = s_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) scalars[0] += 0.5002f * sqrt(max(sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3], 0.0f));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Negative support vector(s): unchosen negative heads with votes >= S_samp / 2 (or S_samp / 3 when 2 slots!)
        uint chosen_bits = 0u;
        for (int a = 0; a < n_anc; a++) chosen_bits |= (1u << (uint)anc_ids[a]);

        if (n_omit > 0) {
            // 1 negative support slot (P - 1)
            float u_d = 0.0f;
            int thresh_v = S_samp >> 1;
            for (int h = 0; h < 32; h++) {
                if (w_sh[h] < 0.0f && !(chosen_bits & (1u << (uint)h)) && votes_sh[h] >= thresh_v) {
                    u_d = fma(fabs(w_sh[h]), q_sh[h][tid], u_d);
                }
            }
            float amax_sg = simd_max(fabs(u_d));
            if ((tid & 31) == 0) sg_red[sg] = amax_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float vmax = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));
                scalars[2] = (vmax > 1e-30f) ? exp2(floor(log2(vmax))) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float su = scalars[2];
            if (su > 0.0f) {
                bfloat bq = static_cast<bfloat>(u_d / su);
                q_scr_row[(P - 1) * 128 + tid] = bq;
                float diff_d = su * static_cast<float>(bq) - u_d;
                float err_sg = simd_sum(diff_d * diff_d);
                if ((tid & 31) == 0) sg_red[sg] = err_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float err_tot = sqrt(max(sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3], 0.0f));
                    u_scale[r] = alpha_neg * su * 0.999998f;
                    scalars[0] += err_tot * 1.002f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            // 2 negative support slots (P - 1 and P - 2)! Cluster by alignment with strongest support head!
            int thresh_v = S_samp / 3;
            if (tid == 0) {
                int lead = -1;
                float best_s = -1.0f;
                for (int h = 0; h < 32; h++) {
                    if (w_sh[h] < 0.0f && !(chosen_bits & (1u << (uint)h)) && votes_sh[h] >= thresh_v) {
                        if (strength_sh[h] > best_s) { best_s = strength_sh[h]; lead = h; }
                    }
                }
                counts_sh[4] = lead;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int lead = counts_sh[4];
            if (lead >= 0) {
                // Compute dot with lead for each head in tid < 32
                threadgroup uint grp2_mask_sh[1];
                if (tid == 0) grp2_mask_sh[0] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 32) {
                    int h = (int)tid;
                    if (w_sh[h] < 0.0f && !(chosen_bits & (1u << (uint)h)) && votes_sh[h] >= thresh_v) {
                        float dl = 0.0f;
                        for (int d = 0; d < 128; d++) dl = fma(q_sh[h][d], q_sh[lead][d], dl);
                        if (dl < 0.0f) {
                            atomic_fetch_or_explicit((threadgroup atomic_uint*)grp2_mask_sh, (1u << (uint)h), memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint grp2_bits = grp2_mask_sh[0];

                for (int pass = 0; pass < 2; pass++) {
                    float u_d = 0.0f;
                    for (int h = 0; h < 32; h++) {
                        if (w_sh[h] < 0.0f && !(chosen_bits & (1u << (uint)h)) && votes_sh[h] >= thresh_v) {
                            bool in_g2 = (grp2_bits & (1u << (uint)h)) != 0;
                            if ((pass == 0 && !in_g2) || (pass == 1 && in_g2)) {
                                u_d = fma(fabs(w_sh[h]), q_sh[h][tid], u_d);
                            }
                        }
                    }
                    float amax_sg = simd_max(fabs(u_d));
                    if ((tid & 31) == 0) sg_red[sg] = amax_sg;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) {
                        float vmax = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));
                        scalars[2] = (vmax > 1e-30f) ? exp2(floor(log2(vmax))) : 0.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float su = scalars[2];
                    if (su > 0.0f) {
                        int slot = (pass == 0) ? (P - 1) : (P - 2);
                        bfloat bq = static_cast<bfloat>(u_d / su);
                        q_scr_row[slot * 128 + tid] = bq;
                        float diff_d = su * static_cast<float>(bq) - u_d;
                        float err_sg = simd_sum(diff_d * diff_d);
                        if ((tid & 31) == 0) sg_red[sg] = err_sg;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid == 0) {
                            float err_tot = sqrt(max(sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3], 0.0f));
                            float sc_dn = alpha_neg * su * 0.999998f;
                            if (pass == 0) u_scale[r] = sc_dn;
                            else c_scale[r] = -sc_dn; // negative signals 2nd ReLU negative support!
                            scalars[0] += err_tot * 1.002f;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        if (tid == 0) {
            g_rho[r] = scalars[0] * 1.0005f + 1e-7f;
            eps_floor[r] = scalars[1] * 1.01f;
        }
    """
    return mx.fast.metal_kernel(
        name="flash_plan_dosa_bf16",
        input_names=["q", "w", "k_sample", "seed_ok"],
        output_names=["q_scr", "w_exact", "w_cone", "c_scale", "u_scale", "g_rho", "eps_floor", "admit"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _screen_compact_kernel():
    """Fused Certified Screen Reduction + Non-HOT Survivor Key Compaction on SLC-sized key slabs."""
    src = """
        uint t_local = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        int KT = dots_shape[2];
        if ((int)t_local >= KT) return;

        int t_global = t0_param[0] + (int)t_local;
        int vis = visible[r];
        if (t_global >= vis) return;
        if (is_hot[t_global] != 0) return;

        if (admit[r] == 0) {
            if (t_local == 0) overflow[r] = 1;
            return;
        }

        int P = dots_shape[1];
        int P_anc = P - 2;
        const device bfloat* d_ptr = dots + ((size_t)r * P) * KT + t_local;
        const device float* we_ptr = w_exact + (size_t)r * P_anc;
        const device float* wc_ptr = w_cone + (size_t)r * P_anc;

        float acc = eps_floor[r] + g_rho[r] * k_rho[t_global];
        for (int p = 0; p < P_anc; p++) {
            float d = static_cast<float>(d_ptr[(size_t)p * KT]);
            float dp = max(d, 0.0f);
            float exact_t = static_cast<float>(static_cast<bfloat>(dp * we_ptr[p]));
            acc += exact_t + dp * wc_ptr[p];
        }
        float d_c = static_cast<float>(d_ptr[(size_t)(P - 2) * KT]);
        float c_sc = c_scale[r];
        if (c_sc >= 0.0f) acc += c_sc * d_c;
        else acc += c_sc * max(d_c, 0.0f);

        float d_u = static_cast<float>(d_ptr[(size_t)(P - 1) * KT]);
        acc -= u_scale[r] * max(d_u, 0.0f);

        // Upward guard (24 FP32 ops * 2^-23) so screen accumulation order never under-approximates
        acc += fabs(acc) * 3e-6f + 1e-7f;

        if (!(acc < tau_pre[r])) {
            int Cap = surv_ids_shape[1];
            uint pos = atomic_fetch_add_explicit((device atomic_uint*)&counts[r], 1u, memory_order_relaxed);
            if ((int)pos < Cap) {
                surv_ids[(size_t)r * Cap + pos] = t_global;
            } else {
                overflow[r] = 1;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="flash_screen_compact_bf16",
        input_names=[
            "dots", "w_exact", "w_cone", "c_scale", "u_scale", "g_rho", "eps_floor",
            "admit", "tau_pre", "k_rho", "is_hot", "visible", "t0_param",
            "surv_ids_in", "counts_in", "overflow_in",
        ],
        output_names=["surv_ids", "counts", "overflow"],
        header=_METAL_HEADER,
        source=src.replace("surv_ids[", "surv_ids_out[").replace("counts[", "counts_out[").replace("overflow[", "overflow_out["),
    )


@lru_cache(maxsize=None)
def _screen_compact_inplace_kernel():
    """Single-slab or multi-slab screen compaction writing into per-slab compact buffers or full key range."""
    # Even cleaner in MLX (where buffers are functional immutable arrays): run ONE kernel over [0, T_slab)
    # OR accumulate per-slab bitmask `keep_bits [R, ceil(T_slab / 32)] uint32` (`256 * 2048 * 4B = 2 MB`!)
    # and compact `keep_bits` ONCE in 0.2 ms in strictly ascending key order!!
    # WAIT A SECOND! Bitmask `keep_bits` across slabs has THREE HUGE ADVANTAGES over atomic global append:
    #   1. ZERO atomic contention across 65,536 keys (1 warp = 32 keys = 1 `simd_ballot` uint32 store!!)!
    #   2. Surviving keys are compacted in STRICTLY ASCENDING key order `0 <= id_0 < id_1 < ...`,
    #      guaranteeing 100% coalesced key gathers AND monotone ascending tie-breaking!!
    #   3. Zero functional array-copy overhead across slabs in MLX!!
    src = """
        uint word_idx = thread_position_in_grid.x; // 1 word = 32 keys!
        uint r = thread_position_in_grid.y;
        int KT = dots_shape[2];
        int n_words = (KT + 31) >> 5;
        if ((int)word_idx >= n_words) return;

        int t_base_local = (int)word_idx * 32;
        int t_base_global = t0_param[0] + t_base_local;
        int vis = visible[r];
        if (t_base_global >= vis) {
            out_words[(size_t)r * n_words + word_idx] = 0u;
            return;
        }
        if (admit[r] == 0) {
            out_words[(size_t)r * n_words + word_idx] = 0xFFFFFFFFu;
            return;
        }

        int P = dots_shape[1];
        int P_anc = P - 2;
        const device float* we_ptr = w_exact + (size_t)r * P_anc;
        const device float* wc_ptr = w_cone + (size_t)r * P_anc;
        float c_sc = c_scale[r];
        float u_sc = u_scale[r];
        float gr = g_rho[r];
        float ef = eps_floor[r];
        float tp = tau_pre[r];

        uint mask = 0u;
        int lim = min(32, min(KT - t_base_local, vis - t_base_global));
        for (int b = 0; b < lim; b++) {
            int tl = t_base_local + b;
            int tg = t_base_global + b;
            if (is_hot[tg] != 0) continue;

            const device bfloat* d_ptr = dots + ((size_t)r * P) * KT + tl;
            float acc = ef + gr * k_rho[tg];
            for (int p = 0; p < P_anc; p++) {
                float d = static_cast<float>(d_ptr[(size_t)p * KT]);
                float dp = max(d, 0.0f);
                float exact_t = static_cast<float>(static_cast<bfloat>(dp * we_ptr[p]));
                acc += exact_t + dp * wc_ptr[p];
            }
            float d_c = static_cast<float>(d_ptr[(size_t)(P - 2) * KT]);
            if (c_sc >= 0.0f) acc += c_sc * d_c;
            else acc += c_sc * max(d_c, 0.0f);

            float d_u = static_cast<float>(d_ptr[(size_t)(P - 1) * KT]);
            acc -= u_sc * max(d_u, 0.0f);
            acc += fabs(acc) * 3e-6f + 1e-7f;

            if (!(acc < tp)) mask |= (1u << (uint)b);
        }
        out_words[(size_t)r * n_words + word_idx] = mask;
    """
    return mx.fast.metal_kernel(
        name="flash_screen_bitmask_bf16",
        input_names=[
            "dots", "w_exact", "w_cone", "c_scale", "u_scale", "g_rho", "eps_floor",
            "admit", "tau_pre", "k_rho", "is_hot", "visible", "t0_param",
        ],
        output_names=["out_words"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _screen_bitmask_simd_kernel():
    """Coalesced 1-thread-per-key `simd_ballot` screen bitmask kernel!
    32 lanes in a simdgroup read 32 contiguous BF16 dots across `tl`, evaluate U(r, tg) in parallel,
    and write 1 uint32 keep word per simdgroup via `simd_ballot` (`32x` better memory coalescing!)."""
    src = """
        uint tl = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        uint lane = tl & 31u;
        uint word_idx = tl >> 5;
        int KT = dots_shape[2];
        int n_words = (KT + 31) >> 5;
        if ((int)word_idx >= n_words) return;

        int tg = t0_param[0] + (int)tl;
        int vis = visible[r];
        bool keep = false;

        if ((int)tl < KT && tg < vis) {
            if (admit[r] == 0) {
                keep = (is_hot[tg] == 0);
            } else if (is_hot[tg] == 0) {
                int P = dots_shape[1];
                int P_anc = P - 2;
                const device bfloat* d_ptr = dots + ((size_t)r * P) * KT + tl;
                const device float* we_ptr = w_exact + (size_t)r * P_anc;
                const device float* wc_ptr = w_cone + (size_t)r * P_anc;

                float acc = eps_floor[r] + g_rho[r] * k_rho[tg];
                for (int p = 0; p < P_anc; p++) {
                    float d = static_cast<float>(d_ptr[(size_t)p * KT]);
                    float dp = max(d, 0.0f);
                    float exact_t = static_cast<float>(static_cast<bfloat>(dp * we_ptr[p]));
                    acc += exact_t + dp * wc_ptr[p];
                }
                float d_c = static_cast<float>(d_ptr[(size_t)(P - 2) * KT]);
                float c_sc = c_scale[r];
                if (c_sc >= 0.0f) acc += c_sc * d_c;
                else acc += c_sc * max(d_c, 0.0f);

                float d_u = static_cast<float>(d_ptr[(size_t)(P - 1) * KT]);
                acc -= u_scale[r] * max(d_u, 0.0f);
                acc += fabs(acc) * 3e-6f + 1e-7f;

                keep = !(acc < tau_pre[r]);
            }
        }
        simd_vote vote = simd_ballot(keep);
        if (lane == 0) {
            uint mask = static_cast<uint>(simd_vote::vote_t(vote) & 0xFFFFFFFFu);
            out_words[(size_t)r * n_words + word_idx] = mask;
        }
    """
    return mx.fast.metal_kernel(
        name="flash_screen_ballot_bf16",
        input_names=[
            "dots", "w_exact", "w_cone", "c_scale", "u_scale", "g_rho", "eps_floor",
            "admit", "tau_pre", "k_rho", "is_hot", "visible", "t0_param",
        ],
        output_names=["out_words"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _tile_counts_kernel():
    """One SIMD group counts 4096 screened keys; tail words are masked."""
    return mx.fast.metal_kernel(
        name="flash_tile_counts", input_names=["words"], output_names=["counts"],
        source="""
            uint r = threadgroup_position_in_grid.y;
            uint tile = threadgroup_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x;
            uint nw = words_shape[1];
            uint n = 0;
            for (uint j = tile * 128 + lane; j < min(nw, (tile + 1) * 128); j += 32)
                n += popcount(words[r * nw + j]);
            n = simd_sum(n);
            if (lane == 0) counts[r * ((nw + 127) / 128) + tile] = n;
        """)


def _tile_counts(words):
    rows, nw = words.shape
    tiles = (nw + 127) // 128
    return _tile_counts_kernel()(
        inputs=[words], grid=(tiles * 32, rows, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, tiles)], output_dtypes=[mx.int32])[0]


@lru_cache(maxsize=None)
def _compact_bitmask_kernel():
    """Compact `keep_words [R, NW]` uint32 bitmasks into sorted ascending `surv_ids [R, Cap]` + `counts [R]` + `overflow [R]`!"""
    src = """
        uint r = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;
        int NW = keep_words_shape[1];
        int Cap = cap_dummy[0];

        if (admit[r] == 0) {
            if (tid == 0) {
                counts[r] = 0;
                overflow[r] = 1;
            }
            return;
        }

        const device uint* row = keep_words + (size_t)r * NW;
        threadgroup uint sg_sum[4];
        threadgroup uint base_cursor[1];
        threadgroup uint word_offs[128];

        if (tid == 0) base_cursor[0] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int w0 = 0; w0 < NW; w0 += 128) {
            int wi = w0 + (int)tid;
            uint mask = (wi < NW) ? row[wi] : 0u;
            uint c = popcount(mask);

            uint p_in_sg = simd_prefix_exclusive_sum(c);
            if ((tid & 31) == 31) sg_sum[sg] = p_in_sg + c;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_off = 0u;
            for (uint s = 0; s < sg; s++) sg_off += sg_sum[s];
            uint tot_tile = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3];
            uint my_off = base_cursor[0] + sg_off + p_in_sg;

            if (c > 0u) {
                if ((int)(my_off + c) <= Cap) {
                    uint pos = my_off;
                    int key_base = wi * 32;
                    while (mask != 0u) {
                        uint b = ctz(mask);
                        surv_ids[(size_t)r * Cap + pos++] = key_base + (int)b;
                        mask &= (mask - 1u);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) base_cursor[0] += tot_tile;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0) {
            uint tot = base_cursor[0];
            if ((int)tot > Cap) {
                counts[r] = Cap;
                overflow[r] = 1;
            } else {
                counts[r] = (int)tot;
                overflow[r] = 0;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="flash_compact_bitmask",
        input_names=["keep_words", "admit", "cap_dummy"],
        output_names=["surv_ids", "counts", "overflow"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _compact_refine_kernel(fused=True):
    """Expand each ballot tile in local memory and score it before writing IDs."""
    src = """
        uint tile = threadgroup_position_in_grid.x;
        uint r = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5;
        uint lane = tid & 31;
        if (overflow[r]) return;
        #if FUSED
        uint t = r * ends_shape[1] + tile;
        int base = tile ? ends[t - 1] : 0;
        int cnt = ends[t] - base;
        if (!cnt) return;
        int Cap = pitch[0];
        uint wi = tile * 128 + tid;
        uint mask = wi < uint(words_shape[1]) ? words[r * words_shape[1] + wi] : 0;
        uint n = popcount(mask);
        uint offset = simd_prefix_exclusive_sum(n);
        threadgroup uint sizes[4];
        threadgroup ushort local_ids[4096];
        if (lane == 31) sizes[sg] = offset + n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < sg; ++i) offset += sizes[i];
        while (mask) {
            local_ids[offset++] = ushort(tid * 32 + ctz(mask));
            mask &= mask - 1;
        }

        #else
        int Cap = key_ids_shape[1];
        int base = tile * 256;
        int cnt = min(256, counts[r] - base);
        if (cnt <= 0) return;
        #endif

        threadgroup bfloat q_sh[32 * 128];
        threadgroup float w_sh[32];
        threadgroup bfloat k_tile[4][8 * 128];
        threadgroup float dots_sh[4][32 * 8];

        const device bfloat* q_row = q + (size_t)r * (32 * 128);
        for (uint i = tid * 8; i < 32 * 128; i += 128 * 8) {
            *reinterpret_cast<threadgroup uint4*>(q_sh + i) = *reinterpret_cast<const device uint4*>(q_row + i);
        }
        if (tid < 32) {
            w_sh[tid] = static_cast<float>(w[r * 32 + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int T = k_shape[0];
        int vis = visible[r];

        #if FUSED
        for (int slot0 = int(sg * 8); slot0 < cnt; slot0 += 32) {
        #else
        for (int slot0 = int(sg * 64); slot0 < min(cnt, int(sg * 64 + 64)); slot0 += 8) {
        #endif
            int kid_lane = -1;
            if (lane < 8 && (slot0 + (int)lane) < cnt) {
                #if FUSED
                kid_lane = int(tile * 4096 + local_ids[slot0 + lane]);
                ids[(size_t)r * Cap + base + slot0 + lane] = kid_lane;
                #else
                kid_lane = key_ids[(size_t)r * Cap + base + slot0 + lane];
                #endif
            }
            for (uint g = 0; g < 4; g++) {
                uint idx_u4 = lane + g * 32;
                uint key_sub = idx_u4 >> 4;
                uint col_u4 = idx_u4 & 15;
                int kid = simd_shuffle(kid_lane, (ushort)key_sub);
                threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(k_tile[sg] + key_sub * 128 + col_u4 * 8);
                if (kid >= 0 && kid < T) {
                    *dst = *reinterpret_cast<const device uint4*>(k + (size_t)kid * 128 + col_u4 * 8);
                } else {
                    *dst = uint4(0u);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
            for (int d = 0; d < 128; d += 8) {
                simdgroup_bfloat8x8 a0, a1, a2, a3, b_mat;
                simdgroup_load(a0, q_sh + 0 * 128 + d, 128);
                simdgroup_load(a1, q_sh + 8 * 128 + d, 128);
                simdgroup_load(a2, q_sh + 16 * 128 + d, 128);
                simdgroup_load(a3, q_sh + 24 * 128 + d, 128);
                simdgroup_load(b_mat, k_tile[sg] + d, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
                simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
                simdgroup_multiply_accumulate(acc2, a2, b_mat, acc2);
                simdgroup_multiply_accumulate(acc3, a3, b_mat, acc3);
            }
            simdgroup_store(acc0, dots_sh[sg] + 0 * 8, 8);
            simdgroup_store(acc1, dots_sh[sg] + 8 * 8, 8);
            simdgroup_store(acc2, dots_sh[sg] + 16 * 8, 8);
            simdgroup_store(acc3, dots_sh[sg] + 24 * 8, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < 8 && (slot0 + (int)lane) < cnt) {
                if (kid_lane < 0 || kid_lane >= vis || kid_lane >= T) {
                    out[(size_t)r * Cap + base + slot0 + lane] = as_type<bfloat>((ushort)0xFF80);
                } else {
                    float s = 0.0f;
                    for (int h = 0; h < 32; h++) {
                        float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][h * 8 + lane]));
                        s += static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h]));
                    }
                    out[(size_t)r * Cap + base + slot0 + lane] = static_cast<bfloat>(s);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    """
    return mx.fast.metal_kernel(
        name="flash_compact_refine_bf16" if fused else "flash_score_keys_at_bf16",
        input_names=["q", "w", "k"] + (
            ["words", "ends", "overflow", "visible", "pitch"] if fused
            else ["key_ids", "counts", "overflow", "visible"]),
        output_names=["out", "ids"] if fused else ["out"],
        header=_METAL_HEADER + f"\n#define FUSED {int(fused)}\n",
        source=src,
    )


@lru_cache(maxsize=None)
def _merge_hot_and_surv_topk_kernel():
    """Exact merge Top-K over (sorted `hot_keys [S]` + sorted `surv_ids [R, Cap]` up to `counts[r]`),
    breaking ties strictly by earlier global key ID and emitting sorted ascending `int32 [R, K]`!"""
    src = """
        uint r = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;
        int S = hot_scores_shape[1];
        int Cap = surv_scores_shape[1];
        int cnt = counts[r];
        int vis = visible[r];
        int K = K_param[0];

        if (overflow[r] != 0) {
            for (int i = (int)tid; i < K; i += 128) out[(size_t)r * K + i] = -1;
            return;
        }

        threadgroup uint whist[4][256];
        threadgroup uint hist[256];
        threadgroup uint sc[8];
        threadgroup uint sg_counts[4];

        for (uint i = tid; i < 256; i += 128) {
            whist[0][i] = 0u; whist[1][i] = 0u; whist[2][i] = 0u; whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device ushort* h_row = reinterpret_cast<const device ushort*>(hot_scores) + (size_t)r * S;
        const device ushort* s_row = reinterpret_cast<const device ushort*>(surv_scores) + (size_t)r * Cap;

        // Pass 1: high-byte histogram over valid HOT + valid survivors
        for (int j = (int)tid; j < S; j += 128) {
            int gid = hot_keys[j];
            if (gid >= 0 && gid < vis) {
                ushort mk = bf16_to_monotone_key(h_row[j]);
                if (mk > 0x007F) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][mk >> 8], 1u, memory_order_relaxed);
                }
            }
        }
        for (int j = (int)tid; j < cnt; j += 128) {
            int gid = surv_ids[(size_t)r * Cap + j];
            if (gid >= 0 && gid < vis) {
                ushort mk = bf16_to_monotone_key(s_row[j]);
                if (mk > 0x007F) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][mk >> 8], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 256; i += 128) {
            hist[i] = whist[0][i] + whist[1][i] + whist[2][i] + whist[3][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint tot_finite = 0;
            for (int h = 0; h < 256; h++) tot_finite += hist[h];
            uint k_eff = min((uint)K, tot_finite);
            sc[6] = k_eff;
            uint cum = 0, hi_star = 0;
            if (k_eff > 0) {
                for (int h = 255; h >= 0; h--) {
                    uint c = hist[h];
                    if (cum + c >= k_eff) { hi_star = (uint)h; break; }
                    cum += c;
                }
            }
            sc[0] = hi_star;
            sc[1] = cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_eff = sc[6];
        if (k_eff == 0u) {
            for (int i = (int)tid; i < K; i += 128) out[(size_t)r * K + i] = -1;
            return;
        }

        uint hi_star = sc[0], gt_hi = sc[1];
        for (uint i = tid; i < 256; i += 128) {
            whist[0][i] = 0u; whist[1][i] = 0u; whist[2][i] = 0u; whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = (int)tid; j < S; j += 128) {
            int gid = hot_keys[j];
            if (gid >= 0 && gid < vis) {
                ushort mk = bf16_to_monotone_key(h_row[j]);
                if (mk > 0x007F && (uint)(mk >> 8) == hi_star) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][mk & 0xFF], 1u, memory_order_relaxed);
                }
            }
        }
        for (int j = (int)tid; j < cnt; j += 128) {
            int gid = surv_ids[(size_t)r * Cap + j];
            if (gid >= 0 && gid < vis) {
                ushort mk = bf16_to_monotone_key(s_row[j]);
                if (mk > 0x007F && (uint)(mk >> 8) == hi_star) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][mk & 0xFF], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 256; i += 128) {
            hist[i] = whist[0][i] + whist[1][i] + whist[2][i] + whist[3][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint cum = gt_hi, lo_star = 0;
            for (int l = 255; l >= 0; l--) {
                uint c = hist[l];
                if (cum + c >= k_eff) { lo_star = (uint)l; break; }
                cum += c;
            }
            sc[2] = (hi_star << 8) | lo_star;
            sc[3] = cum; // strictly > key_star
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Both streams are disjoint and sorted. Each needs at most the
        // global tie budget; the final merge resolves cross-stream ties.
        threadgroup int cand_h[512];
        threadgroup uchar kind_h[512];
        threadgroup int cand_s[512];
        threadgroup uchar kind_s[512];

        ushort key_star = (ushort)sc[2];
        uint tie_need = k_eff - sc[3];

        uint lengths[2];
        for (uint stream = 0; stream < 2; ++stream) {
            uint used = 0, ties = tie_need;
            int length = stream ? cnt : S;
            for (int base = 0; base < length; base += 128) {
                int j = base + (int)tid;
                int gid = -1;
                uint flag = 0;
                if (j < length) {
                    gid = stream ? surv_ids[(size_t)r * Cap + j] : hot_keys[j];
                    if (gid >= 0 && gid < vis) {
                        ushort mk = bf16_to_monotone_key(stream ? s_row[j] : h_row[j]);
                        if (mk > 0x007F)
                            flag = mk > key_star ? 1u : mk == key_star ? 65536u : 0u;
                    }
                }
                int dest = ordered_slot(flag, tid, sg_counts, used, ties);
                if (dest >= 0) {
                    uchar kind = flag == 1u ? 2 : 1;
                    if (stream) { cand_s[dest] = gid; kind_s[dest] = kind; }
                    else { cand_h[dest] = gid; kind_h[dest] = kind; }
                }
                if (used >= k_eff) break;
            }
            lengths[stream] = used;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint nh = lengths[0], ns = lengths[1];
            uint ih = 0, is_i = 0, pos = 0, rem_tie = tie_need;
            while ((ih < nh || is_i < ns) && pos < k_eff) {
                bool take_h;
                if (ih >= nh) take_h = false;
                else if (is_i >= ns) take_h = true;
                else take_h = (cand_h[ih] <= cand_s[is_i]);

                int gid = take_h ? cand_h[ih] : cand_s[is_i];
                uchar kd = take_h ? kind_h[ih] : kind_s[is_i];
                if (take_h) ih++; else is_i++;

                if (kd == 2) {
                    out[(size_t)r * K + pos++] = gid;
                } else if (kd == 1 && rem_tie > 0u) {
                    out[(size_t)r * K + pos++] = gid;
                    rem_tie--;
                }
            }
            sc[0] = pos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int written = (int)sc[0];
        if (written < K) {
            for (int i = written + (int)tid; i < K; i += 128) out[(size_t)r * K + i] = -1;
        }
    """
    return mx.fast.metal_kernel(
        name="flash_merge_hot_surv_topk",
        input_names=["hot_scores", "hot_keys", "surv_scores", "surv_ids", "counts", "overflow", "visible", "K_param"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _vote_hot_keys_kernel():
    """GPU Vote-Carried HOT Seed Selector: counts votes from anchor/previous queries' Top-K IDs,
    pins `sink` (first 128) and `recent` (last 896 of common prefix), and marks top `S_hot` keys!"""
    src = """
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;
        int common_vis = params[0];
        int S_hot = params[1];
        int sink_n = params[2];
        int rec_n = params[3];
        int n_votes = top_ids_shape[0] * top_ids_shape[1];

        // 1. Zero votes[0..common_vis-1]
        int total_keys = T_dummy_shape[0];
        for (int i = (int)tid; i < common_vis; i += 128) {
            votes[i] = 0u;
            is_hot[i] = (uchar)0;
        }
        for (int i = common_vis + (int)tid; i < total_keys; i += 128) {
            is_hot[i] = (uchar)0;
        }
        threadgroup_barrier(mem_flags::mem_device);

        // 2. Pin sinks (priority 10000) and recent window (priority 10000)
        int s_lim = min(sink_n, common_vis);
        for (int i = (int)tid; i < s_lim; i += 128) votes[i] = 10000u;
        int r_start = max(0, common_vis - rec_n);
        for (int i = r_start + (int)tid; i < common_vis; i += 128) votes[i] = 10000u;
        threadgroup_barrier(mem_flags::mem_device);

        // 3. Accumulate votes from anchor/previous-slab Top-K IDs
        for (int i = (int)tid; i < n_votes; i += 128) {
            int kid = top_ids[i];
            if (kid >= 0 && kid < common_vis) {
                atomic_fetch_add_explicit((device atomic_uint*)&votes[kid], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        // 4. Bucket histogram over vote counts (0..63, and >= 64 pinned!)
        threadgroup uint whist[4][65];
        threadgroup uint hist[65];
        threadgroup uint sc[4];
        for (uint i = tid; i < 65; i += 128) {
            whist[0][i] = 0u; whist[1][i] = 0u; whist[2][i] = 0u; whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = (int)tid; i < common_vis; i += 128) {
            uint b = min(votes[i], 64u);
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][b], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 65) {
            hist[tid] = whist[0][tid] + whist[1][tid] + whist[2][tid] + whist[3][tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint cum = 0, v_star = 0;
            for (int b = 64; b >= 0; b--) {
                uint c = hist[b];
                if (cum + c >= (uint)S_hot) { v_star = (uint)b; break; }
                cum += c;
            }
            sc[0] = v_star;
            sc[1] = (uint)S_hot - cum; // ties needed
            sc[2] = 0u;                // write cursor
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint v_star = sc[0];
        threadgroup uchar take[128];
        for (int base = 0; base < common_vis; base += 128) {
            int i = base + (int)tid;
            uchar st = 0;
            if (i < common_vis) {
                uint v = votes[i];
                uint b = min(v, 64u);
                if (b > v_star) st = 2;
                else if (b == v_star) st = 1;
            }
            take[tid] = st;
            bool any_sg = simd_any(st != 0);
            if ((tid & 31) == 0) whist[0][sg] = any_sg ? 1u : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (whist[0][0] | whist[0][1] | whist[0][2] | whist[0][3]) {
                if (tid == 0) {
                    uint pos = sc[2], trem = sc[1];
                    for (int t = 0; t < 128; t++) {
                        uchar s_t = take[t];
                        if (s_t == 2 && pos < (uint)S_hot) {
                            int kid = base + t;
                            hot_keys[pos++] = kid;
                            is_hot[kid] = (uchar)1;
                        } else if (s_t == 1 && trem > 0u && pos < (uint)S_hot) {
                            int kid = base + t;
                            hot_keys[pos++] = kid;
                            is_hot[kid] = (uchar)1;
                            trem--;
                        }
                    }
                    sc[2] = pos; sc[1] = trem;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sc[2] >= (uint)S_hot) break;
        }
        int written = (int)sc[2];
        for (int i = written + (int)tid; i < S_hot; i += 128) hot_keys[i] = -1;
    """
    return mx.fast.metal_kernel(
        name="flash_vote_hot_keys",
        input_names=["top_ids", "params", "T_dummy"],
        output_names=["hot_keys", "is_hot", "votes"],
        header=_METAL_HEADER,
        source=src,
    )


def _parallel_hot_keys(vote_ids, visible, hot_count, total_keys, sink=128, recent=896):
    """Choose the same saturated vote buckets and break ties by lower key ID."""
    ids = vote_ids.reshape(-1)
    valid = (ids >= 0) & (ids < visible)
    counts = mx.zeros((visible,), mx.int32).at[mx.where(valid, ids, 0)].add(valid.astype(mx.int32))
    keys = mx.arange(visible, dtype=mx.int32)
    pinned = (keys < sink) | (keys >= visible - recent)
    votes = mx.where(pinned, 64, mx.minimum(counts, 64))
    # A single vote outranks any ID difference. The dispatcher bounds the
    # span so these composite priorities fit in a signed 32-bit integer.
    priority = keys - votes * visible
    hot = mx.sort(mx.argpartition(priority, hot_count - 1)[:hot_count]).astype(mx.int32)
    is_hot = mx.zeros((total_keys,), mx.uint8)
    is_hot[hot] = mx.array(1, mx.uint8)
    return hot, is_hot


@lru_cache(maxsize=None)
def _l20_sparse_blockmax_mono_kernel():
    src = """
        uint r = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..127
        int nb = nb_dummy[0];
        int S = hot_scores_shape[1];
        int Cap = surv_scores_shape[1];
        int cnt = counts[r];
        int vis = max(0, (int)visible[r]);
        int last_blk = (vis > 0) ? ((vis - 1) >> 3) : -1;

        device uint* mono_row = blk_mono + (size_t)r * nb;
        for (int b = (int)tid; b < nb; b += 128) {
            mono_row[b] = (b == last_blk) ? 0xFF80u : 0x007Fu;
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (overflow[r] == 0) {
            size_t h_base = (size_t)r * S;
            size_t s_base = (size_t)r * Cap;
            for (int j = (int)tid; j < S; j += 128) {
                int gid = hot_keys[j];
                if (gid >= 0 && gid < vis) {
                    uint mk = (uint)bf16_to_monotone_key(as_type<ushort>(hot_scores[h_base + j]));
                    atomic_fetch_max_explicit((device atomic_uint*)&mono_row[gid >> 3], mk, memory_order_relaxed);
                }
            }
            for (int j = (int)tid; j < cnt; j += 128) {
                int gid = surv_ids[s_base + j];
                if (gid >= 0 && gid < vis) {
                    uint mk = (uint)bf16_to_monotone_key(as_type<ushort>(surv_scores[s_base + j]));
                    atomic_fetch_max_explicit((device atomic_uint*)&mono_row[gid >> 3], mk, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
        }

        device ushort* out_row = reinterpret_cast<device ushort*>(blk_out) + (size_t)r * nb;
        for (int b = (int)tid; b < nb; b += 128) {
            uint mk = mono_row[b];
            ushort bf_bits = (mk >= 0x8000u) ? (ushort)(mk & 0x7FFFu) : (ushort)(0xFFFFu - mk);
            out_row[b] = bf_bits;
        }
    """
    return mx.fast.metal_kernel(
        name="flash_l20_sparse_blockmax",
        input_names=["hot_scores", "hot_keys", "surv_scores", "surv_ids", "counts", "overflow", "visible", "nb_dummy"],
        output_names=["blk_out", "blk_mono"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _vote_distinct_block_hot_keys_kernel():
    """For Layer 20 (`is_candidate_source`): choose `S_hot` HOT keys belonging to `S_hot` DISTINCT 8-key blocks
    (picking representative key `b * 8` of each selected block `b`) so the `2048`-th score among them is a
    100% certified lower bound on BOTH the `2048`-th 8-key block maximum AND the `512`-th individual key score!"""
    src = """
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;
        int common_vis = params[0];
        int S_hot = params[1];
        int sink_b = params[2];
        int rec_b = params[3];
        int common_nb = common_vis >> 3;
        int n_votes = top_ids_shape[0] * top_ids_shape[1];

        int total_keys = T_dummy_shape[0];
        for (int b = (int)tid; b < common_nb; b += 128) {
            votes[b] = 0u;
            best_off[b] = (uchar)0;
        }
        for (int i = (int)tid; i < total_keys; i += 128) is_hot[i] = (uchar)0;
        threadgroup_barrier(mem_flags::mem_device);

        int s_lim = min(sink_b, common_nb);
        for (int b = (int)tid; b < s_lim; b += 128) votes[b] = 10000u;
        int r_start = max(0, common_nb - rec_b);
        for (int b = r_start + (int)tid; b < common_nb; b += 128) votes[b] = 10000u;
        threadgroup_barrier(mem_flags::mem_device);

        for (int i = (int)tid; i < n_votes; i += 128) {
            int kid = top_ids[i];
            if (kid >= 0) {
                int b = kid >> 3;
                if (b < common_nb) {
                    atomic_fetch_add_explicit((device atomic_uint*)&votes[b], 1u, memory_order_relaxed);
                    best_off[b] = (uchar)(kid & 7);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        threadgroup uint whist[4][65];
        threadgroup uint hist[65];
        threadgroup uint sc[4];
        for (uint i = tid; i < 65; i += 128) {
            whist[0][i] = 0u; whist[1][i] = 0u; whist[2][i] = 0u; whist[3][i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = (int)tid; b < common_nb; b += 128) {
            uint v = min(votes[b], 64u);
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&whist[sg][v], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 65) hist[tid] = whist[0][tid] + whist[1][tid] + whist[2][tid] + whist[3][tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint cum = 0, v_star = 0;
            for (int v = 64; v >= 0; v--) {
                uint c = hist[v];
                if (cum + c >= (uint)S_hot) { v_star = (uint)v; break; }
                cum += c;
            }
            sc[0] = v_star;
            sc[1] = (uint)S_hot - cum;
            sc[2] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint v_star = sc[0];
        threadgroup uchar take[128];
        for (int base = 0; base < common_nb; base += 128) {
            int b = base + (int)tid;
            uchar st = 0;
            if (b < common_nb) {
                uint v = min(votes[b], 64u);
                if (v > v_star) st = 2;
                else if (v == v_star) st = 1;
            }
            take[tid] = st;
            bool any_sg = simd_any(st != 0);
            if ((tid & 31) == 0) whist[0][sg] = any_sg ? 1u : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (whist[0][0] | whist[0][1] | whist[0][2] | whist[0][3]) {
                if (tid == 0) {
                    uint pos = sc[2], trem = sc[1];
                    for (int t = 0; t < 128; t++) {
                        uchar s_t = take[t];
                        if (s_t == 2 && pos < (uint)S_hot) {
                            int blk_i = base + t;
                            int kid = (blk_i << 3) | (int)(best_off[blk_i] & 7);
                            hot_keys[pos++] = kid;
                            is_hot[kid] = (uchar)1;
                        } else if (s_t == 1 && trem > 0u && pos < (uint)S_hot) {
                            int blk_i = base + t;
                            int kid = (blk_i << 3) | (int)(best_off[blk_i] & 7);
                            hot_keys[pos++] = kid;
                            is_hot[kid] = (uchar)1;
                            trem--;
                        }
                    }
                    sc[2] = pos; sc[1] = trem;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sc[2] >= (uint)S_hot) break;
        }
        int written = (int)sc[2];
        for (int i = written + (int)tid; i < S_hot; i += 128) hot_keys[i] = -1;
    """
    return mx.fast.metal_kernel(
        name="flash_vote_l20_hot_keys",
        input_names=["top_ids", "params", "T_dummy"],
        output_names=["hot_keys", "is_hot", "votes", "best_off"],
        header=_METAL_HEADER,
        source=src,
    )


# ------------------------------------------------------------------------------
# 5. Unified Dispatcher: Dense SLC-Tiled Scan vs Gathered Block Scan vs Certified DoSA-Metal
# ------------------------------------------------------------------------------

# Crossover thresholds (tunable via env vars for A/B benchmarks & ablations):
# - Gathered Candidate-Block Scan in L24..36 pays off as soon as T_slab > 20,480 (16,384 < T_slab).
# - DoSA first checks key count, then policy table / query coherence and sampled survival.
from dataclasses import dataclass
import json as _json


def _screen_width(name, default):
    width = int(os.environ.get(name, default))
    if not 3 <= width <= 34:
        raise ValueError(f"{name} must allow 1–32 anchor heads plus two certificate slots (3–34)")
    return width


DOSA_SCREEN_P = _screen_width("DEEPINFER_DOSA_P", "20")
DOSA_L20_P = _screen_width("DEEPINFER_DOSA_L20_P", "18")
SLC_KEY_TILE = 16384
SLAB_QUERIES = 256
# Restrict the M5 path (PR #16) to the measured prefill range, leaving decode and HOT anchors alone.
M5_MIN_ROWS = 16


def _on_m5_gpu() -> bool:
    return (mx.metal.is_available() and mx.default_device() == mx.gpu
            and mx.device_info().get("device_name", "").startswith("Apple M5"))


@lru_cache(maxsize=1)
def _m5_dense_kernel():
    """PR #16 (darkfulqy): fuse a 32-head by 32-key product and weighted reduction on M5 MPP."""
    header = """
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
    """
    source = """
        size_t row = threadgroup_position_in_grid.y;
        size_t first = size_t(threadgroup_position_in_grid.x) * 32;
        uint lane = thread_position_in_threadgroup.x;
        uint width = keys_shape[0];
        uint count = min(32u, width - uint(first));

        using Queries = extents<int, 128, 32>;
        using Keys = extents<int, 128, dynamic_extent>;
        tensor<device bfloat, Queries, tensor_inline> a(
            const_cast<device bfloat*>(q + row * 32 * 128), Queries());
        tensor<device bfloat, Keys, tensor_inline> b(
            const_cast<device bfloat*>(keys + first * 128), Keys(count));
        constexpr auto desc = matmul2d_descriptor(
            32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
        op.run(a, b, acc);

        threadgroup float dots[32 * 32];
        using Tile = extents<int, 32, 32>;
        tensor<threadgroup float, Tile, tensor_inline> tile(dots, Tile());
        acc.store(tile);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < count) {
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (int h = 0; h < 32; ++h) {
                float dot = float(bfloat(dots[h * 32 + lane]));
                sum += float(bfloat(max(dot, 0.0f) * float(w[row * 32 + h])));
            }
            out[row * width + first + lane] = bfloat(sum);
        }
    """
    return mx.fast.metal_kernel(
        name="flash_m5_dense", input_names=["q", "w", "keys"], output_names=["out"],
        header=header, source=source,
    )


@lru_cache(maxsize=1)
def _block_max_32_kernel():
    """PR #20 chip-agnostic 32-key block maxima; reserves blocks 0..15 (first 512 keys) via -inf."""
    src = """
        uint b = threadgroup_position_in_grid.x;
        uint r = threadgroup_position_in_grid.y;
        uint lane = thread_position_in_threadgroup.x; // 0..31
        int T = scores_shape[1];
        int nb = (T + 31) >> 5;
        if ((int)b >= nb) return;
        if (b < 16u) {
            if (!lane) maxima[(size_t)r * nb + b] = as_type<bfloat>((ushort)0xFF80);
            return;
        }
        int vis = min(T, max(0, (int)visible[r]));
        int pos = (int)b * 32 + (int)lane;
        ushort mk = (pos < vis) ? bf16_to_monotone_key(as_type<ushort>(scores[(size_t)r * T + pos])) : (ushort)0x007F;
        uint x = simd_max((uint)mk);
        if (!lane) {
            ushort hi = (ushort)(x >= 32768u ? x - 32768u : 65535u - x);
            maxima[(size_t)r * nb + b] = as_type<bfloat>(hi);
        }
    """
    return mx.fast.metal_kernel(
        name="flash_block_max32_bf16",
        input_names=["scores", "visible"],
        output_names=["maxima"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=1)
def _gather_prescreen_32_kernel():
    """Gather reserved [0..511] + up to 512 selected 32-key blocks into [R, 16896] BF16."""
    src = """
        uint r = threadgroup_position_in_grid.y;
        uint b = threadgroup_position_in_grid.x; // 0..527
        uint lane = thread_position_in_threadgroup.x; // 0..31
        int T = scores_shape[1];
        int vis = min(T, max(0, (int)visible[r]));
        int blk = (b < 16u) ? (int)b : ids[(size_t)r * 512 + b - 16u];
        bfloat neg = as_type<bfloat>((ushort)0xFF80);
        uint out_idx = r * 16896u + b * 32u + lane;
        if (blk < 0) {
            small[out_idx] = neg;
            return;
        }
        int pos = blk * 32 + (int)lane;
        small[out_idx] = (pos < vis) ? scores[(size_t)r * T + pos] : neg;
    """
    return mx.fast.metal_kernel(
        name="flash_gather_prescreen32_bf16",
        input_names=["scores", "visible", "ids"],
        output_names=["small"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=1)
def _remap_prescreen_32_kernel():
    """Map local [0..16895] Top-512 slots back to exact ascending global key positions."""
    src = """
        uint i = thread_position_in_grid.x;
        int slot = local[i];
        if (slot < 0) {
            out[i] = -1;
        } else if (slot < 512) {
            out[i] = slot;
        } else {
            uint row = i / 512u;
            int blk = ids[row * 512u + (uint)(slot - 512) / 32u];
            out[i] = (blk < 0) ? -1 : (blk * 32 + ((slot - 512) & 31));
        }
    """
    return mx.fast.metal_kernel(
        name="flash_remap_prescreen32",
        input_names=["local", "ids"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=4)
def _score_max32_blocks_kernel(aligned=False, wide=False):
    """Chip-agnostic PR #20 scorer: `simdgroup_bfloat8x8` -> 32-key block maxima ONLY (no `[R, T]` write!)."""
    src = """
        uint blk_group = threadgroup_position_in_grid.x / q_shape[0]; // 32 32-key blocks? No: 8 groups * 4 sgs = 32 32-key blocks (1024 keys)!
        uint r = threadgroup_position_in_grid.x % q_shape[0];
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;                          // 0..3
        uint lane = tid & 31;

        int T = k_shape[0];
        int NB32 = (T + 31) >> 5;
        int vis = min(T, max(0, (int)visible[r]));

        threadgroup bfloat q_sh[32 * 128];
        threadgroup float w_sh[32];
        threadgroup float dots_sh[4][32 * 8];
        #if !ALIGNED
        threadgroup bfloat k_tail[4][8 * 128];
        #endif

        const device bfloat* q_row = q + (size_t)r * (32 * 128);
        for (uint i = tid * 8; i < 32 * 128; i += 128 * 8) {
            *reinterpret_cast<threadgroup uint4*>(q_sh + i) = *reinterpret_cast<const device uint4*>(q_row + i);
        }
        if (tid < 32) {
            w_sh[tid] = static_cast<float>(w[r * 32 + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each simdgroup handles 8 distinct 32-key blocks (each 32-key block = 4 x 8-key tiles).
        for (uint sub_b = 0; sub_b < 8; sub_b++) {
            int b32 = (int)(blk_group * 32 + sg * 8 + sub_b);
            if (b32 >= NB32) break;
            if (b32 < 16) {
                if (lane == 0) maxima[(size_t)r * NB32 + b32] = as_type<bfloat>((ushort)0xFF80);
                continue;
            }
            int b32_k0 = b32 * 32;
            if (b32_k0 >= vis) {
                if (lane == 0) maxima[(size_t)r * NB32 + b32] = as_type<bfloat>((ushort)0xFF80);
                continue;
            }
            ushort best_mk = 0x007F;
            for (int t8 = 0; t8 < 4; t8++) {
                int k_base = b32_k0 + t8 * 8;
                if (k_base >= vis) break;
                const device bfloat* k_ptr = k + (size_t)k_base * 128;
                simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
                if (ALIGNED || k_base + 8 <= T) {
                    for (int d = 0; d < 128; d += 8) {
                        simdgroup_bfloat8x8 a0, a1, a2, a3, b_mat;
                        simdgroup_load(a0, q_sh + 0 * 128 + d, 128);
                        simdgroup_load(a1, q_sh + 8 * 128 + d, 128);
                        simdgroup_load(a2, q_sh + 16 * 128 + d, 128);
                        simdgroup_load(a3, q_sh + 24 * 128 + d, 128);
                        simdgroup_load(b_mat, k_ptr + d, 128, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
                        simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
                        simdgroup_multiply_accumulate(acc2, a2, b_mat, acc2);
                        simdgroup_multiply_accumulate(acc3, a3, b_mat, acc3);
                    }
                }
                #if !ALIGNED
                else {
                    for (uint idx = lane; idx < 8 * 128; idx += 32) {
                        int kk = k_base + (int)(idx >> 7);
                        int dd = (int)(idx & 127);
                        k_tail[sg][idx] = (kk < T) ? k[(size_t)kk * 128 + dd] : static_cast<bfloat>(0.0f);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (int d = 0; d < 128; d += 8) {
                        simdgroup_bfloat8x8 a0, a1, a2, a3, b_mat;
                        simdgroup_load(a0, q_sh + 0 * 128 + d, 128);
                        simdgroup_load(a1, q_sh + 8 * 128 + d, 128);
                        simdgroup_load(a2, q_sh + 16 * 128 + d, 128);
                        simdgroup_load(a3, q_sh + 24 * 128 + d, 128);
                        simdgroup_load(b_mat, k_tail[sg] + d, 128, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
                        simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
                        simdgroup_multiply_accumulate(acc2, a2, b_mat, acc2);
                        simdgroup_multiply_accumulate(acc3, a3, b_mat, acc3);
                    }
                }
                #endif
                simdgroup_store(acc0, dots_sh[sg] + 0 * 8, 8);
                simdgroup_store(acc1, dots_sh[sg] + 8 * 8, 8);
                simdgroup_store(acc2, dots_sh[sg] + 16 * 8, 8);
                simdgroup_store(acc3, dots_sh[sg] + 24 * 8, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #if WIDE
                {   // as in `_score_blocks_kernel`: each lane rounds 8 of the tile's 256 head terms, in place
                    uint key8 = lane & 7u;
                    uint h0 = (lane >> 3) * 8u;
                    for (uint j = 0; j < 8; j++) {
                        uint idx = (h0 + j) * 8u + key8;
                        float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][idx]));
                        dots_sh[sg][idx] = static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h0 + j]));
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #endif
                if (lane < 8 && (k_base + (int)lane) < vis) {
                    float sum_acc = 0.0f;
                    for (int h = 0; h < 32; h++) {
                        #if WIDE
                        sum_acc += dots_sh[sg][h * 8 + lane];
                        #else
                        float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][h * 8 + lane]));
                        sum_acc += static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h]));
                        #endif
                    }
                    ushort mk = bf16_to_monotone_key(as_type<ushort>(static_cast<bfloat>(sum_acc)));
                    if (mk > best_mk) best_mk = mk;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint mx_mk = simd_max((uint)(lane < 8 ? best_mk : (ushort)0x007F));
            if (lane == 0) {
                ushort hi = (ushort)(mx_mk >= 32768u ? mx_mk - 32768u : 65535u - mx_mk);
                maxima[(size_t)r * NB32 + b32] = as_type<bfloat>(hi);
            }
        }
    """
    return mx.fast.metal_kernel(
        name=f"flash_score_max32_{int(aligned)}{'_wide' if wide else ''}",
        input_names=["q", "w", "k", "visible"],
        output_names=["maxima"],
        header=f"#define ALIGNED {int(aligned)}\n#define WIDE {int(wide)}\n" + _METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=4)
def _refine_prescreen_32_kernel(aligned=False, wide=False):
    """Recompute exact BF16 scores for reserved [0..511] + up to 512 selected 32-key blocks ([R, 16896])."""
    src = """
        uint b = threadgroup_position_in_grid.x; // 0..527 (32-key block slot)
        uint r = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x; // 0..127 (4 sgs * 8 keys = 32 keys!)
        uint sg = tid >> 5;
        uint lane = tid & 31;

        int T = k_shape[0];
        int vis = min(T, max(0, (int)visible[r]));
        int blk = (b < 16u) ? (int)b : ids[(size_t)r * 512 + b - 16u];
        bfloat neg = as_type<bfloat>((ushort)0xFF80);
        uint out_base = r * 16896u + b * 32u;
        if (blk < 0 || blk * 32 >= vis) {
            if (tid < 32) small[out_base + tid] = neg;
            return;
        }
        int k_base = blk * 32 + (int)sg * 8;

        threadgroup bfloat q_sh[32 * 128];
        threadgroup float w_sh[32];
        threadgroup float dots_sh[4][32 * 8];
        #if !ALIGNED
        threadgroup bfloat k_tail[4][8 * 128];
        #endif

        const device bfloat* q_row = q + (size_t)r * (32 * 128);
        for (uint i = tid * 8; i < 32 * 128; i += 128 * 8) {
            *reinterpret_cast<threadgroup uint4*>(q_sh + i) = *reinterpret_cast<const device uint4*>(q_row + i);
        }
        if (tid < 32) w_sh[tid] = static_cast<float>(w[r * 32 + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_base >= vis) {
            if (lane < 8) small[out_base + sg * 8 + lane] = neg;
            return;
        }

        const device bfloat* k_ptr = k + (size_t)k_base * 128;
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
        if (ALIGNED || k_base + 8 <= T) {
            for (int d = 0; d < 128; d += 8) {
                simdgroup_bfloat8x8 a0, a1, a2, a3, b_mat;
                simdgroup_load(a0, q_sh + 0 * 128 + d, 128);
                simdgroup_load(a1, q_sh + 8 * 128 + d, 128);
                simdgroup_load(a2, q_sh + 16 * 128 + d, 128);
                simdgroup_load(a3, q_sh + 24 * 128 + d, 128);
                simdgroup_load(b_mat, k_ptr + d, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
                simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
                simdgroup_multiply_accumulate(acc2, a2, b_mat, acc2);
                simdgroup_multiply_accumulate(acc3, a3, b_mat, acc3);
            }
        }
        #if !ALIGNED
        else {
            for (uint idx = lane; idx < 8 * 128; idx += 32) {
                int kk = k_base + (int)(idx >> 7);
                int dd = (int)(idx & 127);
                k_tail[sg][idx] = (kk < T) ? k[(size_t)kk * 128 + dd] : static_cast<bfloat>(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int d = 0; d < 128; d += 8) {
                simdgroup_bfloat8x8 a0, a1, a2, a3, b_mat;
                simdgroup_load(a0, q_sh + 0 * 128 + d, 128);
                simdgroup_load(a1, q_sh + 8 * 128 + d, 128);
                simdgroup_load(a2, q_sh + 16 * 128 + d, 128);
                simdgroup_load(a3, q_sh + 24 * 128 + d, 128);
                simdgroup_load(b_mat, k_tail[sg] + d, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
                simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
                simdgroup_multiply_accumulate(acc2, a2, b_mat, acc2);
                simdgroup_multiply_accumulate(acc3, a3, b_mat, acc3);
            }
        }
        #endif
        simdgroup_store(acc0, dots_sh[sg] + 0 * 8, 8);
        simdgroup_store(acc1, dots_sh[sg] + 8 * 8, 8);
        simdgroup_store(acc2, dots_sh[sg] + 16 * 8, 8);
        simdgroup_store(acc3, dots_sh[sg] + 24 * 8, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #if WIDE
        {
            uint key8 = lane & 7u;
            uint h0 = (lane >> 3) * 8u;
            for (uint j = 0; j < 8; j++) {
                uint idx = (h0 + j) * 8u + key8;
                float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][idx]));
                dots_sh[sg][idx] = static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h0 + j]));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #endif
        if (lane < 8) {
            int pos = k_base + (int)lane;
            if (pos >= vis) {
                small[out_base + sg * 8 + lane] = neg;
            } else {
                float sum_acc = 0.0f;
                for (int h = 0; h < 32; h++) {
                    #if WIDE
                    sum_acc += dots_sh[sg][h * 8 + lane];
                    #else
                    float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][h * 8 + lane]));
                    sum_acc += static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h]));
                    #endif
                }
                small[out_base + sg * 8 + lane] = static_cast<bfloat>(sum_acc);
            }
        }
    """
    return mx.fast.metal_kernel(
        name=f"flash_refine_prescreen32_{int(aligned)}{'_wide' if wide else ''}",
        input_names=["q", "w", "k", "visible", "ids"],
        output_names=["small"],
        header=f"#define ALIGNED {int(aligned)}\n#define WIDE {int(wide)}\n" + _METAL_HEADER,
        source=src,
    )


def block_prescreen_topk_from_scores(scores_bf16: mx.array, visible: mx.array, topk: int = 512) -> mx.array:
    """Chip-agnostic PR #20 exact 32-key block-max pre-screen over an existing `[R, T]` BF16 score matrix.

    Reserves positions `[0, 512)` verbatim and selects up to 512 distinct 32-key blocks >= 16 in
    ascending position order, reducing the final radix Top-512 width to `16,896` keys/row with
    provably zero dropped Top-512 positions and exact smaller-global-ID tie-breaking.
    """
    R, T = scores_bf16.shape
    if topk != 512 or T <= 16896:
        return radix_topk_sorted(scores_bf16, visible, topk, pad_to=topk)
    nb = (T + 31) // 32
    vis32 = visible.astype(mx.int32)
    maxima = _block_max_32_kernel()(
        inputs=[scores_bf16, vis32],
        grid=(nb * 32, R, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(R, nb)],
        output_dtypes=[mx.bfloat16],
    )[0]
    ids = radix_topk_sorted(maxima, mx.full((R,), nb, mx.int32), 512)
    small = _gather_prescreen_32_kernel()(
        inputs=[scores_bf16, vis32, ids],
        grid=(528 * 32, R, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(R, 16896)],
        output_dtypes=[mx.bfloat16],
    )[0]
    local = radix_topk_sorted(small, mx.full((R,), 16896, mx.int32), 512)
    return _remap_prescreen_32_kernel()(
        inputs=[local, ids],
        grid=(R * 512, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, 512)],
        output_dtypes=[mx.int32],
    )[0]


def block_prescreen_recompute_topk(
    q: mx.array, w: mx.array, vis: mx.array, k_slab: mx.array, topk: int = 512,
) -> mx.array:
    """Chip-agnostic PR #20 no-score-buffer Top-512: fused maxima -> 512 blocks -> exact 16,896 recompute."""
    R = q.shape[0]
    T = k_slab.shape[0]
    if topk != 512 or T <= 16896:
        scores = _dense_slc_scores(q, w, k_slab)
        return radix_topk_sorted(scores, vis, topk, pad_to=topk)
    nb = (T + 31) // 32
    groups = (nb + 31) // 32
    vis32 = vis.astype(mx.int32)
    aligned = (T % 8 == 0)
    wide = _wide_reduce()
    maxima = _score_max32_blocks_kernel(aligned=aligned, wide=wide)(
        inputs=[q, w, k_slab, vis32],
        grid=(groups * R * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, nb)],
        output_dtypes=[mx.bfloat16],
    )[0]
    ids = radix_topk_sorted(maxima, mx.full((R,), nb, mx.int32), 512)
    small = _refine_prescreen_32_kernel(aligned=aligned, wide=wide)(
        inputs=[q, w, k_slab, vis32, ids],
        grid=(528 * 128, R, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, 16896)],
        output_dtypes=[mx.bfloat16],
    )[0]
    local = radix_topk_sorted(small, mx.full((R,), 16896, mx.int32), 512)
    return _remap_prescreen_32_kernel()(
        inputs=[local, ids],
        grid=(R * 512, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, 512)],
        output_dtypes=[mx.int32],
    )[0]
DENSE_CHUNK_KEYS = int(os.environ.get("DEEPINFER_DENSE_CHUNK_KEYS", "4096"))

# Failure reason bitmask flags for tiered overflow recovery (#07).
FAIL_OK = 0
FAIL_NUMERICAL = 1
FAIL_CAP_OVERFLOW = 2
FAIL_SCRATCH = 4


@dataclass(frozen=True)
class DosaPolicyConfig:
    """Offline policy entry for joint dense / HOT / certificate-width dispatch (#03)."""
    use_dosa: bool = True
    anchors: int = 4
    seed_k: int = 2048
    screen_p: int | None = None
    cap_frac: float = 0.14
    min_cosine: float = 0.50
    pilot_margin: float = 0.98
    min_keys: int = 1 << 18


def _device_arch() -> str:
    try:
        return str(mx.device_info().get("architecture", "default"))
    except Exception:
        return "default"


def _row_bucket(rows: int) -> str:
    if rows <= 16:
        return "r16"
    if rows <= 64:
        return "r64"
    if rows <= 128:
        return "r128"
    if rows <= 256:
        return "r256"
    return "r_gt256"


def _key_bucket(keys: int) -> str:
    if keys < 65536:
        return "k_lt64k"
    if keys < 131072:
        return "k_64k"
    if keys < 196608:
        return "k_128k"
    if keys < 262144:
        return "k_192k"
    if keys < 524288:
        return "k_256k"
    return "k_512k_plus"


# Conservative offline default policy table keyed by (arch, layer_kind, row_bucket, key_bucket).
# Small query batches (r16) stay on dense per M4 captured evidence (13.85 vs 19.02 ms counterexample).
# L20 uses a separate distinct-block threshold and never inherits L2 defaults blindly.
_DEFAULT_DOSA_POLICY_TABLE: dict[tuple[str, str, str, str], DosaPolicyConfig] = {
    ("default", "std", "r16", "*"): DosaPolicyConfig(use_dosa=False),
    ("default", "std", "r64", "k_256k"): DosaPolicyConfig(
        use_dosa=True, anchors=4, seed_k=2048, screen_p=20, cap_frac=0.14, min_cosine=0.58, min_keys=1 << 18
    ),
    ("default", "std", "r64", "k_512k_plus"): DosaPolicyConfig(
        use_dosa=True, anchors=4, seed_k=2048, screen_p=20, cap_frac=0.14, min_cosine=0.50, min_keys=1 << 18
    ),
    ("default", "std", "r256", "k_256k"): DosaPolicyConfig(
        use_dosa=True, anchors=4, seed_k=2048, screen_p=20, cap_frac=0.14, min_cosine=0.55, min_keys=1 << 18
    ),
    ("default", "std", "r256", "k_512k_plus"): DosaPolicyConfig(
        use_dosa=True, anchors=8, seed_k=4096, screen_p=22, cap_frac=0.16, min_cosine=0.45, min_keys=1 << 18
    ),
    ("default", "l20", "r16", "*"): DosaPolicyConfig(use_dosa=False, min_keys=1 << 22),
    ("default", "l20", "*", "*"): DosaPolicyConfig(
        use_dosa=True, anchors=4, seed_k=2048, screen_p=18, cap_frac=0.14, min_cosine=0.60, min_keys=1 << 22
    ),
}


@lru_cache(maxsize=4)
def _load_policy_overrides(path: str) -> dict[tuple[str, str, str, str], DosaPolicyConfig]:
    with open(path, "r", encoding="utf-8") as f:
        raw = _json.load(f)
    table: dict[tuple[str, str, str, str], DosaPolicyConfig] = {}
    for key_str, vals in raw.items():
        parts = tuple(key_str.split(":"))
        if len(parts) != 4:
            raise ValueError(f"Policy key must be 'arch:layer:rows:keys', got {key_str!r}")
        table[parts] = DosaPolicyConfig(**vals)  # type: ignore[arg-type]
    return table


def _lookup_dosa_policy(
    rows: int,
    keys: int,
    is_candidate_source: bool,
    arch: str | None = None,
) -> DosaPolicyConfig:
    """Resolve the DosaPolicyConfig for `(arch, layer_kind, row_bucket, key_bucket)` with env overrides.

    Note: explicit `DEEPINFER_DOSA_MIN_KEYS` (e.g. `early` A/B mode) or `DEEPINFER_DOSA_POLICY=force`
    intentionally overrides the row-bucket `r16` dense gate so ablation sweeps can force-test sparse paths.
    """
    mode = os.environ.get("DEEPINFER_DOSA_POLICY", "auto")
    layer = "l20" if is_candidate_source else "std"
    dev = arch or _device_arch()
    rb = _row_bucket(rows)
    kb = _key_bucket(keys)

    base = DosaPolicyConfig(
        use_dosa=True,
        anchors=4,
        seed_k=2048 if is_candidate_source else 1024,
        screen_p=DOSA_L20_P if is_candidate_source else DOSA_SCREEN_P,
        cap_frac=float(os.environ.get("DEEPINFER_DOSA_CAP_FRAC", "0.14")),
        min_cosine=0.60 if keys < 524288 else 0.50,
        min_keys=_dosa_min_keys(is_candidate_source),
    )

    if mode == "legacy":
        return base

    table = dict(_DEFAULT_DOSA_POLICY_TABLE)
    policy_file = os.environ.get("DEEPINFER_DOSA_POLICY_FILE")
    if policy_file:
        table.update(_load_policy_overrides(policy_file))

    entry = None
    for candidate_key in (
        (dev, layer, rb, kb),
        (dev, layer, rb, "*"),
        (dev, layer, "*", kb),
        (dev, layer, "*", "*"),
        ("default", layer, rb, kb),
        ("default", layer, rb, "*"),
        ("default", layer, "*", kb),
        ("default", layer, "*", "*"),
    ):
        if candidate_key in table:
            entry = table[candidate_key]
            break

    if entry is None:
        cfg = base
    else:
        cfg = entry

    # Respect explicit env var overrides for sweeps and ablations.
    env_min = os.environ.get("DEEPINFER_DOSA_MIN_KEYS")
    min_keys = int(env_min) if env_min is not None else cfg.min_keys
    # Explicit DEEPINFER_DOSA_MIN_KEYS or policy="force" overrides row-bucket dense gate.
    use_dosa = True if (mode == "force" or env_min is not None) else cfg.use_dosa
    anchors = int(os.environ.get("DEEPINFER_DOSA_ANCHORS", str(cfg.anchors)))
    seed_k = int(os.environ.get("DEEPINFER_DOSA_SEED_K", str(cfg.seed_k)))
    screen_p_env = "DEEPINFER_DOSA_L20_P" if is_candidate_source else "DEEPINFER_DOSA_P"
    module_default_p = DOSA_L20_P if is_candidate_source else DOSA_SCREEN_P
    if screen_p_env in os.environ:
        screen_p = _screen_width(screen_p_env, str(module_default_p))
    elif cfg.screen_p is not None and module_default_p == (18 if is_candidate_source else 20):
        screen_p = cfg.screen_p
    else:
        screen_p = module_default_p
    cap_frac = float(os.environ.get("DEEPINFER_DOSA_CAP_FRAC", str(cfg.cap_frac)))
    min_cosine = float(os.environ.get("DEEPINFER_DOSA_MIN_COSINE", str(cfg.min_cosine)))
    if mode == "force":
        min_cosine = -1.0
    if anchors < 1:
        raise ValueError("DEEPINFER_DOSA_ANCHORS must be >= 1")
    if seed_k < 1:
        raise ValueError("DEEPINFER_DOSA_SEED_K must be >= 1")
    return DosaPolicyConfig(
        use_dosa=use_dosa,
        anchors=anchors,
        seed_k=seed_k,
        screen_p=screen_p,
        cap_frac=cap_frac,
        min_cosine=min_cosine,
        pilot_margin=cfg.pilot_margin,
        min_keys=min_keys,
    )


def _estimate_dosa_remaining_vs_dense(
    rows: int,
    t_slab: int,
    sample_len: int,
    est_survivor_rate: float,
    est_overflow_frac: float,
    screen_p: int,
    is_candidate_source: bool,
) -> tuple[float, float]:
    """Return normalized `(est_sparse_remaining_cost, est_dense_cost)` in FLOP-equivalent units.

    Models exact work remaining AFTER the 4096-key pilot:
      - screen remaining: R * (T - sample) * P * 128 MACs + ballot bandwidth
      - refine valid rows: R * (1 - ov) * est_survivor_rate * T * 32 * 128 MACs * gather_penalty
      - recovery of overflow rows: R * ov * T * 32 * 128 MACs
      - dense slab baseline: R * T * 32 * 128 MACs
    """
    rem_keys = max(0, t_slab - sample_len)
    dense_macs = float(rows) * float(t_slab) * 32.0 * 128.0
    screen_macs = float(rows) * float(rem_keys) * float(screen_p) * 128.0
    # Scattered key gather in refine has ~2.2x effective cost per key vs contiguous GEMM on M4.
    gather_factor = 2.4 if is_candidate_source else 2.2
    valid_frac = max(0.0, 1.0 - est_overflow_frac)
    refine_macs = float(rows) * valid_frac * max(0.0, min(1.0, est_survivor_rate)) * float(t_slab) * 32.0 * 128.0 * gather_factor
    # Paged recovery of overflowing rows still scans exact survivors once; dense fallback costs 1.0x.
    recover_macs = float(rows) * est_overflow_frac * float(t_slab) * 32.0 * 128.0
    # Compaction + merge overhead modeled as small fraction of dense scan.
    overhead_macs = float(rows) * float(t_slab) * 64.0
    return screen_macs + refine_macs + recover_macs + overhead_macs, dense_macs


def _dosa_min_keys(is_candidate_source: bool) -> int:
    env_v = os.environ.get("DEEPINFER_DOSA_MIN_KEYS")
    if env_v is not None:
        return int(env_v)
    # Minimum key counts, not guarantees of a speedup. L20 needs a
    # separate threshold because it must also certify candidate blocks.
    return (1 << 22) if is_candidate_source else (1 << 18)


def flash_indexer_enabled() -> bool:
    return os.environ.get("DEEPINFER_FLASH_INDEXER", "1") != "0"


def _mpp_dense_scores(q: mx.array, w: mx.array, k_slab: mx.array) -> mx.array:
    """Shared MPP scorer from PR #16. Callers gate the GPU and input shape."""
    T_s = k_slab.shape[0]
    return _m5_dense_kernel()(
        inputs=[q, w, k_slab],
        grid=(((T_s + 31) // 32) * 32, q.shape[0], 1), threadgroup=(32, 1, 1),
        output_shapes=[(q.shape[0], T_s)], output_dtypes=[mx.bfloat16],
    )[0]


def _m6_use_tiles(rows: int, keys: int) -> bool:
    """PR #25: measured base M6 crossover between dense MPP and exact 32-key tiles."""
    return (rows >= 128 and keys >= 131072) or (rows >= 64 and keys >= 196608)


def _dense_slc_scores(
    q: mx.array, w: mx.array, k_slab: mx.array, kt: int = SLC_KEY_TILE, *, profile=None, eval_pairs: bool = False,
) -> mx.array:
    """Exact BF16 scores `[R, T_slab]` computed in SLC-sized key slabs without `[R, 32, T]` DRAM spill."""
    T_s = k_slab.shape[0]
    if (os.environ.get("DEEPINFER_M5_DENSE") == "1"
            and kt == SLC_KEY_TILE and T_s >= kt and q.shape[0] >= M5_MIN_ROWS
            and q.shape[1:] == (32, 128) and w.shape == q.shape[:2] and k_slab.shape[1:] == (128,)
            and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
            and _on_m5_gpu()):
        scores = _mpp_dense_scores(q, w, k_slab)
        if profile is not None:
            profile["m5_dense_rows"] = profile.get("m5_dense_rows", 0) + q.shape[0]
        return scores
    if (T_s >= 32768 and q.shape == (1, 32, 128)
            and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16):
        # The candidate kernel also supports the full contiguous block range.
        # Accumulate the 32 heads in place instead of spilling a [32,T] tensor.
        nb = (T_s + 7) // 8
        blocks = mx.arange(nb, dtype=mx.int32)[None, :]
        return _score_blocks_kernel(aligned=T_s % 8 == 0, wide=_wide_reduce())(
            inputs=[q, w, k_slab, blocks, mx.array([T_s], mx.int32)],
            grid=(((nb + 31) // 32) * 128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(1, nb * 8)], output_dtypes=[mx.bfloat16])[0][:, :T_s]
    if T_s <= kt:
        return index_head_sum(mx.einsum("lhd,td->lht", q, k_slab), w)
    parts = []
    for t0 in range(0, T_s, kt):
        t1 = min(T_s, t0 + kt)
        parts.append(index_head_sum(mx.einsum("lhd,td->lht", q, k_slab[t0:t1]), w))
        # PR #24: retire pairs before queuing more BF16 products; leave final 1-2 tiles lazy.
        if eval_pairs and len(parts) % 2 == 0 and t1 < T_s:
            mx.eval(parts[-2], parts[-1])
            if profile is not None:
                profile["host_syncs"] = profile.get("host_syncs", 0) + 1
    return mx.concatenate(parts, axis=-1)


def _dense_chunked_topk(
    q: mx.array,
    w: mx.array,
    vis: mx.array,
    k_slab: mx.array,
    topk: int,
    chunk_keys: int | None = None,
    cand_mask_slice: mx.array | None = None,
    online_merge: bool = False,
    profile=None,
) -> mx.array:
    """Exact chunked dense scoring + local Top-K fusion (#01).

    Global Top-K winners cannot rank past K inside their contiguous chunk.
    Merging local winners in ascending chunk order preserves exact BF16
    `(score, -global_position)` tie-breaking while slashing intermediate
    score-buffer peak memory from `O(R * T)` to `O(R * chunk_keys + R * num_chunks * K)`
    (or `O(R * (chunk_keys + K))` with `online_merge=True`).
    """
    R = q.shape[0]
    T_s = k_slab.shape[0]
    if T_s == 0 or topk <= 0:
        return mx.full((R, topk), -1, dtype=mx.int32)
    ck = int(chunk_keys or os.environ.get("DEEPINFER_DENSE_CHUNK_KEYS", str(DENSE_CHUNK_KEYS)))
    ck = max(512, ck)
    k_eff = min(topk, T_s)
    use_block_scorer = (
        q.shape[1:] == (32, 128)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and (2 * R * ck * (q.shape[1] + 1) >= 1 << 30
             or os.environ.get("DEEPINFER_DENSE_MODE") == "block_chunked")
    )

    if online_merge:
        run_ids: mx.array | None = None
        run_sc: mx.array | None = None
        for t0 in range(0, T_s, ck):
            t1 = min(T_s, t0 + ck)
            width = t1 - t0
            vis_c = mx.clip(vis - t0, 0, width)
            if use_block_scorer:
                sc_c = _dense_block_scores(q, w, k_slab[t0:t1], vis_c)
            else:
                sc_c = _dense_slc_scores(q, w, k_slab[t0:t1], kt=min(ck, SLC_KEY_TILE))
            if cand_mask_slice is not None:
                sc_c = _masked_scores(sc_c, cand_mask_slice[:, t0:t1])
            loc_idx = radix_topk_sorted(sc_c, vis_c, min(k_eff, width))
            loc_sc = _winner_scores(sc_c, loc_idx)
            loc_gid = mx.where(loc_idx < 0, -1, loc_idx + t0)
            if run_ids is None:
                run_ids, run_sc = loc_gid, loc_sc
            else:
                # run_ids holds strictly smaller global IDs than loc_gid -> ascending concatenation!
                cat_ids = mx.concatenate([run_ids, loc_gid], axis=1)
                cat_sc = mx.concatenate([run_sc, loc_sc], axis=1)
                sel = radix_topk_sorted(cat_sc, mx.full((R,), cat_sc.shape[1], mx.int32), k_eff)
                safe_sel = mx.maximum(sel, 0)
                run_ids = mx.where(sel < 0, -1, mx.take_along_axis(cat_ids, safe_sel, axis=1))
                run_sc = _masked_scores(mx.take_along_axis(cat_sc, safe_sel, axis=1), sel >= 0)
        assert run_ids is not None
        out = run_ids
        if k_eff < topk:
            out = mx.concatenate([out, mx.full((R, topk - k_eff), -1, dtype=mx.int32)], axis=-1)
        if profile is not None:
            profile.setdefault("dense_mode", []).append("chunked_online")
        return out

    cand_ids_list: list[mx.array] = []
    cand_sc_list: list[mx.array] = []
    for t0 in range(0, T_s, ck):
        t1 = min(T_s, t0 + ck)
        width = t1 - t0
        vis_c = mx.clip(vis - t0, 0, width)
        if use_block_scorer:
            sc_c = _dense_block_scores(q, w, k_slab[t0:t1], vis_c)
        else:
            sc_c = _dense_slc_scores(q, w, k_slab[t0:t1], kt=min(ck, SLC_KEY_TILE))
        if cand_mask_slice is not None:
            sc_c = _masked_scores(sc_c, cand_mask_slice[:, t0:t1])
        loc_idx = radix_topk_sorted(sc_c, vis_c, min(k_eff, width))
        loc_sc = _winner_scores(sc_c, loc_idx)
        loc_gid = mx.where(loc_idx < 0, -1, loc_idx + t0)
        cand_ids_list.append(loc_gid)
        cand_sc_list.append(loc_sc)

    if len(cand_ids_list) == 1:
        out = cand_ids_list[0]
    else:
        cat_ids = mx.concatenate(cand_ids_list, axis=1)
        cat_sc = mx.concatenate(cand_sc_list, axis=1)
        sel = radix_topk_sorted(cat_sc, mx.full((R,), cat_sc.shape[1], mx.int32), k_eff)
        out = mx.where(sel < 0, -1, mx.take_along_axis(cat_ids, mx.maximum(sel, 0), axis=1))
    if out.shape[1] < topk:
        out = mx.concatenate([out, mx.full((R, topk - out.shape[1]), -1, dtype=mx.int32)], axis=-1)
    if profile is not None:
        profile.setdefault("dense_mode", []).append("chunked_flat")
    return out


@lru_cache(maxsize=None)
def _fused_screen_dot_ballot_kernel():
    """Fused `simdgroup_bfloat8x8` screen dot-product -> upper bound -> `simd_ballot` bitmap (#22).

    Eliminates the `[R, P, KT]` intermediate BF16 tensor write/read by computing 8-key dot
    tiles in registers/threadgroup memory and emitting uint32 `keep_words` directly.
    Rounds each dot to BF16 before ReLU/weight multiplication and applies the same conservative
    upward guard (`fabs(acc) * 3e-6 + 1e-7`) so zero keys can be false-dropped.
    """
    src = """
        uint blk_x = threadgroup_position_in_grid.x; // 1 word = 32 keys per threadgroup (4 sgs * 8 keys)
        uint r = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;                          // 0..3
        uint lane = tid & 31;                        // 0..31

        int KT = kt_param[0];
        int t0 = t0_param[0];
        int P = q_scr_shape[1];
        int P_anc = P - 2;
        int n_words = (KT + 31) >> 5;
        if ((int)blk_x >= n_words) return;

        int tg_base = t0 + (int)blk_x * 32;
        int vis = visible[r];
        if (tg_base >= vis) {
            if (tid == 0) out_words[(size_t)r * n_words + blk_x] = 0u;
            return;
        }
        if (admit[r] == 0) {
            uint m = 0u;
            if (tid == 0) {
                int lim = min(32, min(KT - (int)blk_x * 32, vis - tg_base));
                for (int b = 0; b < lim; b++) {
                    if (is_hot[tg_base + b] == 0) m |= (1u << (uint)b);
                }
                out_words[(size_t)r * n_words + blk_x] = m;
            }
            return;
        }

        // Load 8 keys for this simdgroup into threadgroup memory (4 sgs * 8 keys = 32 keys = 1 uint32 word).
        threadgroup bfloat k_sh[4][8 * 128];
        threadgroup bfloat q_tail[4][8 * 8];
        threadgroup float dots_sh[4][8 * 8];
        threadgroup float acc_sh[4][8];
        threadgroup uint sg_word[4];

        int k_group_local = (int)blk_x * 32 + (int)sg * 8;
        int k_group_global = t0 + k_group_local;
        for (uint g = 0; g < 4; g++) {
            uint idx_u4 = lane + g * 32;
            uint key_sub = idx_u4 >> 4; // 0..7
            uint col_u4 = idx_u4 & 15;  // 0..15
            int tl_k = k_group_local + (int)key_sub;
            int tg_k = k_group_global + (int)key_sub;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(k_sh[sg] + key_sub * 128 + col_u4 * 8);
            if (tl_k < KT && tg_k < vis) {
                *dst = *reinterpret_cast<const device uint4*>(k_slab + (size_t)tl_k * 128 + col_u4 * 8);
            } else {
                *dst = uint4(0u);
            }
        }
        if (lane < 8) {
            acc_sh[sg][lane] = eps_floor[r] + ((k_group_global + (int)lane < vis && k_group_local + (int)lane < KT)
                               ? (g_rho[r] * k_rho_slab[k_group_global + (int)lane]) : 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const device bfloat* q_row = q_scr + ((size_t)r * P) * 128;
        const device float* we_ptr = w_exact + (size_t)r * P_anc;
        const device float* wc_ptr = w_cone + (size_t)r * P_anc;
        float c_sc = c_scale[r];
        float u_sc = u_scale[r];
        float tp = tau_pre[r];

        // Process P screen rows in 8-row matrix strips using simdgroup_bfloat8x8.
        for (int p0 = 0; p0 < P; p0 += 8) {
            int valid_p = min(8, P - p0);
            simdgroup_float8x8 acc_m(0.0f);
            for (int d = 0; d < 128; d += 8) {
                simdgroup_bfloat8x8 a_m, b_m;
                if (valid_p == 8) {
                    simdgroup_load(a_m, q_row + (size_t)p0 * 128 + d, 128);
                } else {
                    for (uint i = lane; i < 8 * 8; i += 32) {
                        int pr = (int)(i >> 3);
                        int dc = (int)(i & 7);
                        q_tail[sg][pr * 8 + dc] = (pr < valid_p) ? q_row[(size_t)(p0 + pr) * 128 + d + dc] : static_cast<bfloat>(0.0f);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(a_m, q_tail[sg], 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_load(b_m, k_sh[sg] + d, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_m, a_m, b_m, acc_m);
            }
            simdgroup_store(acc_m, dots_sh[sg], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < 8) {
                float cur = acc_sh[sg][lane];
                for (int pp = 0; pp < valid_p; pp++) {
                    int p = p0 + pp;
                    float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][pp * 8 + lane]));
                    if (p < P_anc) {
                        float dp = max(d_bf, 0.0f);
                        float exact_t = static_cast<float>(static_cast<bfloat>(dp * we_ptr[p]));
                        cur += exact_t + dp * wc_ptr[p];
                    } else if (p == P - 2) {
                        if (c_sc >= 0.0f) cur += c_sc * d_bf;
                        else cur += c_sc * max(d_bf, 0.0f);
                    } else {
                        cur -= u_sc * max(d_bf, 0.0f);
                    }
                }
                acc_sh[sg][lane] = cur;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < 8) {
            int tl_k = k_group_local + (int)lane;
            int tg_k = k_group_global + (int)lane;
            bool keep = false;
            if (tl_k < KT && tg_k < vis && is_hot[tg_k] == 0) {
                float acc = acc_sh[sg][lane];
                acc += fabs(acc) * 3e-6f + 1e-7f;
                keep = !(acc < tp);
            }
            simd_vote vote = simd_ballot(keep);
            if (lane == 0) {
                sg_word[sg] = static_cast<uint>(simd_vote::vote_t(vote) & 0xFFu);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            out_words[(size_t)r * n_words + blk_x] =
                sg_word[0] | (sg_word[1] << 8) | (sg_word[2] << 16) | (sg_word[3] << 24);
        }
    """
    return mx.fast.metal_kernel(
        name="flash_fused_screen_dot_ballot_bf16",
        input_names=[
            "q_scr", "k_slab", "w_exact", "w_cone", "c_scale", "u_scale", "g_rho", "eps_floor",
            "admit", "tau_pre", "k_rho_slab", "is_hot", "visible", "t0_param", "kt_param",
        ],
        output_names=["out_words"],
        header=_METAL_HEADER,
        source=src,
    )


class CandidateWorkspace:
    """Per-execution-slot lifecycle guard and slab-budget tracker across non-overlapping layers (#20).

    Note: MLX `mx.fast.metal_kernel` allocates functional immutable output buffers and does not
    expose arbitrary caller-owned output buffer aliasing in Python. Therefore this class does NOT
    pre-allocate duplicate `mx.zeros` pools (which would increase live RAM); instead it enforces
    exclusive slot ownership across non-overlapping layers and pairs with `_choose_physical_slab_rows`
    (64/128/256 physical rows under fixed logical `SLAB_QUERIES=256`) to actually cut peak live
    temporary bytes by 2x–4x without altering cross-slab HOT voting or L20 candidate ownership.
    """

    def __init__(self, slot_id: int = 0):
        self.slot_id = int(slot_id)
        self.in_use = False
        self.owner_layer: int | None = None
        self.pool_rows: int = 0
        self.pool_cap: int = 0
        self.peak_live_bytes: int = 0
        self.reused_calls: int = 0
        self.fresh_allocs: int = 0

    def acquire(self, layer_id: int, rows: int, cap: int) -> tuple[bool, int]:
        """Claim slot for one non-overlapping layer call. Returns `(reused, est_live_bytes)`."""
        if self.in_use:
            raise RuntimeError(f"CandidateWorkspace slot {self.slot_id} already owned by layer {self.owner_layer}")
        self.in_use = True
        self.owner_layer = layer_id
        need_bytes = int(rows) * int(cap) * 6  # int32 ID + bf16 score for physical slab
        reused = (self.pool_rows >= rows and self.pool_cap >= cap and self.fresh_allocs > 0)
        if reused:
            self.reused_calls += 1
        else:
            self.fresh_allocs += 1
            self.pool_rows = max(self.pool_rows, int(rows))
            self.pool_cap = max(self.pool_cap, int(cap))
        self.peak_live_bytes = max(self.peak_live_bytes, need_bytes)
        return reused, need_bytes

    def release(self):
        self.in_use = False
        self.owner_layer = None

    def stats(self) -> dict:
        return {
            "slot_id": self.slot_id,
            "pool_rows": self.pool_rows,
            "pool_cap": self.pool_cap,
            "est_pool_bytes": int(self.pool_rows * self.pool_cap * 6),
            "peak_live_bytes": self.peak_live_bytes,
            "reused_calls": self.reused_calls,
            "fresh_allocs": self.fresh_allocs,
            "mlx_buffer_aliasing": False,
        }


def _choose_physical_slab_rows(logical_rows: int) -> int:
    """Select physical execution slab height (64/128/256) from memory headroom (#20)."""
    override = os.environ.get("DEEPINFER_DOSA_PHYS_SLAB", "auto")
    if override != "auto":
        return max(16, min(logical_rows, int(override)))
    try:
        info = mx.device_info()
        headroom = int(info["max_recommended_working_set_size"]) - int(mx.get_active_memory())
    except Exception:
        headroom = 4 << 30
    if headroom < (2 << 30):
        return min(logical_rows, 64)
    if headroom < (5 << 30):
        return min(logical_rows, 128)
    return min(logical_rows, 256)


def _short_dense32_scores(q: mx.array, w: mx.array, keys: mx.array, *, packed_q: bool) -> mx.array:
    # _dense_slc_scores uses the block kernel for one long row. Its remainder needs that
    # same accumulation order. For 2–8 rows retain MLX's exact SLC remainder, even if aligned.
    tile = 32 if len(q) == 1 else SLC_KEY_TILE
    n = len(keys) // tile * tile
    assert n > 0
    vis = mx.full((len(q),), n, mx.int32)
    scores = _dense32_scores(q, w, keys[:n], vis, single=True, packed_q=packed_q)
    if n == len(keys):
        return scores
    if len(q) == 1:
        tail = _dense_block_scores(q, w, keys[n:], mx.full((1,), len(keys) - n, mx.int32))
    else:
        tail = _dense_slc_scores(q, w, keys[n:])
    return mx.concatenate([scores, tail], axis=1)


def _m4_short_dense_scores(q: mx.array, w: mx.array, keys: mx.array) -> mx.array:
    return _short_dense32_scores(q, w, keys, packed_q=False)


def _m2_max_short_dense_scores(q: mx.array, w: mx.array, keys: mx.array) -> mx.array:
    return _short_dense32_scores(q, w, keys, packed_q=True)


def _short_query_exact_topk(
    q: mx.array,
    w: mx.array,
    vis: mx.array,
    index_k: mx.array,
    topk: int,
    cand_mask_slice: mx.array | None = None,
    profile=None,
) -> mx.array:
    """Fast exact selection for small decode batches (R <= 8) trimmed to effective visible length (#24)."""
    import numpy as np

    R = q.shape[0]
    T_alloc = index_k.shape[0]
    if R == 0 or T_alloc == 0 or topk <= 0:
        return mx.full((R, topk), -1, dtype=mx.int32)
    t_eff = min(T_alloc, max(0, int(np.asarray(vis).max())))
    if t_eff == 0:
        return mx.full((R, topk), -1, dtype=mx.int32)
    if t_eff <= topk and cand_mask_slice is None:
        pos = mx.arange(t_eff, dtype=mx.int32)[None, :]
        idx = mx.where(pos < vis[:, None], pos, -1)
        if t_eff < topk:
            idx = mx.concatenate([idx, mx.full((R, topk - t_eff), -1, dtype=mx.int32)], axis=-1)
        if profile is not None:
            profile.setdefault("dense_mode", []).append("short_direct")
        return idx
    use_m4 = os.environ.get("DEEPINFER_M4_SHORT_DENSE") == "1" and 2 <= R <= 8
    use_m2 = os.environ.get("DEEPINFER_M2_MAX_SHORT_DENSE") == "1" and 1 <= R <= 8
    scorer, mode = _dense_slc_scores, "short_query_fast"
    if (
        (use_m4 or use_m2) and cand_mask_slice is None and topk == 512
        and 4 * SLC_KEY_TILE <= t_eff <= 262272
        and q.shape[1:] == (32, 128) and w.shape == q.shape[:2] and index_k.shape[1:] == (128,)
        and q.dtype == w.dtype == index_k.dtype == mx.bfloat16
        and mx.metal.is_available() and mx.default_device() == mx.gpu
    ):
        chip = mx.device_info().get("device_name")
        if use_m4 and chip == "Apple M4":
            scorer, mode = _m4_short_dense_scores, "short_m4_dense32"
        elif use_m2 and chip == "Apple M2 Max" and os.environ.get("DEEPINFER_DENSE_MODE", "auto") == "auto":
            scorer, mode = _m2_max_short_dense_scores, "short_m2_max_packed_q"
    scores = scorer(q, w, index_k[:t_eff])
    if cand_mask_slice is not None:
        scores = _masked_scores(scores, cand_mask_slice[:, :t_eff])
    idx = radix_topk_sorted(scores, mx.minimum(vis, t_eff), topk, pad_to=topk)
    if profile is not None:
        profile.setdefault("dense_mode", []).append(mode)
    return idx


def select_distributed_index_axis(
    rows: int,
    visible,
    total_keys: int,
    world: int,
    topk: int,
    *,
    is_candidate_source: bool = False,
    uses_candidates: bool = False,
    keys_replicated: bool = True,
    link_bps: float = 2.0e9,
    kv_row_bytes: int = 256,
) -> tuple[str, dict]:
    """Choose `"query"` vs `"key"` distributed index sharding from actual visible work & wire cost (#27)."""
    import numpy as np

    override = os.environ.get("DEEPINFER_INDEX_SHARD_AXIS", "auto")
    vis_arr = np.maximum(0, np.minimum(total_keys, np.asarray(visible, dtype=np.int64)))
    total_work = int(vis_arr.sum())
    id_bytes = 2 if total_keys <= 65535 else 4
    pair_bytes = id_bytes + 2

    info = {
        "rows": int(rows),
        "world": int(world),
        "total_keys": int(total_keys),
        "total_visible_work": total_work,
        "keys_replicated": bool(keys_replicated),
        "is_candidate_source": bool(is_candidate_source),
        "uses_candidates": bool(uses_candidates),
    }

    if world <= 1 or total_keys <= topk:
        info["reason"] = "trivial"
        return "key", info

    if is_candidate_source or uses_candidates:
        if override == "key":
            raise ValueError("key sharding is incompatible with candidate-block layers (L20/L24..36)")
        info["reason"] = "candidate_layer_alignment"
        return "query", info

    if override in ("key", "query"):
        if override == "query" and (not keys_replicated or rows < world):
            raise ValueError("query sharding requires replicated keys and rows >= world")
        info["reason"] = f"override_{override}"
        return override, info

    if not keys_replicated or rows < world:
        info["reason"] = "unreplicated_or_few_rows"
        return "key", info

    key_wire_bytes = int(world * (world - 1) * rows * topk * pair_bytes)
    query_wire_bytes = int(rows * (world - 1) * topk * id_bytes)
    query_skew = 1.0 + (float(world) / max(1.0, float(rows)))
    avg_vis = float(total_work) / max(1.0, float(rows))
    sec_per_key_row = 2.7e-9
    key_cost = (total_work / float(world)) * sec_per_key_row + key_wire_bytes / max(1.0, link_bps)
    query_cost = (total_work / float(world)) * query_skew * sec_per_key_row + query_wire_bytes / max(1.0, link_bps)
    if rows < 8 * world and avg_vis >= 65536:
        axis = "key"
        reason = "short_query_long_history"
    elif query_cost <= key_cost:
        axis = "query"
        reason = "cost_model_query"
    else:
        axis = "key"
        reason = "cost_model_key"
    info.update({
        "key_wire_bytes": key_wire_bytes,
        "query_wire_bytes": query_wire_bytes,
        "key_est_sec": key_cost,
        "query_est_sec": query_cost,
        "reason": reason,
    })
    return axis, info


@lru_cache(maxsize=None)
def _chunk_block_max_kernel():
    """Chunk-local 8-key block-max preserving GLOBAL `last_blk` force-active rule (#14)."""
    src = """
        uint b = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        int W = scores_shape[1];
        int chunk_t0 = params[0];
        int blk = params[1];
        int nb_chunk = (W + blk - 1) / blk;
        if ((int)b >= nb_chunk) return;

        int vis = max(0, (int)visible[r]);
        int global_blk = (chunk_t0 / blk) + (int)b;
        int global_last_blk = (vis > 0) ? ((vis - 1) / blk) : -1;
        int k0_local = (int)b * blk;
        int k0_global = chunk_t0 + k0_local;

        if (k0_global >= vis) {
            out[(size_t)r * nb_chunk + b] = as_type<bfloat>((ushort)0xFF80); // -inf
            return;
        }
        if (global_blk == global_last_blk) {
            out[(size_t)r * nb_chunk + b] = as_type<bfloat>((ushort)0x7F80); // +inf, forced active
            return;
        }
        int k_end_local = min(W, min(k0_local + blk, vis - chunk_t0));
        ushort best_key = 0x007F;
        ushort best_bits = 0xFF80;
        size_t base = (size_t)r * W;
        for (int j = k0_local; j < k_end_local; j++) {
            ushort bits = as_type<ushort>(scores[base + j]);
            ushort mk = bf16_to_monotone_key(bits);
            if (mk > best_key) {
                best_key = mk;
                best_bits = (bits == 0x8000) ? (ushort)0x0000 : bits;
            }
        }
        out[(size_t)r * nb_chunk + b] = as_type<bfloat>(best_bits);
    """
    return mx.fast.metal_kernel(
        name="flash_chunk_block_max_bf16",
        input_names=["scores", "visible", "params"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=None)
def _reduce_row_status_kernel():
    """GPU-resident row status reduction (#12): outputs `[ov_cnt, num_fail, cap_fail, max_valid, sum_valid]`."""
    src = """
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;
        int R = counts_shape[0];
        int cap = cap_param[0];

        uint ov = 0u, nf = 0u, cf = 0u, mxv = 0u, smv = 0u;
        for (int r = (int)tid; r < R; r += 128) {
            uchar ad = admit[r];
            int c = counts[r];
            int o = overflow[r];
            bool is_nf = (ad == 0);
            bool is_cf = (!is_nf) && (o != 0 || c > cap);
            bool is_ov = is_nf || is_cf;
            if (is_ov) ov++;
            if (is_nf) nf++;
            if (is_cf) cf++;
            if (!is_ov && c > 0) {
                uint uc = (uint)c;
                smv += uc;
                if (uc > mxv) mxv = uc;
            }
        }
        threadgroup uint sg_ov[4], sg_nf[4], sg_cf[4], sg_mx[4], sg_sm[4];
        ov = simd_sum(ov); nf = simd_sum(nf); cf = simd_sum(cf);
        mxv = simd_max(mxv); smv = simd_sum(smv);
        if ((tid & 31) == 0) {
            sg_ov[sg] = ov; sg_nf[sg] = nf; sg_cf[sg] = cf;
            sg_mx[sg] = mxv; sg_sm[sg] = smv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            out[0] = (int)(sg_ov[0] + sg_ov[1] + sg_ov[2] + sg_ov[3]);
            out[1] = (int)(sg_nf[0] + sg_nf[1] + sg_nf[2] + sg_nf[3]);
            out[2] = (int)(sg_cf[0] + sg_cf[1] + sg_cf[2] + sg_cf[3]);
            out[3] = (int)max(max(sg_mx[0], sg_mx[1]), max(sg_mx[2], sg_mx[3]));
            out[4] = (int)(sg_sm[0] + sg_sm[1] + sg_sm[2] + sg_sm[3]);
        }
    """
    return mx.fast.metal_kernel(
        name="flash_reduce_row_status",
        input_names=["counts", "overflow", "admit", "cap_param"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


@lru_cache(maxsize=2)
def _shared_page_refine_kernel(group: int = 2):
    """Q2/Q4 shared candidate page refinement (#16): loads each union K ONCE, writes ONLY owning rows."""
    assert group in (2, 4)
    src = """
        uint tile = threadgroup_position_in_grid.x;
        uint grp = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint sg = tid >> 5;
        uint lane = tid & 31;
        int R = q_shape[0];
        int T = k_shape[0];
        int nw = words_shape[1];
        int n_tiles = ends_shape[1];
        int Cap = pitch[0];
        int r_base = (int)(grp * GROUP);
        int g_cnt = min((int)GROUP, R - r_base);
        if (g_cnt <= 0) return;

        // Build tile-local union IDs and per-key ownership mask across the GROUP rows.
        threadgroup ushort u_ids[4096];
        threadgroup uchar u_mask[4096];
        threadgroup uint sg_sizes[4];
        threadgroup uint row_cursor[4];
        threadgroup uint active_row[4];
        threadgroup uint tile_u_cnt[1];
        threadgroup bfloat k_tile[8 * 128];
        threadgroup float dots_sh[4][32 * 8];

        if (tid < 4) {
            row_cursor[tid] = 0u;
            active_row[tid] = 0u;
        }
        if (tid < (uint)g_cnt) {
            int r = r_base + (int)tid;
            if (overflow[r] == 0) {
                uint t_idx = (uint)r * (uint)n_tiles + tile;
                uint b_off = tile ? (uint)ends[t_idx - 1] : 0u;
                uint c_row = (uint)ends[t_idx] - b_off;
                row_cursor[tid] = b_off;
                active_row[tid] = (c_row > 0u) ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!(active_row[0] | active_row[1] | active_row[2] | active_row[3])) return;

        uint wi = tile * 128 + tid;
        uint rm[4] = {0u, 0u, 0u, 0u};
        uint umask = 0u;
        if (wi < (uint)nw) {
            for (int g = 0; g < g_cnt; g++) {
                if (active_row[g]) {
                    uint m = words[(size_t)(r_base + g) * (uint)nw + wi];
                    rm[g] = m;
                    umask |= m;
                }
            }
        }
        uint n_u = popcount(umask);
        uint u_off = simd_prefix_exclusive_sum(n_u);
        if (lane == 31) sg_sizes[sg] = u_off + n_u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < sg; s++) u_off += sg_sizes[s];
        if (tid == 127) tile_u_cnt[0] = u_off + n_u;

        while (umask) {
            uint bit = ctz(umask);
            uint own = 0u;
            for (int g = 0; g < g_cnt; g++) {
                if ((rm[g] >> bit) & 1u) own |= (1u << (uint)g);
            }
            u_ids[u_off] = (ushort)(tid * 32 + bit);
            u_mask[u_off] = (uchar)own;
            u_off++;
            umask &= (umask - 1u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_cnt = tile_u_cnt[0];
        if (u_cnt == 0u) return;

        // Cooperative DRAM K load once per 8 union keys; each simdgroup scores its assigned row(s).
        for (uint slot0 = 0u; slot0 < u_cnt; slot0 += 8u) {
            uint batch_n = min(8u, u_cnt - slot0);
            uint key_sub = tid >> 4;   // 0..7
            uint col_u4 = tid & 15;    // 0..15 (16 uint4 = 128 bf16)
            int kid_load = (key_sub < batch_n) ? (int)(tile * 4096u + u_ids[slot0 + key_sub]) : -1;
            threadgroup uint4* dst_k = reinterpret_cast<threadgroup uint4*>(k_tile + key_sub * 128 + col_u4 * 8);
            if (kid_load >= 0 && kid_load < T) {
                *dst_k = *reinterpret_cast<const device uint4*>(k + (size_t)kid_load * 128 + col_u4 * 8);
            } else {
                *dst_k = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Each simdgroup sg < g_cnt scores row (r_base + sg) in parallel against shared k_tile!
            if ((int)sg < g_cnt && active_row[sg]) {
                int r = r_base + (int)sg;
                int vis = visible[r];
                int kid_lane = (lane < batch_n) ? (int)(tile * 4096u + u_ids[slot0 + lane]) : -1;
                uint owns_bit = (lane < batch_n) ? (((uint)u_mask[slot0 + lane] >> sg) & 1u) : 0u;
                if (simd_any(owns_bit != 0u)) {
                    const device bfloat* q_row = q + (size_t)r * (32 * 128);
                    simdgroup_float8x8 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
                    for (int d = 0; d < 128; d += 8) {
                        simdgroup_bfloat8x8 a0, a1, a2, a3, b_mat;
                        simdgroup_load(a0, q_row + 0 * 128 + d, 128);
                        simdgroup_load(a1, q_row + 8 * 128 + d, 128);
                        simdgroup_load(a2, q_row + 16 * 128 + d, 128);
                        simdgroup_load(a3, q_row + 24 * 128 + d, 128);
                        simdgroup_load(b_mat, k_tile + d, 128, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc0, a0, b_mat, acc0);
                        simdgroup_multiply_accumulate(acc1, a1, b_mat, acc1);
                        simdgroup_multiply_accumulate(acc2, a2, b_mat, acc2);
                        simdgroup_multiply_accumulate(acc3, a3, b_mat, acc3);
                    }
                    simdgroup_store(acc0, dots_sh[sg] + 0 * 8, 8);
                    simdgroup_store(acc1, dots_sh[sg] + 8 * 8, 8);
                    simdgroup_store(acc2, dots_sh[sg] + 16 * 8, 8);
                    simdgroup_store(acc3, dots_sh[sg] + 24 * 8, 8);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    uint rank_in_batch = simd_prefix_exclusive_sum(owns_bit);
                    uint total_in_batch = simd_sum(owns_bit);
                    if (lane < batch_n && owns_bit != 0u) {
                        uint dst_idx = row_cursor[sg] + rank_in_batch;
                        ids[(size_t)r * Cap + dst_idx] = kid_lane;
                        if (kid_lane < 0 || kid_lane >= vis || kid_lane >= T) {
                            out[(size_t)r * Cap + dst_idx] = as_type<bfloat>((ushort)0xFF80);
                        } else {
                            float s = 0.0f;
                            for (int h = 0; h < 32; h++) {
                                float wh = static_cast<float>(w[r * 32 + h]);
                                float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][h * 8 + lane]));
                                s += static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * wh));
                            }
                            out[(size_t)r * Cap + dst_idx] = static_cast<bfloat>(s);
                        }
                    }
                    if (lane == 0) row_cursor[sg] += total_in_batch;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    """
    return mx.fast.metal_kernel(
        name=f"flash_shared_page_refine_q{group}",
        input_names=["q", "w", "k", "words", "ends", "overflow", "visible", "pitch"],
        output_names=["out", "ids"],
        header=_METAL_HEADER + f"\n#define GROUP {group}\n",
        source=src,
    )


def _page_overlap_stats(keep_words: mx.array, group: int = 2) -> dict:
    """Measure survivor overlap ratio across adjacent row groups of size `group` (#16)."""
    R, nw = keep_words.shape
    if R < group or nw == 0:
        return {"group": group, "overlap_ratio": 1.0, "sum_survivors": 0, "union_survivors": 0, "groups": 0}
    n_groups = R // group
    kw = keep_words[: n_groups * group].reshape(n_groups, group, nw)
    # Use _tile_counts on bitwise OR vs individual sum (all on GPU, 1 tiny sync!).
    union_w = kw[:, 0, :]
    for g in range(1, group):
        union_w = mx.bitwise_or(union_w, kw[:, g, :])
    ind_sum = mx.sum(_tile_counts(keep_words[: n_groups * group]))
    uni_sum = mx.sum(_tile_counts(union_w))
    mx.eval(ind_sum, uni_sum)
    s_i = int(ind_sum.item())
    u_i = int(uni_sum.item())
    ratio = (float(s_i) / float(u_i)) if u_i > 0 else 1.0
    return {
        "group": group,
        "overlap_ratio": ratio,
        "sum_survivors": s_i,
        "union_survivors": u_i,
        "groups": n_groups,
    }


def _classify_certificate_families(q: mx.array, w: mx.array, base_p: int) -> dict[int, list[int]]:
    """Bucket rows by positive-head count & finiteness into certified P families (#10).

    Note: local `P = P_anc + 2` includes 2 extra slots for linear center / 2nd negative support,
    distinct from upstream paid-row budgets (14/16/20). Unadmissible rows (0 positive heads or
    non-finite values) are assigned to key `0` (exact dense fallback, never screened).
    """
    import numpy as np

    R = q.shape[0]
    w_f = w.astype(mx.float32)
    n_pos = mx.sum((w_f > 0).astype(mx.int32), axis=1)
    q_ok = mx.all(mx.isfinite(q.astype(mx.float32)), axis=(1, 2))
    w_ok = mx.all(mx.isfinite(w_f), axis=1)
    ok = q_ok & w_ok
    mx.eval(n_pos, ok)
    np_pos = np.asarray(n_pos, dtype=np.int32)
    np_ok = np.asarray(ok, dtype=bool)

    p_narrow = min(base_p, 14)   # <= 12 pos heads + 2 cert slots (zero omitted pos heads!)
    p_mid = min(base_p, 18)      # <= 16 pos heads + 2 cert slots (zero omitted pos heads!)
    p_wide = max(base_p, 20)     # > 16 pos heads + hypercube residual

    buckets: dict[int, list[int]] = {}
    for r in range(R):
        if (not np_ok[r]) or np_pos[r] <= 0:
            fam = 0
        elif np_pos[r] <= 12:
            fam = p_narrow
        elif np_pos[r] <= 16:
            fam = p_mid
        else:
            fam = p_wide
        buckets.setdefault(int(fam), []).append(r)
    return buckets


def _dense_l20_dual_chunked(
    q: mx.array,
    w: mx.array,
    vis: mx.array,
    k_slab: mx.array,
    topk: int,
    cand_topk_blocks: int,
    cand_block_size: int = 8,
    chunk_keys: int | None = None,
    profile=None,
) -> tuple[mx.array, mx.array]:
    """L20 exact dual-output chunked scorer (#14): independent token Top-512 & 8-key block Top-2048.

    Every chunk boundary is aligned to `cand_block_size` (8 keys), so no 8-key block straddles
    two chunks. Block-max uses GLOBAL `last_blk = (vis - 1) // 8` (never chunk-local tail) and is
    NEVER derived from token Top-512 winners.
    """
    R = q.shape[0]
    T_s = k_slab.shape[0]
    nb_total = (T_s + cand_block_size - 1) // cand_block_size
    if T_s == 0:
        return mx.full((R, topk), -1, dtype=mx.int32), mx.full((R, 0), -1, dtype=mx.int32)

    raw_ck = int(chunk_keys or os.environ.get("DEEPINFER_DENSE_CHUNK_KEYS", str(DENSE_CHUNK_KEYS)))
    ck = max(512, (raw_ck // cand_block_size) * cand_block_size)
    k_eff = min(topk, T_s)
    k_blk_eff = min(cand_topk_blocks, nb_total)
    use_block_scorer = (
        q.shape[1:] == (32, 128)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and (2 * R * ck * (q.shape[1] + 1) >= 1 << 30
             or os.environ.get("DEEPINFER_DENSE_MODE") == "block_chunked")
    )

    tok_ids_parts: list[mx.array] = []
    tok_sc_parts: list[mx.array] = []
    blk_ids_parts: list[mx.array] = []
    blk_sc_parts: list[mx.array] = []
    blk_kernel = _chunk_block_max_kernel()

    for t0 in range(0, T_s, ck):
        t1 = min(T_s, t0 + ck)
        width = t1 - t0
        vis_c = mx.clip(vis - t0, 0, width)
        if use_block_scorer:
            sc_c = _dense_block_scores(q, w, k_slab[t0:t1], vis_c)
        else:
            sc_c = _dense_slc_scores(q, w, k_slab[t0:t1], kt=min(ck, SLC_KEY_TILE))

        # Stream 1: independent token Top-K
        loc_tok = radix_topk_sorted(sc_c, vis_c, min(k_eff, width))
        loc_tok_sc = _winner_scores(sc_c, loc_tok)
        tok_ids_parts.append(mx.where(loc_tok < 0, -1, loc_tok + t0))
        tok_sc_parts.append(loc_tok_sc)

        # Stream 2: independent 8-key block-max Top-K (global last_blk preserved!)
        nb_c = (width + cand_block_size - 1) // cand_block_size
        blk_sc_c = blk_kernel(
            inputs=[sc_c, vis, mx.array([t0, cand_block_size], dtype=mx.int32)],
            grid=(nb_c, R, 1),
            threadgroup=(min(256, max(32, ((nb_c + 31) // 32) * 32)), 1, 1),
            output_shapes=[(R, nb_c)],
            output_dtypes=[mx.bfloat16],
        )[0]
        b0 = t0 // cand_block_size
        vis_nb_c = mx.clip((vis + cand_block_size - 1) // cand_block_size - b0, 0, nb_c)
        loc_blk = radix_topk_sorted(blk_sc_c, vis_nb_c, min(k_blk_eff, nb_c))
        loc_blk_sc = _winner_scores(blk_sc_c, loc_blk)
        blk_ids_parts.append(mx.where(loc_blk < 0, -1, loc_blk + b0))
        blk_sc_parts.append(loc_blk_sc)

    if len(tok_ids_parts) == 1:
        tok_out = tok_ids_parts[0]
        blk_out = blk_ids_parts[0]
    else:
        cat_tok_ids = mx.concatenate(tok_ids_parts, axis=1)
        cat_tok_sc = mx.concatenate(tok_sc_parts, axis=1)
        sel_t = radix_topk_sorted(cat_tok_sc, mx.full((R,), cat_tok_sc.shape[1], mx.int32), k_eff)
        tok_out = mx.where(sel_t < 0, -1, mx.take_along_axis(cat_tok_ids, mx.maximum(sel_t, 0), axis=1))

        cat_blk_ids = mx.concatenate(blk_ids_parts, axis=1)
        cat_blk_sc = mx.concatenate(blk_sc_parts, axis=1)
        sel_b = radix_topk_sorted(cat_blk_sc, mx.full((R,), cat_blk_sc.shape[1], mx.int32), k_blk_eff)
        blk_out = mx.where(sel_b < 0, -1, mx.take_along_axis(cat_blk_ids, mx.maximum(sel_b, 0), axis=1))

    if tok_out.shape[1] < topk:
        tok_out = mx.concatenate([tok_out, mx.full((R, topk - tok_out.shape[1]), -1, dtype=mx.int32)], axis=-1)
    if profile is not None:
        profile.setdefault("dense_mode", []).append("l20_dual_chunked")
    return tok_out, blk_out


def _incremental_key_rho(index_k: mx.array, max_vis_call: int, comp_state=None, profile=None) -> mx.array:
    """Compute upward-rounded key L2 norms incrementally using CompressorState cache (#18)."""
    use_incr = os.environ.get("DEEPINFER_DOSA_INCR_RHO", "1") != "0" and comp_state is not None
    cached_rho = getattr(comp_state, "index_k_rho", None) if use_incr else None
    cached_len = int(getattr(comp_state, "index_k_rho_len", 0)) if use_incr else 0

    if use_incr and cached_rho is not None and cached_len >= max_vis_call:
        if profile is not None:
            profile["rho_recomputed_keys"] = 0
            profile["rho_reused_keys"] = max_vis_call
        return cached_rho[:max_vis_call]

    start = cached_len if (use_incr and cached_rho is not None and cached_len > 0) else 0
    delta_n = max_vis_call - start
    new_rho = _key_l2_norm_kernel()(
        inputs=[index_k[start:max_vis_call]],
        grid=(delta_n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(delta_n,)],
        output_dtypes=[mx.float32],
    )[0]
    if start > 0 and cached_rho is not None:
        full_rho = mx.concatenate([cached_rho[:start], new_rho], axis=0)
    else:
        full_rho = new_rho
    if use_incr:
        comp_state.index_k_rho = full_rho
        comp_state.index_k_rho_len = max_vis_call
    if profile is not None:
        profile["rho_recomputed_keys"] = delta_n
        profile["rho_reused_keys"] = start
    return full_rho


def _queued_dense_scores(q: mx.array, w: mx.array, keys: mx.array) -> mx.array:
    """PR #15: queue at most two 32-row groups in flight and retain reduced `[R, T]` BF16 scores."""
    reduced = []
    # Fold a singleton tail (e.g. row 33) into its neighbor to avoid switching to
    # the single-query Metal kernel on the last row of a multi-query slab.
    start = 0
    while start < len(q):
        end = min(start + 32, len(q))
        if len(q) - end == 1:
            end += 1
        if len(reduced) >= 2:
            mx.eval(reduced[-2])
        score = _dense_slc_scores(q[start:end], w[start:end], keys, kt=8 * SLC_KEY_TILE)
        mx.async_eval(score)
        reduced.append(score)
        start = end
    return mx.concatenate(reduced, axis=0)


def _m4_row_topk(
    q: mx.array, w: mx.array, vis: mx.array, keys: mx.array, source: bool, *, profile=None,
) -> tuple[mx.array, mx.array | None]:
    """Keep at most two row groups in flight. Reduce both outputs before recycling scores."""
    # A 32-row tile of 262272 BF16 scores per row takes just over 16 MiB.
    # Avoid extra launches when the whole slab already fits in that budget.
    count = 1 if len(q) * len(keys) <= 32 * 262272 else (len(q) + 31) // 32
    # Preserve the default MLX matmul shape for the entire final SLC slab.
    # Even padding a single remaining key can change BF16 cancellation at the cutoff.
    n = len(keys) // SLC_KEY_TILE * SLC_KEY_TILE
    tail = _dense_slc_scores(q, w, keys[n:]) if n < len(keys) else None
    groups = []
    for part in range(count):
        if len(groups) >= 2:
            mx.eval(*groups[-2])
            if profile is not None:
                profile["host_syncs"] = profile.get("host_syncs", 0) + 1
        # Balance rows so a short final group cannot trigger the small-batch
        # radix path. Each query retains its full visible key range.
        rows = slice(part * len(q) // count, (part + 1) * len(q) // count)
        v = vis[rows]
        scores = _m4_max_dense_scores(q[rows], w[rows], keys[:n], v, single=len(v) % 4 != 0)
        if tail is not None:
            scores = mx.concatenate([scores, tail[rows]], axis=1)
        ids = radix_topk_sorted(scores, v, 512)
        group = (ids, select_candidate_block_ids(scores, v, 2048, 8)) if source else (ids,)
        if part + 1 < count:
            mx.async_eval(*group)
        groups.append(group)
        del scores

    if len(groups) == 1:
        return groups[0][0], groups[0][1] if source else None
    tokens = mx.concatenate([group[0] for group in groups], axis=0)
    blocks = mx.concatenate([group[1] for group in groups], axis=0) if source else None
    return tokens, blocks


def _dense_slab(
    q: mx.array,
    w: mx.array,
    vis: mx.array,
    k_slab: mx.array,
    topk: int,
    is_candidate_source: bool,
    cand_topk_blocks: int,
    cand_block_size: int,
    uses_candidates: bool,
    cand_mask_slice: mx.array | None,
    profile=None,
) -> tuple[mx.array, mx.array | None]:
    R = q.shape[0]
    T_s = k_slab.shape[0]
    if T_s == 0:
        empty_idx = mx.full((R, topk), -1, dtype=mx.int32)
        empty_cb = mx.full((R, 0), -1, dtype=mx.int32) if is_candidate_source else None
        return empty_idx, empty_cb

    dense_mode = os.environ.get("DEEPINFER_DENSE_MODE", "auto")
    score_bytes = 2 * R * T_s * (q.shape[1] + 1)
    high_pressure = (
        score_bytes >= 1 << 30
        and q.shape[1:] == (32, 128)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and mx.get_active_memory() + score_bytes > mx.device_info()["max_recommended_working_set_size"]
    )
    chunk_keys = int(os.environ.get("DEEPINFER_DENSE_CHUNK_KEYS", str(DENSE_CHUNK_KEYS)))
    can_chunk_tokens = (
        not is_candidate_source
        and T_s > chunk_keys
        and T_s >= 32768
        and R >= 4
        and topk <= 512
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
    )

    # #01: Chunked scoring + local Top-K fusion cuts [R, T] score peak by 58–77%,
    # but on M4 (f850893) regressed latency +9.6–17.7% vs `tiled` due to extra per-chunk
    # GEMM/radix/gather launches (and existing `block` already hits 196 MiB peak at 262K).
    # Keep chunked paths opt-in via DEEPINFER_DENSE_MODE=chunked|chunked_online|block_chunked.
    if can_chunk_tokens and dense_mode in ("chunked", "chunked_online", "block_chunked"):
        mask_slice = cand_mask_slice[:, :T_s] if (uses_candidates and cand_mask_slice is not None) else None
        idx = _dense_chunked_topk(
            q, w, vis, k_slab, topk,
            chunk_keys=chunk_keys,
            cand_mask_slice=mask_slice,
            online_merge=(dense_mode == "chunked_online"),
            profile=profile,
        )
        return idx, None

    # #14: L20 dual-output chunked path (independent token Top-512 + aligned 8-key block Top-2048).
    # Kept opt-in until M4 L20 dual-output benchmarks confirm no latency regression vs `tiled`.
    l20_dual_env = os.environ.get("DEEPINFER_L20_DUAL_CHUNKED", "0")
    if (
        is_candidate_source
        and l20_dual_env != "0"
        and T_s > chunk_keys
        and T_s >= 32768
        and R >= 4
        and topk <= 512
        and cand_block_size == 8
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and (l20_dual_env == "force" or dense_mode in ("chunked", "block_chunked"))
    ):
        return _dense_l20_dual_chunked(
            q, w, vis, k_slab, topk, cand_topk_blocks, cand_block_size, chunk_keys=chunk_keys, profile=profile
        )

    # Exact L20 block-first dual output (xieshubin2020, Issue #12; opt-in DEEPINFER_L20_BLOCK_FIRST=1).
    # Chip-agnostic: exact whenever cand_topk_blocks >= topk + 1 and cand_block_size == 8.
    if (
        os.environ.get("DEEPINFER_L20_BLOCK_FIRST") == "1"
        and is_candidate_source and not uses_candidates
        and dense_mode == "auto" and not high_pressure
        and topk > 0 and cand_topk_blocks >= topk + 1 and cand_block_size == 8
        and R >= 1 and T_s >= 32 and T_s % 32 == 0
        and q.shape[1:] == (32, 128) and w.shape == q.shape[:2] and k_slab.shape[1:] == (128,)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and mx.metal.is_available() and mx.default_device() == mx.gpu
    ):
        if profile is not None:
            profile.setdefault("dense_mode", []).append("l20_block_first")
        return _l20_block_first(q, w, vis, k_slab, topk=topk, cand_topk_blocks=cand_topk_blocks)

    if (
        is_candidate_source and not uses_candidates and not high_pressure
        and topk == 512 and cand_topk_blocks == 2048 and cand_block_size == 8
        and T_s >= 131072 and _m5_candidate_shape(q, w, k_slab, vis)
    ):
        from . import _m5_candidates as m5

        certified, q, k_slab = m5.checked_inputs(q, k_slab)
        if certified:
            if profile is not None:
                profile.setdefault("dense_mode", []).append("m5_l20")
            return _m5_l20_certified(q, w, vis, k_slab)

    # PR #20 M5-only exact tiles (strictly gated on M5 + DEEPINFER_M5_EXACT_TILES=1).
    if (
        not is_candidate_source
        and not uses_candidates
        and topk == 512
        and R >= 64
        and T_s >= 131072
        and q.shape[1:] == (32, 128)
        and w.shape == q.shape[:2]
        and k_slab.shape[1:] == (128,)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and not high_pressure
        and os.environ.get("DEEPINFER_M5_EXACT_TILES") == "1"
        and _on_m5_gpu()
    ):
        from ._m5_exact_tiles import run as exact_tiles
        return exact_tiles(q, w, vis.astype(mx.int32), k_slab, radix_topk_sorted, _METAL_HEADER, profile), None

    # PR #20 chip-agnostic 32-key block-max pre-screen (opt-in: DEEPINFER_BLOCK_PRESCREEN=1|recompute).
    prescreen_mode = os.environ.get("DEEPINFER_BLOCK_PRESCREEN", "0")
    if (
        prescreen_mode == "recompute"
        and not is_candidate_source
        and not uses_candidates
        and topk == 512
        and T_s > 16896
        and q.shape[1:] == (32, 128)
        and w.shape == q.shape[:2]
        and k_slab.shape[1:] == (128,)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
    ):
        if profile is not None:
            profile.setdefault("dense_mode", []).append("block_prescreen_recompute")
        return block_prescreen_recompute_topk(q, w, vis, k_slab, topk), None

    # Ordinary dense slabs only. Preserve the memory fallback, queue and explicit scoring modes.
    if (
        os.environ.get("DEEPINFER_M4_PRO_MAX8") == "1"
        and dense_mode == "auto" and prescreen_mode == "0" and not high_pressure
        and os.environ.get("DEEPINFER_INDEXER_QUEUE") != "1"
        and not (is_candidate_source or uses_candidates) and topk == 512
        and R in (16, 256) and 131072 <= T_s <= 262272
        and q.shape == (R, 32, 128) and w.shape == (R, 32) and k_slab.shape == (T_s, 128)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and mx.metal.is_available() and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == "Apple M4 Pro"
    ):
        if profile is not None:
            profile.setdefault("dense_mode", []).append("m4_pro_max8")
        return _m4_pro_max8_topk(q, w, vis, k_slab), None

    # Opt-in base M4. Keep explicit modes, candidate consumers and pressure fallbacks intact.
    if (
        os.environ.get("DEEPINFER_M4_ROW_TOPK") == "1"
        and dense_mode == "auto" and prescreen_mode == "0" and not high_pressure
        and os.environ.get("DEEPINFER_INDEXER_QUEUE") != "1"
        and not uses_candidates and (not is_candidate_source or (cand_topk_blocks, cand_block_size) == (2048, 8))
        and topk == 512 and 16 <= R <= SLAB_QUERIES and SLC_KEY_TILE <= T_s <= 262272
        and q.shape[1:] == (32, 128) and w.shape == q.shape[:2] and k_slab.shape[1:] == (128,)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and mx.metal.is_available() and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == "Apple M4"
    ):
        if profile is not None:
            profile.setdefault("dense_mode", []).append("m4_row_topk")
        return _m4_row_topk(q, w, vis, k_slab, is_candidate_source, profile=profile)

    # PR #25: opt-in base Apple M6 MPP dispatch (reuses PR #16 scorer & PR #20 exact tiles).
    if (
        os.environ.get("DEEPINFER_M6_MPP") == "1"
        and dense_mode in ("auto", "tiled") and prescreen_mode == "0"
        and not (is_candidate_source or uses_candidates or high_pressure)
        and topk == 512 and 16 <= R <= SLAB_QUERIES
        and SLC_KEY_TILE <= T_s <= 262272
        and q.shape[1:] == (32, 128) and w.shape == q.shape[:2] and k_slab.shape[1:] == (128,)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and mx.metal.is_available() and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == "Apple M6"
    ):
        tiled = _m6_use_tiles(R, T_s)
        if profile is not None:
            profile.setdefault("dense_mode", []).append("m6_mpp_tiles" if tiled else "m6_mpp_dense")
        if tiled:
            from ._m5_exact_tiles import run as exact_tiles
            return exact_tiles(q, w, vis.astype(mx.int32), k_slab, radix_topk_sorted, _METAL_HEADER), None
        scores = _mpp_dense_scores(q, w, k_slab)
        return radix_topk_sorted(scores, vis, topk, pad_to=topk), None

    # Legacy/L20/small-slab exact dense paths (kept intact as reference & fallback).
    if dense_mode == "block" or (dense_mode == "auto" and high_pressure):
        scores = _dense_block_scores(q, w, k_slab, vis)
        if profile is not None:
            profile.setdefault("dense_mode", []).append("block")
    elif (
        dense_mode == "auto"
        and score_bytes >= 1 << 30
        and R > 33
        and not (is_candidate_source or uses_candidates)
        and q.shape[1:] == (32, 128)
        and w.shape == q.shape[:2]
        and k_slab.shape[1:] == (128,)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and prescreen_mode == "0"
        and os.environ.get("DEEPINFER_INDEXER_QUEUE") == "1"
        and os.environ.get("DEEPINFER_M5_DENSE") != "1"
        and os.environ.get("DEEPINFER_M5_EXACT_TILES") != "1"
    ):
        # PR #15: opt-in bounded-queue scorer; explicit modes and high_pressure keep priority.
        scores = _queued_dense_scores(q, w, k_slab)
        if profile is not None:
            profile.setdefault("dense_mode", []).append("queued")
    elif (
        dense_mode == "auto" and os.environ.get("DEEPINFER_M2_MAX_PACKED_Q") == "1"
        and prescreen_mode == "0" and not (is_candidate_source or uses_candidates)
        and topk == 512 and 16 <= R <= 256 and R % 4 == 0
        and q.shape[1:] == (32, 128) and w.shape == q.shape[:2]
        and SLC_KEY_TILE <= T_s <= 262272 and k_slab.shape[1:] == (128,)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and mx.metal.is_available() and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == "Apple M2 Max"
    ):
        scores = _m2_max_dense_scores(q, w, k_slab, vis)
        if profile is not None:
            profile.setdefault("dense_mode", []).append("m2_max_packed_q")
    elif (
        # PR #26 (wangruiping): opt-in Apple M4 Max 4-query shared-tile dense scorer.
        dense_mode == "auto" and os.environ.get("DEEPINFER_M4_MAX_DENSE") == "1"
        and prescreen_mode == "0" and not (is_candidate_source or uses_candidates)
        and topk == 512 and q.shape == (256, 32, 128) and w.shape == q.shape[:2]
        and 32768 <= T_s <= 262272 and T_s % 32 == 0 and k_slab.shape[1:] == (128,)
        and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
        and mx.metal.is_available() and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == "Apple M4 Max"
    ):
        scores = _m4_max_dense_scores(q, w, k_slab, vis)
        if profile is not None:
            profile.setdefault("dense_mode", []).append("m4_max_dense32")
    else:
        # PR #24: opt-in pair-wise tile evaluation for Apple M1 Pro long dense slabs.
        eval_pairs = (
            dense_mode == "auto" and os.environ.get("DEEPINFER_M1_PRO_PAIRS") == "1"
            and not is_candidate_source and not uses_candidates and topk == 512
            and T_s >= 8 * SLC_KEY_TILE and q.shape == (256, 32, 128)
            and w.shape == q.shape[:2] and k_slab.shape[1:] == (128,)
            and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
            and mx.metal.is_available() and mx.default_device() == mx.gpu
            and mx.device_info().get("device_name") == "Apple M1 Pro"
        )
        scores = _dense_slc_scores(q, w, k_slab, profile=profile, eval_pairs=eval_pairs)
        if profile is not None:
            profile.setdefault("dense_mode", []).append("m1_pro_pairs" if eval_pairs else "tiled")
    cand_blocks = None
    if is_candidate_source:
        cand_blocks = select_candidate_block_ids(scores, vis, cand_topk_blocks, cand_block_size)
    elif uses_candidates and cand_mask_slice is not None:
        scores = _masked_scores(scores, cand_mask_slice[:, :T_s])

    if prescreen_mode == "1" and not is_candidate_source and topk == 512 and T_s > 16896:
        if profile is not None:
            profile.setdefault("dense_mode", []).append("block_prescreen_gather")
        idx = block_prescreen_topk_from_scores(scores, vis, topk)
    else:
        idx = radix_topk_sorted(scores, vis, topk, pad_to=topk)
    return idx, cand_blocks


def _slab_cosines(q, w, visibility, threshold):
    """Read all long-slab admission decisions with one GPU fence per layer."""
    starts, scores = [], []
    for lo in range(0, len(q), SLAB_QUERIES):
        hi = min(len(q), lo + SLAB_QUERIES)
        if hi - lo < 16 or visibility[hi - 1] < max(threshold, 131072):
            continue
        stride = max(1, (hi - lo) // 32)
        queries = q[lo:hi:stride].astype(mx.float32)
        weights = w[lo:hi:stride].astype(mx.float32)
        n = queries.shape[0]
        vectors = (queries * mx.maximum(weights, 0)[..., None]).reshape(n, -1)
        vectors = vectors / mx.maximum(mx.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        scores.append((mx.sum(mx.square(vectors.sum(axis=0))) - n) / (n * (n - 1)))
        starts.append(lo)
    return dict(zip(starts, mx.stack(scores).tolist())) if scores else {}


def _paged_refine_overflow_rows(
    q_sub: mx.array,
    w_sub: mx.array,
    vis_sub: mx.array,
    k_slab: mx.array,
    keep_words_sub: mx.array,
    tile_counts_sub: mx.array,
    hot_scores_sub: mx.array,
    hot_keys: mx.array,
    topk: int,
    is_candidate_source: bool,
    cand_topk_blocks: int,
    page_budget: int,
) -> tuple[mx.array, mx.array | None, int]:
    """Exact multi-pass paged refinement for rows whose COMPLETE `keep_words` exceed `cap` (#07).

    Never truncates IDs: splits the bitmap into contiguous 4096-key tile pages, scores every
    surviving key exactly, and merges disjoint streams in ascending global ID order so exact
    `(bf16_score, -global_position)` tie-breaking is strictly preserved. For L20, maintains an
    independent 8-key block-max across HOT + all pages.
    """
    import numpy as np

    B = q_sub.shape[0]
    T_s = k_slab.shape[0]
    n_tiles = tile_counts_sub.shape[1]
    k_eff = min(topk, T_s)

    # Seed running exact winners from visible HOT keys.
    # Mask invalid/invisible HOT IDs to -1 BEFORE gather so rows with < k_eff visible
    # HOT keys can never leak an invisible key ID into run_ids.
    hot_valid = (hot_keys >= 0)[None, :] & (hot_keys[None, :] < vis_sub[:, None])
    hot_ids_masked = mx.where(hot_valid, hot_keys[None, :], -1)
    hot_masked_sc = _masked_scores(hot_scores_sub, hot_valid)
    hot_vis_n = mx.full((B,), hot_keys.shape[0], mx.int32)
    sel_h = radix_topk_sorted(hot_masked_sc, hot_vis_n, min(k_eff, hot_keys.shape[0]))
    safe_h = mx.maximum(sel_h, 0)
    run_ids = mx.where(sel_h < 0, -1, mx.take_along_axis(hot_ids_masked, safe_h, axis=1))
    run_sc = _masked_scores(mx.take_along_axis(hot_masked_sc, safe_h, axis=1), run_ids >= 0)

    nb = (T_s + 7) // 8
    blk_keys_acc: mx.array | None = None
    if is_candidate_source:
        empty_surv = mx.zeros((B, 1), dtype=mx.bfloat16)
        empty_ids = mx.full((B, 1), -1, dtype=mx.int32)
        zeros_b = mx.zeros((B,), dtype=mx.int32)
        _, blk_keys_acc = _l20_sparse_blockmax_mono_kernel()(
            inputs=[hot_scores_sub, hot_keys, empty_surv, empty_ids, zeros_b, zeros_b, vis_sub, mx.array([nb], mx.int32)],
            grid=(B * 128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(B, nb), (B, nb)], output_dtypes=[mx.bfloat16, mx.uint32],
        )

    tc_np = np.asarray(tile_counts_sub)
    row_max_per_tile = tc_np.max(axis=0) if B > 0 and n_tiles > 0 else np.zeros((0,), dtype=np.int32)
    zeros_ov = mx.zeros((B,), dtype=mx.int32)

    # Partition tiles [0, n_tiles) into pages where max survivors per row <= page_budget.
    pages: list[tuple[int, int, int]] = []
    t0 = 0
    while t0 < n_tiles:
        running_sum = 0
        t1 = t0
        while t1 < n_tiles:
            nxt = int(row_max_per_tile[t1])
            if t1 > t0 and running_sum + nxt > page_budget:
                break
            running_sum += nxt
            t1 += 1
        if running_sum > 0:
            pages.append((t0, t1, running_sum))
        t0 = t1

    empty_hot_keys = mx.full((1,), -1, dtype=mx.int32)
    empty_hot_sc = mx.full((B, 1), -mx.inf, dtype=mx.bfloat16)

    for tile_lo, tile_hi, page_max in pages:
        key_lo = tile_lo * 4096
        key_hi = min(T_s, tile_hi * 4096)
        w_lo = tile_lo * 128
        w_hi = min(keep_words_sub.shape[1], tile_hi * 128)
        words_p = keep_words_sub[:, w_lo:w_hi]
        ends_p = mx.cumsum(tile_counts_sub[:, tile_lo:tile_hi], axis=1)
        vis_local = mx.clip(vis_sub - key_lo, 0, key_hi - key_lo)
        pitch = max(1, page_max)
        p_scores, p_local_ids = _compact_refine_kernel()(
            inputs=[q_sub, w_sub, k_slab[key_lo:key_hi], words_p, ends_p, zeros_ov, vis_local, mx.array([pitch], mx.int32)],
            grid=((tile_hi - tile_lo) * 128, B, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(B, pitch), (B, pitch)],
            output_dtypes=[mx.bfloat16, mx.int32],
        )
        cnt_p = ends_p[:, -1]
        valid_slot = mx.arange(pitch, dtype=mx.int32)[None, :] < cnt_p[:, None]
        p_ids = mx.where(valid_slot & (p_local_ids >= 0), p_local_ids + key_lo, -1)
        p_sc = _masked_scores(p_scores, p_ids >= 0)

        if is_candidate_source and blk_keys_acc is not None:
            _, blk_p = _l20_sparse_blockmax_mono_kernel()(
                inputs=[empty_hot_sc, empty_hot_keys, p_sc, p_ids, cnt_p, zeros_ov, vis_sub, mx.array([nb], mx.int32)],
                grid=(B * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(B, nb), (B, nb)], output_dtypes=[mx.bfloat16, mx.uint32],
            )
            blk_keys_acc = mx.maximum(blk_keys_acc, blk_p)

        # Exact tie-breaking merge: sort concatenated disjoint IDs ascending before radix Top-K.
        cat_ids = mx.concatenate([run_ids, p_ids], axis=1)
        cat_sc = mx.concatenate([run_sc, p_sc], axis=1)
        sort_key = mx.where(cat_ids < 0, T_s + 1, cat_ids)
        order = mx.argsort(sort_key, axis=1)
        sorted_ids = mx.take_along_axis(cat_ids, order, axis=1)
        sorted_sc = mx.take_along_axis(cat_sc, order, axis=1)
        sel = radix_topk_sorted(sorted_sc, mx.full((B,), sorted_sc.shape[1], mx.int32), k_eff)
        safe_sel = mx.maximum(sel, 0)
        run_ids = mx.where(sel < 0, -1, mx.take_along_axis(sorted_ids, safe_sel, axis=1))
        run_sc = _masked_scores(mx.take_along_axis(sorted_sc, safe_sel, axis=1), sel >= 0)

    if run_ids.shape[1] < topk:
        run_ids = mx.concatenate([run_ids, mx.full((B, topk - run_ids.shape[1]), -1, dtype=mx.int32)], axis=-1)

    cand_blocks = None
    if is_candidate_source and blk_keys_acc is not None:
        vis_nb = mx.minimum(nb, mx.maximum(0, (vis_sub + 7) // 8))
        # Compare monotone integers across pages: mx.maximum on BF16 also
        # flushes subnormals. Invert bf16_to_monotone_key only once.
        bits = mx.where(blk_keys_acc >= 0x8000, blk_keys_acc & 0x7fff, 0xffff - blk_keys_acc)
        scores = bits.astype(mx.uint16).view(mx.bfloat16)
        cand_blocks = radix_topk_sorted(scores, vis_nb, min(cand_topk_blocks, nb))
    return run_ids, cand_blocks, len(pages)


def _bucket_dense_recover(
    q: mx.array,
    w: mx.array,
    vis: mx.array,
    host_vis_slab,
    bad_rows,
    k_slab: mx.array,
    topk: int,
    is_candidate_source: bool,
    cand_topk_blocks: int,
    cand_block_size: int,
    profile=None,
) -> tuple[mx.array, mx.array | None, int]:
    """Group failed rows by similar visible length for dense recovery, preserving exact order (#07)."""
    import numpy as np

    bad_arr = np.asarray(bad_rows, dtype=np.int32)
    T_s = k_slab.shape[0]
    row_vis = np.minimum(T_s, np.maximum(0, np.asarray(host_vis_slab[bad_arr], dtype=np.int32)))
    order = np.argsort(row_vis, kind="stable")
    sorted_bad = bad_arr[order]
    sorted_vis = row_vis[order]

    # Split into up to 4 length buckets when spread exceeds 16,384 keys so short rows trim early.
    buckets: list[np.ndarray] = []
    start = 0
    while start < len(sorted_bad):
        v_lo = int(sorted_vis[start])
        end = start + 1
        while end < len(sorted_bad) and (int(sorted_vis[end]) - v_lo <= 16384 or len(buckets) >= 3):
            end += 1
        buckets.append(sorted_bad[start:end])
        start = end

    out_idx = mx.full((len(bad_arr), topk), -1, dtype=mx.int32)
    out_cb = mx.full((len(bad_arr), min(cand_topk_blocks, max(1, (T_s + cand_block_size - 1) // cand_block_size))), -1, dtype=mx.int32) if is_candidate_source else None
    pos_map = {int(r): i for i, r in enumerate(bad_arr.tolist())}
    recomputed_keys = 0

    for b_rows in buckets:
        b_len = int(np.minimum(T_s, np.maximum(0, host_vis_slab[b_rows])).max())
        b_mx = mx.array(b_rows, dtype=mx.int32)
        idx_b, cb_b = _dense_slab(
            q[b_mx], w[b_mx], vis[b_mx], k_slab[:b_len], topk,
            is_candidate_source, cand_topk_blocks, cand_block_size, False, None,
            profile=profile,
        )
        recomputed_keys += len(b_rows) * b_len
        dst_pos = mx.array([pos_map[int(r)] for r in b_rows.tolist()], dtype=mx.int32)
        out_idx[dst_pos] = idx_b
        if is_candidate_source and out_cb is not None and cb_b is not None:
            if cb_b.shape[1] < out_cb.shape[1]:
                cb_b = mx.concatenate([cb_b, mx.full((len(b_rows), out_cb.shape[1] - cb_b.shape[1]), -1, dtype=mx.int32)], axis=-1)
            out_cb[dst_pos] = cb_b
    return out_idx, out_cb, recomputed_keys


def _dosa_slab(
    q: mx.array,
    w: mx.array,
    vis: mx.array,
    k_slab: mx.array,
    k_rho_slab: mx.array,
    k_sample: mx.array,
    topk: int,
    is_candidate_source: bool,
    cand_topk_blocks: int,
    cand_block_size: int,
    carry_vote_ids: mx.array | None,
    common_vis: int,
    cosine: float | None,
    profile=None,
    policy: DosaPolicyConfig | None = None,
) -> tuple[mx.array, mx.array | None, mx.array | None]:
    """Run GPU Certified DoSA-Metal on one causal query slab `[R, 32, 128]` over `k_slab [T_s, 128]`.
    Returns `(topk_idx, cand_blocks_or_None, next_vote_ids)`."""
    R = q.shape[0]
    T_s = k_slab.shape[0]
    cfg = policy or _lookup_dosa_policy(R, T_s, is_candidate_source)

    # Policy table may route small/unfavorable buckets directly to dense (#03).
    if not cfg.use_dosa:
        if profile is not None:
            profile.setdefault("decisions", []).append(dict(decision="dense_policy", rows=R, keys=T_s, screen_p=cfg.screen_p))
        idx, cb = _dense_slab(
            q, w, vis, k_slab, topk, is_candidate_source, cand_topk_blocks, cand_block_size, False, None, profile=profile
        )
        return idx, cb, None

    # If common prefix is too small for HOT seed, fall back cleanly to exact dense SLC scan
    min_common = (cand_topk_blocks + 512) * 8 if is_candidate_source else 4096
    if common_vis < min_common or R < 4:
        idx, cb = _dense_slab(
            q, w, vis, k_slab, topk, is_candidate_source, cand_topk_blocks, cand_block_size, False, None, profile=profile
        )
        return idx, cb, idx

    # HOT votes transfer poorly when queries point in unrelated directions.
    # The squared resultant gives mean pairwise cosine in O(R*H*D), with
    # no R x R matrix. This dispatch heuristic never masks a single key.
    if T_s >= 131072 and cosine is not None:
        if profile is not None:
            profile.setdefault("query_cosine", []).append(cosine)
        if cosine < cfg.min_cosine:
            if profile is not None:
                profile.setdefault("decisions", []).append(dict(decision="dense_cosine", rows=R, keys=T_s, cosine=cosine, min_cosine=cfg.min_cosine))
            idx, cb = _dense_slab(
                q, w, vis, k_slab, topk, is_candidate_source, cand_topk_blocks, cand_block_size, False, None, profile=profile
            )
            return idx, cb, None

    # 1. Choose HOT seed (reuse previous slab's voted Top-K IDs if available; else `cfg.anchors` anchor queries!)
    if carry_vote_ids is None:
        n_anc_q = min(R, max(1, cfg.anchors))
        if n_anc_q == 1:
            anc_idx = [R // 2]
        else:
            anc_idx = sorted({(i * (R - 1)) // (n_anc_q - 1) for i in range(n_anc_q)})
        anchors = mx.array(anc_idx, dtype=mx.int32)
        q_anc = q[anchors]
        w_anc = w[anchors]
        sc_anc = _dense_slc_scores(q_anc, w_anc, k_slab[:common_vis])
        vis_anc = mx.full((len(anc_idx),), common_vis, dtype=mx.int32)
        vote_k = max(cfg.seed_k, 2048 if is_candidate_source else 1024)
        vote_ids = radix_topk_sorted(sc_anc, vis_anc, min(vote_k, common_vis))
    else:
        vote_ids = carry_vote_ids

    if is_candidate_source:
        S_hot = min(6144, max(2560, ((common_vis // 80 + 127) // 128) * 128))
        S_hot = min(S_hot, common_vis // 8)
        K_tau = cand_topk_blocks  # 2048-th distinct-block score certifies BOTH Top-512 & Top-2048 blocks!
        params = mx.array([common_vis, S_hot, 128, 768], dtype=mx.int32)
        nb_common = max(1, common_vis // 8)
        hot_keys, is_hot, _, _ = _vote_distinct_block_hot_keys_kernel()(
            inputs=[vote_ids, params, k_rho_slab],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(S_hot,), (T_s,), (nb_common,), (nb_common,)],
            output_dtypes=[mx.int32, mx.uint8, mx.uint32, mx.uint8],
        )
    else:
        S_hot = min(4096, max(2048, ((common_vis // 128 + 127) // 128) * 128))
        S_hot = min(S_hot, common_vis)
        K_tau = topk  # 512
        if 65536 <= common_vis < (1 << 25):
            hot_keys, is_hot = _parallel_hot_keys(vote_ids, common_vis, S_hot, T_s)
        else:
            params = mx.array([common_vis, S_hot, 128, 896], dtype=mx.int32)
            hot_keys, is_hot, _ = _vote_hot_keys_kernel()(
                inputs=[vote_ids, params, k_rho_slab],
                grid=(128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(S_hot,), (T_s,), (common_vis,)],
                output_dtypes=[mx.int32, mx.uint8, mx.uint32],
            )

    # 2. Score HOT keys exactly -> extract certified pre-rounding threshold tau_pre [R]
    k_hot = k_slab[mx.maximum(hot_keys, 0)]
    hot_scores = index_head_sum(mx.einsum("lhd,sd->lhs", q, k_hot), w)
    tau_pre, seed_ok = _seed_tau_kernel()(
        inputs=[hot_scores, hot_keys, vis, mx.array([K_tau], dtype=mx.int32)],
        grid=(R * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R,), (R,)],
        output_dtypes=[mx.float32, mx.uint8],
    )

    # 3. Metal Direct-ABS + Multi-Anchor NNLS + Exact Hypercube Planner + Screen
    # #10: Per-row certificate family bucketing (skipped when all rows share one family!).
    base_P = cfg.screen_p if cfg.screen_p is not None else (DOSA_L20_P if is_candidate_source else DOSA_SCREEN_P)
    fam_mode = os.environ.get("DEEPINFER_DOSA_FAMILY_BUCKETING", "auto")
    use_families = (fam_mode == "1") or (fam_mode == "auto" and R >= 32 and os.environ.get("DEEPINFER_DOSA_POLICY", "auto") != "legacy")
    sync_mode = os.environ.get("DEEPINFER_DOSA_SYNC_MODE", "gpu_min")
    host_syncs = 0

    def _plan_and_screen_subset(q_sub, w_sub, seed_ok_sub, vis_sub, P_val):
        R_sub = q_sub.shape[0]
        P_anc_sub = P_val - 2
        q_scr_s, we_s, wc_s, cs_s, us_s, gr_s, ef_s, ad_s = _plan_dosa_kernel()(
            inputs=[q_sub, w_sub, k_sample, seed_ok_sub],
            template=[("P", P_val)],
            grid=(R_sub * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (R_sub, P_val, 128), (R_sub, P_anc_sub), (R_sub, P_anc_sub),
                (R_sub,), (R_sub,), (R_sub,), (R_sub,), (R_sub,),
            ],
            output_dtypes=[
                mx.bfloat16, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32, mx.uint8,
            ],
        )

        def _screen_range(t0, t1):
            kt_len = t1 - t0
            nw_chunk = (kt_len + 31) // 32
            use_fused_scr = (
                os.environ.get("DEEPINFER_DOSA_FUSED_SCREEN", "0") == "1"
                and (kt_len % 32 == 0)
            )
            if use_fused_scr:
                return _fused_screen_dot_ballot_kernel()(
                    inputs=[
                        q_scr_s, k_slab[t0:t1], we_s, wc_s, cs_s, us_s, gr_s, ef_s,
                        ad_s, tau_pre_sub, k_rho_slab, is_hot, vis_sub,
                        mx.array([t0], dtype=mx.int32), mx.array([kt_len], dtype=mx.int32),
                    ],
                    grid=(nw_chunk * 128, R_sub, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(R_sub, nw_chunk)],
                    output_dtypes=[mx.uint32],
                )[0]
            dots_chunk = mx.einsum("lpd,td->lpt", q_scr_s, k_slab[t0:t1])
            return _screen_bitmask_simd_kernel()(
                inputs=[
                    dots_chunk, we_s, wc_s, cs_s, us_s, gr_s, ef_s,
                    ad_s, tau_pre_sub, k_rho_slab, is_hot, vis_sub, mx.array([t0], dtype=mx.int32),
                ],
                grid=(nw_chunk * 32, R_sub, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(R_sub, nw_chunk)],
                output_dtypes=[mx.uint32],
            )[0]

        return ad_s, _screen_range

    families = _classify_certificate_families(q, w, base_P) if use_families else {base_P: list(range(R))}
    if use_families:
        host_syncs += 1
    non_empty_fams = [p_k for p_k, rows_k in families.items() if rows_k]
    single_family = (len(non_empty_fams) == 1) and (non_empty_fams[0] > 0)
    if profile is not None:
        profile.setdefault("family_buckets", []).append(dict(
            buckets={int(k): len(v) for k, v in families.items()},
            skipped_sort=single_family,
        ))

    surv_frac = cfg.cap_frac
    cap = min(T_s, max(2048, ((int(T_s * surv_frac) + 255) // 256) * 256))
    screen_kt = 32768
    nw_total = (T_s + 31) // 32

    if single_family or not use_families:
        P = non_empty_fams[0] if single_family else base_P
        tau_pre_sub = tau_pre
        admit, screen = _plan_and_screen_subset(q, w, seed_ok, vis, P)

        # Pilot decision (#03 / #12): single compact GPU reduction in gpu_min mode.
        if T_s >= 131072 and os.environ.get("DEEPINFER_DOSA_POLICY", "auto") != "force":
            sample = 4096
            start = (common_vis // 2 // 32) * 32
            pilot = screen(start, start + sample)
            limit = max(1, (cap * sample + T_s - 1) // T_s)
            pilot_counts = _tile_counts(pilot)[:, 0]
            failed = (pilot_counts > limit) | (admit == 0)
            valid_f = (~failed).astype(mx.int32)
            if sync_mode == "gpu_min":
                summary = mx.stack([
                    mx.sum(failed.astype(mx.int32)),
                    mx.sum(pilot_counts * valid_f),
                    mx.sum(valid_f),
                ])
                mx.eval(summary)
                host_syncs += 1
                rejected = int(summary[0].item())
                sum_valid = float(summary[1].item())
                cnt_valid = int(summary[2].item())
                est_surv_rate = (sum_valid / (cnt_valid * sample)) if cnt_valid > 0 else 1.0
            else:
                mx.eval(pilot_counts, failed)
                host_syncs += 1
                import numpy as np
                pc_np = np.asarray(pilot_counts, dtype=np.float64)
                fl_np = np.asarray(failed, dtype=bool)
                rejected = int(fl_np.sum())
                valid_mask = ~fl_np
                est_surv_rate = float(pc_np[valid_mask].mean() / sample) if valid_mask.any() else 1.0
            est_ov_frac = float(rejected) / float(R)
            est_sparse, est_dense = _estimate_dosa_remaining_vs_dense(
                R, T_s, sample, est_surv_rate, est_ov_frac, P, is_candidate_source
            )
            if profile is not None:
                profile.setdefault("pilot_failed_rows", []).append(rejected)
                profile.setdefault("pilot_estimates", []).append(dict(
                    est_survivor_rate=est_surv_rate,
                    est_overflow_frac=est_ov_frac,
                    est_sparse_cost=est_sparse,
                    est_dense_cost=est_dense,
                    screen_p=P,
                    anchors=cfg.anchors,
                    seed_k=cfg.seed_k,
                ))
            cost_reject = (
                os.environ.get("DEEPINFER_DOSA_POLICY", "auto") != "legacy"
                and est_sparse >= est_dense * cfg.pilot_margin
            )
            if rejected * 8 > R or cost_reject:
                if profile is not None:
                    profile.setdefault("decisions", []).append(dict(
                        decision="dense_pilot_cost" if cost_reject else "dense_pilot_overflow",
                        rows=R, keys=T_s, rejected=rejected,
                    ))
                    profile["host_syncs"] = profile.get("host_syncs", 0) + host_syncs
                idx, cb = _dense_slab(
                    q, w, vis, k_slab, topk, is_candidate_source, cand_topk_blocks, cand_block_size, False, None, profile=profile
                )
                return idx, cb, None
        elif T_s >= 131072:
            sample = 4096
            start = (common_vis // 2 // 32) * 32
            pilot = screen(start, start + sample)
            if profile is not None:
                pilot_counts = _tile_counts(pilot)[:, 0]
                limit = max(1, (cap * sample + T_s - 1) // T_s)
                rejected = int(mx.sum((pilot_counts > limit) | (admit == 0)).item())
                host_syncs += 1
                profile.setdefault("pilot_failed_rows", []).append(rejected)

        def tiles(lo, hi):
            return [screen(t, min(hi, t + screen_kt)) for t in range(lo, hi, screen_kt)]

        if T_s >= 131072:
            word_chunks = tiles(0, start) + [pilot] + tiles(start + sample, T_s)
        else:
            word_chunks = tiles(0, T_s)
        keep_words = word_chunks[0] if len(word_chunks) == 1 else mx.concatenate(word_chunks, axis=-1)
    else:
        # Multi-family certified screen: each family uses its own certified P; scatter into shared keep_words.
        keep_words = mx.zeros((R, nw_total), dtype=mx.uint32)
        admit = mx.zeros((R,), dtype=mx.uint8)
        for p_fam, rows_fam in sorted(families.items()):
            r_mx = mx.array(rows_fam, dtype=mx.int32)
            if p_fam == 0:
                # Unadmissible rows stay admit=0 -> routed to exact dense recovery!
                continue
            tau_pre_sub = tau_pre[r_mx]
            ad_sub, scr_sub = _plan_and_screen_subset(q[r_mx], w[r_mx], seed_ok[r_mx], vis[r_mx], p_fam)
            wc_sub = [scr_sub(t, min(T_s, t + screen_kt)) for t in range(0, T_s, screen_kt)]
            kw_sub = wc_sub[0] if len(wc_sub) == 1 else mx.concatenate(wc_sub, axis=-1)
            keep_words[r_mx] = kw_sub
            admit[r_mx] = ad_sub

    # Fixed-size gathers balance work better. When their worst-case scratch
    # would exceed Metal's working set, allocate only the observed peak.
    scratch = R * cap * 6  # int32 ID + BF16 score
    fused = mx.get_active_memory() + scratch > mx.device_info()["max_recommended_working_set_size"]
    tile_counts_all = None
    if fused:
        tile_counts_all = _tile_counts(keep_words)
        ends = mx.cumsum(tile_counts_all, axis=1)
        counts = ends[:, -1]
        overflow = ((counts > cap) | (admit == 0)).astype(mx.int32)
    else:
        surv_ids, counts, overflow = _compact_bitmask_kernel()(
            inputs=[keep_words, admit, mx.array([cap], dtype=mx.int32)],
            grid=(R * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(R, cap), (R,), (R,)],
            output_dtypes=[mx.int32, mx.int32, mx.int32],
        )
    import numpy as np

    # #12: GPU-resident status reduction avoids full-row host readbacks on clean slabs (ov_cnt == 0).
    if sync_mode == "gpu_min":
        status = _reduce_row_status_kernel()(
            inputs=[counts, overflow, admit, mx.array([cap], dtype=mx.int32)],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(5,)],
            output_dtypes=[mx.int32],
        )[0]
        mx.eval(status)
        host_syncs += 1
        ov_cnt = int(status[0].item())
        num_fail_cnt = int(status[1].item())
        cap_fail_cnt = int(status[2].item())
        max_cnt = int(status[3].item())
        sum_valid = int(status[4].item())
        valid_cnt = R - ov_cnt
        if ov_cnt == 0:
            bad_rows = np.zeros((0,), dtype=np.int32)
            num_fail_rows = bad_rows
            cap_fail_rows = bad_rows
            scratch_fail_cnt = 0
            survivors = None
        else:
            mx.eval(counts, overflow, admit)
            host_syncs += 1
            admit_np = np.asarray(admit, dtype=np.uint8)
            counts_np = np.asarray(counts, dtype=np.int32)
            ov_np = np.asarray(overflow, dtype=np.int32)
            fail_reason = np.zeros(R, dtype=np.uint8)
            fail_reason[admit_np == 0] |= FAIL_NUMERICAL
            fail_reason[(admit_np != 0) & (ov_np != 0)] |= FAIL_CAP_OVERFLOW
            if fused:
                fail_reason[(admit_np != 0) & (counts_np > cap)] |= (FAIL_CAP_OVERFLOW | FAIL_SCRATCH)
            scratch_fail_cnt = int(np.count_nonzero((fail_reason & FAIL_SCRATCH) != 0))
            bad_rows = np.flatnonzero(fail_reason != 0)
            num_fail_rows = np.flatnonzero((fail_reason & FAIL_NUMERICAL) != 0)
            cap_fail_rows = np.flatnonzero(((fail_reason & FAIL_CAP_OVERFLOW) != 0) & ((fail_reason & FAIL_NUMERICAL) == 0))
            survivors = counts_np.copy()
            survivors[bad_rows] = 0
    else:
        mx.eval(counts, overflow, admit)
        host_syncs += 1
        admit_np = np.asarray(admit, dtype=np.uint8)
        counts_np = np.asarray(counts, dtype=np.int32)
        ov_np = np.asarray(overflow, dtype=np.int32)
        # #07: Classify every row into distinct failure reasons; set FAIL_SCRATCH if fused workspace triggered overflow.
        fail_reason = np.zeros(R, dtype=np.uint8)
        fail_reason[admit_np == 0] |= FAIL_NUMERICAL
        fail_reason[(admit_np != 0) & (ov_np != 0)] |= FAIL_CAP_OVERFLOW
        if fused:
            fail_reason[(admit_np != 0) & (counts_np > cap)] |= (FAIL_CAP_OVERFLOW | FAIL_SCRATCH)
        bad_rows = np.flatnonzero(fail_reason != 0)
        num_fail_rows = np.flatnonzero((fail_reason & FAIL_NUMERICAL) != 0)
        cap_fail_rows = np.flatnonzero(((fail_reason & FAIL_CAP_OVERFLOW) != 0) & ((fail_reason & FAIL_NUMERICAL) == 0))
        ov_cnt = len(bad_rows)
        num_fail_cnt = len(num_fail_rows)
        cap_fail_cnt = len(cap_fail_rows)
        scratch_fail_cnt = int(np.count_nonzero((fail_reason & FAIL_SCRATCH) != 0))
        valid_cnt = R - ov_cnt
        survivors = counts_np.copy()
        survivors[bad_rows] = 0
        max_cnt = int(survivors.max()) if valid_cnt > 0 else 0
        sum_valid = int(survivors.sum())

    recovery_policy = os.environ.get("DEEPINFER_DOSA_RECOVERY", "tiered")
    # Post-screen decision: compare preserving valid rows + recovering failed rows vs full dense.
    use_full_dense = False
    if recovery_policy == "legacy":
        use_full_dense = ov_cnt * 8 > R
    elif ov_cnt == R:
        use_full_dense = cap_fail_cnt == 0 or num_fail_cnt == R
    elif ov_cnt * 8 > R:
        valid_surv_sum = float(sum_valid)
        cost_keep_valid = valid_surv_sum * 2.2 + float(num_fail_cnt) * float(T_s)
        cost_keep_valid += float(cap_fail_cnt) * float(T_s) * 0.9
        cost_all_dense = float(R) * float(T_s)
        use_full_dense = (valid_cnt == 0) or (cost_keep_valid >= cost_all_dense)

    if use_full_dense:
        if profile is not None:
            profile.setdefault("slabs", []).append(dict(
                rows=R, keys=T_s, overflow=ov_cnt,
                fail_numerical=num_fail_cnt, fail_cap_overflow=cap_fail_cnt, fail_scratch=scratch_fail_cnt,
                exact_survivors=sum_valid, peak=max_cnt, hot=S_hot, fused=fused,
                dense_recovery=True, recovery_mode="full_dense",
                valid_rows_preserved=0, recovered_paged_rows=0, recovered_dense_rows=R,
                recomputed_keys=R * T_s, paged_refine_passes=0, host_syncs=host_syncs,
            ))
            profile["host_syncs"] = profile.get("host_syncs", 0) + host_syncs
        idx_d, cb_d = _dense_slab(
            q, w, vis, k_slab, topk, is_candidate_source, cand_topk_blocks, cand_block_size, False, None, profile=profile
        )
        return idx_d, cb_d, None

    any_overflow = ov_cnt > 0
    refine_mode = "q1"
    if valid_cnt > 0:
        shared_cfg = os.environ.get("DEEPINFER_DOSA_SHARED_REFINE", "off")
        if fused and shared_cfg in ("q2", "q4", "auto"):
            grp = 4 if shared_cfg == "q4" else 2
            stats = _page_overlap_stats(keep_words, group=grp)
            host_syncs += 1
            if profile is not None:
                profile.setdefault("refine_overlap", []).append(stats)
            min_ov = 2.2 if grp == 4 else 1.6
            if shared_cfg in ("q2", "q4") or stats["overlap_ratio"] >= min_ov:
                pitch = max(1, max_cnt)
                n_groups = (R + grp - 1) // grp
                surv_scores, surv_ids = _shared_page_refine_kernel(grp)(
                    inputs=[q, w, k_slab, keep_words, ends, overflow, vis, mx.array([pitch], dtype=mx.int32)],
                    grid=(ends.shape[1] * 128, n_groups, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(R, pitch), (R, pitch)],
                    output_dtypes=[mx.bfloat16, mx.int32],
                )
                refine_mode = f"shared_q{grp}"
            else:
                pitch = max(1, max_cnt)
                surv_scores, surv_ids = _compact_refine_kernel()(
                    inputs=[q, w, k_slab, keep_words, ends, overflow, vis, mx.array([pitch], dtype=mx.int32)],
                    grid=(ends.shape[1] * 128, R, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(R, pitch), (R, pitch)],
                    output_dtypes=[mx.bfloat16, mx.int32],
                )
        elif fused:
            pitch = max(1, max_cnt)
            surv_scores, surv_ids = _compact_refine_kernel()(
                inputs=[q, w, k_slab, keep_words, ends, overflow, vis, mx.array([pitch], dtype=mx.int32)],
                grid=(ends.shape[1] * 128, R, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(R, pitch), (R, pitch)],
                output_dtypes=[mx.bfloat16, mx.int32],
            )
        else:
            groups = max(1, (max_cnt + 255) // 256)
            surv_scores = _compact_refine_kernel(False)(
                inputs=[q, w, k_slab, surv_ids, counts, overflow, vis],
                grid=(groups * 128, R, 1), threadgroup=(128, 1, 1),
                output_shapes=[(R, cap)], output_dtypes=[mx.bfloat16])[0]

        idx = _merge_hot_and_surv_topk_kernel()(
            inputs=[
                hot_scores, hot_keys, surv_scores, surv_ids, counts, overflow, vis,
                mx.array([topk], dtype=mx.int32),
            ],
            grid=(R * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(R, topk)],
            output_dtypes=[mx.int32],
        )[0]

        cand_blocks = None
        if is_candidate_source:
            nb = (T_s + 7) // 8
            blk_scores, _ = _l20_sparse_blockmax_mono_kernel()(
                inputs=[
                    hot_scores, hot_keys, surv_scores, surv_ids, counts, overflow, vis,
                    mx.array([nb], dtype=mx.int32),
                ],
                grid=(R * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(R, nb), (R, nb)],
                output_dtypes=[mx.bfloat16, mx.uint32],
            )
            vis_nb = mx.minimum(nb, mx.maximum(0, (vis + 7) // 8))
            cand_blocks = radix_topk_sorted(blk_scores, vis_nb, min(cand_topk_blocks, nb))
    else:
        idx = mx.full((R, topk), -1, dtype=mx.int32)
        nb = (T_s + 7) // 8
        cand_blocks = mx.full((R, min(cand_topk_blocks, nb)), -1, dtype=mx.int32) if is_candidate_source else None

    # #07: Tiered exact recovery without truncating any ID table.
    recovered_paged = 0
    recovered_dense = 0
    recomputed_keys = 0
    paged_passes = 0
    if any_overflow:
        host_vis_slab = np.asarray(vis, dtype=np.int32)
        dense_recover_rows = num_fail_rows
        if len(cap_fail_rows) > 0 and recovery_policy == "tiered":
            # Compute exact tile counts once for cap-overflow rows.
            if tile_counts_all is None:
                tile_counts_all = _tile_counts(keep_words)
            cap_mx = mx.array(cap_fail_rows, dtype=mx.int32)
            tc_cap = tile_counts_all[cap_mx]
            mx.eval(tc_cap)
            cap_totals = np.asarray(tc_cap, dtype=np.int64).sum(axis=1)
            # Only paged-refine rows whose exact survivor count is strictly cheaper than full dense.
            # Rows above 45% of T_s route to length-bucketed dense to avoid extra pass overhead.
            paged_mask = cap_totals <= int(T_s * 0.45)
            paged_rows = cap_fail_rows[paged_mask]
            too_wide_rows = cap_fail_rows[~paged_mask]
            if len(paged_rows) > 0:
                p_mx = mx.array(paged_rows, dtype=mx.int32)
                idx_p, cb_p, paged_passes = _paged_refine_overflow_rows(
                    q[p_mx], w[p_mx], vis[p_mx], k_slab,
                    keep_words[p_mx], tile_counts_all[p_mx],
                    hot_scores[p_mx], hot_keys,
                    topk, is_candidate_source, cand_topk_blocks,
                    page_budget=max(2048, cap),
                )
                idx[p_mx] = idx_p
                if is_candidate_source and cand_blocks is not None and cb_p is not None:
                    cand_blocks[p_mx] = cb_p
                recovered_paged = len(paged_rows)
                recomputed_keys += int(cap_totals[paged_mask].sum())
            if len(too_wide_rows) > 0:
                dense_recover_rows = np.concatenate([dense_recover_rows, too_wide_rows])
        elif len(cap_fail_rows) > 0:
            dense_recover_rows = bad_rows

        if len(dense_recover_rows) > 0:
            idx_bad, cb_bad, rec_keys = _bucket_dense_recover(
                q, w, vis, host_vis_slab, dense_recover_rows, k_slab, topk,
                is_candidate_source, cand_topk_blocks, cand_block_size, profile=profile,
            )
            bad_mx = mx.array(dense_recover_rows, dtype=mx.int32)
            idx[bad_mx] = idx_bad
            if is_candidate_source and cand_blocks is not None and cb_bad is not None:
                cand_blocks[bad_mx] = cb_bad
            recovered_dense = len(dense_recover_rows)
            recomputed_keys += rec_keys

    if profile is not None:
        profile.setdefault("slabs", []).append(dict(
            rows=R, keys=T_s, overflow=ov_cnt,
            fail_numerical=num_fail_cnt, fail_cap_overflow=cap_fail_cnt, fail_scratch=scratch_fail_cnt,
            exact_survivors=sum_valid, peak=max_cnt, hot=S_hot, fused=fused,
            dense_recovery=False,
            recovery_mode="none" if not any_overflow else ("tiered" if recovery_policy == "tiered" else "legacy"),
            refine_mode=refine_mode,
            valid_rows_preserved=valid_cnt,
            recovered_paged_rows=recovered_paged,
            recovered_dense_rows=recovered_dense,
            recomputed_keys=recomputed_keys,
            paged_refine_passes=paged_passes,
            host_syncs=host_syncs,
        ))
        profile["host_syncs"] = profile.get("host_syncs", 0) + host_syncs

    return idx, cand_blocks, idx


def run_flash_indexer(
    attn,
    q: mx.array,
    w: mx.array,
    visible: mx.array,
    index_k: mx.array,
    T: int,
    sh,
    *, profile=None, comp_state=None, workspace: CandidateWorkspace | None = None,
) -> mx.array:
    """Drop-in exact replacement for Attention._indexer's block scoring loop."""
    a = attn.a
    L = q.shape[0]
    topk = a.index_topk
    vis32 = visible.astype(mx.int32)
    q_bf = q.astype(mx.bfloat16)
    w_bf = w.astype(mx.bfloat16)

    is_full_shape = (
        a.index_n_heads == 32 and a.index_head_dim == 128 and a.candidate_block_size == 8 and a.index_topk <= 512
    )

    # Opt-in DoSA++ (One Query, One Scan; strictly isolated approximate mode, default OFF).
    dosa_pp_raw = os.environ.get("DEEPINFER_DOSA_PP", "0").strip().lower()
    if is_full_shape and (not attn.uses_candidates) and dosa_pp_raw in ("1", "true", "on", "dosa_pp", "hybrid", "l20"):
        from .dosa_plus_plus import DoSAPPConfig, dosa_pp_decode_step, dosa_pp_l20_dual_topk, dosa_pp_topk

        pp_cfg = DoSAPPConfig.from_env(dosa_pp_raw, topk=topk)
        c_state_pp = comp_state if comp_state is not None else getattr(sh, "comp", None)
        lid_pp = int(getattr(attn, "layer_id", -1))
        if attn.is_candidate_source:
            tok_out, blk_out = dosa_pp_l20_dual_topk(
                q_bf, w_bf, vis32, index_k[:T], topk, a.candidate_topk_blocks, a.candidate_block_size,
                comp_state=c_state_pp, layer_id=lid_pp,
                cfg=pp_cfg, radix_fn=radix_topk_sorted, profile=profile,
            )
            if sh is not None:
                sh.candidate_blocks = blk_out
            return tok_out
        if L == 1 and c_state_pp is not None and os.environ.get("DEEPINFER_DOSA_PP_DECODE_HIST", "1") != "0":
            return dosa_pp_decode_step(
                q_bf, w_bf, int(vis32[0].item()), index_k[:T], topk,
                comp_state=c_state_pp, layer_id=lid_pp, cfg=pp_cfg, radix_fn=radix_topk_sorted, profile=profile,
            )
        if T > pp_cfg.seed_s:
            def _exact_grp(qg, wg, vg, k_all, k_req):
                idx_fb, _ = _dense_slab(
                    qg, wg, vg, k_all, k_req,
                    is_candidate_source=False,
                    cand_topk_blocks=a.candidate_topk_blocks,
                    cand_block_size=a.candidate_block_size,
                    uses_candidates=False,
                    cand_mask_slice=None,
                    profile=None,
                )
                return idx_fb
            return dosa_pp_topk(
                q_bf, w_bf, vis32, index_k[:T], topk,
                comp_state=c_state_pp, layer_id=lid_pp,
                cfg=pp_cfg, exact_fallback=_exact_grp, radix_fn=radix_topk_sorted, profile=profile,
            )

    # Fast path 0 (#24): short decode batches (1..8 rows) trim strictly to effective visible length.
    if (
        is_full_shape
        and (not attn.is_candidate_source)
        and (not attn.uses_candidates)
        and 1 <= L <= 8
        and os.environ.get("DEEPINFER_SHORT_QUERY_FAST", "1") != "0"
    ):
        return _short_query_exact_topk(q_bf, w_bf, vis32, index_k[:T], topk, profile=profile)

    # Fast path 1: `uses_candidates` (Layers 24, 28, 32, 36) with compact candidate_blocks from Layer 20!
    cand_blocks_in = getattr(sh, "candidate_blocks", None)
    if is_full_shape and attn.uses_candidates and cand_blocks_in is not None and T > 20480:
        outs = []
        for b0 in range(0, L, SLAB_QUERIES):
            b1 = min(L, b0 + SLAB_QUERIES)
            idx = score_candidate_blocks_topk(
                q_bf[b0:b1], w_bf[b0:b1], index_k, cand_blocks_in[b0:b1], vis32[b0:b1], topk
            )
            mx.eval(idx)
            outs.append(idx)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)

    # Precompute per-key L2 norm rho [T] and 64 sampled keys ONCE per layer call if DoSA will activate!
    import numpy as np

    host_vis = np.asarray(vis32)
    max_vis_call = min(T, max(0, int(host_vis[-1]))) if L > 0 else 0
    call_policy = _lookup_dosa_policy(min(L, SLAB_QUERIES), max_vis_call, attn.is_candidate_source)
    min_keys_dosa = call_policy.min_keys
    use_dosa_call = (
        is_full_shape
        and (not attn.uses_candidates)
        and call_policy.use_dosa
        and (max_vis_call >= min_keys_dosa)
        and (L >= 16)
    )

    # #18: Reuse incremental key norm summary & layer-scoped cross-call HOT votes from CompressorState.
    c_state = comp_state if comp_state is not None else getattr(sh, "comp", None)
    layer_id = int(getattr(attn, "layer_id", -1))
    use_carry_votes = os.environ.get("DEEPINFER_DOSA_CARRY_VOTES", "1") != "0" and c_state is not None

    k_rho_all = None
    k_sample = None
    if use_dosa_call:
        cosines = _slab_cosines(q_bf, w_bf, host_vis, min_keys_dosa)
        k_rho_all = _incremental_key_rho(index_k, max_vis_call, comp_state=c_state, profile=profile)
        stride = max(1, max_vis_call // 64)
        samp_ids = mx.arange(0, stride * 64, stride, dtype=mx.int32)
        k_sample = index_k[samp_ids]

    outs = []
    cand_blks_list = []
    max_cb_width = a.candidate_topk_blocks
    carry_votes = None
    if use_carry_votes and L > 0 and hasattr(c_state, "get_hot_votes"):
        carry_votes = c_state.get_hot_votes(layer_id, int(host_vis[0]), attn.is_candidate_source)
        if profile is not None:
            profile["carry_vote_hit"] = carry_votes is not None

    # #20: Cross-layer shared candidate workspace & adaptive physical slab chunking.
    ws = workspace if workspace is not None else getattr(sh, "workspace", None)
    use_shared_ws = (ws is not None) and (os.environ.get("DEEPINFER_DOSA_SHARED_WS", "1") != "0")
    ws_claimed = False
    if use_shared_ws and use_dosa_call:
        est_cap = min(max_vis_call, max(2048, ((int(max_vis_call * call_policy.cap_frac) + 255) // 256) * 256))
        phys_rows_est = _choose_physical_slab_rows(min(L, SLAB_QUERIES))
        if not ws.in_use:
            reused, _ = ws.acquire(layer_id, phys_rows_est, est_cap)
            ws_claimed = True
            if profile is not None:
                profile["workspace"] = {**ws.stats(), "reused_this_call": reused, "physical_slab_rows": phys_rows_est}
    phys_step = _choose_physical_slab_rows(SLAB_QUERIES) if use_dosa_call else SLAB_QUERIES
    try:
        for b0 in range(0, L, SLAB_QUERIES):
            b1 = min(L, b0 + SLAB_QUERIES)
            vis_slab = vis32[b0:b1]
            T_slab = min(T, max(0, int(host_vis[b1 - 1])))
            slab_policy = _lookup_dosa_policy(b1 - b0, T_slab, attn.is_candidate_source)

            if use_dosa_call and slab_policy.use_dosa and T_slab >= slab_policy.min_keys and (b1 - b0) >= 16:
                sub_outs = []
                sub_cbs = []
                for p0 in range(b0, b1, phys_step):
                    p1 = min(b1, p0 + phys_step)
                    p_vis = vis32[p0:p1]
                    p_T = min(T, max(0, int(host_vis[p1 - 1])))
                    p_idx, p_cb, carry_votes = _dosa_slab(
                        q_bf[p0:p1],
                        w_bf[p0:p1],
                        p_vis,
                        index_k[:p_T],
                        k_rho_all[:p_T],
                        k_sample,
                        topk,
                        attn.is_candidate_source,
                        a.candidate_topk_blocks,
                        a.candidate_block_size,
                        carry_votes, int(host_vis[p0]), cosines.get(b0), profile,
                        policy=slab_policy,
                    )
                    sub_outs.append(p_idx)
                    if attn.is_candidate_source and p_cb is not None:
                        sub_cbs.append(p_cb)
                idx = sub_outs[0] if len(sub_outs) == 1 else mx.concatenate(sub_outs, axis=0)
                cb = (sub_cbs[0] if len(sub_cbs) == 1 else mx.concatenate(sub_cbs, axis=0)) if sub_cbs else None
            else:
                cand_slice = sh.candidates[b0:b1] if (attn.uses_candidates and sh.candidates is not None) else None
                idx, cb = _dense_slab(
                    q_bf[b0:b1],
                    w_bf[b0:b1],
                    vis_slab,
                    index_k[:T_slab],
                    topk,
                    attn.is_candidate_source,
                    a.candidate_topk_blocks,
                    a.candidate_block_size,
                    attn.uses_candidates,
                    cand_slice,
                    profile=profile,
                )

            if attn.is_candidate_source and cb is not None:
                if cb.shape[1] < max_cb_width:
                    cb = mx.concatenate(
                        [cb, mx.full((b1 - b0, max_cb_width - cb.shape[1]), -1, dtype=mx.int32)], axis=-1
                    )
                cand_blks_list.append(cb)
                mx.eval(idx, cb)
            else:
                mx.eval(idx)
            outs.append(idx)
    finally:
        if ws_claimed and ws is not None:
            ws.release()

    if use_carry_votes and hasattr(c_state, "set_hot_votes"):
        if attn.is_candidate_source and cand_blks_list:
            # L20 votes distinct blocks, never raw token Top-512 IDs!
            last_cb = cand_blks_list[-1]
            block_vote_ids = mx.where(last_cb < 0, -1, last_cb * a.candidate_block_size)
            c_state.set_hot_votes(layer_id, max_vis_call, block_vote_ids, is_candidate_source=True)
        elif carry_votes is not None:
            c_state.set_hot_votes(layer_id, max_vis_call, carry_votes, is_candidate_source=False)
        else:
            c_state.set_hot_votes(layer_id, max_vis_call, None, is_candidate_source=attn.is_candidate_source)

    if attn.is_candidate_source and cand_blks_list:
        all_cb = cand_blks_list[0] if len(cand_blks_list) == 1 else mx.concatenate(cand_blks_list, axis=0)
        sh.candidate_blocks = all_cb
        # Only materialize legacy bool mask when L24..36 use dense slab
        need_bool_mask = (not is_full_shape) or (T <= 20480)
        sh.candidates = blocks_to_bool_mask(all_cb, T, a.candidate_block_size) if need_bool_mask else None

    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)


def index_span(mesh, length):
    """Reserve one key per rank and divide the remainder by measured throughput."""
    cuts = getattr(mesh, "index_cuts", None)
    if cuts is None:
        return length * mesh.rank // mesh.world, length * (mesh.rank + 1) // mesh.world
    i = mesh.rank
    remaining = length - mesh.world
    return i + int(remaining * cuts[i]), i + 1 + int(remaining * cuts[i + 1])


def _balance_index(mesh, rates):
    # Rank order is identical everywhere. Damp transient differences in GPU load.
    old = getattr(mesh, "index_cuts", [i / mesh.world for i in range(mesh.world + 1)])
    total = sum(rates)
    mesh.index_cuts = [0.0] + [
        0.75 * old[i] + 0.25 * sum(rates[:i]) / total for i in range(1, mesh.world)
    ] + [1.0]


def distributed_query_topk(attn, q, w, visible, keys, mesh):
    """Assign causal query ranges to ranks; share only final global IDs."""
    import numpy as np
    from ..index_wire import pack_query_ids, unpack_query_ids

    rows = len(q)
    # Early prefill rows see fewer keys. Balance the scan's actual area
    # while leaving at least one row for each rank.
    work = np.cumsum(np.maximum(np.asarray(visible), 1), dtype=np.int64)
    cuts = [0]
    for i in range(1, mesh.world):
        cut = int(np.searchsorted(work, work[-1] * i // mesh.world, side="right"))
        cuts.append(max(cuts[-1] + 1, min(cut, rows - (mesh.world - i))))
    cuts.append(rows)
    lo, hi = cuts[mesh.rank:mesh.rank+2]
    idx = run_flash_indexer(attn, q[lo:hi], w[lo:hi], visible[lo:hi], keys, len(keys), None)
    # No scores cross the link: every assigned row already saw the full
    # visible key range and resolved its own score and position ties.
    dtype = mx.uint16 if len(keys) <= 65535 else mx.int32
    local = np.asarray((idx + 1).astype(dtype))
    pack = os.environ.get("DEEPINFER_PACK_INDEX_IDS", "0") == "1"
    packet = pack_query_ids(local) if pack else [local]
    blocks = mesh.exchange({rank: packet for rank in mesh.peers})
    blocks[mesh.rank] = [local]
    return mx.concatenate([mx.array(unpack_query_ids(blocks[i])) for i in range(mesh.world)], axis=0).astype(mx.int32) - 1


@lru_cache(maxsize=1)
def _decode_bf16_order():
    """Ascending sort keys for descending BF16 scores, matching the Metal radix kernel."""
    import numpy as np

    bits = np.arange(65536, dtype=np.uint16)
    bits[0x8000] = 0  # equal signed zeros
    bits[(bits & 0x7fff) > 0x7f80] = 0xff80  # NaNs rank with -inf
    order = np.where(bits < 0x8000, bits ^ 0x7fff, bits)
    order.flags.writeable = False
    return order


def _merge_decode_shards(shards, k):
    """Merge one already host-resident row. Shards must be sorted by global offset."""
    import numpy as np

    ids = np.concatenate([s[1][0] for s in shards], dtype=np.int32)
    scores = _decode_bf16_order()[np.concatenate([s[2][0] for s in shards])]
    padding = (ids == 0) | (scores == 0xff80)
    pos = 0
    for offset, local, _, _, _ in shards:
        end = pos + local.shape[1]
        ids[pos:end] += offset - 1  # one-based local to zero-based global
        pos = end
    ids[padding] = -1

    # Earlier keys win a score tie. Emit in position order, including any
    # -1 slots selected at the cutoff, just like radix_topk_sorted.
    chosen = np.argsort(scores, kind="stable")[:k]
    keep = np.zeros(ids.size, dtype=bool)
    keep[chosen] = True
    result = np.full((1, k), -1, dtype=np.int32)
    result[0, :chosen.size] = ids[keep]
    return mx.array(result)


def distributed_index_topk(attn, q, w, visible, local_keys, start, mesh):
    """Exact key-sharded Top-K for independent 32x128 index layers.

    All ranks hold the same projected queries, in causal order. The key
    shards partition the global key sequence; start is the first global
    position of this rank. At most K (local ID, BF16 score) pairs per row
    cross each directed link, irrespective of the local context length.
    """
    a = attn.a
    if attn.uses_candidates or attn.is_candidate_source or (a.index_n_heads, a.index_head_dim) != (32, 128):
        raise ValueError("key sharding requires an independent 32x128 index layer")
    rows, k = q.shape[0], a.index_topk
    vis = mx.clip(visible.astype(mx.int32) - start, 0, local_keys.shape[0])
    q, w = q.astype(mx.bfloat16), w.astype(mx.bfloat16)
    begin = time.perf_counter()
    import numpy as np

    width = min(k, local_keys.shape[0])
    dtype = mx.uint16 if local_keys.shape[0] <= 65535 else mx.int32
    if width == 0:
        ids = mx.zeros((rows, 0), dtype=dtype)
        bits = mx.zeros((rows, 0), dtype=mx.uint16)
        rate = 0.0
    else:
        if rows == 1:
            dense = _dense_slc_scores(q, w, local_keys)
            idx = radix_topk_sorted(dense, vis, k, pad_to=k)
            scores = _winner_scores(dense, idx)
        else:
            idx = run_flash_indexer(attn, q, w, vis, local_keys, local_keys.shape[0], None)
            scores = _compact_refine_kernel(False)(
                inputs=[q, w, local_keys, idx, mx.full((rows,), k, mx.int32),
                        mx.zeros((rows,), mx.int32), vis],
                grid=(((k + 255) // 256) * 128, rows, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, k)], output_dtypes=[mx.bfloat16])[0]
        ids = (idx[:, :width] + 1).astype(dtype)
        bits = scores[:, :width].view(mx.uint16)
        mx.eval(ids, bits)
        elapsed = max(1e-9, time.perf_counter() - begin)
        rate = local_keys.shape[0] / elapsed
    packet = [start, np.asarray(ids), np.asarray(bits), rate, local_keys.shape[0]]
    received = mesh.exchange({r: packet for r in mesh.peers})
    shards = [packet, *received.values()]
    # Only near-fully-visible long decode shards have comparable work per key.
    if rows == 1 and len(shards) > 1 and min(s[4] for s in shards) >= 4096:
        received[mesh.rank] = packet
        _balance_index(mesh, [received[i][3] for i in range(mesh.world)])
    # A global winner must be in its local top K. Ordering shards by
    # global offset preserves the earlier-key tie rule for equal scores.
    shards.sort(key=lambda x: x[0])
    if (rows == 1 and k == 512 and 2 <= len(shards) <= 4
            and os.environ.get("DEEPINFER_HOST_INDEX_MERGE") == "1"):
        return _merge_decode_shards(shards, k)
    global_ids = []
    global_scores = []
    for offset, local, sc_bits, _, _ in shards:
        if local.shape[1] == 0:
            continue
        encoded = mx.array(local).astype(mx.int32)
        global_ids.append(mx.where(encoded == 0, -1, encoded + offset - 1))
        global_scores.append(mx.array(sc_bits))
    if not global_ids:
        return mx.full((rows, k), -1, dtype=mx.int32)
    all_ids = mx.concatenate(global_ids, axis=1)
    all_scores = mx.concatenate(global_scores, axis=1).view(mx.bfloat16)
    positions = radix_topk_sorted(all_scores, mx.full((rows,), all_scores.shape[1], mx.int32), k)
    return mx.where(positions < 0, -1, mx.take_along_axis(all_ids, mx.maximum(positions, 0), axis=1))
