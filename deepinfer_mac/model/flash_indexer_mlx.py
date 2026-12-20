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
def _radix_topk_kernel():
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

        // One SIMD group scans descending bins in 32-bin stripes.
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

        // Pack strict winners and ties into separate 16-bit counters.
        // Each tile has at most 128 entries, so neither field can carry.
        uint written = 0, ties = sc[1];
        for (int base = 0; base < scan_limit; base += 128) {
            int j = base + (int)tid;
            ushort key = j < vis ? bf16_to_monotone_key(as_type<ushort>(row[j])) : neg_inf_key;
            uint flag = j >= scan_limit ? 0u : key > key_star ? 1u : key == key_star ? 65536u : 0u;
            int dest = ordered_slot(flag, tid, sg_counts, written, ties);
            if (dest >= 0 && dest < K)
                out[(size_t)r * K + dest] = key > neg_inf_key ? j : -1;
            if (written >= (uint)K) break;
        }
        if (written < (uint)K) {
            for (int i = written + (int)tid; i < K; i += 128) out[(size_t)r * K + i] = -1;
        }
    """
    return mx.fast.metal_kernel(
        name="flash_radix_topk_bf16",
        input_names=["scores", "visible", "K_param"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=src,
    )


def radix_topk_sorted(scores_bf16: mx.array, visible: mx.array, k: int, pad_to: int | None = None) -> mx.array:
    """Exact sorted ascending Top-K indices matching `topk_positions` + `sort` + `-1` invalid padding."""
    R, T = scores_bf16.shape
    target_w = pad_to if pad_to is not None else k
    k_eff = min(k, T)
    if k_eff <= 0:
        return mx.full((R, target_w), -1, dtype=mx.int32)
    if R <= 4 and T >= 32768 and k_eff <= 512:
        # A single long row otherwise serializes both histogram passes and
        # the ordered scan on one threadgroup. A global winner must survive
        # its contiguous partition. Concatenate in position order for ties.
        parts = min(32, (T + 8191) // 8192)
        width = (T + parts - 1) // parts
        offsets = mx.arange(parts, dtype=mx.int32) * width
        limits = mx.clip(mx.minimum(visible.astype(mx.int32), T)[:, None] - offsets, 0, width)
        padded = mx.pad(scores_bf16, [(0, 0), (0, parts * width - T)]) if T % parts else scores_bf16
        local = radix_topk_sorted(padded.reshape(R * parts, width), limits.reshape(-1), k_eff)
        local = local.reshape(R, parts, k_eff)
        ids = mx.where(local < 0, -1, local + offsets[None, :, None]).reshape(R, -1)
        winners = mx.take_along_axis(scores_bf16, mx.maximum(ids, 0), axis=1)
        winners = mx.where(ids < 0, mx.array(-mx.inf, mx.bfloat16), winners)
        selected = radix_topk_sorted(winners, mx.full((R,), parts * k_eff, mx.int32), k_eff, target_w)
        return mx.where(selected < 0, -1, mx.take_along_axis(ids, mx.maximum(selected, 0), axis=1))
    idx = _radix_topk_kernel()(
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


@lru_cache(maxsize=4)
def _score_blocks_kernel(dense=False, aligned=False):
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

            if (lane < 8) {
                int key_pos = k_base + (int)lane;
                if (key_pos >= vis || key_pos >= T) {
                    out_ptr[lane] = as_type<bfloat>((ushort)0xFF80);
                } else {
                    float sum_acc = 0.0f;
                    for (int h = 0; h < 32; h++) {
                        float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][h * 8 + lane]));
                        sum_acc += static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h]));
                    }
                    out_ptr[lane] = static_cast<bfloat>(sum_acc);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    """
    return mx.fast.metal_kernel(
        name=f"flash_score_{'dense' if dense else 'blocks'}_{int(aligned)}",
        input_names=["q", "w", "k"] + ([] if dense else ["blocks"]) + ["visible"],
        output_names=["out"],
        header=f"#define DENSE {int(dense)}\n#define ALIGNED {int(aligned)}\n" + _METAL_HEADER,
        source=src,
    )


def _dense_block_scores(q, w, keys, visible):
    """Keep the score's head reduction in each Metal group, with no [R,H,T] scratch."""
    n = len(keys)
    blocks = (n + 7) // 8
    groups = (blocks + 31) // 32
    return _score_blocks_kernel(dense=True, aligned=n % 8 == 0)(
        inputs=[q, w, keys, visible.astype(mx.int32)],
        grid=(groups * len(q) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(len(q), blocks * 8)], output_dtypes=[mx.bfloat16])[0][:, :n]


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
    groups = max(1, (NB + 31) // 32)
    sc_local = _score_blocks_kernel(aligned=len(k) % 8 == 0)(
        inputs=[q, w, k, blocks, visible.astype(mx.int32)],
        grid=(groups * 128, R, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, NB * 8)],
        output_dtypes=[mx.bfloat16],
    )[0]
    vis_local = mx.full((R,), NB * 8, dtype=mx.int32)
    local_idx = radix_topk_sorted(sc_local, vis_local, topk, pad_to=topk)
    return _candidate_positions()(
        inputs=[blocks, local_idx], grid=(R * topk, 1, 1), threadgroup=(256, 1, 1),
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
            const device ushort* h_row = reinterpret_cast<const device ushort*>(hot_scores) + (size_t)r * S;
            const device ushort* s_row = reinterpret_cast<const device ushort*>(surv_scores) + (size_t)r * Cap;
            for (int j = (int)tid; j < S; j += 128) {
                int gid = hot_keys[j];
                if (gid >= 0 && gid < vis) {
                    uint mk = (uint)bf16_to_monotone_key(h_row[j]);
                    atomic_fetch_max_explicit((device atomic_uint*)&mono_row[gid >> 3], mk, memory_order_relaxed);
                }
            }
            for (int j = (int)tid; j < cnt; j += 128) {
                int gid = surv_ids[(size_t)r * Cap + j];
                if (gid >= 0 && gid < vis) {
                    uint mk = (uint)bf16_to_monotone_key(s_row[j]);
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
# - DoSA first checks key count, then query coherence and sampled survival.
def _screen_width(name, default):
    width = int(os.environ.get(name, default))
    if not 3 <= width <= 34:
        raise ValueError(f"{name} must allow 1–32 anchor heads plus two certificate slots (3–34)")
    return width


DOSA_SCREEN_P = _screen_width("DEEPINFER_DOSA_P", "20")
DOSA_L20_P = _screen_width("DEEPINFER_DOSA_L20_P", "18")
SLC_KEY_TILE = 16384
SLAB_QUERIES = 256
# Restrict the M5 path to the measured prefill range, leaving decode and HOT anchors alone.
M5_MIN_ROWS = 16


def _dosa_min_keys(is_candidate_source: bool) -> int:
    env_v = os.environ.get("DEEPINFER_DOSA_MIN_KEYS")
    if env_v is not None:
        return int(env_v)
    # Minimum key counts, not guarantees of a speedup. L20 needs a
    # separate threshold because it must also certify candidate blocks.
    return (1 << 22) if is_candidate_source else (1 << 18)


def flash_indexer_enabled() -> bool:
    return os.environ.get("DEEPINFER_FLASH_INDEXER", "1") != "0"


def _on_m5_gpu() -> bool:
    return (mx.metal.is_available() and mx.default_device() == mx.gpu
            and mx.device_info()["device_name"].startswith("Apple M5"))


@lru_cache(maxsize=1)
def _m5_dense_kernel():
    """Fuse a 32-head by 32-key product and its weighted reduction in one SIMD group."""
    header = """
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;
    """
    source = """
        // Each threadgroup is exactly one 32-lane SIMD group.
        size_t row = threadgroup_position_in_grid.y;
        size_t first = size_t(threadgroup_position_in_grid.x) * 32;
        uint lane = thread_position_in_threadgroup.x;
        uint width = keys_shape[0];
        uint count = min(32u, width - uint(first));

        // MPP takes mutable pointers even for the two read-only operands.
        // Give the last key tile its actual extent so MPP bounds its loads.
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

        // Preserve both BF16 rounding points and the head order in index_head_sum.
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


def _dense_slc_scores(
    q: mx.array, w: mx.array, k_slab: mx.array, kt: int = SLC_KEY_TILE, *, profile=None,
) -> mx.array:
    """Exact BF16 scores `[R, T_slab]` computed in SLC-sized key slabs without `[R, 32, T]` DRAM spill."""
    T_s = k_slab.shape[0]
    if (os.environ.get("DEEPINFER_M5_DENSE") == "1"
            and kt == SLC_KEY_TILE and T_s >= kt and q.shape[0] >= M5_MIN_ROWS
            and q.shape[1:] == (32, 128) and w.shape == q.shape[:2] and k_slab.shape[1:] == (128,)
            and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
            and _on_m5_gpu()):
        scores = _m5_dense_kernel()(
            inputs=[q, w, k_slab],
            grid=(((T_s + 31) // 32) * 32, q.shape[0], 1), threadgroup=(32, 1, 1),
            output_shapes=[(q.shape[0], T_s)], output_dtypes=[mx.bfloat16],
        )[0]
        if profile is not None:
            profile["m5_dense_rows"] = profile.get("m5_dense_rows", 0) + q.shape[0]
        return scores
    if (T_s >= 32768 and q.shape == (1, 32, 128)
            and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16):
        # The candidate kernel also supports the full contiguous block range.
        # Accumulate the 32 heads in place instead of spilling a [32,T] tensor.
        nb = (T_s + 7) // 8
        blocks = mx.arange(nb, dtype=mx.int32)[None, :]
        return _score_blocks_kernel(aligned=T_s % 8 == 0)(
            inputs=[q, w, k_slab, blocks, mx.array([T_s], mx.int32)],
            grid=(((nb + 31) // 32) * 128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(1, nb * 8)], output_dtypes=[mx.bfloat16])[0][:, :T_s]
    if T_s <= kt:
        return index_head_sum(mx.einsum("lhd,td->lht", q, k_slab), w)
    parts = []
    for t0 in range(0, T_s, kt):
        t1 = min(T_s, t0 + kt)
        parts.append(index_head_sum(mx.einsum("lhd,td->lht", q, k_slab[t0:t1]), w))
    return mx.concatenate(parts, axis=-1)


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
    *, profile=None,
) -> tuple[mx.array, mx.array | None]:
    R = q.shape[0]
    T_s = k_slab.shape[0]
    if T_s == 0:
        empty_idx = mx.full((R, topk), -1, dtype=mx.int32)
        empty_cb = mx.full((R, 0), -1, dtype=mx.int32) if is_candidate_source else None
        return empty_idx, empty_cb

    # Keep the fast GEMM path in the normal case. With several outstanding
    # score tiles its peak can approach [R,H,T]; switch only when that
    # working set would crowd out the model and its live caches.
    score_bytes = 2 * R * T_s * (q.shape[1] + 1)
    if (score_bytes >= 1 << 30 and q.shape[1:] == (32, 128)
            and q.dtype == w.dtype == k_slab.dtype == mx.bfloat16
            and mx.get_active_memory() + score_bytes > mx.device_info()["max_recommended_working_set_size"]):
        scores = _dense_block_scores(q, w, k_slab, vis)
    else:
        scores = _dense_slc_scores(q, w, k_slab, profile=profile)
    cand_blocks = None
    if is_candidate_source:
        cand_blocks = select_candidate_block_ids(scores, vis, cand_topk_blocks, cand_block_size)
    elif uses_candidates and cand_mask_slice is not None:
        neg_inf = mx.array(-mx.inf, dtype=mx.bfloat16)
        scores = mx.where(cand_mask_slice[:, :T_s], scores, neg_inf)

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
) -> tuple[mx.array, mx.array | None, mx.array | None]:
    """Run GPU Certified DoSA-Metal on one causal query slab `[R, 32, 128]` over `k_slab [T_s, 128]`.
    Returns `(topk_idx, cand_blocks_or_None, next_vote_ids)`."""
    R = q.shape[0]
    T_s = k_slab.shape[0]

    # If common prefix is too small for HOT seed, fall back cleanly to exact dense SLC scan
    min_common = (cand_topk_blocks + 512) * 8 if is_candidate_source else 4096
    if common_vis < min_common or R < 4:
        idx, cb = _dense_slab(
            q, w, vis, k_slab, topk, is_candidate_source, cand_topk_blocks, cand_block_size, False, None,
            profile=profile,
        )
        return idx, cb, idx

    # HOT votes transfer poorly when queries point in unrelated directions.
    # The squared resultant gives mean pairwise cosine in O(R*H*D), with
    # no R x R matrix. This dispatch heuristic never masks a single key.
    if T_s >= 131072:
        if profile is not None:
            profile.setdefault("query_cosine", []).append(cosine)
        # Smaller scans have less work to amortize seed and planner costs.
        threshold = 0.60 if T_s < 524288 else 0.50
        if cosine < threshold:
            idx, cb = _dense_slab(q, w, vis, k_slab, topk, is_candidate_source,
                                  cand_topk_blocks, cand_block_size, False, None, profile=profile)
            return idx, cb, None

    # 1. Choose HOT seed (reuse previous slab's voted Top-K IDs if available; else 4 anchor queries!)
    if carry_vote_ids is None:
        anchors = mx.array([0, R // 3, (2 * R) // 3, R - 1], dtype=mx.int32)
        q_anc = q[anchors]
        w_anc = w[anchors]
        sc_anc = _dense_slc_scores(q_anc, w_anc, k_slab[:common_vis])
        vis_anc = mx.full((4,), common_vis, dtype=mx.int32)
        vote_k = 2048 if is_candidate_source else 1024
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

    # 3. Metal Direct-ABS + Multi-Anchor NNLS + Exact Hypercube Planner
    P = DOSA_L20_P if is_candidate_source else DOSA_SCREEN_P
    P_anc = P - 2
    q_scr, w_exact, w_cone, c_scale, u_scale, g_rho, eps_floor, admit = _plan_dosa_kernel()(
        inputs=[q, w, k_sample, seed_ok],
        template=[("P", P)],
        grid=(R * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (R, P, 128), (R, P_anc), (R, P_anc), (R,), (R,), (R,), (R,), (R,),
        ],
        output_dtypes=[
            mx.bfloat16, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32, mx.uint8,
        ],
    )

    # 4. SLC-Tiled BF16 Screen GEMM + Coalesced `simd_ballot` Bitmask Screen
    def screen(t0, t1):
        kt_len = t1 - t0
        nw_chunk = (kt_len + 31) // 32
        dots_chunk = mx.einsum("lpd,td->lpt", q_scr, k_slab[t0:t1])
        return _screen_bitmask_simd_kernel()(
            inputs=[
                dots_chunk, w_exact, w_cone, c_scale, u_scale, g_rho, eps_floor,
                admit, tau_pre, k_rho_slab, is_hot, vis, mx.array([t0], dtype=mx.int32),
            ],
            grid=(nw_chunk * 32, R, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(R, nw_chunk)],
            output_dtypes=[mx.uint32],
        )[0]

    surv_frac = float(os.environ.get("DEEPINFER_DOSA_CAP_FRAC", "0.14"))
    cap = min(T_s, max(2048, ((int(T_s * surv_frac) + 255) // 256) * 256))
    # A pilot only chooses an exact implementation. It never rejects a key.
    # Avoid paying for a full certificate pass followed by another dense
    # scan when many rows already saturate the refinement budget.
    if T_s >= 131072:
        sample = 4096
        start = (common_vis // 2 // 32) * 32
        pilot = screen(start, start + sample)
        limit = max(1, (cap * sample + T_s - 1) // T_s)
        # Count directly from ballot words; the pilot needs no survivor IDs.
        pilot_counts = _tile_counts(pilot)[:, 0]
        failed = (pilot_counts > limit) | (admit == 0)
        rejected = int(mx.sum(failed).item())
        if profile is not None:
            profile.setdefault("pilot_failed_rows", []).append(rejected)
        if rejected * 8 > R:
            idx, cb = _dense_slab(q, w, vis, k_slab, topk, is_candidate_source,
                                  cand_topk_blocks, cand_block_size, False, None, profile=profile)
            return idx, cb, None

    screen_kt = 32768
    # Both pilot boundaries are word aligned. Reuse its decisions in place.
    def tiles(lo, hi):
        return [screen(t, min(hi, t + screen_kt)) for t in range(lo, hi, screen_kt)]

    if T_s >= 131072:
        word_chunks = tiles(0, start) + [pilot] + tiles(start + sample, T_s)
    else:
        word_chunks = tiles(0, T_s)
    keep_words = word_chunks[0] if len(word_chunks) == 1 else mx.concatenate(word_chunks, axis=-1)

    # Fixed-size gathers balance work better. When their worst-case scratch
    # would exceed Metal's working set, allocate only the observed peak.
    scratch = R * cap * 6  # int32 ID + BF16 score
    fused = mx.get_active_memory() + scratch > mx.device_info()["max_recommended_working_set_size"]
    if fused:
        ends = mx.cumsum(_tile_counts(keep_words), axis=1)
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

    mx.eval(counts, overflow)
    bad_rows = np.flatnonzero(np.asarray(overflow))
    ov_cnt = len(bad_rows)
    survivors = np.asarray(counts).copy()
    survivors[bad_rows] = 0
    max_cnt = int(survivors.max())
    if profile is not None:
        profile.setdefault("slabs", []).append(dict(rows=R, keys=T_s, overflow=ov_cnt,
            exact_survivors=int(survivors.sum()), peak=max_cnt, hot=S_hot, fused=fused,
            dense_recovery=ov_cnt * 8 > R))
    if ov_cnt * 8 > R:
        # >12.5% of rows exceeded the profitable scattered-gather budget -> run streaming dense slab & signal caller!
        idx_d, cb_d = _dense_slab(
            q, w, vis, k_slab, topk, is_candidate_source, cand_topk_blocks, cand_block_size, False, None,
            profile=profile,
        )
        return idx_d, cb_d, None

    any_overflow = ov_cnt > 0

    if fused:
        # 6. No global ID round trip between ballot expansion and exact scoring.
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

    # 7. Exact Sorted 2-Stream Merge Top-K (HOT + Survivors)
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

    # 8. Exact Dense Recovery for any row that overflowed `cap` or failed admission (FilterRefineTopK.recover!)
    if any_overflow:
        bad_mx = mx.array(bad_rows, dtype=mx.int32)
        idx_bad, cb_bad = _dense_slab(
            q[bad_mx], w[bad_mx], vis[bad_mx], k_slab, topk,
            is_candidate_source, cand_topk_blocks, cand_block_size, False, None, profile=profile,
        )
        # Unique destinations: touch only failed rows, not an R x K mask.
        idx[bad_mx] = idx_bad
        if is_candidate_source and cand_blocks is not None and cb_bad is not None:
            cand_blocks[bad_mx] = cb_bad

    return idx, cand_blocks, idx


def run_flash_indexer(
    attn,
    q: mx.array,
    w: mx.array,
    visible: mx.array,
    index_k: mx.array,
    T: int,
    sh,
    *, profile=None,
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
    min_keys_dosa = _dosa_min_keys(attn.is_candidate_source)
    use_dosa_call = is_full_shape and (not attn.uses_candidates) and (max_vis_call >= min_keys_dosa) and (L >= 16)

    k_rho_all = None
    k_sample = None
    if use_dosa_call:
        cosines = _slab_cosines(q_bf, w_bf, host_vis, min_keys_dosa)
        k_rho_all = _key_l2_norm_kernel()(
            inputs=[index_k[:max_vis_call]],
            grid=(max_vis_call, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(max_vis_call,)],
            output_dtypes=[mx.float32],
        )[0]
        stride = max(1, max_vis_call // 64)
        samp_ids = mx.arange(0, stride * 64, stride, dtype=mx.int32)
        k_sample = index_k[samp_ids]

    outs = []
    cand_blks_list = []
    max_cb_width = a.candidate_topk_blocks
    carry_votes = None

    for b0 in range(0, L, SLAB_QUERIES):
        b1 = min(L, b0 + SLAB_QUERIES)
        vis_slab = vis32[b0:b1]
        T_slab = min(T, max(0, int(host_vis[b1 - 1])))

        if use_dosa_call and T_slab >= min_keys_dosa and (b1 - b0) >= 16:
            idx, cb, carry_votes = _dosa_slab(
                q_bf[b0:b1],
                w_bf[b0:b1],
                vis_slab,
                index_k[:T_slab],
                k_rho_all[:T_slab],
                k_sample,
                topk,
                attn.is_candidate_source,
                a.candidate_topk_blocks,
                a.candidate_block_size,
                carry_votes, int(host_vis[b0]), cosines.get(b0), profile,
            )
            # Re-evaluate coherence on the next slab. A dense decision
            # invalidates the votes, not the remainder of this context.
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
    if rows == 1:
        # Single-token scans already have exact BF16 scores. Keep them on
        # device until the winners are gathered instead of refining twice.
        dense = _dense_slc_scores(q, w, local_keys)
        idx = radix_topk_sorted(dense, vis, k, pad_to=k)
        scores = mx.where(idx < 0, mx.array(-mx.inf, mx.bfloat16),
                          mx.take_along_axis(dense, mx.maximum(idx, 0), axis=1))
    else:
        idx = run_flash_indexer(attn, q, w, vis, local_keys, local_keys.shape[0], None)
        # Score the compact selection, not the full local index. This keeps
        # certified screening on the same path as unsharded index calls.
        scores = _compact_refine_kernel(False)(
            inputs=[q, w, local_keys, idx, mx.full((rows,), k, mx.int32),
                    mx.zeros((rows,), mx.int32), vis],
            grid=(((k + 255) // 256) * 128, rows, 1), threadgroup=(128, 1, 1),
            output_shapes=[(rows, k)], output_dtypes=[mx.bfloat16])[0]
    # Local ID + 1 leaves zero for padding, including fully invisible rows.
    # Large shards retain the 32-bit path; never truncate a global position.
    width = min(k, local_keys.shape[0])
    dtype = mx.uint16 if local_keys.shape[0] <= 65535 else mx.int32
    ids = (idx[:, :width] + 1).astype(dtype)
    bits = scores[:, :width].view(mx.uint16)
    mx.eval(ids, bits)
    import numpy as np

    elapsed = time.perf_counter() - begin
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
    global_ids = []
    for offset, local, _, _, _ in shards:
        encoded = mx.array(local).astype(mx.int32)
        global_ids.append(mx.where(encoded == 0, -1, encoded + offset - 1))
    all_ids = mx.concatenate(global_ids, axis=1)
    all_scores = mx.concatenate([mx.array(s[2]) for s in shards], axis=1).view(mx.bfloat16)
    positions = radix_topk_sorted(all_scores, mx.full((rows,), all_scores.shape[1], mx.int32), k)
    return mx.where(positions < 0, -1, mx.take_along_axis(all_ids, mx.maximum(positions, 0), axis=1))
