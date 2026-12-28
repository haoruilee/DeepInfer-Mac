"""Packed affine Q8 KV with fused online softmax on Apple GPUs.

A 32-channel group occupies nine uint32 words: eight code words followed
by a BF16 scale/bias pair. Quantization writes the final representation
for both K and V together. The attention kernel reuses each dequantized
vector across the query heads of its GQA group.
"""
import os
from functools import lru_cache

import mlx.core as mx


GROUP = 32
WORDS = 9


@lru_cache(maxsize=1)
def _merge_parts():
    """One SIMD group per 32 output channels; no expanded weighted tensor."""
    return mx.fast.metal_kernel(
        name="qwen_merge_parts",
        input_names=["partial", "lse"],
        output_names=["result"],
        source="""
            uint row = threadgroup_position_in_grid.y;
            uint d = thread_position_in_threadgroup.x;
            uint lane = d & 31;
            float z = lane < PARTS ? lse[row*PARTS+lane] : -INFINITY;
            float weight = exp(z - simd_max(z));
            weight /= simd_sum(weight);
            float acc = 0;
            for (uint i = 0; i < PARTS; ++i)
                acc += simd_shuffle(weight, ushort(i)) * partial[(row*PARTS+i)*DIM+d];
            result[row*DIM+d] = OUT(acc);
        """)


@lru_cache(maxsize=1)
def _quantize_pair_kernel():
    # Match MLX's affine zero-point construction (mlx/backend/metal/kernels/quantized.h).
    # The final two BF16 parameters share one word instead of separate arrays.
    return mx.fast.metal_kernel(
        name="qwen_pack_q8_pair", input_names=["keys", "values"], output_names=["packed_k", "packed_v"],
        ensure_row_contiguous=False, source="""
            uint d = thread_position_in_grid.x, lane = d & 31;
            uint t = thread_position_in_grid.y, rowhead = thread_position_in_grid.z;
            uint vectors = keys_shape[0]*HEADS;
            bool value = rowhead >= vectors;
            rowhead = value ? rowhead-vectors : rowhead;
            uint r = rowhead/HEADS, h = rowhead%HEADS;
            size_t index = (size_t(rowhead)*keys_shape[2]+t)*(DIM/32)+d/32;
            size_t offset = value ? r*values_strides[0]+h*values_strides[1]+t*values_strides[2]+d*values_strides[3]
                                  : r*keys_strides[0]+h*keys_strides[1]+t*keys_strides[2]+d*keys_strides[3];
            float x = value ? float(values[offset]) : float(keys[offset]);
            float lo = simd_min(x), hi = simd_max(x);
            float magnitude = max((hi-lo)/255.0f,1.0e-7f);
            bool negative_edge = abs(lo)>abs(hi);
            float scale = negative_edge ? magnitude : -magnitude;
            float edge = negative_edge ? lo : hi;
            float zero = round(edge/scale);
            float bias = 0.0f;
            if (zero != 0.0f) {
                scale = edge/zero;
                bias = edge;
            }
            uint code = uint(clamp(round((x-bias)/scale),0.0f,255.0f));
            uint codes = code | (simd_shuffle_down(code,ushort(1))<<8)
                              | (simd_shuffle_down(code,ushort(2))<<16)
                              | (simd_shuffle_down(code,ushort(3))<<24);
            device uint* out = value ? packed_v : packed_k;
            if ((lane&3u)==0) out[index*9+lane/4] = codes;
            if (!lane) {
                uint s = uint(as_type<ushort>(static_cast<bfloat>(scale)));
                uint b = uint(as_type<ushort>(static_cast<bfloat>(bias)));
                out[index*9+8] = s | (b<<16);
            }
        """, header="#pragma clang fp contract(off)\n")


def quantize_pair(keys, values):
    """Pack two [B, Hkv, T, D] BF16 tensors with one SIMD quantization pass."""
    keys, values = keys.astype(mx.bfloat16), values.astype(mx.bfloat16)
    shape = (*keys.shape[:-1], keys.shape[-1] // GROUP * WORDS)
    rows, heads, length, dim = keys.shape
    return _quantize_pair_kernel()(
        inputs=[keys, values], template=[("HEADS", heads), ("DIM", dim)],
        grid=(dim, length, 2*rows*heads), threadgroup=(dim, 1, 1),
        output_shapes=[shape, shape], output_dtypes=[mx.uint32, mx.uint32])


def unpack(packed):
    """MLX tuple representation, useful for numerical oracle comparisons."""
    group = packed.reshape(*packed.shape[:-1], -1, WORDS)
    codes = group[..., :8].reshape(*packed.shape[:-1], -1)
    parameters = group[..., 8]
    scale = (parameters & 65535).astype(mx.uint16).view(mx.bfloat16)
    bias = (parameters >> 16).astype(mx.uint16).view(mx.bfloat16)
    return codes, scale, bias


@lru_cache(maxsize=1)
def _resize_kernel():
    return mx.fast.metal_kernel(
        name="qwen_resize_ragged_q8", input_names=["cache", "plan"], output_names=["out"],
        ensure_row_contiguous=True, source="""
            uint word = thread_position_in_grid.x;
            uint head = thread_position_in_grid.y;
            uint row = thread_position_in_grid.z;
            uint src = plan[2 * row], valid = plan[2 * row + 1];
            size_t heads = cache_shape[1], stride = size_t(cache_shape[2]) * cache_shape[3];
            size_t dst = (row * heads + head) * threads_per_grid.x + word;
            out[dst] = word < valid ? cache[(src * heads + head) * stride + word] : 0u;
        """)


def resize_ragged(cache, plan, cap):
    """Copy committed Q8 words and zero the unused tail in the same pass."""
    rows, heads, width = plan.shape[0], cache.shape[1], cache.shape[3]
    return _resize_kernel()(
        inputs=[cache, plan], grid=(cap * width, heads, rows), threadgroup=(256, 1, 1),
        output_shapes=[(rows, heads, cap, width)], output_dtypes=[mx.uint32])[0]


def _parts(length):
    return 1 if length <= 128 else 4 if length <= 512 else 8 if length <= 2048 else 16 if length <= 8192 else 32


_DECODE = """
inline float q8_scale(uint p) { return float(as_type<bfloat>(ushort(p&65535u))); }
inline float q8_bias(uint p) { return float(as_type<bfloat>(ushort(p>>16))); }
inline float q8_value(const device uint* packed, size_t base, uint d) {
    size_t group = base + (d / 32) * 9;
    uint code = (packed[group+(d%32)/4] >> ((d&3u)*8)) & 255u;
    uint params = packed[group+8];
    return float(code)*q8_scale(params)+q8_bias(params);
}
"""


@lru_cache(maxsize=2)
def _attention_kernel(fast_peak=False):
    return mx.fast.metal_kernel(
        name="qwen_packed_q8_gqa_fast_peak" if fast_peak else "qwen_packed_q8_gqa",
        input_names=["query", "keys", "values", "positions", "slots"],
        output_names=["result", "lse"], ensure_row_contiguous=False,
        header=_DECODE + ("#define DI_Q8_FAST_PEAK 1\n" if fast_peak else ""), source="""
            uint row = threadgroup_position_in_grid.z, base = threadgroup_position_in_grid.y*QGROUP;
            uint part = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = base / (HEADS / KV_HEADS), physical = uint(slots[row]);
            uint length = uint(positions[row])+1;
            // Partition each row from its own length, so adding a longer
            // request preserves the live row's reduction order.
            uint count = length <= 128 ? 1 : length <= 512 ? 4 : length <= 2048 ? 8 : length <= 8192 ? 16 : 32;
            uint begin = length*min(part,count)/count;
            uint end = length*min(part+1,count)/count;
            constexpr uint N = DIM/32, WORDS_PER_HEAD = DIM/32*9;
            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                for (uint j = 0; j < N; ++j)
                    qr[g][j] = float(query[row*query_strides[0]+(base+g)*query_strides[1]+(lane*N+j)*query_strides[3]]);
            }
            for (uint token = begin+sg; token < end; token += SIMDS) {
                size_t word = ((size_t(physical)*KV_HEADS+kv)*keys_shape[2]+token)*WORDS_PER_HEAD;
                float key[N], value[N];
                if (DIM == 128) {
                    size_t group = word+(lane/8)*9;
                    uint pk = keys[group+lane%8], pv = values[group+lane%8];
                    uint mk = keys[group+8], mv = values[group+8];
                    float sk = q8_scale(mk), bk = q8_bias(mk), sv = q8_scale(mv), bv = q8_bias(mv);
                    for (uint j = 0; j < N; ++j) {
                        key[j] = float((pk>>(8*j))&255u)*sk+bk;
                        value[j] = float((pv>>(8*j))&255u)*sv+bv;
                    }
                } else {
                    for (uint j = 0; j < N; ++j) {
                        uint d = lane*N+j;
                        key[j] = q8_value(keys,word,d);
                        value[j] = q8_value(values,word,d);
                    }
                }
                for (uint g = 0; g < QGROUP; ++g) {
                    float dotp = 0;
                    for (uint j = 0; j < N; ++j) dotp += qr[g][j]*key[j];
                    float score = simd_sum(dotp)*rsqrt(float(DIM));
#ifdef DI_Q8_FAST_PEAK
                    // Both cases scale the smaller term by exp(smaller - larger).
                    // Keep the accumulator rescale before the value update below.
                    bool up = score > peak[g];
                    float factor = fast::exp(-abs(score - peak[g]));
                    float weight = up ? 1.0f : factor;
                    float decay = up ? factor : 1.0f;
                    for (uint j = 0; j < N; ++j) acc[g][j] *= decay;
                    mass[g] *= decay;
                    peak[g] = up ? score : peak[g];
#else
                    float weight = 1.0f;
                    if (score > peak[g]) {
                        float decay = fast::exp(peak[g]-score);
                        for (uint j = 0; j < N; ++j) acc[g][j] *= decay;
                        mass[g] *= decay;
                        peak[g] = score;
                    } else {
                        weight = fast::exp(score-peak[g]);
                    }
#endif
                    for (uint j = 0; j < N; ++j) acc[g][j] += weight*value[j];
                    mass[g] += weight;
                }
            }
            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                for (uint j = 0; j < N; ++j) sums[g][sg][lane*N+j] = acc[g][j];
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = -INFINITY, total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) top = max(top,peaks[g][i]);
                    for (uint i = 0; i < SIMDS; ++i) {
                        float w = masses[g][i] > 0 ? fast::exp(peaks[g][i]-top) : 0.0f;
                        total += sums[g][i][tid]*w;
                        denom += masses[g][i]*w;
                    }
                    size_t dest = (size_t(row)*HEADS+base+g)*PARTS+part;
                    result[dest*DIM+tid] = OUT(denom > 0 ? total/denom : 0.0f);
                    if (!tid) lse[dest] = denom > 0 ? top+log(denom) : -INFINITY;
                }
            }
        """)


def attention(query, keys, values, positions, slots, length, *, fast_peak=False):
    """Attend to packed physical rows, dequantizing only in registers.

    fast_peak opts into a predicated softmax update on the tested four-row shapes.
    """
    rows, heads, _, dim = query.shape
    kv_heads = keys.shape[1]
    repeats = heads // kv_heads
    qgroup = 4 if repeats % 4 == 0 else 2 if repeats % 2 == 0 else 1
    simds = 8 if dim == 128 else 4
    parts = _parts(length)
    dtype = mx.float32 if parts > 1 else query.dtype
    # Opt in only for measured single-token BF16/Q8 decode shapes.
    use_fast_peak = bool(
        fast_peak and rows == 4 and heads in (32, 64) and kv_heads == 4 and dim == 128
        and query.shape[2] == 1 and query.dtype == mx.bfloat16 and 2048 <= length <= 32768
        and keys.ndim == 4 and keys.shape == values.shape and keys.shape[-1] == dim // GROUP * WORDS
        and keys.dtype == values.dtype == mx.uint32
    )
    result, lse = _attention_kernel(use_fast_peak)(
        inputs=[query, keys, values, positions, slots],
        template=[("DIM", dim), ("HEADS", heads), ("KV_HEADS", kv_heads),
                  ("PARTS", parts), ("QGROUP", qgroup), ("SIMDS", simds), ("OUT", dtype)],
        grid=(32*simds*parts, heads//qgroup, rows), threadgroup=(32*simds, 1, 1),
        output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
        output_dtypes=[dtype, mx.float32])
    if parts == 1:
        return result
    return _merge_parts()(
        inputs=[result, lse], template=[("PARTS", parts), ("DIM", dim), ("OUT", query.dtype)],
        grid=(dim, rows * heads, 1), threadgroup=(dim, 1, 1),
        output_shapes=[query.shape], output_dtypes=[query.dtype])[0]


# ---------------------------------------------------------------------------
# Roadmap #06: Direct-read Q8 paged causal prefill with online LSE updates
# ---------------------------------------------------------------------------

_Q8_PREFILL_HEADER = "#pragma clang fp contract(off)\n" + _DECODE


@lru_cache(maxsize=2)
def _q8_prefill_slab_kernel(has_prev: bool = False):
    """Direct-read packed affine Q8 history slab for causal prefill.

    Each threadgroup has 8 SIMD groups (256 threads) that cooperatively load and
    dequantize a tile of ``TILE_T = 8`` Q8 K/V tokens into threadgroup memory,
    then reuse that tile across ``ROWS_PER_SG * QGROUP`` independent query
    (row, head) pairs with float32 online softmax. Never materializes a BF16
    copy of the historical KV cache in global memory.
    """
    input_names = ["query", "hist_k", "hist_v"]
    if has_prev:
        input_names.extend(["prev_o", "prev_lse"])
    return mx.fast.metal_kernel(
        name=f"qwen_q8_prefill_slab_{int(has_prev)}",
        input_names=input_names,
        output_names=["out_o", "out_lse"],
        header=f"#define HAS_PREV {int(has_prev)}\n" + _Q8_PREFILL_HEADER,
        ensure_row_contiguous=False,
        source="""
            constexpr uint SIMDS = 8;
            constexpr uint TILE_T = 8;
            constexpr uint N = DIM / 32;
            constexpr uint WORDS_PER_HEAD = (DIM / 32) * 9;

            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5;
            uint lane = tid & 31;

            uint q_block = threadgroup_position_in_grid.x;
            uint h_sub = threadgroup_position_in_grid.y;
            uint kv = threadgroup_position_in_grid.z;

            uint lq = uint(query_shape[2]);
            uint lh = uint(hist_k_shape[2]);
            uint base_h = kv * (HEADS / KV_HEADS) + h_sub * QGROUP;
            uint row_base = q_block * (SIMDS * ROWS_PER_SG);
            float scale = rsqrt(float(DIM));

            float qr[ROWS_PER_SG][QGROUP][N];
            float acc[ROWS_PER_SG][QGROUP][N];
            float peak[ROWS_PER_SG][QGROUP];
            float mass[ROWS_PER_SG][QGROUP];

            for (uint r = 0; r < ROWS_PER_SG; ++r) {
                uint qr_idx = row_base + r * SIMDS + sg;
                bool valid_r = qr_idx < lq;
                for (uint g = 0; g < QGROUP; ++g) {
                    uint h = base_h + g;
                    #if HAS_PREV
                    if (valid_r) {
                        size_t lse_idx = size_t(h) * lq + qr_idx;
                        float pl = prev_lse[lse_idx];
                        if (pl > -INFINITY) {
                            peak[r][g] = pl;
                            mass[r][g] = 1.0f;
                            size_t o_base = lse_idx * DIM + lane * N;
                            for (uint j = 0; j < N; ++j) acc[r][g][j] = prev_o[o_base + j];
                        } else {
                            peak[r][g] = -INFINITY;
                            mass[r][g] = 0.0f;
                            for (uint j = 0; j < N; ++j) acc[r][g][j] = 0.0f;
                        }
                    } else {
                        peak[r][g] = -INFINITY;
                        mass[r][g] = 0.0f;
                        for (uint j = 0; j < N; ++j) acc[r][g][j] = 0.0f;
                    }
                    #else
                    peak[r][g] = -INFINITY;
                    mass[r][g] = 0.0f;
                    for (uint j = 0; j < N; ++j) acc[r][g][j] = 0.0f;
                    #endif
                    if (valid_r) {
                        size_t q_off = size_t(h) * query_strides[1]
                                     + size_t(qr_idx) * query_strides[2]
                                     + (lane * N) * query_strides[3];
                        for (uint j = 0; j < N; ++j) {
                            qr[r][g][j] = float(query[q_off + j * query_strides[3]]);
                        }
                    } else {
                        for (uint j = 0; j < N; ++j) qr[r][g][j] = 0.0f;
                    }
                }
            }

            threadgroup float tg_k[TILE_T][DIM];
            threadgroup float tg_v[TILE_T][DIM];

            for (uint tile = 0; tile < lh; tile += TILE_T) {
                uint t_count = min(TILE_T, lh - tile);
                if (sg < t_count) {
                    uint t = tile + sg;
                    size_t word = (size_t(kv) * lh + t) * WORDS_PER_HEAD;
                    if (DIM == 128) {
                        size_t grp = word + (lane >> 3) * 9;
                        uint sub = lane & 7;
                        uint pk = hist_k[grp + sub];
                        uint pv = hist_v[grp + sub];
                        uint mk = hist_k[grp + 8];
                        uint mv = hist_v[grp + 8];
                        float sk = q8_scale(mk), bk = q8_bias(mk);
                        float sv = q8_scale(mv), bv = q8_bias(mv);
                        for (uint j = 0; j < N; ++j) {
                            tg_k[sg][lane * N + j] = fma(float((pk >> (8u * j)) & 255u), sk, bk);
                            tg_v[sg][lane * N + j] = fma(float((pv >> (8u * j)) & 255u), sv, bv);
                        }
                    } else {
                        for (uint j = 0; j < N; ++j) {
                            uint d = lane * N + j;
                            tg_k[sg][d] = q8_value(hist_k, word, d);
                            tg_v[sg][d] = q8_value(hist_v, word, d);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint tt = 0; tt < t_count; ++tt) {
                    float kv_r[N], vv_r[N];
                    for (uint j = 0; j < N; ++j) {
                        uint d = lane * N + j;
                        kv_r[j] = tg_k[tt][d];
                        vv_r[j] = tg_v[tt][d];
                    }
                    for (uint r = 0; r < ROWS_PER_SG; ++r) {
                        if (row_base + r * SIMDS + sg >= lq) continue;
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = 0.0f;
                            for (uint j = 0; j < N; ++j) dotp += qr[r][g][j] * kv_r[j];
                            float score = simd_sum(dotp) * scale;
                            if (score > peak[r][g]) {
                                float decay = fast::exp(peak[r][g] - score);
                                for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(acc[r][g][j], decay, vv_r[j]);
                                mass[r][g] = fma(mass[r][g], decay, 1.0f);
                                peak[r][g] = score;
                            } else {
                                float weight = fast::exp(score - peak[r][g]);
                                for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(weight, vv_r[j], acc[r][g][j]);
                                mass[r][g] += weight;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint r = 0; r < ROWS_PER_SG; ++r) {
                uint qr_idx = row_base + r * SIMDS + sg;
                if (qr_idx >= lq) continue;
                for (uint g = 0; g < QGROUP; ++g) {
                    uint h = base_h + g;
                    size_t lse_idx = size_t(h) * lq + qr_idx;
                    size_t o_base = lse_idx * DIM + lane * N;
                    float m = mass[r][g];
                    float inv_m = m > 0.0f ? (1.0f / m) : 0.0f;
                    for (uint j = 0; j < N; ++j) out_o[o_base + j] = acc[r][g][j] * inv_m;
                    if (!lane) out_lse[lse_idx] = m > 0.0f ? (peak[r][g] + log(m)) : -INFINITY;
                }
            }
        """)


@lru_cache(maxsize=1)
def _bf16_causal_chunk_merge_kernel():
    """BF16 causal self-attention inside the current prefill chunk merged online
    onto `(prev_o, prev_lse)` from the historical Q8 slabs (zero extra merge pass)."""
    return mx.fast.metal_kernel(
        name="qwen_bf16_causal_chunk_merge",
        input_names=["query", "cur_k", "cur_v", "prev_o", "prev_lse"],
        output_names=["out"],
        header="#pragma clang fp contract(off)\n",
        ensure_row_contiguous=False,
        source="""
            constexpr uint SIMDS = 8;
            constexpr uint TILE_T = 8;
            constexpr uint N = DIM / 32;

            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5;
            uint lane = tid & 31;

            uint q_block = threadgroup_position_in_grid.x;
            uint h_sub = threadgroup_position_in_grid.y;
            uint kv = threadgroup_position_in_grid.z;

            uint lq = uint(query_shape[2]);
            uint base_h = kv * (HEADS / KV_HEADS) + h_sub * QGROUP;
            uint row_base = q_block * (SIMDS * ROWS_PER_SG);
            uint max_row = min(lq, row_base + SIMDS * ROWS_PER_SG);
            float scale = rsqrt(float(DIM));

            float qr[ROWS_PER_SG][QGROUP][N];
            float acc[ROWS_PER_SG][QGROUP][N];
            float peak[ROWS_PER_SG][QGROUP];
            float mass[ROWS_PER_SG][QGROUP];

            for (uint r = 0; r < ROWS_PER_SG; ++r) {
                uint qr_idx = row_base + r * SIMDS + sg;
                bool valid_r = qr_idx < lq;
                for (uint g = 0; g < QGROUP; ++g) {
                    uint h = base_h + g;
                    if (valid_r) {
                        size_t lse_idx = size_t(h) * lq + qr_idx;
                        float pl = prev_lse[lse_idx];
                        if (pl > -INFINITY) {
                            peak[r][g] = pl;
                            mass[r][g] = 1.0f;
                            size_t o_base = lse_idx * DIM + lane * N;
                            for (uint j = 0; j < N; ++j) acc[r][g][j] = prev_o[o_base + j];
                        } else {
                            peak[r][g] = -INFINITY;
                            mass[r][g] = 0.0f;
                            for (uint j = 0; j < N; ++j) acc[r][g][j] = 0.0f;
                        }
                        size_t q_off = size_t(h) * query_strides[1]
                                     + size_t(qr_idx) * query_strides[2]
                                     + (lane * N) * query_strides[3];
                        for (uint j = 0; j < N; ++j) {
                            qr[r][g][j] = float(query[q_off + j * query_strides[3]]);
                        }
                    } else {
                        peak[r][g] = -INFINITY;
                        mass[r][g] = 0.0f;
                        for (uint j = 0; j < N; ++j) {
                            qr[r][g][j] = 0.0f;
                            acc[r][g][j] = 0.0f;
                        }
                    }
                }
            }

            threadgroup float tg_k[TILE_T][DIM];
            threadgroup float tg_v[TILE_T][DIM];

            for (uint tile = 0; tile < max_row; tile += TILE_T) {
                uint t_count = min(TILE_T, max_row - tile);
                if (sg < t_count) {
                    uint t = tile + sg;
                    size_t k_off = size_t(kv) * cur_k_strides[1] + size_t(t) * cur_k_strides[2]
                                 + (lane * N) * cur_k_strides[3];
                    size_t v_off = size_t(kv) * cur_v_strides[1] + size_t(t) * cur_v_strides[2]
                                 + (lane * N) * cur_v_strides[3];
                    for (uint j = 0; j < N; ++j) {
                        uint d = lane * N + j;
                        tg_k[sg][d] = float(cur_k[k_off + j * cur_k_strides[3]]);
                        tg_v[sg][d] = float(cur_v[v_off + j * cur_v_strides[3]]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint tt = 0; tt < t_count; ++tt) {
                    uint tk = tile + tt;
                    float kv_r[N], vv_r[N];
                    for (uint j = 0; j < N; ++j) {
                        uint d = lane * N + j;
                        kv_r[j] = tg_k[tt][d];
                        vv_r[j] = tg_v[tt][d];
                    }
                    for (uint r = 0; r < ROWS_PER_SG; ++r) {
                        uint qr_idx = row_base + r * SIMDS + sg;
                        if (qr_idx >= lq || tk > qr_idx) continue;
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = 0.0f;
                            for (uint j = 0; j < N; ++j) dotp += qr[r][g][j] * kv_r[j];
                            float score = simd_sum(dotp) * scale;
                            if (score > peak[r][g]) {
                                float decay = fast::exp(peak[r][g] - score);
                                for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(acc[r][g][j], decay, vv_r[j]);
                                mass[r][g] = fma(mass[r][g], decay, 1.0f);
                                peak[r][g] = score;
                            } else {
                                float weight = fast::exp(score - peak[r][g]);
                                for (uint j = 0; j < N; ++j) acc[r][g][j] = fma(weight, vv_r[j], acc[r][g][j]);
                                mass[r][g] += weight;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint r = 0; r < ROWS_PER_SG; ++r) {
                uint qr_idx = row_base + r * SIMDS + sg;
                if (qr_idx >= lq) continue;
                for (uint g = 0; g < QGROUP; ++g) {
                    uint h = base_h + g;
                    size_t o_base = (size_t(h) * lq + qr_idx) * DIM + lane * N;
                    float m = mass[r][g];
                    float inv_m = m > 0.0f ? (1.0f / m) : 0.0f;
                    for (uint j = 0; j < N; ++j) out[o_base + j] = OUT(acc[r][g][j] * inv_m);
                }
            }
        """)


def _choose_prefill_tile(repeats: int, q_tile: int) -> tuple[int, int]:
    """Map requested `q_tile` (8/16/32) to `(ROWS_PER_SG, QGROUP)` with constant register budget."""
    if q_tile not in (8, 16, 32):
        raise ValueError(f"q_tile must be one of (8, 16, 32), got {q_tile}")
    rows_per_sg = q_tile // 8
    max_qgroup = max(1, 4 // rows_per_sg)
    for g in (max_qgroup, 2, 1):
        if g <= max_qgroup and repeats % g == 0:
            return rows_per_sg, g
    return rows_per_sg, 1


@lru_cache(maxsize=1)
def _dequantize_q8_pair_bf16_kernel():
    """Single-dispatch affine Q8 -> BF16 dequantizer for `(pk, pv)` (bit-exact vs `mx.dequantize`)."""
    return mx.fast.metal_kernel(
        name="qwen_dequant_q8_pair_bf16",
        input_names=["pk", "pv"],
        output_names=["ok", "ov"],
        ensure_row_contiguous=True,
        source="""
            uint g = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            uint ng = DIM / 32;
            size_t base = (size_t(row) * ng + g) * 9;
            size_t obase = size_t(row) * DIM + g * 32;
            uint mk = pk[base + 8], mv = pv[base + 8];
            float sk = float(as_type<bfloat>(ushort(mk & 65535u)));
            float bk = float(as_type<bfloat>(ushort(mk >> 16)));
            float sv = float(as_type<bfloat>(ushort(mv & 65535u)));
            float bv = float(as_type<bfloat>(ushort(mv >> 16)));
            for (uint w = 0; w < 8; ++w) {
                uint ck = pk[base + w], cv = pv[base + w];
                for (uint b = 0; b < 4; ++b) {
                    uint d = obase + w * 4 + b;
                    ok[d] = bfloat(fma(float((ck >> (8u * b)) & 255u), sk, bk));
                    ov[d] = bfloat(fma(float((cv >> (8u * b)) & 255u), sv, bv));
                }
            }
        """,
    )


def dequantize_q8_pair_bf16(pk: mx.array, pv: mx.array, dim: int) -> tuple[mx.array, mx.array]:
    """Dequantize packed affine Q8 `[B, Hkv, T, W]` pair to BF16 in one Metal dispatch."""
    b, hkv, t, _ = pk.shape
    ng = dim // GROUP
    out_shape = (b, hkv, t, dim)
    return _dequantize_q8_pair_bf16_kernel()(
        inputs=[pk, pv],
        template=[("DIM", dim)],
        grid=(ng, b * hkv * t, 1),
        threadgroup=(ng, 1, 1),
        output_shapes=[out_shape, out_shape],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )


# One buffer per slab, plus the BF16 tail, offsets and output. With the
# default 4K slabs this covers 64K of history without a long argument list.
_MAX_JOIN_SLABS = 16


def _can_join_q8(q, k_cur, v_cur, slabs):
    if len(slabs) > _MAX_JOIN_SLABS or not (q.dtype == k_cur.dtype == v_cur.dtype == mx.bfloat16):
        return False
    _, _, length, dim = q.shape
    kv_heads = k_cur.shape[1]
    if not length or not (k_cur.shape == v_cur.shape == (1, kv_heads, length, dim)):
        return False
    return all(
        k.dtype == v.dtype == mx.uint32
        and k.shape == v.shape == (1, kv_heads, k.shape[2], dim // GROUP * WORDS)
        for k, v in slabs
    )


@lru_cache(maxsize=_MAX_JOIN_SLABS)
def _q8_join_kernel(count):
    """Write one complete K or V tensor. Slab lengths are runtime values."""
    names = [f"slab{i}" for i in range(count)]
    return mx.fast.metal_kernel(
        name=f"qwen_q8_join_{count}",
        input_names=[*names, "tail", "offsets"], output_names=["out"],
        ensure_row_contiguous=True,
        source="""
            const device uint* slabs[] = {""" + ", ".join(names) + """};
            uint x = thread_position_in_grid.x;
            uint head = thread_position_in_grid.y;
            uint slab = thread_position_in_grid.z;
            uint start = offsets[slab], len = offsets[slab+1] - start;
            if (x >= len * (DIM/4)) return;
            size_t dst = (size_t(head) * offsets[COUNT+1] + start) * DIM + x * 4;
            size_t src = size_t(head) * len * (DIM/4) + x;
            if (slab == COUNT) {
                for (uint j = 0; j < 4; ++j) out[dst+j] = tail[src*4+j];
                return;
            }
            // Eight lanes share one affine scale and bias for 32 channels.
            const device uint* group = slabs[slab] + (src / 8) * 9;
            uint params = group[8];
            float4 codes = float4(as_type<uchar4>(group[src % 8]));
            float4 val = fma(codes, q8_scale(params), q8_bias(params));
            for (uint j = 0; j < 4; ++j) out[dst+j] = bfloat(val[j]);
        """,
        header=_DECODE,
    )


def _join_q8_prefill(slabs, k_cur, v_cur):
    """Unpack slabs directly into the final SDPA inputs, including the unquantized tail."""
    _, heads, length, dim = k_cur.shape
    sizes = [k.shape[2] for k, _ in slabs] + [length]
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    total = offsets[-1]
    bounds = mx.array(offsets, mx.uint32)
    kernel = _q8_join_kernel(len(slabs))

    def join(index, tail):
        return kernel(
            inputs=[*(pair[index] for pair in slabs), tail, bounds],
            template=[("DIM", dim), ("COUNT", len(slabs))],
            grid=(max(sizes) * (dim // 4), heads, len(sizes)), threadgroup=(128, 1, 1),
            output_shapes=[(1, heads, total, dim)], output_dtypes=[mx.bfloat16],
        )[0]

    return join(0, k_cur), join(1, v_cur)


def direct_read_q8_prefill(
    q: mx.array,
    k_cur: mx.array,
    v_cur: mx.array,
    history_q8_slabs: list[tuple[mx.array, mx.array]],
    *,
    q_tile: int = 8,
    backend: str = "fused_deq_sdpa",
) -> mx.array:
    """Causal prefill attention over historical packed Q8 slabs + BF16 current chunk.

    `backend="fused_deq_sdpa"` (default) uses single-dispatch `dequantize_q8_pair_bf16`
    (2.1× faster than `unpack_q8 + mx.dequantize`, bit-exact) followed by MLX's native
    hardware-MMA `scaled_dot_product_attention`, which is 2.3–5.1× faster than scalar
    Metal online softmax on Apple M4 while keeping #02's 1.00× paged Q8 write amp.
    `backend="scalar_metal"` selects the direct register-dequant Metal kernel directly.
    With DEEPINFER_Q8_JOIN=1, eligible BF16 inputs use two direct writes
    instead of allocating a second copy of the dequantized history.
    Empty slabs are skipped in both modes.
    """
    batch, heads, lq, dim = q.shape
    if batch != 1:
        raise ValueError(f"direct_read_q8_prefill expects batch=1, got {batch}")
    if dim not in (32, 64, 128):
        raise ValueError(f"direct_read_q8_prefill supports dim in (32, 64, 128), got {dim}")
    non_empty = [(sk, sv) for sk, sv in history_q8_slabs if sk.shape[2] > 0]
    if not non_empty:
        mask = "causal" if lq > 1 else None
        return mx.fast.scaled_dot_product_attention(q, k_cur, v_cur, scale=dim**-0.5, mask=mask)

    if backend == "fused_deq_sdpa":
        if os.environ.get("DEEPINFER_Q8_JOIN") == "1" and _can_join_q8(q, k_cur, v_cur, non_empty):
            all_k, all_v = _join_q8_prefill(non_empty, k_cur, v_cur)
            # MLX aligns the causal triangle to the right edge of the KV sequence.
            return mx.fast.scaled_dot_product_attention(
                q, all_k, all_v, scale=dim**-0.5, mask="causal" if lq > 1 else None)
        d_ks, d_vs = [], []
        lh = 0
        for hk, hv in non_empty:
            dk, dv = dequantize_q8_pair_bf16(hk, hv, dim)
            d_ks.append(dk)
            d_vs.append(dv)
            lh += int(hk.shape[2])
        all_k = mx.concatenate([*d_ks, k_cur], axis=2)
        all_v = mx.concatenate([*d_vs, v_cur], axis=2)
        if lq == 1:
            mask = None
        else:
            qi = mx.arange(lq)[:, None] + lh
            kj = mx.arange(lh + lq)[None, :]
            mask = qi >= kj
        return mx.fast.scaled_dot_product_attention(q, all_k, all_v, scale=dim**-0.5, mask=mask)
    if backend != "scalar_metal":
        raise ValueError(f"Unsupported direct_read_q8_prefill backend: {backend}")

    kv_heads = k_cur.shape[1]
    repeats = heads // kv_heads
    rows_per_sg, qgroup = _choose_prefill_tile(repeats, q_tile)
    rows_per_tg = 8 * rows_per_sg
    q_blocks = (lq + rows_per_tg - 1) // rows_per_tg
    h_subs = repeats // qgroup
    grid = (256 * q_blocks, h_subs, kv_heads)
    tg = (256, 1, 1)
    base_template = [
        ("HEADS", heads), ("KV_HEADS", kv_heads), ("DIM", dim),
        ("QGROUP", qgroup), ("ROWS_PER_SG", rows_per_sg),
    ]

    o_shape = (1, heads, lq, dim)
    lse_shape = (1, heads, lq)
    prev_o = None
    prev_lse = None
    for hk, hv in non_empty:
        if prev_o is None:
            prev_o, prev_lse = _q8_prefill_slab_kernel(False)(
                inputs=[q, hk, hv],
                template=base_template,
                grid=grid,
                threadgroup=tg,
                output_shapes=[o_shape, lse_shape],
                output_dtypes=[mx.float32, mx.float32],
            )
        else:
            prev_o, prev_lse = _q8_prefill_slab_kernel(True)(
                inputs=[q, hk, hv, prev_o, prev_lse],
                template=base_template,
                grid=grid,
                threadgroup=tg,
                output_shapes=[o_shape, lse_shape],
                output_dtypes=[mx.float32, mx.float32],
            )

    out = _bf16_causal_chunk_merge_kernel()(
        inputs=[q, k_cur, v_cur, prev_o, prev_lse],
        template=base_template + [("OUT", q.dtype)],
        grid=grid,
        threadgroup=tg,
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
    return out


# ---------------------------------------------------------------------------
# Roadmap #15: Compact slot-ready Q8 decode packing (zero intermediate transpose)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _quantize_pair_slot_kernel():
    """Quantize decode `[B, Hkv, 1, D]` BF16 K/V directly to slot-ready `[B, Hkv, W]` uint32.

    Uses the exact same affine zero-point, rounding, and BF16 scale/bias packing
    as `_quantize_pair_kernel`, matching one-shot `quantize_pair` byte-for-byte
    while avoiding the intermediate `[B, Hkv, 1, W]` -> `squeeze(2)` tensor view.
    """
    return mx.fast.metal_kernel(
        name="qwen_pack_q8_pair_slot",
        input_names=["keys", "values"],
        output_names=["slot_k", "slot_v"],
        ensure_row_contiguous=False,
        header="#pragma clang fp contract(off)\n",
        source="""
            uint d = thread_position_in_grid.x, lane = d & 31;
            uint rowhead = thread_position_in_grid.y;
            uint vectors = keys_shape[0] * HEADS;
            bool value = rowhead >= vectors;
            rowhead = value ? rowhead - vectors : rowhead;
            uint r = rowhead / HEADS, h = rowhead % HEADS;
            size_t index = size_t(rowhead) * (DIM / 32) + d / 32;
            size_t offset = value
                ? r * values_strides[0] + h * values_strides[1] + d * values_strides[3]
                : r * keys_strides[0] + h * keys_strides[1] + d * keys_strides[3];
            float x = value ? float(values[offset]) : float(keys[offset]);
            float lo = simd_min(x), hi = simd_max(x);
            float magnitude = max((hi - lo) / 255.0f, 1.0e-7f);
            bool negative_edge = abs(lo) > abs(hi);
            float scale = negative_edge ? magnitude : -magnitude;
            float edge = negative_edge ? lo : hi;
            float zero = round(edge / scale);
            float bias = 0.0f;
            if (zero != 0.0f) {
                scale = edge / zero;
                bias = edge;
            }
            uint code = uint(clamp(round((x - bias) / scale), 0.0f, 255.0f));
            uint codes = code | (simd_shuffle_down(code, ushort(1)) << 8)
                              | (simd_shuffle_down(code, ushort(2)) << 16)
                              | (simd_shuffle_down(code, ushort(3)) << 24);
            device uint* out = value ? slot_v : slot_k;
            if ((lane & 3u) == 0) out[index * 9 + lane / 4] = codes;
            if (!lane) {
                uint s = uint(as_type<ushort>(static_cast<bfloat>(scale)));
                uint b = uint(as_type<ushort>(static_cast<bfloat>(bias)));
                out[index * 9 + 8] = s | (b << 16);
            }
        """,
    )


def quantize_pair_for_slots(keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
    """Pack single-step `[B, Hkv, 1, D]` BF16 K/V directly into `[B, Hkv, W]` uint32 slot layout."""
    if keys.shape[2] != 1 or values.shape[2] != 1:
        pk, pv = quantize_pair(keys, values)
        return pk.squeeze(2), pv.squeeze(2)
    keys, values = keys.astype(mx.bfloat16), values.astype(mx.bfloat16)
    rows, heads, _, dim = keys.shape
    out_shape = (rows, heads, (dim // GROUP) * WORDS)
    return _quantize_pair_slot_kernel()(
        inputs=[keys, values],
        template=[("HEADS", heads), ("DIM", dim)],
        grid=(dim, 2 * rows * heads, 1),
        threadgroup=(dim, 1, 1),
        output_shapes=[out_shape, out_shape],
        output_dtypes=[mx.uint32, mx.uint32],
    )


def assert_exclusive_writes(writes: mx.array) -> None:
    """Verify decode slot indices are unique so parallel writes never collide."""
    vals = writes.tolist()
    if len(vals) != len(set(vals)):
        raise ValueError(f"Non-exclusive write slots detected: {vals}")
