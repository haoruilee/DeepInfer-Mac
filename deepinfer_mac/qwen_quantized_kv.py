"""Packed affine Q8 KV with fused online softmax on Apple GPUs.

A 32-channel group occupies nine uint32 words: eight code words followed
by a BF16 scale/bias pair. Quantization writes the final representation
for both K and V together. The attention kernel reuses each dequantized
vector across the query heads of its GQA group.
"""
from functools import lru_cache

import mlx.core as mx

from .paged_attention import _merge_parts


GROUP = 32
WORDS = 9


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


@lru_cache(maxsize=1)
def _attention_kernel():
    return mx.fast.metal_kernel(
        name="qwen_packed_q8_gqa", input_names=["query", "keys", "values", "positions", "slots"],
        output_names=["result", "lse"], header=_DECODE, ensure_row_contiguous=False, source="""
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
                    float weight = 1.0f;
                    if (score > peak[g]) {
                        float decay = fast::exp(peak[g]-score);
                        for (uint j = 0; j < N; ++j) acc[g][j] *= decay;
                        mass[g] *= decay;
                        peak[g] = score;
                    } else {
                        weight = fast::exp(score-peak[g]);
                    }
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


def attention(query, keys, values, positions, slots, length):
    """Read live compressed physical rows; dequantize only into GPU registers."""
    rows, heads, _, dim = query.shape
    kv_heads = keys.shape[1]
    repeats = heads // kv_heads
    qgroup = 4 if repeats % 4 == 0 else 2 if repeats % 2 == 0 else 1
    simds = 8 if dim == 128 else 4
    parts = _parts(length)
    dtype = mx.float32 if parts > 1 else query.dtype
    result, lse = _attention_kernel()(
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
