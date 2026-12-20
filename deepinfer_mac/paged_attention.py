"""Page-table GQA (BF16 and packed affine Q8) for Qwen decode on Apple Silicon."""
from functools import lru_cache

import mlx.core as mx
import numpy as np

PAGE = 64


_PREFIX_ADDRESS = """
inline size_t prefix_offset(int page, uint token, uint kv, uint channel,
                            uint length, uint page_size, uint dim) {
    uint index = uint(-page - 2) * page_size + token;
    return (size_t(kv) * length + index) * dim + channel;
}
"""

_Q8_HELPERS = """
inline float pq8_scale(uint p) { return float(as_type<bfloat>(ushort(p & 65535u))); }
inline float pq8_bias(uint p) { return float(as_type<bfloat>(ushort(p >> 16))); }
inline float pq8_value(const device uint* packed, size_t base, uint d) {
    size_t grp = base + (d / 32) * 9;
    uint code = (packed[grp + (d % 32) / 4] >> ((d & 3u) * 8)) & 255u;
    uint params = packed[grp + 8];
    return float(code) * pq8_scale(params) + pq8_bias(params);
}
inline size_t prefix_q8_offset(int page, uint token, uint kv, uint length, uint page_size, uint words_per_head) {
    uint index = uint(-page - 2) * page_size + token;
    return (size_t(kv) * length + index) * words_per_head;
}
"""


def dequantize_q8(packed: mx.array, dim: int) -> mx.array:
    """Restore BF16 [B, Hkv, T, D] from packed affine Q8 [B, Hkv, T, D // 32 * 9]."""
    codes, scale, bias = unpack_q8(packed)
    return mx.dequantize(codes, scale, bias, group_size=Q8_GROUP, bits=8).astype(mx.bfloat16)


class QuantizedPrefixKV:
    """Immutable shared prefix stored in packed affine Q8 (43.75% smaller than BF16).

    Exposes `.q8_layer(i)` zero-copy for `PagedWave(kv_bits=8)` decode and `.layer(i)`
    on-demand single-layer BF16 dequantization so suffix forks remain compatible.
    """

    def __init__(self, length: int, qk: dict[int, mx.array], qv: dict[int, mx.array], dim: int, base=None):
        self.length = length
        self.qk = qk
        self.qv = qv
        self.dim = dim
        self.base = base

    @classmethod
    def from_seq_kv(cls, seq_kv, layers, dim: int, *, reclaim: bool = False):
        if isinstance(seq_kv, cls):
            return seq_kv
        qk, qv = {}, {}
        for i in list(layers):
            pk, pv = seq_kv.layer(i)
            ki, vi = quantize_pair(pk, pv)
            mx.eval(ki, vi)
            qk[i], qv[i] = ki, vi
            if reclaim and seq_kv.base is None:
                seq_kv.k.pop(i, None)
                seq_kv.v.pop(i, None)
        return cls(seq_kv.length, qk, qv, dim)

    def q8_layer(self, i: int):
        if self.base is None:
            return self.qk[i], self.qv[i]
        hk, hv = self.base.q8_layer(i)
        return mx.concatenate([hk, self.qk[i]], axis=2), mx.concatenate([hv, self.qv[i]], axis=2)

    def layer(self, i: int):
        qk, qv = self.q8_layer(i)
        return dequantize_q8(qk, self.dim), dequantize_q8(qv, self.dim)

    def prefix(self, length: int):
        if length == self.length:
            return self
        if self.base is not None and length <= self.base.length:
            return self.base.prefix(length)
        kept = length - (self.base.length if self.base is not None else 0)
        return QuantizedPrefixKV(
            length,
            {i: x[:, :, :kept] for i, x in self.qk.items()},
            {i: x[:, :, :kept] for i, x in self.qv.items()},
            self.dim,
            base=self.base,
        )

    def segments(self):
        if self.base is None:
            yield 0, self.length, self.qk, self.qv
        else:
            yield from self.base.segments()
            yield self.base.length, self.length, self.qk, self.qv

    def span(self, start: int, stop: int):
        parts = [
            (k, v, max(lo, start) - lo, min(hi, stop) - lo)
            for lo, hi, k, v in self.segments()
            if lo < stop and start < hi
        ]
        caches = []
        for j in range(2):
            slices = []
            for k, v, lo, hi in parts:
                cache = k if j == 0 else v
                slices.append({i: mx.contiguous(x[:, :, lo:hi]) for i, x in cache.items()})
            caches.append(
                slices[0]
                if len(slices) == 1
                else {i: mx.concatenate([s[i] for s in slices], axis=2) for i in slices[0]}
            )
        return QuantizedPrefixKV(stop - start, caches[0], caches[1], self.dim)


@lru_cache(maxsize=2)
def _attention(borrowed=False):
    return mx.fast.metal_kernel(
        name=f"qwen_paged_gqa_{int(borrowed)}",
        input_names=["query", "keys", "values", "pages", "positions"]
                    + (["prefix_keys", "prefix_values"] if borrowed else []),
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _PREFIX_ADDRESS,
        source="""
            uint row = threadgroup_position_in_grid.z;
            uint h = threadgroup_position_in_grid.y;
            uint part = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            uint q0 = (row * HEADS + h) * DIM + lane * N;
            float q[N], acc[N] = {};
            for (uint j = 0; j < N; ++j) q[j] = float(query[q0+j]);
            float peak = -INFINITY, mass = 0;
            for (uint p = part; p <= uint(positions[row]) / PAGE_SIZE; p += PARTS) {
                int page = pages[row * pages_shape[1] + p];
                uint count = min(uint(PAGE_SIZE), uint(positions[row])+1 - p*PAGE_SIZE);
                for (uint t = sg; t < count; t += 8) {
                    size_t offset = (((size_t(page)*PAGE_SIZE+t)*KV_HEADS+kv)*DIM) + lane*N;
                    const device bfloat* read_k = keys;
                    const device bfloat* read_v = values;
                    #if BORROWED
                    if (page < 0) {
                        offset = prefix_offset(page, t, kv, lane*N, prefix_keys_shape[2], PAGE_SIZE, DIM);
                        read_k = prefix_keys;
                        read_v = prefix_values;
                    }
                    #endif
                    float dotp = 0;
                    for (uint j = 0; j < N; ++j) dotp += q[j] * float(read_k[offset+j]);
                    float score = simd_sum(dotp) * rsqrt(float(DIM));
                    float top = max(peak, score);
                    float old = exp(peak-top), weight = exp(score-top);
                    for (uint j = 0; j < N; ++j)
                        acc[j] = acc[j]*old + weight*float(read_v[offset+j]);
                    mass = mass*old + weight;
                    peak = top;
                }
            }
            threadgroup float sums[8][DIM];
            threadgroup float peaks[8], masses[8];
            if (!lane) { peaks[sg] = peak; masses[sg] = mass; }
            for (uint j = 0; j < N; ++j) sums[sg][lane*N+j] = acc[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                float top = peaks[0];
                for (uint i = 1; i < 8; ++i) top = max(top, peaks[i]);
                float total = 0, denom = 0;
                for (uint i = 0; i < 8; ++i) {
                    float factor = masses[i] > 0 ? exp(peaks[i]-top) : 0;
                    total += sums[i][tid]*factor;
                    denom += masses[i]*factor;
                }
                uint dst = (row * HEADS + h) * PARTS + part;
                result[dst*DIM+tid] = OUT(denom > 0 ? total / denom : 0);
                if (!tid) lse[dst] = denom > 0 ? top + log(denom) : -INFINITY;
            }
        """)


@lru_cache(maxsize=2)
def _grouped_attention(borrowed=False):
    """Register-grouped multi-head BF16 GQA: load each KV vector once per simdgroup and
    update all QGROUP query heads in registers without inner threadgroup barriers."""
    return mx.fast.metal_kernel(
        name=f"qwen_paged_gqa_reggroup_{int(borrowed)}",
        input_names=["query", "keys", "values", "pages", "positions"]
                    + (["prefix_keys", "prefix_values"] if borrowed else []),
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _PREFIX_ADDRESS,
        source="""
            uint row = threadgroup_position_in_grid.z;
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint part = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }
            for (uint p = part; p <= uint(positions[row]) / PAGE_SIZE; p += PARTS) {
                int page = pages[row * pages_shape[1] + p];
                uint count = min(uint(PAGE_SIZE), uint(positions[row]) + 1 - p * PAGE_SIZE);
                for (uint t = sg; t < count; t += SIMDS) {
                    size_t offset = (((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * DIM) + lane * N;
                    const device bfloat* read_k = keys;
                    const device bfloat* read_v = values;
                    #if BORROWED
                    if (page < 0) {
                        offset = prefix_offset(page, t, kv, lane * N, prefix_keys_shape[2], PAGE_SIZE, DIM);
                        read_k = prefix_keys;
                        read_v = prefix_values;
                    }
                    #endif
                    float key[N], val[N];
                    for (uint j = 0; j < N; ++j) {
                        key[j] = float(read_k[offset + j]);
                        val[j] = float(read_v[offset + j]);
                    }
                    for (uint g = 0; g < QGROUP; ++g) {
                        float dotp = 0;
                        for (uint j = 0; j < N; ++j) dotp += qr[g][j] * key[j];
                        float score = simd_sum(dotp) * rsqrt(float(DIM));
                        if (score > peak[g]) {
                            float decay = fast::exp(peak[g] - score);
                            for (uint j = 0; j < N; ++j) acc[g][j] = acc[g][j] * decay + val[j];
                            mass[g] = mass[g] * decay + 1.0f;
                            peak[g] = score;
                        } else {
                            float weight = fast::exp(score - peak[g]);
                            for (uint j = 0; j < N; ++j) acc[g][j] += weight * val[j];
                            mass[g] += weight;
                        }
                    }
                }
            }
            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                for (uint j = 0; j < N; ++j) sums[g][sg][lane * N + j] = acc[g][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = peaks[g][0];
                    for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                    float total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) {
                        float factor = masses[g][i] > 0 ? fast::exp(peaks[g][i] - top) : 0.0f;
                        total += sums[g][i][tid] * factor;
                        denom += masses[g][i] * factor;
                    }
                    size_t dst = (size_t(row) * HEADS + base_h + g) * PARTS + part;
                    result[dst * DIM + tid] = OUT(denom > 0 ? total / denom : 0.0f);
                    if (!tid) lse[dst] = denom > 0 ? top + log(denom) : -INFINITY;
                }
            }
        """)


@lru_cache(maxsize=2)
def _paged_q8_attention(borrowed=False):
    """Register-grouped multi-head Paged-Q8 GQA over page tables and negative borrowed Q8 prefix pages."""
    return mx.fast.metal_kernel(
        name=f"qwen_paged_q8_gqa_{int(borrowed)}",
        input_names=["query", "keys", "values", "pages", "positions"]
                    + (["prefix_keys", "prefix_values"] if borrowed else []),
        output_names=["result", "lse"],
        header=f"#define BORROWED {int(borrowed)}\n" + _Q8_HELPERS,
        source="""
            uint row = threadgroup_position_in_grid.z;
            uint base_h = threadgroup_position_in_grid.y * QGROUP;
            uint part = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint sg = tid >> 5, lane = tid & 31;
            uint kv = base_h / (HEADS / KV_HEADS);
            constexpr uint N = DIM / 32;
            constexpr uint WORDS_PER_HEAD = (DIM / 32) * 9;
            float qr[QGROUP][N], acc[QGROUP][N] = {};
            float peak[QGROUP], mass[QGROUP] = {};
            for (uint g = 0; g < QGROUP; ++g) {
                peak[g] = -INFINITY;
                uint q0 = (row * HEADS + base_h + g) * DIM + lane * N;
                for (uint j = 0; j < N; ++j) qr[g][j] = float(query[q0 + j]);
            }
            uint row_base = row * pages_shape[1];
            uint max_p = uint(positions[row]) / PAGE_SIZE;
            uint total_tok = uint(positions[row]) + 1;
            uint grp_off = (lane >> 3) * 9;
            uint sub = lane & 7;
            for (uint p = part; p <= max_p; p += PARTS) {
                int page = pages[row_base + p];
                uint count = min(uint(PAGE_SIZE), total_tok - p * PAGE_SIZE);
                for (uint t = sg; t < count; t += SIMDS) {
                    size_t word = ((size_t(page) * PAGE_SIZE + t) * KV_HEADS + kv) * WORDS_PER_HEAD;
                    const device uint* rk = keys;
                    const device uint* rv = values;
                    #if BORROWED
                    if (page < 0) {
                        word = prefix_q8_offset(page, t, kv, prefix_keys_shape[2], PAGE_SIZE, WORDS_PER_HEAD);
                        rk = prefix_keys;
                        rv = prefix_values;
                    }
                    #endif
                    if (DIM == 128) {
                        size_t grp = word + grp_off;
                        uchar4 ck = as_type<uchar4>(rk[grp + sub]);
                        uint mk = rk[grp + 8];
                        float sk = pq8_scale(mk), bk = pq8_bias(mk);
                        float4 kv4 = fma(float4(ck), sk, bk);
                        float scores[QGROUP];
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = dot(float4(qr[g][0], qr[g][1], qr[g][2], qr[g][3]), kv4);
                            scores[g] = simd_sum(dotp) * rsqrt(float(DIM));
                        }
                        uchar4 cv = as_type<uchar4>(rv[grp + sub]);
                        uint mv = rv[grp + 8];
                        float sv = pq8_scale(mv), bv = pq8_bias(mv);
                        float4 vv4 = fma(float4(cv), sv, bv);
                        for (uint g = 0; g < QGROUP; ++g) {
                            float score = scores[g];
                            if (score > peak[g]) {
                                float decay = fast::exp(peak[g] - score);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(acc[g][j], decay, vv4[j]);
                                mass[g] = fma(mass[g], decay, 1.0f);
                                peak[g] = score;
                            } else {
                                float weight = fast::exp(score - peak[g]);
                                for (uint j = 0; j < N; ++j) acc[g][j] = fma(weight, vv4[j], acc[g][j]);
                                mass[g] += weight;
                            }
                        }
                    } else {
                        float key[N], val[N];
                        for (uint j = 0; j < N; ++j) {
                            uint d = lane * N + j;
                            key[j] = pq8_value(rk, word, d);
                            val[j] = pq8_value(rv, word, d);
                        }
                        for (uint g = 0; g < QGROUP; ++g) {
                            float dotp = 0;
                            for (uint j = 0; j < N; ++j) dotp += qr[g][j] * key[j];
                            float score = simd_sum(dotp) * rsqrt(float(DIM));
                            if (score > peak[g]) {
                                float decay = fast::exp(peak[g] - score);
                                for (uint j = 0; j < N; ++j) acc[g][j] = acc[g][j] * decay + val[j];
                                mass[g] = mass[g] * decay + 1.0f;
                                peak[g] = score;
                            } else {
                                float weight = fast::exp(score - peak[g]);
                                for (uint j = 0; j < N; ++j) acc[g][j] += weight * val[j];
                                mass[g] += weight;
                            }
                        }
                    }
                }
            }
            threadgroup float sums[QGROUP][SIMDS][DIM];
            threadgroup float peaks[QGROUP][SIMDS], masses[QGROUP][SIMDS];
            for (uint g = 0; g < QGROUP; ++g) {
                if (!lane) { peaks[g][sg] = peak[g]; masses[g][sg] = mass[g]; }
                for (uint j = 0; j < N; ++j) sums[g][sg][lane * N + j] = acc[g][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < DIM) {
                for (uint g = 0; g < QGROUP; ++g) {
                    float top = peaks[g][0];
                    for (uint i = 1; i < SIMDS; ++i) top = max(top, peaks[g][i]);
                    float total = 0.0f, denom = 0.0f;
                    for (uint i = 0; i < SIMDS; ++i) {
                        float factor = masses[g][i] > 0 ? fast::exp(peaks[g][i] - top) : 0.0f;
                        total += sums[g][i][tid] * factor;
                        denom += masses[g][i] * factor;
                    }
                    size_t dst = (size_t(row) * HEADS + base_h + g) * PARTS + part;
                    result[dst * DIM + tid] = OUT(denom > 0 ? total / denom : 0.0f);
                    if (!tid) lse[dst] = denom > 0 ? top + log(denom) : -INFINITY;
                }
            }
        """)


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


from .qwen_quantized_kv import GROUP as Q8_GROUP, WORDS as Q8_WORDS, quantize_pair, unpack as unpack_q8  # noqa: E402


def _choose_qgroup_simds(heads: int, n_kv: int, dim: int) -> tuple[int, int]:
    """Choose (QGROUP, SIMDS) within Apple Metal's 32 KiB threadgroup budget so every thread
    participates in the final DIM-wide reduction (`SIMDS * 32 >= DIM`).

    Cap QGROUP at 4: QGROUP=8 spills per-thread accumulators (`qr[8][4] + acc[8][4]`) to
    local memory on M4 (~3.6-4.2x slower than QGROUP=4)."""
    repeats = heads // n_kv
    simds = max(4, dim // 32)  # >= 4 simdgroups (128 threads >= DIM)
    for g in (4, 2, 1):
        if repeats % g == 0 and (g * simds * dim * 4 + 2 * g * simds * 4) <= 24576:
            return g, simds
    return 1, simds


class PageCursor:
    """Shared per-step RoPE offsets, physical write locations and read table."""

    def __init__(self, positions, table):
        self.offsets = mx.array(positions, mx.int32)
        self.table = table
        self.writes = table[mx.arange(len(positions)), self.offsets // PAGE] * PAGE + self.offsets % PAGE
        self.max_pos = int(positions.max())
        self.parts = min(32, self.max_pos // (PAGE * 4) + 1)

    def attend(self, q, k, v, keys, values, prefix=None):
        rows, heads, _, dim = q.shape
        parts = self.parts
        n_kv = keys.shape[1]
        out_dtype = mx.float32 if parts > 1 else q.dtype
        is_q8 = keys.dtype == mx.uint32
        if is_q8:
            pk, pv = quantize_pair(k, v)
            keys[self.writes] = pk.squeeze(2)
            values[self.writes] = pv.squeeze(2)
            qgroup, simds = _choose_qgroup_simds(heads, n_kv, dim)
            template = [
                ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                ("PAGE_SIZE", PAGE), ("PARTS", parts), ("QGROUP", qgroup),
                ("SIMDS", simds), ("OUT", out_dtype),
            ]
            inputs = [q, keys, values, self.table, self.offsets]
            if prefix is not None:
                inputs.extend(prefix)
            tg = 32 * simds
            out, lse = _paged_q8_attention(prefix is not None)(
                inputs=inputs, template=template,
                grid=(tg * parts, heads // qgroup, rows), threadgroup=(tg, 1, 1),
                output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
                output_dtypes=[out_dtype, mx.float32])
        else:
            keys[self.writes] = k.squeeze(2).astype(keys.dtype)
            values[self.writes] = v.squeeze(2).astype(values.dtype)
            qgroup, simds = _choose_qgroup_simds(heads, n_kv, dim)
            use_reggroup = qgroup > 1 and self.max_pos >= 512
            if use_reggroup:
                template = [
                    ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                    ("PAGE_SIZE", PAGE), ("PARTS", parts), ("QGROUP", qgroup),
                    ("SIMDS", simds), ("OUT", out_dtype),
                ]
                inputs = [q, keys, values, self.table, self.offsets]
                if prefix is not None:
                    inputs.extend(prefix)
                tg = 32 * simds
                out, lse = _grouped_attention(prefix is not None)(
                    inputs=inputs, template=template,
                    grid=(tg * parts, heads // qgroup, rows), threadgroup=(tg, 1, 1),
                    output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
                    output_dtypes=[out_dtype, mx.float32])
            else:
                template = [
                    ("HEADS", heads), ("KV_HEADS", n_kv), ("DIM", dim),
                    ("PAGE_SIZE", PAGE), ("PARTS", parts), ("OUT", out_dtype),
                ]
                inputs = [q, keys, values, self.table, self.offsets]
                if prefix is not None:
                    inputs.extend(prefix)
                out, lse = _attention(prefix is not None)(
                    inputs=inputs, template=template,
                    grid=(256 * parts, heads, rows), threadgroup=(256, 1, 1),
                    output_shapes=[(rows, heads, parts, dim), (rows, heads, parts)],
                    output_dtypes=[out_dtype, mx.float32])
        if parts == 1:
            return out
        return _merge_parts()(
            inputs=[out, lse], template=[("PARTS", parts), ("DIM", dim), ("OUT", q.dtype)],
            grid=(dim, rows * heads, 1), threadgroup=(dim, 1, 1),
            output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


class PagedWave:
    """Physical KV arena for one rolling batch (BF16 or packed affine Q8)."""

    def __init__(self, model, kv_bits: int = 16, *, reclaim_borrowed_prefix: bool = False):
        if kv_bits not in (8, 16):
            raise ValueError(f"PagedWave supports kv_bits in (8, 16), got {kv_bits}")
        self.layers = range(model.lo, model.hi)
        self.n_kv_heads = model.a.n_kv_heads
        self.head_dim = model.a.head_dim
        self.kv_bits = kv_bits
        self.reclaim_borrowed_prefix = reclaim_borrowed_prefix
        if kv_bits == 8:
            if self.head_dim % Q8_GROUP != 0:
                raise ValueError(f"Paged-Q8 requires head_dim divisible by {Q8_GROUP}")
            self.shape = (self.n_kv_heads, (self.head_dim // Q8_GROUP) * Q8_WORDS)
            self.dtype = mx.uint32
        else:
            self.shape = (self.n_kv_heads, self.head_dim)
            self.dtype = mx.bfloat16
        self.k_cache, self.v_cache = {}, {}
        self.capacity = 0
        self.shared = 0
        self.prefix = None
        self.prefix_tags = {}
        self.next_tag = 0

    @property
    def arena_bytes(self) -> int:
        return sum(x.nbytes for pool in (self.k_cache, self.v_cache) for x in pool.values())

    @property
    def prefix_bytes(self) -> int:
        if self.prefix is None:
            return 0
        if isinstance(self.prefix, QuantizedPrefixKV):
            return sum(x.nbytes for pool in (self.prefix.qk, self.prefix.qv) for x in pool.values())
        return sum(x.nbytes for pool in (self.prefix.k, self.prefix.v) for x in pool.values())

    def _tag(self, tokens):
        parent = 0
        tags = []
        for end in range(PAGE, len(tokens) + 1, PAGE):
            key = parent, tuple(tokens[end-PAGE:end])
            if key not in self.prefix_tags:
                self.next_tag += 1
                self.prefix_tags[key] = self.next_tag
            parent = self.prefix_tags[key]
            tags.append(parent)
        return tags

    def _grow(self, required):
        if required <= self.capacity:
            return
        capacity = max(required, self.capacity + max(4, self.capacity // 4))
        for pool in (self.k_cache, self.v_cache):
            for i in self.layers:
                extra = mx.zeros(((capacity - self.capacity) * PAGE, *self.shape), self.dtype)
                pool[i] = mx.concatenate([pool[i], extra]) if self.capacity else extra
        self.capacity = capacity

    def bind(self, states):
        # Live rows retain their page numbers. Rebuild ownership from live
        # references so the last departing reader releases a shared page.
        active = set()
        prefixes = {}
        for state in states:
            if state.kv is None:
                active.update(state.blocks)
                prefixes.update(zip(state.page_ids, state.blocks))
        if not any(block < 0 for block in active):
            self.prefix = None
        free = (i for i in range(self.capacity) if i not in active)
        high = self.capacity
        uploads = []
        borrowed_source = None
        for state in states:
            if state.kv is None:
                continue
            state.page_ids = self._tag(state.prompt_tokens)
            base = state.kv.base
            while base is not None and base.base is not None:
                base = base.base
            if not active and not prefixes and base is not None and base.length >= 8192:
                borrowed_source = base
                self.prefix = base
                for p, tag in enumerate(state.page_ids[:base.length // PAGE]):
                    prefixes.setdefault(tag, -p - 2)
            state.prompt_tokens = None
            state.blocks = []
            count = state.position // PAGE + 1
            fresh = []
            for p in range(count):
                key = state.page_ids[p] if p < len(state.page_ids) else None
                if key in prefixes:
                    state.blocks.append(prefixes[key])
                    continue
                block = next(free, None)
                if block is None:
                    block = high
                    high += 1
                if key is not None:
                    prefixes[key] = block
                state.blocks.append(block)
                if p * PAGE < state.position:
                    fresh.append((p, block))
            if fresh:
                uploads.append((state.kv, fresh))

        self._grow(high)
        for kv, fresh in uploads:
            src = np.concatenate([np.arange(p*PAGE, min(kv.length, (p+1)*PAGE)) for p, _ in fresh])
            dst = np.concatenate([b*PAGE + np.arange(min(PAGE, kv.length-p*PAGE)) for p, b in fresh])
            if self.kv_bits == 8 and isinstance(kv, QuantizedPrefixKV):
                reads = mx.array(src, mx.int32)
                writes = mx.array(dst, mx.int32)
                for i in self.layers:
                    qk_i, qv_i = kv.q8_layer(i)
                    self.k_cache[i][writes] = qk_i[0].transpose(1, 0, 2)[reads]
                    self.v_cache[i][writes] = qv_i[0].transpose(1, 0, 2)[reads]
                continue
            for lo, hi, keys, values in kv.segments():
                begin, end = np.searchsorted(src, [lo, hi])
                if begin == end:
                    continue
                reads = mx.array(src[begin:end] - lo, mx.int32)
                writes = mx.array(dst[begin:end], mx.int32)
                if self.kv_bits == 8:
                    sample_val = next(iter(keys.values()), None)
                    already_q8 = sample_val is not None and sample_val.dtype == mx.uint32
                    for i in self.layers:
                        ks = mx.take(keys[i], reads, axis=2)
                        vs = mx.take(values[i], reads, axis=2)
                        qk_i, qv_i = (ks, vs) if already_q8 else quantize_pair(ks, vs)
                        self.k_cache[i][writes] = qk_i[0].transpose(1, 0, 2)
                        self.v_cache[i][writes] = qv_i[0].transpose(1, 0, 2)
                else:
                    for pool, cache in ((self.k_cache, keys), (self.v_cache, values)):
                        for i in self.layers:
                            pool[i][writes] = cache[i][0].transpose(1, 0, 2)[reads]

        if self.kv_bits == 8 and borrowed_source is not None:
            self.prefix = QuantizedPrefixKV.from_seq_kv(
                borrowed_source, self.layers, self.head_dim, reclaim=self.reclaim_borrowed_prefix
            )
            for state in states:
                if state.kv is not None and state.kv.base is borrowed_source:
                    state.kv.base = self.prefix

        self.blocks = [s.blocks for s in states]
        occupied = {b for blocks in self.blocks for b in blocks}
        self.free = [i for i in reversed(range(self.capacity)) if i not in occupied]
        self._update_table()
        self.positions = np.array([s.position for s in states], dtype=np.int32)
        self.shared = sum(len(s.page_ids) for s in states) - len(prefixes)
        self.prefix_tags = {key: tag for key, tag in self.prefix_tags.items() if tag in prefixes}
        self._cursor = None

    def _update_table(self):
        width = max(map(len, self.blocks))
        self.table = mx.array([blocks + [-1] * (width - len(blocks))
                               for blocks in self.blocks], mx.int32)

    @property
    def borrowed(self):
        return self.prefix.length // PAGE if self.prefix is not None else 0

    @property
    def pos(self):
        if self._cursor is None:
            changed = False
            for n, blocks in zip(self.positions, self.blocks):
                if n == len(blocks) * PAGE:
                    if not self.free:
                        old = self.capacity
                        self._grow(old + 1)
                        self.free.extend(reversed(range(old, self.capacity)))
                    blocks.append(self.free.pop())
                    changed = True
            if changed:
                self._update_table()
            self._cursor = PageCursor(self.positions, self.table)
        return self._cursor

    def advance(self):
        self.positions = self.positions + 1
        self._cursor = None


class PagedQ8Wave(PagedWave):
    """Convenience subclass configuring `PagedWave` for packed affine 8-bit KV pages."""

    def __init__(self, model, *, reclaim_borrowed_prefix: bool = False):
        super().__init__(model, kv_bits=8, reclaim_borrowed_prefix=reclaim_borrowed_prefix)
