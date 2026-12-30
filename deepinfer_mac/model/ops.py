"""Numerics shared by the model: QAT fake-quant, RoPE/YaRN, mHC Sinkhorn, sparse attention.

Each function mirrors a TileLang kernel of the official inference/kernel.py; the docstrings say
which, and tests/test_parity.py checks them against a CPU emulation of those kernels.
"""

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np

FP8_MAX = 448.0
FP4_MAX = 6.0


def _pow2_ceil_log2(x: mx.array) -> mx.array:
    """2**ceil(log2(x)) for positive normal float32 x, by the same bit manipulation as the
    kernels' fast_round_scale."""
    bits = x.astype(mx.float32).view(mx.uint32)
    exp = (bits >> 23) & 0xFF
    exp = exp + ((bits & 0x7FFFFF) != 0).astype(mx.uint32)
    return (exp << 23).view(mx.float32)


def round_e4m3(x: mx.array) -> mx.array:
    """Round float32 to the nearest e4m3 value (inputs are pre-clamped to +-448)."""
    return mx.from_fp8(mx.to_fp8(x), dtype=mx.float32)


def round_e2m1(x: mx.array) -> mx.array:
    """Round to the nearest e2m1 value, ties to even mantissa (inputs pre-clamped to +-6)."""
    a = mx.abs(x)
    q = mx.where(
        a <= 0.25, 0.0,
        mx.where(a < 0.75, 0.5,
        mx.where(a <= 1.25, 1.0,
        mx.where(a < 1.75, 1.5,
        mx.where(a <= 2.5, 2.0,
        mx.where(a < 3.5, 3.0,
        mx.where(a <= 5.0, 4.0, 6.0)))))))
    return mx.where(x < 0, -q, q)


def act_quant(x: mx.array, block: int = 32) -> mx.array:
    return _act_quant_c[block](x)


def _act_quant(x: mx.array, block: int = 32) -> mx.array:
    """kernel.act_quant(..., scale_fmt='ue8m0', inplace=True): fp8 fake-quant per `block` along
    the last dim with power-of-two scales; returns x's dtype."""
    shape, dtype = x.shape, x.dtype
    xf = x.astype(mx.float32).reshape(-1, shape[-1] // block, block)
    amax = mx.maximum(mx.abs(xf).max(axis=-1, keepdims=True), 1e-4)
    s = _pow2_ceil_log2(amax / FP8_MAX)
    y = round_e4m3(mx.clip(xf / s, -FP8_MAX, FP8_MAX)) * s
    return y.reshape(shape).astype(dtype)


def fp4_act_quant(x: mx.array, block: int = 32, e4m3_scale: bool = False) -> mx.array:
    return _fp4_c[(block, e4m3_scale)](x)


def _fp4_act_quant(x: mx.array, block: int = 32, e4m3_scale: bool = False) -> mx.array:
    """kernel.fp4_act_quant(..., inplace=True): fp4 fake-quant. Power-of-two scales (indexer) or,
    with e4m3_scale, scales rounded to e4m3 (compressed KV, block 16)."""
    shape, dtype = x.shape, x.dtype
    xf = x.astype(mx.float32).reshape(-1, shape[-1] // block, block)
    amax = mx.abs(xf).max(axis=-1, keepdims=True)
    if e4m3_scale:
        s = round_e4m3(mx.maximum(amax, FP4_MAX * 2.0**-9) / FP4_MAX)
    else:
        s = _pow2_ceil_log2(mx.maximum(amax, FP4_MAX * 2.0**-126) / FP4_MAX)
    y = round_e2m1(mx.clip(xf / s, -FP4_MAX, FP4_MAX)) * s
    return y.reshape(shape).astype(dtype)


def rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    """RMSNorm in fp32, weight applied before casting back (matches the reference exactly; the
    model's eps is 1e-20, below what mx.fast.rms_norm guarantees to honour)."""
    return _rms_c(x, w, mx.array(eps, dtype=mx.float32))


@mx.compile
def _rms_c(x, w, eps):
    xf = x.astype(mx.float32)
    y = xf * mx.rsqrt(mx.square(xf).mean(-1, keepdims=True) + eps)
    return (w.astype(mx.float32) * y).astype(x.dtype)


# ------------------------------------------------------------------------------ rope


@lru_cache(8)
def rope_table(dim: int, original_seq_len: int, base: float, factor: float, beta_fast: int, beta_slow: int):
    """Per-pair inverse frequencies with YaRN ramp (precompute_freqs_cis), as numpy float32."""
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / max(high - low, 1e-3), 0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return freqs.astype(np.float32)


class Rope:
    def __init__(self, dim, original_seq_len, base, factor, beta_fast, beta_slow):
        self.inv = mx.array(rope_table(dim, original_seq_len, base, factor, beta_fast, beta_slow))

    def cos_sin(self, positions: mx.array):
        # angles in float32 like torch.outer(arange, freqs) followed by torch.polar
        ang = positions.astype(mx.float32)[:, None] * self.inv[None, :]
        return mx.cos(ang), mx.sin(ang)

    @staticmethod
    def apply(x: mx.array, cs, inverse: bool = False) -> mx.array:
        """Rotate adjacent pairs of the last dim. x: [L, ..., rd]; cos/sin: [L, rd/2]."""
        cos, sin = cs
        if inverse:
            sin = -sin
        shape = x.shape
        xf = x.astype(mx.float32).reshape(*shape[:-1], -1, 2)
        while cos.ndim < xf.ndim - 1:
            cos, sin = cos[:, None], sin[:, None]
        a, b = xf[..., 0], xf[..., 1]
        y = mx.stack([a * cos - b * sin, a * sin + b * cos], axis=-1)
        return y.reshape(shape).astype(x.dtype)


def rope_tail(x: mx.array, cs, rd: int, inverse: bool = False) -> mx.array:
    """Apply RoPE to the last `rd` dims only (the model's `x[..., -rd:]` in-place rotations)."""
    return mx.concatenate([x[..., :-rd], Rope.apply(x[..., -rd:], cs, inverse)], axis=-1)


# ------------------------------------------------------------------------------ mHC


def hc_split_sinkhorn(mixes: mx.array, scale: mx.array, base: mx.array, hc: int, iters: int, eps: float):
    key = (hc, iters, eps)
    if key not in _sinkhorn_c:
        _sinkhorn_c[key] = mx.compile(lambda m, s, b: _hc_split_sinkhorn(m, s, b, hc, iters, eps))
    return _sinkhorn_c[key](mixes, scale, base)


_sinkhorn_c: dict = {}


def _hc_split_sinkhorn(mixes: mx.array, scale: mx.array, base: mx.array, hc: int, iters: int, eps: float):
    """kernel.hc_split_sinkhorn. mixes: [..., (2+hc)*hc] fp32 -> pre [..., hc], post [..., hc],
    comb [..., hc, hc] (doubly stochastic)."""
    pre = mx.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * mx.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]
    comb = comb.reshape(*comb.shape[:-1], hc, hc)
    comb = mx.softmax(comb, axis=-1, precise=True) + eps
    comb = comb / (comb.sum(-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + eps)
        comb = comb / (comb.sum(-2, keepdims=True) + eps)
    return pre, post, comb


# These reductions deliberately follow MLX's FP32 single-token paths for
# [4, 5120] residuals on M5 Pro. They are not general matrix multiplications.
@lru_cache(maxsize=1)
def _m5_hc_project_kernel():
    return mx.fast.metal_kernel(
        name="hc_decode_project_8x4",
        input_names=["x", "weights"], output_names=["proj"],
        source="""
            constexpr uint width = 5120;  // 4 x 5120 features in groups of four
            uint tid = thread_index_in_threadgroup;
            uint group = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            uint first = threadgroup_position_in_grid.x * 8;
            uint col = threadgroup_position_in_grid.y * 4;
            uint rows = x_shape[0];
            threadgroup float partial[8][32];
            float acc[8][4] = {};

            // Eight independent tokens share the weights. Keep four consecutive
            // products per lane and the same stride as a 256-thread GEMV.
            for (uint i = tid; i < width; i += 256) {
                float4 w[4];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    for (uint k = 0; k < 4; ++k)
                        w[j][k] = weights[4 * ((col + j) * width + i) + k];
                #pragma clang loop unroll(full)
                for (uint row = 0; row < 8; ++row) {
                    // Pad only the reads. Every thread must reach the barrier.
                    uint idx = min(first + row, rows - 1);
                    float4 v;
                    for (uint k = 0; k < 4; ++k) v[k] = float(x[4 * (idx * width + i) + k]);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        for (uint k = 0; k < 4; ++k)
                            acc[row][j] = fma(w[j][k], v[k], acc[row][j]);
                }
            }

            // The order of the reductions matters as much as the products.
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 32; ++k) {
                float a = acc[k / 4][k % 4];
                for (ushort step = 16; step; step >>= 1)
                    a += simd_shuffle_down(a, step);
                if (!lane) partial[group][k] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32 && first + tid / 4 < rows) {
                float a = partial[0][tid];
                for (uint g = 1; g < 8; ++g) a += partial[g][tid];
                proj[(first + tid / 4) * 24 + col + tid % 4] = a;
            }
        """,
    )


@lru_cache(maxsize=1)
def _m5_hc_squares_kernel():
    return mx.fast.metal_kernel(
        name="hc_decode_sum_squares",
        input_names=["x"], output_names=["sq"],
        header="#pragma clang fp contract(off)\n",
        source="""
            // Match the four-at-a-time FP32 row sum without materializing
            // the expanded activations or their squares in device memory.
            uint tid = thread_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.y;
            threadgroup float partial[32];
            float a = 0;
            for (uint i = tid; i < 5120; i += 1024) {
                float4 v;
                for (uint k = 0; k < 4; ++k) v[k] = float(x[4 * (row * 5120 + i) + k]);
                a += v.x * v.x;
                a += v.y * v.y;
                a += v.z * v.z;
                a += v.w * v.w;
            }
            a = simd_sum(a);
            if (!thread_index_in_simdgroup) partial[simdgroup_index_in_threadgroup] = a;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32) {
                float sum = simd_sum(partial[tid]);
                if (!tid) sq[row] = sum;
            }
        """,
    )


@mx.compile
def hc_decode_m5(x, fn, scale, base, eps):
    rows = x.shape[0]
    proj = _m5_hc_project_kernel()(
        inputs=[x, fn], grid=(((rows + 7) // 8) * 256, 6, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, 24)], output_dtypes=[mx.float32],
    )[0]
    sq = _m5_hc_squares_kernel()(
        inputs=[x], grid=(1024, rows, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(rows, 1)], output_dtypes=[mx.float32],
    )[0]
    rs = mx.rsqrt(sq * (1.0 / 20480) + eps)
    return _hc_split_sinkhorn(proj * rs, scale, base, 4, 20, 1e-6)


@lru_cache(maxsize=1)
def _hc_post_kernel():
    return mx.fast.metal_kernel(
        name="hc_post_four_outputs",
        input_names=["hidden", "residual", "post", "comb"],
        output_names=["out"],
        header="#pragma clang fp contract(off)\n",
        source="""
            uint d = thread_position_in_grid.x;
            uint r = thread_position_in_grid.y;
            uint dim = hidden_shape[1];
            size_t base = size_t(r) * 4 * dim + d;
            const device float4* matrix = reinterpret_cast<const device float4*>(comb) + r * 4;
            float4 acc = float(residual[base]) * matrix[0];
            for (uint j = 1; j < 4; ++j)
                acc += float(residual[base + j * dim]) * matrix[j];
            acc += float(hidden[size_t(r) * dim + d]) * reinterpret_cast<const device float4*>(post)[r];
            for (uint k = 0; k < 4; ++k)
                out[base + k * dim] = OUT(acc[k]);
        """,
    )


def hc_post_metal(hidden, residual, post, comb):
    """Reuse each residual load across four outputs, preserving the ordered FP32 sums."""
    rows, dim = hidden.shape
    return _hc_post_kernel()(
        inputs=[hidden, residual, post, comb], template=[("OUT", hidden.dtype)],
        grid=(dim, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[residual.shape], output_dtypes=[hidden.dtype],
    )[0]


# ------------------------------------------------------------------------------ attention


def index_head_sum(s: mx.array, w: mx.array) -> mx.array:
    """The indexer's head reduction, bf16(sum_h bf16(relu(s_h) * w_h))  -- s [R, H, T] bf16 (the
    rounded q.k), w [R, H] bf16 -> [R, T] bf16. One pass instead of three over the [R, H, T]
    tensor (16x faster at 32K keys); the same per-element roundings as the elementwise form."""
    R, H, T = s.shape
    # Full dense prefill tiles on M1 Max. Keep decode, short tails and other GPUs on the scalar path.
    if ((R, H, T) == (256, 32, 16384) and s.dtype == w.dtype == mx.bfloat16
            and mx.device_info().get("device_name") == "Apple M1 Max"):
        return _index_head_sum4_kernel()(
            inputs=[s, w], grid=(T // 4, R, 1), threadgroup=(256, 1, 1),
            output_shapes=[(R, T)], output_dtypes=[mx.bfloat16]
        )[0]
    return _index_head_sum_kernel()(
        inputs=[s, w], grid=(T, R, 1), threadgroup=(256, 1, 1), output_shapes=[(R, T)], output_dtypes=[mx.bfloat16]
    )[0]


@lru_cache(maxsize=None)
def _index_head_sum_kernel():
    src = """
        uint r = thread_position_in_grid.y, t = thread_position_in_grid.x;
        int H = s_shape[1], T = s_shape[2];
        if (t >= (uint)T) return;
        float acc = 0.0f;
        for (int h = 0; h < H; h++) {
            float x = static_cast<float>(s[((size_t)r * H + h) * T + t]);
            acc += static_cast<float>(static_cast<bfloat16_t>(max(x, 0.0f) * static_cast<float>(w[r * H + h])));
        }
        out[(size_t)r * T + t] = static_cast<bfloat16_t>(acc);
    """
    return mx.fast.metal_kernel(name="index_head_sum", input_names=["s", "w"], output_names=["out"], source=src)


@lru_cache(maxsize=None)
def _index_head_sum4_kernel():
    # Vectorize across keys, never across heads. Scalar loads also work for a view at an odd BF16 offset.
    src = """
        uint r = thread_position_in_grid.y, t = 4 * thread_position_in_grid.x;
        int T = s_shape[2];
        float4 acc = float4(0.0f);
        for (int h = 0; h < 32; ++h) {
            size_t b = ((size_t)r * 32 + h) * T + t;
            float4 x = float4(float(s[b]), float(s[b+1]), float(s[b+2]), float(s[b+3]));
            acc += float4(bfloat4(max(x, 0.0f) * float(w[r * 32 + h])));
        }
        for (int lane = 0; lane < 4; ++lane)
            out[(size_t)r * T + t + lane] = bfloat16_t(acc[lane]);
    """
    return mx.fast.metal_kernel(name="index_head_sum4", input_names=["s", "w"], output_names=["out"], source=src)


def sparse_attn(q: mx.array, kv: mx.array, sink: mx.array, idxs: mx.array, scale: float, q_block: int = 128) -> mx.array:
    """kernel.sparse_attn for one sequence. q: [L, H, D]; kv: [N, D] (keys == values, MQA with a
    single latent head); idxs: [L, K] int32 into kv, -1 = empty slot; sink: [H] fp32 extra logit
    that only joins the softmax denominator. A query with no valid slot outputs zeros."""
    L = q.shape[0]
    outs = []
    for a in range(0, L, q_block):
        qi, ii = q[a : a + q_block], idxs[a : a + q_block]
        valid = ii >= 0
        g = kv[mx.maximum(ii, 0)]  # [l, K, D]
        s = (qi.astype(mx.float32) @ g.astype(mx.float32).swapaxes(-1, -2)) * scale  # [l, H, K]
        s = mx.where(valid[:, None, :], s, -mx.inf)
        m = mx.maximum(s.max(-1, keepdims=True), -1e30)
        p = mx.exp(s - m)
        denom = p.sum(-1, keepdims=True) + mx.exp(sink[None, :, None] - m)
        # probabilities go through bf16 before the PV product, as in the kernel
        o = (p.astype(mx.bfloat16).astype(mx.float32) @ g.astype(mx.float32)) / denom
        outs.append(o.astype(q.dtype))
    return mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]


_act_quant_c = {b: mx.compile(lambda x, b=b: _act_quant(x, b)) for b in (16, 32)}
_fp4_c = {(b, e): mx.compile(lambda x, b=b, e=e: _fp4_act_quant(x, b, e)) for b in (16, 32) for e in (False, True)}
