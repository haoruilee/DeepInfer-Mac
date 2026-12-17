"""Exact storage of the compressor's E2M1 values and E4M3 block scales."""
from functools import lru_cache

import mlx.core as mx


@mx.compile
def pack(x):
    """Each 16-channel block is eight nibble pairs and one scale byte."""
    rows, dim = x.shape
    xf = x.astype(mx.float32).reshape(rows, dim // 16, 16)
    amax = mx.abs(xf).max(axis=-1, keepdims=True)
    scales = mx.to_fp8(mx.maximum(amax, 6.0 * 2.0**-9) / 6.0)
    y = xf / mx.from_fp8(scales, dtype=mx.float32)
    a = mx.abs(y)
    magnitude = mx.where(
        a <= 0.25, 0, mx.where(a < 0.75, 1, mx.where(a <= 1.25, 2,
        mx.where(a < 1.75, 3, mx.where(a <= 2.5, 4, mx.where(a < 3.5, 5,
        mx.where(a <= 5.0, 6, 7)))))),
    ).astype(mx.uint8)
    codes = magnitude | ((y < 0).astype(mx.uint8) << 3)
    return mx.concatenate([codes[..., ::2] | (codes[..., 1::2] << 4), scales], axis=-1).reshape(rows, -1)


METAL_UNPACK = """
inline float read_fp4_kv(const device uchar* data, size_t row, uint dim, uint d) {
    size_t block = (row * (dim / 16) + d / 16) * 9;
    uint code = (data[block + ((d & 15) >> 1)] >> ((d & 1) * 4)) & 15;
    uint scale = data[block + 8], exp = scale >> 3, mantissa = scale & 7;
    if (scale == 0x7f) return NAN;
    float factor = ldexp(float(exp ? 8 + mantissa : mantissa), int(exp ? exp : 1) - 10);
    constexpr float levels[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    float value = levels[code & 7] * factor;
    return code & 8 ? -value : value;
}
"""


@lru_cache(maxsize=1)
def _unpack():
    return mx.fast.metal_kernel(
        name="unpack_fp4_kv", header=METAL_UNPACK, input_names=["packed"], output_names=["values"],
        source="""
            uint i = thread_position_in_grid.x;
            values[i] = bfloat16_t(read_fp4_kv(packed, i / DIM, DIM, i % DIM));
        """)


def unpack(packed, dim):
    """Materialize a BF16 view for callers that seed ordinary batched KV."""
    rows = packed.shape[0]
    if rows == 0:
        return mx.zeros((0, dim), mx.bfloat16)
    return _unpack()(inputs=[packed], template=[("DIM", dim)],
                     grid=(rows * dim, 1, 1), threadgroup=(256, 1, 1),
                     output_shapes=[(rows, dim)], output_dtypes=[mx.bfloat16])[0]
