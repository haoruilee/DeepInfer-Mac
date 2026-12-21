"""Exact Top-512 for long M5 prefill slabs.

BF16 scoring is adapted from darkfulqy's DeepInfer-Mac PR #16 (e384537).
The opt-in path here is independent of that PR. It uses 64-key tiles, checks
for exact integer dot products and selects by 32-key block maxima.

Use on the dense, non-candidate path only. No state outlives the call except
the compiled Metal programs. The public result is an ordered int32 ID array.
"""

from functools import lru_cache
import mlx.core as mx

KEY_STEP = 81920
ROW_STEP = 64
PACKED = 512 + 512 * 32
_MPP = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# Convert only finite, bounded values. Round trip the original bits, treating
# the two signs of zero as equal. A failed check disables the whole tile.
_QUERY = """
    uint head = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint i = head * 32 + lane;
    ushort4 raw = as_type<ushort4>(reinterpret_cast<device const bfloat4*>(q)[i]);
    ushort4 bits = raw & ushort4(0x7fff);
    ushort high = max(max(bits.x, bits.y), max(bits.z, bits.w));
    int ex = int(simd_max(uint(high))) >> 7;
    int e = clamp(ex - 127 - 6, -32, 16);
    float gain = as_type<float>(uint(e + 127) << 23);
    float inv = as_type<float>(uint(127 - e) << 23);
    float4 value = float4(as_type<bfloat4>(select(raw, ushort4(0), bits >= ushort4(0x4b00))));
    char4 b = char4(clamp(value * inv, float4(-128.0f), float4(127.0f)));
    reinterpret_cast<device char4*>(packed)[i] = b;
    ushort4 check = as_type<ushort4>(bfloat4(float4(b) * gain));
    bool exact = simd_all(all((check == raw) | (bits == ushort4(0))));
    if (!lane) scales[head] = exact ? gain * 0.03125f : 0.0f;
"""

_KEYS = """
    uint lane = thread_position_in_threadgroup.x;
    uint off = threadgroup_position_in_grid.x * 512 + lane;
    bool valid = true;
    #pragma clang loop unroll_count(4)
    for (uint j = 0; j < 16; ++j) {
        uint pos = off + j * 32;
        uint index = min(pos, uint(keys_shape[0]) * 32 - 1);
        ushort4 raw = as_type<ushort4>(reinterpret_cast<device const bfloat4*>(keys)[index]);
        ushort4 bits = raw & ushort4(0x7fff);
        float4 value = float4(as_type<bfloat4>(select(raw, ushort4(0), bits >= ushort4(0x4100))));
        char4 b = char4(clamp(value * 32.0f, float4(-128.0f), float4(127.0f)));
        reinterpret_cast<device char4*>(packed)[pos] = b;
        ushort4 check = as_type<ushort4>(bfloat4(float4(b) * 0.03125f));
        valid = valid && pos == index && all((check == raw) | (bits == ushort4(0)));
    }
    bool exact = simd_all(valid);
    if (!lane) flags[threadgroup_position_in_grid.x] = exact ? 1 : 0;
"""

# One SIMD group evaluates one query against 64 keys. Group z advances
# only after independent queries have had a chance to read the same keys.
_START = """
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y * 2 + threadgroup_position_in_grid.x;
    if (row >= q_shape[0]) return;
    uint first = threadgroup_position_in_grid.z * 64;
    uint width = keys_shape[0];
    uint count = min(64u, width - first);
    float sum = 0.0f, sum2 = 0.0f;
    threadgroup float storage[32 * 64];
"""

# Every product shares a single power-of-two scale within this dot product.
# Even the largest absolute partial sum is at most 128 * 128 * 128 < 2**24.
# Scaling before the first BF16 rounding is exact within the encoder bounds.
_INT = """
    bool q_ok = simd_all(scales[row * 32 + lane] > 0.0f);
    uint4 checks = reinterpret_cast<device const uint4*>(flags)[first >> 6];
    if (q_ok && count == 64 && all(checks > uint4(0))) {
        using Q = extents<int, 128, 32>;
        using K = extents<int, 128, 64>;
        tensor<device int8_t, Q, tensor_inline> a(
            const_cast<device int8_t*>(q8 + row * 4096), Q());
        tensor<device int8_t, K, tensor_inline> b(
            const_cast<device int8_t*>(k8 + first * 128), K());
        constexpr auto desc = matmul2d_descriptor(
            64, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto acc = op.get_destination_cooperative_tensor<decltype(b), decltype(a), int32_t>();
        op.run(b, a, acc);
        threadgroup int32_t* dots = reinterpret_cast<threadgroup int32_t*>(storage);
        using Tile = extents<int, 32, 64>;
        tensor<threadgroup int32_t, Tile, tensor_inline> tile(dots, Tile());
        acc.store(tile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int h = 0; h < 32; ++h) {
            float scale = scales[row * 32 + h];
            float weight = float(w[row * 32 + h]);
            float left = float(bfloat(float(dots[lane * 32 + h]) * scale));
            float right = float(bfloat(float(dots[(lane + 32) * 32 + h]) * scale));
            sum += float(bfloat(max(left, 0.0f) * weight));
            sum2 += float(bfloat(max(right, 0.0f) * weight));
        }
    } else
"""

_FLOAT = """
    {
        using Q = extents<int, 128, 32>;
        using K = extents<int, 128, dynamic_extent>;
        tensor<device bfloat, Q, tensor_inline> a(
            const_cast<device bfloat*>(q + row * 4096), Q());
        tensor<device bfloat, K, tensor_inline> b(
            const_cast<device bfloat*>(keys + first * 128), K(count));
        constexpr auto desc = matmul2d_descriptor(
            32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
        op.run(a, b, acc);
        using Tile = extents<int, 64, 32>;
        tensor<threadgroup float, Tile, tensor_inline> tile(storage, Tile());
        acc.store(tile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int h = 0; h < 32; ++h) {
            float weight = float(w[row * 32 + h]);
            float left = float(bfloat(storage[h * 64 + lane]));
            float right = float(bfloat(storage[h * 64 + lane + 32]));
            sum += float(bfloat(max(left, 0.0f) * weight));
            sum2 += float(bfloat(max(right, 0.0f) * weight));
        }
    }
"""

_VISIBLE = """
    uint vis = uint(max(0, visible[row] - offset[0]));
    uint pos = first + lane;
    bfloat neg = as_type<bfloat>(ushort(0xff80));
    bfloat left = pos < min(width, vis) ? bfloat(sum) : neg;
    bfloat right = pos + 32 < min(width, vis) ? bfloat(sum2) : neg;
"""
_WRITE = """
    uint stride = ((width + 63) / 64) * 64;
    scores[row * stride + pos] = left;
    scores[row * stride + pos + 32] = right;
"""
_MAX = """
    uint x = simd_max(uint(bf16_to_monotone_key(as_type<ushort>(left))));
    uint y = simd_max(uint(bf16_to_monotone_key(as_type<ushort>(right))));
    if (!lane) {
        size_t idx = row * ((width + 63) / 64) * 2 + first / 32;
        ushort hi = ushort(x >= 32768 ? x - 32768 : 65535 - x);
        ushort lo = ushort(y >= 32768 ? y - 32768 : 65535 - y);
        bool prefix = offset[0] + first < 512;
        maxima[idx] = prefix ? neg : as_type<bfloat>(hi);
        maxima[idx + 1] = prefix ? neg : as_type<bfloat>(lo);
    }
"""

# Reserve the first 512 original positions, including invalid tie slots.
_BLOCK = """
    uint row = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint out_idx = row * 16896 + b * 32 + lane;
    int block = b < 16 ? int(b) : ids[row * 512 + b - 16];
    bfloat neg = as_type<bfloat>(ushort(0xff80));
    if (block < 0) { small[out_idx] = neg; return; }
    uint first = uint(block) * 32;
"""
_GATHER = (
    _BLOCK
    + """
    small[out_idx] = scores[row * scores_shape[1] + first + lane];
"""
)
_REFINE = (
    _BLOCK
    + """
    uint count = min(32u, uint(keys_shape[0]) - first);
    using Q = extents<int, 128, 32>;
    using K = extents<int, 128, dynamic_extent>;
    tensor<device bfloat, Q, tensor_inline> a(
        const_cast<device bfloat*>(q + row * 4096), Q());
    tensor<device bfloat, K, tensor_inline> k(
        const_cast<device bfloat*>(keys + first * 128), K(count));
    constexpr auto desc = matmul2d_descriptor(
        32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(k), float>();
    op.run(a, k, acc);
    threadgroup float dots[1024];
    using Tile = extents<int, 32, 32>;
    tensor<threadgroup float, Tile, tensor_inline> tile(dots, Tile());
    acc.store(tile);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= count || int(first + lane) >= visible[row]) { small[out_idx] = neg; return; }
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 32; ++h) {
        float dot = float(bfloat(dots[h * 32 + lane]));
        sum += float(bfloat(max(dot, 0.0f) * float(w[row * 32 + h])));
    }
    small[out_idx] = bfloat(sum);
"""
)
_REMAP = """
    uint i = thread_position_in_grid.x;
    int slot = local[i];
    int key = slot;
    if (slot >= 512) key = ids[(i / 512) * 512 + (slot - 512) / 32] * 32 + slot % 32;
    out[i] = key;
"""


def _make(name, source, inputs, outputs, header=""):
    return mx.fast.metal_kernel(
        name="flash_exact_" + name,
        source=source,
        input_names=inputs.split(),
        output_names=outputs.split(),
        header=header,
    )


@lru_cache(maxsize=1)
def encoders():
    return (
        _make("encode_q", _QUERY, "q", "packed scales"),
        _make("encode_k", _KEYS, "keys", "packed flags"),
    )


def encode_q(kernel, q):
    return kernel(
        inputs=[q],
        grid=(len(q) * 1024, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape, q.shape[:2]],
        output_dtypes=[mx.int8, mx.float32],
    )


def encode_k(kernel, keys):
    padded = (len(keys) + 63) // 64 * 64
    return kernel(
        inputs=[keys],
        grid=(padded * 2, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(padded, 128), (padded // 16,)],
        output_dtypes=[mx.int8, mx.uint32],
    )


@lru_cache(maxsize=2)
def kernels(header, compress):
    inputs = "q w keys visible offset"
    src = (
        _START
        + (_INT if compress else "")
        + _FLOAT
        + _VISIBLE
        + ("" if compress else _WRITE)
        + _MAX
    )
    if compress:
        score = _make("maxima", src, inputs + " q8 scales k8 flags", "maxima", header + _MPP)
        read = _make("refine", _REFINE, "q w keys visible ids", "small", header + _MPP)
    else:
        score = _make("scores", src, inputs, "scores maxima", header + _MPP)
        read = _make("gather", _GATHER, "scores ids", "small", header)
    return score, read, _make("positions", _REMAP, "local ids", "out", header)


def _scores(score, q, w, vis, k, offset, packed=()):
    r, n = len(q), (len(k) + 63) // 64
    shapes = ([(r, n * 64)] if not packed else []) + [(r, n * 2)]
    return score(
        inputs=[q, w, k, vis, mx.array([offset], mx.int32), *packed],
        grid=(64, (r + 1) // 2, n),
        threadgroup=(32, 1, 1),
        output_shapes=shapes,
        output_dtypes=[mx.bfloat16] * len(shapes),
    )


def _select(radix, read, remap, maxima, args):
    # Every omitted block has 512 distinct block winners ahead of it.
    # Radix emits retained blocks in position order, preserving ties.
    r, n = maxima.shape
    ids = radix(maxima, mx.full((r,), n, mx.int32), 512)
    small = read(
        inputs=[*args, ids],
        grid=(PACKED, r, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(r, PACKED)],
        output_dtypes=[mx.bfloat16],
    )[0]
    local = radix(small, mx.full((r,), PACKED, mx.int32), 512)
    return remap(
        inputs=[local, ids],
        grid=(r * 512, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(r, 512)],
        output_dtypes=[mx.int32],
    )[0]


def _rows(q, w, vis, k, radix, header):
    score, read, remap = kernels(header, False)
    result = []
    for start in range(0, len(q), ROW_STEP):
        sl = slice(start, start + ROW_STEP)
        scores, maxima = _scores(score, q[sl], w[sl], vis[sl], k, 0)
        ids = _select(radix, read, remap, maxima, [scores])
        if start + ROW_STEP < len(q):
            mx.eval(ids)
        result.append(ids)
        del scores, maxima
    return mx.concatenate(result, axis=0) if len(result) > 1 else result[0]


def run(q, w, vis, k, radix, header, profile=None):
    """Return Top-512 IDs for a pre-qualified dense slab. All timings include encoding."""
    if profile is not None:
        for key in ("m5_dense_rows", "m5_partition_rows"):
            profile[key] = profile.get(key, 0) + len(q)
    eq, ek = encoders()
    q8, scales = encode_q(eq, q)
    n = (len(k) + KEY_STEP - 1) // KEY_STEP
    step = ((len(k) + 64 * n - 1) // (64 * n)) * 64
    # Only a scheduling choice. Every tile still checks its own exactness.
    good_q = mx.sum(mx.min(scales, axis=1) > 0)
    k8, flags = encode_k(ek, k[:step])
    good_k = mx.sum(mx.min(flags.reshape(-1, 4), axis=1) > 0)
    mx.eval(good_q, good_k)
    if int(good_q.item()) * 2 < len(q) or int(good_k.item()) * 8 < len(flags):
        del q8, scales, k8, flags
        return _rows(q, w, vis, k, radix, header)
    if profile is not None:
        profile["m5_recompute_rows"] = profile.get("m5_recompute_rows", 0) + len(q)
    score, read, remap = kernels(header, True)
    parts = []
    for start in range(0, len(k), step):
        tile = k[start : start + step]
        if start:
            k8, flags = encode_k(ek, tile)
        maxima = _scores(score, q, w, vis, tile, start, (q8, scales, k8, flags))[0]
        mx.eval(maxima)
        parts.append(maxima)
        del k8, flags
    maxima = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
    return _select(radix, read, remap, maxima, [q, w, k, vis])
