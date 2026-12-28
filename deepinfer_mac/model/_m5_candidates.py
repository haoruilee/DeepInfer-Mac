"""Opt-in Apple M5 / M5 Pro scorer for Layer 20 and its four candidate consumers.

Reuse the 64-key MPP tiles from PRs #16/#20. Matrix products on MPP and
simdgroup matrices can differ for arbitrary BF16 inputs, so first check a
sufficient condition for exact FP32 accumulation in *either* reduction order.
"""

from functools import lru_cache

import mlx.core as mx

from . import _m5_exact_tiles as tiles


@lru_cache(maxsize=1)
def _certificate():
    return mx.fast.metal_kernel(
        name="m5_exact_dot_inputs", input_names=["x"], output_names=["status"],
        source="""
            uint lane = thread_index_in_simdgroup;
            uint row = thread_position_in_grid.x / 32;
            // An offset slice can be row-contiguous without being vector-aligned.
            // The fallback also uses uint4 loads. Check before any vector access.
            if (reinterpret_cast<ulong>(x) & 15ul) {
                if (!lane) status[row] = 2;
                return;
            }
            ushort4 bits = as_type<ushort4>(
                reinterpret_cast<device const bfloat4*>(x)[row * 32 + lane]) & ushort4(0x7fff);
            uint peak = max(max(bits.x, bits.y), max(bits.z, bits.w));
            int exponent = int(simd_max(peak) >> 7) - 127;
            float scale = as_type<float>(uint(127 + 8 - clamp(exponent, -30, 30)) << 23);
            float4 units = float4(as_type<bfloat4>(bits)) * scale;
            // Also reject nonzero values flushed to zero and exponents outside the safe range.
            bool whole = all(units == floor(units)) && all((bits == 0) | (units >= 1.0f));
            bool exact = simd_all(whole) && exponent <= 30;
            float l1 = simd_sum((units.x + units.y) + (units.z + units.w));
            if (!lane) status[row] = (exact && l1 <= 32768.0f) ? 0 : 1;
        """,
    )


def _check(x):
    rows = x.size // 128
    return _certificate()(
        inputs=[x], grid=(32 * rows, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows,)], output_dtypes=[mx.uint8],
    )[0]


def rejection_code(q, keys):
    """Each vector is a power of two times integers with max < 512 and L1 <= 32768.

    Every partial dot therefore has integer magnitude < 2**24 before rescaling.
    This is a sufficient condition only. Pay one host check per eligible slab
    and keep the usual scorer if even one vector fails.
    """
    # Each 2-bit field is 0 (pass), 1 (numerics) or 2 (misaligned).
    return mx.max(_check(q)) | (mx.max(_check(keys)) << 2)


def _host_status(q, keys):
    return rejection_code(q, keys).item()


def checked_inputs(q, keys):
    """Return the route and safe buffers for both the dense and gathered paths."""
    status = _host_status(q, keys)
    # mx.contiguous can preserve an offset view. Only materialize the affected
    # buffer on rejection, and do not retry the fast path after that copy.
    if status & 2:
        q = mx.array(q)
    if status & 8:
        keys = mx.array(keys)
    return status == 0, q, keys


_SKIP = """
    int vis = visible[row];
    size_t base = (size_t)row * (width / 8) + first / 8;
    if (int(first) >= vis) {
        if (lane < count / 8) maxima[base + lane] = as_type<bfloat>(ushort(0xff80));
        return;
    }
"""

# In contrast to the 32-key pre-screen, L20 keeps every block eligible,
# including the prefix. The last visible block must win even at a boundary.
_MAX8 = """
    ushort2 best = ushort2(bf16_to_monotone_key(as_type<ushort>(bfloat(sum))),
                           bf16_to_monotone_key(as_type<ushort>(bfloat(sum2))));
    for (ushort step = 4; step; step >>= 1)
        best = max(best, simd_shuffle_xor(best, step));
    if ((lane & 7u) == 0) {
        for (uint side = 0; side < 2; ++side) {
            uint offset = lane + side * 32;
            if (offset >= count) break;
            int pos = int(first + offset);
            ushort key = best[side];
            ushort bits = (key & 0x8000) ? (key ^ 0x8000) : ushort(~key);
            if (pos >= vis) bits = 0xff80;
            else if (pos + 8 >= vis) bits = 0x7f80;
            maxima[base + offset / 8] = as_type<bfloat>(bits);
        }
    }
"""


@lru_cache(maxsize=1)
def _max_kernel(header):
    return tiles._make(
        "m5_l20_max8", tiles._START + _SKIP + tiles._INT + tiles._FLOAT + _MAX8,
        "q w keys visible q8 scales k8 flags", "maxima", header + tiles._MPP,
    )


def maxima(q, w, keys, visible, header):
    """Emit one BF16 maximum per eight keys, without an R x T score array."""
    eq, ek = tiles.encoders()
    return _max_kernel(header)(
        inputs=[q, w, keys, visible, *tiles.encode_q(eq, q), *tiles.encode_k(ek, keys)],
        grid=(64, (len(q) + 1) // 2, (len(keys) + 63) // 64), threadgroup=(32, 1, 1),
        output_shapes=[(len(q), len(keys) // 8)], output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(maxsize=1)
def _gather_kernel():
    """Stage four 8-key blocks in 8 KiB for one 32-head x 32-key MPP product.

    Reuse the 8 KiB staging buffer for the 4 KiB float dot-product tile after
    `op.run` finishes reading `kg`, keeping threadgroup memory at 8 KiB (vs 12 KiB)
    so twice as many 32-thread threadgroups fit concurrently per Apple GPU core.
    """
    source = """
        uint lane = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.y;
        uint start = row * blocks_shape[1] + threadgroup_position_in_grid.x * 4;
        uint limit = k_shape[0] / 8;
        alignas(16) threadgroup bfloat kg[32 * 128];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            uint idx = uint(blocks[start + i]);
            if (idx >= limit) idx = 0;
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 8; ++t) {
                reinterpret_cast<threadgroup bfloat4*>(kg)[(i * 8 + t) * 32 + lane] =
                    reinterpret_cast<device const bfloat4*>(k)[(idx * 8 + t) * 32 + lane];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        using Matrix = extents<int, 128, 32>;
        tensor<device bfloat, Matrix, tensor_inline> a(
            const_cast<device bfloat*>(q + row * 4096), Matrix());
        tensor<threadgroup bfloat, Matrix, tensor_inline> b(kg, Matrix());
        constexpr auto desc = matmul2d_descriptor(
            32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
        op.run(a, b, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* dots = reinterpret_cast<threadgroup float*>(kg);
        using Tile = extents<int, 32, 32>;
        tensor<threadgroup float, Tile, tensor_inline> tile(dots, Tile());
        acc.store(tile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint block = uint(blocks[start + lane / 8]);
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int h = 0; h < 32; ++h) {
            float dot = float(bfloat(dots[h * 32 + lane]));
            sum += float(bfloat(max(dot, 0.0f) * float(w[row * 32 + h])));
        }
        bool valid = block < limit && int(block * 8 + lane % 8) < visible[row];
        out[start * 8 + lane] = valid ? bfloat(sum) : as_type<bfloat>(ushort(0xff80));
    """
    return tiles._make("m5_gather", source, "q w k blocks visible", "out", tiles._MPP)


def gather(q, w, keys, blocks, visible):
    """Return BF16 token scores for a multiple of four compact blocks per row."""
    rows, width = blocks.shape
    return _gather_kernel()(
        inputs=[q, w, keys, blocks, visible], grid=(width * 8, rows, 1),
        threadgroup=(32, 1, 1), output_shapes=[(rows, width * 8)], output_dtypes=[mx.bfloat16],
    )[0]
