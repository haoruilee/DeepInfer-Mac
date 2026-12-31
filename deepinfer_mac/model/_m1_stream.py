"""Exact, bounded dense prefill for the base M1, opt-in only.

The 32-key dot order follows PR #26 (wangruiping). As in PR #82 (WNDDD),
let Metal choose each lane's pair. Here Q stays in BF16 pairs, the four
pairs for one lane are adjacent and K is widened one panel at a time.
Only 512 previous scores and their global IDs cross a panel boundary.
"""

from functools import lru_cache

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_K = 512


@lru_cache(maxsize=2)
def _packer(keys: bool):
    # An input BF16 view may start two bytes into a buffer. Only use typed
    # BF16 loads there. All wider stores target freshly allocated arrays.
    cast = "float" if keys else "bfloat"
    return mx.fast.metal_kernel(
        name="flash_m1_pack_k" if keys else "flash_m1_pack_q",
        input_names=["x"], output_names=["out"], header=_HEADER,
        source="""
            uint tid = thread_position_in_grid.x;
            uint strip = tid / 32;
            uint first = (strip / 16) * 4096 + (strip % 16) * 8;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_bfloat8x8 m;
                simdgroup_load(m, x + first + i * 8 * 128, 128, ulong2(0, 0), TRANSPOSE);
                uint pair = tid * 4 + i;
                out[2 * pair] = CAST(m.thread_elements()[0]);
                out[2 * pair + 1] = CAST(m.thread_elements()[1]);
            }
        """.replace("TRANSPOSE", "true" if keys else "false").replace("CAST", cast),
    )


def _pack(x: mx.array, *, keys: bool) -> mx.array:
    return _packer(keys)(
        inputs=[x],
        grid=(x.size // 8, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32 if keys else mx.bfloat16],
    )[0]


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="flash_m1_stream", input_names=["q", "w", "k", "prev"], output_names=["out"],
        header=_HEADER,
        source="""
            uint row = thread_position_in_grid.x / 32;
            uint sg = thread_position_in_threadgroup.x / 32;
            uint lane = thread_position_in_threadgroup.x % 32;
            uint col = threadgroup_position_in_grid.y * 32;
            const device uint* qr = reinterpret_cast<const device uint*>(q) + row * 2048;
            const device float* kt = k + col * 128;
            simdgroup_float8x8 acc[4][4];
            #pragma clang loop unroll(full)
            for (int h = 0; h < 4; ++h) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) acc[h][j] = simdgroup_float8x8(0.0f);
            }
            #pragma clang loop unroll_count(2)
            for (int d = 0; d < 16; ++d) {
                uint start = (d * 32 + lane) * 4;
                simdgroup_float8x8 b[4];
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    b[j].thread_elements()[0] = kt[2 * (start + j)];
                    b[j].thread_elements()[1] = kt[2 * (start + j) + 1];
                }
                #pragma clang loop unroll(full)
                for (int h = 0; h < 4; ++h) {
                    uint pair = qr[start + h];
                    simdgroup_float8x8 a;
                    a.thread_elements()[0] = as_type<float>(pair << 16);
                    a.thread_elements()[1] = as_type<float>(pair & 0xffff0000u);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[h][j], a, b[j], acc[h][j]);
                }
            }
            threadgroup float dots[4][32 * 32];
            #pragma clang loop unroll(full)
            for (int h = 0; h < 4; ++h) {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    simdgroup_store(acc[h][j], dots[sg] + h * 8 * 32 + j * 8, 32);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (int h = 0; h < 32; ++h) {
                float dot = float(bfloat(dots[sg][h * 32 + lane]));
                sum += float(bfloat(max(dot, 0.0f) * w[row * 32 + h]));
            }
            // No second score slab or extra reduction to merge a panel.
            uint prefix = prev_shape[1] == 512 ? 512 : 0;
            uint pos = col + lane;
            uint dst = row * (k_shape[0] + prefix) + pos;
            if (pos < prefix) out[dst] = prev[row * 512 + pos];
            out[dst + prefix] = bfloat(sum);
        """,
    )


def _panel(q, w, k, previous):
    assert len(q) % 4 == 0 and len(k) >= _K and len(k) % 32 == 0
    assert previous is None or previous.shape == (len(q), _K)
    # The first panel has no prefix. Use a real buffer even on that launch.
    old = previous if previous is not None else mx.zeros((1, 1), mx.bfloat16)
    return _kernel()(
        inputs=[q, w, _pack(k, keys=True), old],
        grid=(len(q) * 32, len(k) // 32, 1), threadgroup=(128, 1, 1),
        output_shapes=[(len(q), len(k) + (_K if previous is not None else 0))],
        output_dtypes=[mx.bfloat16],
    )[0]


def run(q, w, vis, keys, *, profile=None):
    """All complete tiles stream, including the one before a short MLX tail."""
    from . import flash_indexer_mlx as ix

    width = ix.SLC_KEY_TILE
    assert len(keys) >= width
    packed = _pack(q, keys=False)
    weights = w.astype(mx.float32)
    # Clamp once before subtracting offsets, even for INT_MIN or unsigned views.
    vis = mx.clip(vis.astype(mx.int32), 0, len(keys))
    winners = ids = None
    for start in range(0, len(keys), width):
        panel = keys[start:start + width]
        if len(panel) == width:
            scores = _panel(packed, weights, panel, winners)
        else:
            # Keep the original GEMM dimensions even for a 32-aligned tail.
            scores = mx.concatenate([winners, ix._dense_slc_scores(q, w, panel)], axis=1)

        # Retire packed K before allocating radix scratch and the next panel.
        mx.eval(scores)
        limit = mx.clip(vis - start, 0, len(panel))
        sel = ix.radix_topk_sorted(scores, limit + (_K if start else 0), _K)
        if start:
            # All earlier winners precede all new keys. Thus ordering the
            # prefix by global ID preserves the tie break at the cutoff.
            old = mx.take_along_axis(ids, mx.clip(sel, 0, _K - 1), axis=1)
            ids = mx.where(sel < 0, -1, mx.where(sel < _K, old, sel + (start - _K)))
            del old
        else:
            ids = sel
        if start + width < len(keys):
            winners = ix._winner_scores(scores, sel)
            mx.eval(ids, winners)
        del scores, sel
    if profile is not None:
        profile.setdefault("dense_mode", []).append("m1_stream")
        panels = (len(keys) + width - 1) // width
        profile["host_syncs"] = profile.get("host_syncs", 0) + 2 * panels - 1
    return ids
