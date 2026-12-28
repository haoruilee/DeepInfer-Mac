"""Paired AB/BA benchmark for aliasing `dots` onto `kg` (12 KiB -> 8 KiB) in `_m5_candidates._gather_kernel`.

Run in a clean environment without `DEEPINFER_*` overrides:
    PYTHONPATH=.:scripts .venv/bin/python experiments/m5_gather_alias_ab.py --pairs 24

Compares the legacy 12 KiB kernel (`kg[32*128]` + separate `dots[1024]`) against
the production 8 KiB aliased kernel (`deepinfer_mac.model._m5_candidates.gather`)
in both ascending and descending row orders, verifying bit-for-bit BF16 equality
on every shape and reporting per-pair timings and MLX peak memory deltas.
"""

import argparse
from functools import lru_cache
import json
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import _m5_candidates as m5
from deepinfer_mac.model import _m5_exact_tiles as tiles


@lru_cache(maxsize=1)
def _legacy_12k_gather_kernel():
    """Pre-aliasing `_gather_kernel` (8 KiB `kg` + separate 4 KiB `dots` = 12 KiB TG memory)."""
    source = """
        uint lane = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.y;
        uint start = row * blocks_shape[1] + threadgroup_position_in_grid.x * 4;
        uint limit = k_shape[0] / 8;
        threadgroup bfloat kg[32 * 128];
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
        threadgroup float dots[1024];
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
    return tiles._make("m5_gather_legacy12k", source, "q w k blocks visible", "out", tiles._MPP)


def _legacy_gather(q, w, keys, blocks, visible):
    rows, width = blocks.shape
    return _legacy_12k_gather_kernel()(
        inputs=[q, w, keys, blocks, visible],
        grid=(width * 8, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, width * 8)],
        output_dtypes=[mx.bfloat16],
    )[0]


def bench_shape(order_name: str, rows: int, n_keys: int, nb: int, pairs: int, seed: int) -> dict:
    rng = np.random.default_rng(seed + rows * 31 + n_keys)
    q = mx.array(rng.integers(-4, 5, (rows, 32, 128), dtype=np.int8)).astype(mx.bfloat16)
    k = mx.array(rng.integers(-4, 5, (n_keys, 128), dtype=np.int8)).astype(mx.bfloat16) / mx.array(8.0, mx.bfloat16)
    w = mx.array(rng.standard_normal((rows, 32), dtype=np.float32)).astype(mx.bfloat16)
    blk = mx.array(np.sort(rng.integers(0, n_keys // 8, (rows, nb), dtype=np.int32), axis=1))
    vis = mx.full((rows,), n_keys, mx.int32)
    mx.eval(q, k, w, blk, vis)

    assert m5._host_status(q, k) == 0, "expected certified exact integer inputs"
    ref = _legacy_gather(q, w, k, blk, vis)
    got = m5.gather(q, w, k, blk, vis)
    mx.eval(ref, got)
    bit_mismatches = int(mx.sum(ref.view(mx.uint16) != got.view(mx.uint16)).item())
    if bit_mismatches != 0:
        raise RuntimeError(f"BF16 bit mismatch ({bit_mismatches}) for rows={rows}, keys={n_keys}")
    del ref, got

    # Warmup 4 alternating pairs
    for i in range(4):
        fns = (_legacy_gather, m5.gather) if i % 2 == 0 else (m5.gather, _legacy_gather)
        for fn in fns:
            out = fn(q, w, k, blk, vis)
            mx.eval(out)
            del out

    legacy_us, alias_us = [], []
    legacy_peak, alias_peak = [], []
    for i in range(pairs):
        arms = (("legacy12k", _legacy_gather), ("alias8k", m5.gather))
        if i % 2 == 1:
            arms = (arms[1], arms[0])
        for name, fn in arms:
            mx.synchronize()
            base = mx.get_active_memory()
            mx.reset_peak_memory()
            t0 = perf_counter_ns()
            out = fn(q, w, k, blk, vis)
            mx.eval(out)
            us = (perf_counter_ns() - t0) / 1e3
            peak = mx.get_peak_memory() - base
            del out
            if name == "legacy12k":
                legacy_us.append(us)
                legacy_peak.append(peak)
            else:
                alias_us.append(us)
                alias_peak.append(peak)

    med_leg = median(legacy_us)
    med_ali = median(alias_us)
    wins = sum(1 for a, b in zip(legacy_us, alias_us) if b < a)
    return {
        "order": order_name,
        "device": mx.device_info().get("device_name"),
        "mlx": mx.__version__,
        "rows": rows,
        "keys": n_keys,
        "blocks": nb,
        "pairs": pairs,
        "bit_mismatches": bit_mismatches,
        "legacy12k_median_us": round(med_leg, 2),
        "alias8k_median_us": round(med_ali, 2),
        "reduction_pct": round((1.0 - med_ali / med_leg) * 100.0, 2),
        "alias_faster_pairs": wins,
        "peak_delta_bytes": max(alias_peak) - max(legacy_peak),
        "legacy12k_us": [round(x, 2) for x in legacy_us],
        "alias8k_us": [round(x, 2) for x in alias_us],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[64, 128, 256])
    parser.add_argument("--keys", nargs="+", type=int, default=[32768, 131072, 262144])
    parser.add_argument("--blocks", type=int, default=2048)
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1228)
    args = parser.parse_args()

    mx.set_cache_limit(192 << 20)
    for order_name, row_seq in (("ascending", args.rows), ("descending", list(reversed(args.rows)))):
        for n_keys in args.keys:
            for rows in row_seq:
                rec = bench_shape(order_name, rows, n_keys, args.blocks, args.pairs, args.seed)
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
