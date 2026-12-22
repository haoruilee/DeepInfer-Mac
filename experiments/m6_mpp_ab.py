"""Base M6 only. Compare the auto indexer with and without DEEPINFER_M6_MPP.

Run from the repository root with PYTHONPATH=. and no other DeepInfer overrides.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from deepinfer_mac.model._m5_exact_tiles import run as exact_tiles
from dosa_captured_ab import CAPTURES, MODES, measure
from unpack_frontier_captures import DEFAULT, unpack


def load(path):
    with np.load(path, allow_pickle=False) as raw:
        q, w, k = (mx.array(raw[name]).view(mx.bfloat16) for name in ("q", "w", "keys"))
        vis = mx.array(raw["visible"], mx.int32)
    mx.eval(q, w, k, vis)
    return q, w, k, vis


def check_scores(path):
    # Include every key, even those outside the row's visibility cutoff.
    q, w, k, _ = load(path)
    mpp = ix._mpp_dense_scores(q, w, k)
    mx.eval(mpp)
    differences = 0
    for start in range(0, len(q), 8):
        ref = ix._dense_slc_scores(q[start:start + 8], w[start:start + 8], k)
        differences += int(mx.sum(ref.view(mx.uint16) != mpp[start:start + 8].view(mx.uint16)).item())
    print(json.dumps(dict(capture=path.name, bf16_scores=mpp.size, bit_mismatches=differences)), flush=True)
    if differences:
        raise ValueError(f"{path.name} has {differences} differing BF16 payloads")


def compare(q, w, k, vis, reps):
    """Time both component choices independently of the dispatch threshold."""
    def dense():
        return ix.radix_topk_sorted(ix._mpp_dense_scores(q, w, k), vis, 512)

    def tiled():
        return exact_tiles(q, w, vis, k, ix.radix_topk_sorted, ix._METAL_HEADER)

    mx.eval(q, w, k, vis)
    ref = dense()
    mx.eval(ref)
    times = {"dense": [], "tiles": []}
    for i in range(-2, reps):
        arms = [("dense", dense), ("tiles", tiled)]
        for name, fn in (arms if i % 2 else reversed(arms)):
            start = perf_counter()
            ids = fn()
            mx.eval(ids)
            ms = (perf_counter() - start) * 1000
            if not mx.array_equal(ids, ref).item():
                raise ValueError(f"{len(q)} x {len(k)} {name} IDs differ")
            if i >= 0:
                times[name].append(ms)
            del ids
    print(json.dumps(dict(rows=len(q), keys=len(k), ms=times,
                          median_ms={name: median(v) for name, v in times.items()})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--crossover", action="store_true", help="time both MPP paths on prefixes of the largest capture")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("reps must be positive")
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu and mx.device_info()["device_name"] == "Apple M6"):
        parser.error("this replay targets the base Apple M6 GPU")
    if any(name.startswith("DEEPINFER_") for name in os.environ):
        parser.error("clear DEEPINFER_ overrides before the replay")
    mx.set_cache_limit(512 << 20)
    with TemporaryDirectory(prefix="m6-mpp-") as folder:
        out = Path(folder)
        unpack(DEFAULT, out)
        if args.crossover:
            q, w, k, vis = load(out / "m4-layer2-524288.npz")
            for rows in (16, 32, 64, 128, 256):
                for width in (16512, 32768, 65536, 98304, 131200, 196736, 262272):
                    mx.clear_cache()
                    compare(q[:rows], w[:rows], k[:width], mx.minimum(vis[:rows], width), args.reps)
            return
        for capture in CAPTURES:
            check_scores(out / capture)
            mx.clear_cache()
            measure(out / capture, args.reps, {
                "default": dict(MODES["default"], DEEPINFER_M6_MPP="0"),
                "m6": dict(MODES["default"], DEEPINFER_M6_MPP="1"),
            })


if __name__ == "__main__":
    main()
