"""Replay the compact candidate scorer using the public layer-2 inputs as a proxy.

Build 2,048 candidate blocks per row once. Time scoring, sorted selection and
remapping only. These are component measurements, with no checkpoint required.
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
from dosa_captured_ab import CAPTURES
from unpack_frontier_captures import DEFAULT, unpack


def measure(path, reps):
    with np.load(path, allow_pickle=False) as raw:
        q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        visible = mx.array(raw["visible"], mx.int32)
        truth = mx.array(raw["topk"], mx.int32)

    dense = ix._dense_block_scores(q, w, keys, visible)
    blocks = ix.select_candidate_block_ids(dense, visible, 2048)
    mx.eval(blocks, truth)
    del dense
    args = q, w, keys, blocks, visible
    samples = {"0": [], "1": []}
    peaks = {"0": 0, "1": 0}
    scores = []
    for flag in samples:
        os.environ["DEEPINFER_M4_PRO_GATHER"] = flag
        scores.append(ix._gathered_scores(*args).view(mx.uint16))
    if not mx.array_equal(*scores).item():
        raise AssertionError(f"{path.name} has different BF16 score bits")
    del scores

    for i in range(-2, reps):
        for flag in ("01" if i % 2 else "10"):
            os.environ["DEEPINFER_M4_PRO_GATHER"] = flag
            mx.reset_peak_memory()
            start = perf_counter()
            ids = ix.score_candidate_blocks_topk(*args, 512)
            mx.eval(ids)
            elapsed = (perf_counter() - start) * 1000
            peak = mx.get_peak_memory()
            if not mx.array_equal(ids, truth).item():
                raise AssertionError(f"{path.name} disagrees with captured IDs on arm {flag}")
            if i >= 0:
                samples[flag].append(round(elapsed, 6))
                peaks[flag] = max(peaks[flag], peak)
            del ids

    print(json.dumps(dict(capture=path.name, queries=len(q), keys=len(keys), blocks=blocks.shape[1],
                          exact_scores=True, exact_ids=True, median_ms={k: median(v) for k, v in samples.items()},
                          peak_mlx_bytes=peaks, samples_ms=samples)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=16)
    args = parser.parse_args()
    if args.reps < 2 or args.reps % 2:
        parser.error("--reps must be positive and even for balanced order")
    if (not mx.metal.is_available() or mx.default_device() != mx.gpu
            or mx.device_info().get("device_name") != "Apple M4 Pro"):
        parser.error("this comparison requires the Apple M4 Pro GPU")
    with TemporaryDirectory() as folder:
        out = Path(folder)
        unpack(DEFAULT, out)
        for name in CAPTURES:
            measure(out / name, args.reps)


if __name__ == "__main__":
    main()
