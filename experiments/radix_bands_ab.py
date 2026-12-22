"""Alternated prefill top-k and dispatcher replay on the published DoSA captures.

Run from the repository root: PYTHONPATH=. python experiments/radix_bands_ab.py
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
from dosa_captured_ab import CAPTURES, MODES, _apply_env, measure
from unpack_frontier_captures import DEFAULT, unpack


def switches(scan4, bands):
    return {
        "DEEPINFER_RADIX_SCAN4": "1" if scan4 else "0",
        "DEEPINFER_RADIX_BANDS": "1" if bands else "0",
    }


def selection(path, reps, scan4):
    _apply_env(switches(False, False))
    with np.load(path, allow_pickle=False) as raw:
        q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        visible = mx.array(raw["visible"], mx.int32)
        truth = mx.array(raw["topk"], mx.int32)

    # Bound the temporary dot products. Only time selection over the same
    # fully materialized BF16 scores in each arm.
    blocks = []
    for start in range(0, len(q), 8):
        block = ix._dense_slc_scores(q[start:start + 8], w[start:start + 8], keys)
        mx.eval(block)
        blocks.append(block)
    scores = mx.concatenate(blocks, axis=0)
    mx.eval(scores, visible, truth)
    del blocks

    control = "select_scan4" if scan4 else "select"
    rows = {control: [], "select_bands": []}
    for i in range(-2, reps):
        for mode in (rows if i % 2 == 0 else reversed(rows)):
            os.environ.update(switches(scan4 and mode == control, mode == "select_bands"))
            start = perf_counter()
            selected = ix.radix_topk_sorted(scores, visible, truth.shape[1])
            mx.eval(selected)
            elapsed = perf_counter() - start
            if i >= 0:
                rows[mode].append(dict(ms=elapsed * 1000, truth_mismatches=int(mx.sum(selected != truth).item())))
    for mode, trials in rows.items():
        print(json.dumps(dict(capture=path.name, mode=mode, queries=len(q), keys=len(keys),
                              topk=truth.shape[1], median_ms=median(r["ms"] for r in trials),
                              exact_capture=all(r["truth_mismatches"] == 0 for r in trials),
                              trials=trials)), flush=True)


def bench(path, reps, scan4):
    selection(path, reps, scan4)
    for mode in ("tiled", "default"):
        mx.clear_cache()
        measure(path, reps, {
            mode + ("_scan4" if scan4 else ""): {**MODES[mode], **switches(scan4, False)},
            mode + "_bands": {**MODES[mode], **switches(False, True)},
        })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=12)
    p.add_argument("--capture", action="append", choices=CAPTURES)
    p.add_argument("--scan4", action="store_true", help="use upstream scan4 as the control")
    args = p.parse_args()
    if args.reps <= 0:
        p.error("reps must be positive")
    # Exclude other optional paths, which can bypass the selection under test.
    for name in ("DEEPINFER_BLOCK_PRESCREEN", "DEEPINFER_M5_DENSE", "DEEPINFER_M5_EXACT_TILES"):
        os.environ.pop(name, None)
    mx.set_cache_limit(512 << 20)
    with TemporaryDirectory(prefix="deepinfer-bands-") as directory:
        out = Path(directory)
        unpack(DEFAULT, out)
        for capture in args.capture or CAPTURES:
            bench(out / capture, args.reps, args.scan4)


if __name__ == "__main__":
    main()
