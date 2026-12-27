"""Replay the candidate consumer on base M4, including short final key blocks.

Run experiments/unpack_frontier_captures.py first. The published layer-2
activations supply both inputs and a proxy candidate list, not a model decode.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix

FLAG = "DEEPINFER_M4_GATHER"


def measure(path, rows, drop, reps):
    with np.load(path, allow_pickle=False) as data:
        q, w = (mx.array(data[name][-rows:]).view(mx.bfloat16) for name in ("q", "w"))
        keys = mx.array(data["keys"]).view(mx.bfloat16)
        keys = keys[:len(keys) - drop]
        visible = mx.minimum(mx.array(data["visible"][-rows:], mx.int32), len(keys))
        captured = mx.array(data["topk"][-rows:], mx.int32)

    # Build once outside the timer. Trimming keys changes the reference winners.
    dense = ix._dense_block_scores(q, w, keys, visible)
    blocks = ix.select_candidate_block_ids(dense, visible, 2048)
    reference = ix.radix_topk_sorted(dense, visible, 512)
    mx.eval(blocks, reference, captured)
    if not drop and not mx.array_equal(captured, reference).item():
        raise AssertionError("dense replay disagrees with the published IDs")
    if not mx.any(blocks == (len(keys) - 1) // 8).item():
        raise AssertionError("the final block is absent from the candidate list")
    del dense

    cfg = SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                          candidate_block_size=8, candidate_topk_blocks=2048)
    attn = SimpleNamespace(a=cfg, uses_candidates=True, is_candidate_source=False)
    shared = SimpleNamespace(candidate_blocks=blocks)
    samples = {"0": [], "1": []}
    peaks = {"0": 0, "1": 0}
    scores = []
    for flag in samples:
        os.environ[FLAG] = flag
        scores.append(ix._gathered_scores(q, w, keys, blocks, visible).view(mx.uint16))
    if not mx.array_equal(*scores).item():
        raise AssertionError(f"different score bits: {path.name}, {rows=}, {drop=}")
    del scores

    for iteration in range(-4, reps):
        for flag in ("01" if iteration % 2 else "10"):
            os.environ[FLAG] = flag
            mx.reset_peak_memory()
            active = mx.get_active_memory()
            start = perf_counter_ns()
            ids = ix.run_flash_indexer(attn, q, w, visible, keys, len(keys), shared)
            mx.eval(ids)
            elapsed = perf_counter_ns() - start
            peak = mx.get_peak_memory() - active
            if not mx.array_equal(ids, reference).item():
                raise AssertionError(f"different IDs: {path.name}, {rows=}, {drop=}, {flag=}")
            if iteration >= 0:
                samples[flag].append(elapsed)
                peaks[flag] = max(peaks[flag], peak)
            del ids
    print(json.dumps(dict(capture=path.name, rows=rows, drop=drop, keys=len(keys),
                          exact_scores=True, exact_ids=True, peak_extra_bytes=peaks,
                          median_ns={k: median(v) for k, v in samples.items()}, samples_ns=samples)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, help="folder with the unpacked frontier captures")
    parser.add_argument("--reps", type=int, default=40)
    args = parser.parse_args()
    if args.reps < 2 or args.reps % 2:
        parser.error("use an even positive repetition count for paired trials")
    if (not mx.metal.is_available() or mx.default_device() != mx.gpu
            or mx.device_info().get("device_name") != "Apple M4"):
        parser.error("this replay requires a base M4 GPU")
    for prefix in (262144, 393216, 524288):
        for drop in range(8):
            for rows in range(1, 9):
                measure(args.captures / f"m4-layer2-{prefix}.npz", rows, drop, args.reps)


if __name__ == "__main__":
    main()
