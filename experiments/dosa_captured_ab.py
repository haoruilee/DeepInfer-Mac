"""Replay the certified DoSA dispatcher on published real DeepSeek index inputs."""

import argparse
import json
import os
from statistics import median
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from unpack_frontier_captures import DEFAULT, unpack

MODES = {"tiled": str(1 << 30), "default": None, "early": "65536"}
CAPTURES = (
    "m3-layer2-32768.npz", "m4-layer2-262144.npz", "m4-layer2-393216.npz",
    "m4-layer2-393216-coherent16.npz", "m4-layer2-524288.npz",
)


def measure(path, reps, *, compare_m5=False):
    with np.load(path, allow_pickle=False) as raw:
        q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        visible = mx.array(raw["visible"], mx.int32)
        truth = mx.array(raw["topk"], mx.int32)
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=truth.shape[1], index_n_heads=32,
                           index_head_dim=128, candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    mx.eval(q, w, keys, visible, truth)
    modes = {"tiled": MODES["tiled"], "default": None, "m5": None} if compare_m5 else MODES
    rows = {mode: [] for mode in modes}
    reference = None
    for repeat in range(-1, reps):
        order = list(modes)  # Warm up with the dense reference first.
        if repeat >= 0 and repeat % 2 == 0:
            order.reverse()
        for mode in order:
            os.environ["DEEPINFER_M5_DENSE"] = "1" if mode == "m5" else "0"
            minimum = modes[mode]
            if minimum is None:
                os.environ.pop("DEEPINFER_DOSA_MIN_KEYS", None)
            else:
                os.environ["DEEPINFER_DOSA_MIN_KEYS"] = minimum
            profile = {}
            mx.reset_peak_memory()
            start = perf_counter()
            selected = ix.run_flash_indexer(attn, q, w, visible, keys, len(keys), None, profile=profile)
            mx.eval(selected)
            elapsed = perf_counter() - start
            if (mode == "m5") != bool(profile.get("m5_dense_rows")):
                raise RuntimeError(f"{path.name}: unexpected M5 dispatch for {mode}")
            if reference is None:
                reference = selected
            if repeat >= 0:
                rows[mode].append(dict(ms=elapsed*1000, profile=profile, peak_mlx_bytes=mx.get_peak_memory(),
                    truth_mismatches=int(mx.sum(selected != truth).item()),
                    dense_mismatches=int(mx.sum(selected != reference).item())))
    for mode, trials in rows.items():
        print(json.dumps(dict(capture=path.name, mode=mode, queries=len(q), keys=len(keys), topk=truth.shape[1],
                              median_ms=median(r["ms"] for r in trials),
                              exact_dense=all(r["dense_mismatches"] == 0 for r in trials),
                              exact_capture=all(r["truth_mismatches"] == 0 for r in trials),
                              trials=trials)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", action="append", choices=CAPTURES)
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--compare-m5", action="store_true",
                   help="alternate stock and M5 fused scoring against the same tiled reference")
    args = p.parse_args()
    if args.reps < 1:
        p.error("reps must be positive")
    if args.compare_m5 and not ix._on_m5_gpu():
        p.error("--compare-m5 requires an Apple M5 GPU")
    mx.set_cache_limit(512 << 20)
    with patch.dict(os.environ), TemporaryDirectory(prefix="deepinfer-index-") as directory:
        out = Path(directory)
        unpack(DEFAULT, out)
        for capture in args.capture or CAPTURES:
            measure(out / capture, args.reps, compare_m5=args.compare_m5)


if __name__ == "__main__":
    main()
