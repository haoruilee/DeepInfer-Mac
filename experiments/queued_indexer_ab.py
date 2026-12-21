"""Alternate the default and queued scorers on the five released Layer 2 captures."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from dosa_captured_ab import CAPTURES
from unpack_frontier_captures import DEFAULT, unpack

FLAG = "DEEPINFER_INDEXER_QUEUE"


def replay(path, repeats):
    with np.load(path, allow_pickle=False) as data:
        q, weights, keys = [mx.array(data[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
        visible = mx.array(data["visible"], mx.int32)
        truth = mx.array(data["topk"], mx.int32)
    attn = SimpleNamespace(
        a=SimpleNamespace(index_topk=truth.shape[1], index_n_heads=32, index_head_dim=128,
                          candidate_block_size=8, candidate_topk_blocks=2048),
        uses_candidates=False, is_candidate_source=False,
    )
    mx.eval(q, weights, keys, visible, truth)
    reference = None
    rows = []
    warmup_modes = {}
    for trial in range(-1, repeats):
        for queued in ((False, True) if trial < 0 or trial % 2 == 0 else (True, False)):
            os.environ[FLAG] = str(int(queued))
            profile = {} if trial == -1 else None
            mx.synchronize()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            selected = ix.run_flash_indexer(
                attn, q, weights, visible, keys, len(keys), None, profile=profile
            )
            mx.eval(selected)
            elapsed = (perf_counter_ns() - start) / 1e6
            peak = mx.get_peak_memory()
            if profile is not None:
                warmup_modes["on" if queued else "off"] = profile.get("dense_mode", [])
            if reference is None:
                reference = selected
            truth_errors = int(mx.sum(selected != truth).item())
            baseline_errors = int(mx.sum(selected != reference).item())
            if truth_errors or baseline_errors:
                raise RuntimeError((path.name, trial, queued, truth_errors, baseline_errors))
            if trial >= 0:
                rows.append(dict(trial=trial, queued=queued, ms=elapsed, peak_bytes=peak,
                                 truth_errors=truth_errors, baseline_errors=baseline_errors))
            del selected
    stats = []
    for enabled in (False, True):
        arm = [r for r in rows if r["queued"] == enabled]
        stats.append(dict(queued=enabled, median_ms=median(r["ms"] for r in arm),
                          max_peak_bytes=max(r["peak_bytes"] for r in arm)))
    return dict(capture=path.name, queries=len(q), keys=len(keys), topk=truth.shape[1],
                mlx=mx.__version__, warmup_dense_modes=warmup_modes, summary=stats, measurements=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--capture", choices=CAPTURES, action="append")
    parser.add_argument("--dense-only", action="store_true",
                        help="disable sparse dispatch to isolate the dense scorer on newer checkouts")
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2 or args.cache_mib < 0:
        parser.error("use an even number of repeats >= 2, and nonnegative cache size")
    overrides = ("DOSA_MIN_KEYS", "DOSA_POLICY", "DOSA_PHYS_SLAB", "DENSE_MODE",
                 "M5_DENSE", "M5_EXACT_TILES", "BLOCK_PRESCREEN")
    for key in overrides:
        if "DEEPINFER_" + key in os.environ:
            parser.error(f"unset DEEPINFER_{key} before running the comparison")
    if args.dense_only:
        os.environ["DEEPINFER_DOSA_MIN_KEYS"] = str(1 << 30)
    mx.set_cache_limit(args.cache_mib << 20)
    with TemporaryDirectory(prefix="index-queue-") as tmp:
        out = Path(tmp)
        unpack(DEFAULT, out)
        for name in args.capture or CAPTURES:
            result = replay(out / name, args.repeats)
            print(json.dumps(dict(cache_mib=args.cache_mib, dense_only=args.dense_only, **result)), flush=True)


if __name__ == "__main__":
    main()
