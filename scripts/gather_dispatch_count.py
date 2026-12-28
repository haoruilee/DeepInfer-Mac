#!/usr/bin/env python3
"""Count which kernel MLX gives each sorted `gather_qmm` that an engine launches.

    python scripts/gather_dispatch_count.py scripts/qwen_slab_engine.py single <slab> --rows 256 --steps 10
    python scripts/gather_dispatch_count.py -m deepinfer_mac bench <slab> ...

The command after the script name runs unchanged with `mx.gather_qmm` wrapped. At exit one
`gather_dispatch {...}` line reports the launches with one row per pair and sorted indices: how many
(row, expert) pairs got the batched kernel (`B >= 16` and `B // E >= 4`, `E` being the first dimension of
the weight array passed), and of the rest how many would get it from the launch's slot span passed as a
view, or else from its distinct slots gathered into a compact array. See `bench_gather_dispatch.py` for
the two kernels' timings.
"""
from __future__ import annotations

import atexit
import json
import os
import runpy
import sys

import mlx.core as mx
import numpy as np

_orig = mx.gather_qmm
stat = {k: 0 for k in ("launches", "pairs", "batched_launches", "batched_pairs", "span_launches", "span_pairs",
                       "distinct_launches", "distinct_pairs", "unread_launches", "other_calls")}
missed: dict[str, list[int]] = {"pairs": [], "slots": [], "span": [], "distinct": []}


def classify(pairs: int, slots: int, idx: np.ndarray | None) -> str:
    """`batched`, `span`, `distinct` or `none` for a sorted one-row-per-pair launch over `slots` matrices."""
    if pairs >= 16 and pairs // slots >= 4:
        return "batched"
    if idx is None or pairs < 16:
        return "none"
    if pairs // (int(idx[-1]) - int(idx[0]) + 1) >= 4:
        return "span"
    return "distinct" if pairs // np.unique(idx).size >= 4 else "none"


def _wrapped(x, w, scales, biases=None, *, lhs_indices=None, rhs_indices=None, **kw):
    out = _orig(x, w, scales, biases, lhs_indices=lhs_indices, rhs_indices=rhs_indices, **kw)
    if (rhs_indices is None or lhs_indices is not None or not kw.get("sorted_indices") or x.ndim < 2
            or x.shape[-2] != 1 or rhs_indices.ndim != 1):
        stat["other_calls"] += 1
        return out
    pairs, slots = int(rhs_indices.size), int(w.shape[0])
    stat["launches"] += 1
    stat["pairs"] += pairs
    idx = None
    if not (pairs >= 16 and pairs // slots >= 4):
        try:
            idx = np.array(rhs_indices).astype(np.int64)
        except Exception:  # traced inside mx.compile: shapes only
            stat["unread_launches"] += 1
    kind = classify(pairs, slots, idx)
    if kind != "none":
        stat[kind + "_launches"] += 1
        stat[kind + "_pairs"] += pairs
    if kind != "batched":
        missed["pairs"].append(pairs)
        missed["slots"].append(slots)
        if idx is not None:
            missed["span"].append(int(idx[-1]) - int(idx[0]) + 1)
            missed["distinct"].append(int(np.unique(idx).size))
    return out


def report() -> dict:
    q = lambda v: [int(np.percentile(v, p)) for p in (10, 50, 90)] if v else None
    return {**stat, "mlx": mx.__version__, **{"not_batched_%s_p10_50_90" % k: q(v) for k, v in missed.items()}}


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    mx.gather_qmm = _wrapped
    atexit.register(lambda: print("gather_dispatch " + json.dumps(report()), flush=True))
    if sys.argv[1] == "-m":
        sys.argv = sys.argv[2:]
        runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
    else:
        target = os.path.abspath(sys.argv[1])
        sys.path.insert(0, os.path.dirname(target))
        sys.argv = sys.argv[1:]
        runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
