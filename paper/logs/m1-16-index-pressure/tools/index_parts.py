"""Where the time of the `tiled` and `block` index paths goes: scoring and Top-K selection timed apart.

    python index_parts.py REPO [--reps 8] [--capture m4-layer2-262144.npz ...]

For each capture: the tile scorer (`_dense_slc_scores`), the block scorer (`_dense_block_scores`) and
`radix_topk_sorted` on a finished score matrix, interleaved, each forced with `mx.eval`. One JSON line per capture.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("repo", type=Path)
p.add_argument("--reps", type=int, default=8)
p.add_argument("--capture", action="append")
a = p.parse_args()
sys.path[:0] = [str(a.repo), str(a.repo / "experiments")]

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from deepinfer_mac.model import flash_indexer_mlx as ix  # noqa: E402
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402

mx.set_cache_limit(512 << 20)
with TemporaryDirectory(prefix="deepinfer-index-") as directory:
    out = Path(directory)
    unpack(DEFAULT, out)
    for capture in a.capture or ["m4-layer2-262144.npz", "m4-layer2-393216.npz", "m4-layer2-524288.npz"]:
        with np.load(out / capture, allow_pickle=False) as raw:
            q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
            visible = mx.minimum(mx.array(raw["visible"], mx.int32), len(keys))
            truth = mx.array(raw["topk"], mx.int32)
        mx.eval(q, w, keys, visible, truth)
        scores = ix._dense_slc_scores(q, w, keys)
        mx.eval(scores)
        k = truth.shape[1]
        parts = {
            "tile_scores": lambda q=q, w=w, keys=keys: ix._dense_slc_scores(q, w, keys),
            "block_scores": lambda q=q, w=w, keys=keys, visible=visible: ix._dense_block_scores(q, w, keys, visible),
            "topk_of_scores": lambda scores=scores, visible=visible, k=k: ix.radix_topk_sorted(scores, visible, k, pad_to=k),
        }
        same = bool(mx.all(parts["topk_of_scores"]() == truth).item())
        block_same = bool(mx.all(ix.radix_topk_sorted(parts["block_scores"](), visible, k, pad_to=k) == truth).item())
        times = {name: [] for name in parts}
        for rep in range(-1, a.reps):
            names = list(parts) if rep % 2 else list(reversed(parts))
            for name in names:
                start = perf_counter()
                mx.eval(parts[name]())
                if rep >= 0:
                    times[name].append((perf_counter() - start) * 1000)
        print(json.dumps(dict(capture=capture, keys=len(keys), queries=len(q), device=mx.device_info().get("device_name"),
                              topk_matches_capture=same, block_scores_topk_matches_capture=block_same,
                              **{name + "_ms": round(median(v), 2) for name, v in times.items()},
                              **{name + "_range_ms": [round(min(v), 2), round(max(v), 2)] for name, v in times.items()})), flush=True)
        del scores, parts
        mx.clear_cache()
