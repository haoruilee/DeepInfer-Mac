"""Replay 1-8 trailing queries from real index captures, with and without fused selection."""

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
from unpack_frontier_captures import DEFAULT, unpack

FLAG = "DEEPINFER_M4_PRO_SHORT_RADIX"


def measure(path, rows, reps, selector_only):
    with np.load(path, allow_pickle=False) as raw:
        q, w = [mx.array(raw[key][-rows:]).view(mx.bfloat16) for key in ("q", "w")]
        keys = mx.array(raw["keys"]).view(mx.bfloat16)
        visible = mx.array(raw["visible"][-rows:], mx.int32)
        truth = mx.array(raw["topk"][-rows:], mx.int32)
    width = int(visible.max().item())
    attn = SimpleNamespace(
        a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                          candidate_block_size=8, candidate_topk_blocks=2048),
        uses_candidates=False, is_candidate_source=False,
    )
    mx.eval(q, w, keys, visible, truth)
    if selector_only:
        scores = ix._dense_slc_scores(q, w, keys[:width])
        mx.eval(scores)

    times = [[], []]
    peaks = [0, 0]
    for i in range(-4, reps):
        for enabled in ((1, 0) if i % 2 else (0, 1)):
            os.environ[FLAG] = str(enabled)
            mx.reset_peak_memory()
            start = perf_counter_ns()
            if selector_only:
                result = ix.radix_topk_sorted(scores, visible, 512)
            else:
                result = ix.run_flash_indexer(attn, q, w, visible, keys, len(keys), None)
            mx.eval(result)
            ms = (perf_counter_ns() - start) / 1e6
            if i >= 0:
                times[enabled].append(ms)
                peaks[enabled] = max(peaks[enabled], mx.get_peak_memory())
            if not mx.array_equal(result, truth).item():
                raise ValueError(f"Position mismatch on {path.name}, {rows} rows, {enabled=}")
            del result

    old, new = map(median, times)
    print(json.dumps(dict(capture=path.name, rows=rows, keys=width, exact=True,
                          scope="selector" if selector_only else "indexer",
                          median_ms=[old, new], saved_pct=100 * (1 - new / old),
                          peak_mlx_bytes=peaks, off_ms=times[0], on_ms=times[1])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=40, help="measured pairs after four warmup pairs")
    args = parser.parse_args()
    if args.reps < 2 or args.reps % 2:
        parser.error("use an even number of pairs >= 2")
    os.environ[FLAG] = "1"
    if not ix._packed_radix_enabled(1, 32768) or mx.device_info().get("device_name") != "Apple M4 Pro":
        parser.error("select the Metal GPU on an M4 Pro")
    os.environ.update(DEEPINFER_RADIX_SCAN4="0", DEEPINFER_RADIX_BANDS="0",
                      DEEPINFER_DOSA_PP="0", DEEPINFER_SHORT_QUERY_FAST="1")
    mx.set_cache_limit(128 << 20)
    with TemporaryDirectory(prefix="short-radix-") as tmp:
        unpack(DEFAULT, Path(tmp))
        for capture in sorted(Path(tmp).glob("m4-layer2-*.npz")):
            for count in range(1, 9):
                for selector in (True, False):
                    measure(capture, count, args.reps, selector)
