"""Replay the 9–15 row gap between M4 short decode and the original row queue.

Run with PYTHONPATH=. python experiments/m4_row_gap_ab.py [--reverse].
Both arms use the same selector. Each timed call produces every requested ID.
"""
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


def measure(q, w, vis, keys, tokens, blocks, pairs, reverse, **meta):
    source = blocks is not None
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                           candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=source)
    order = ("tiled", "m4_row_topk")
    times = {m: [] for m in order}
    peaks = dict.fromkeys(order, 0)
    for i in range(-4, pairs):
        for mode in (order[::-1] if (i % 2) ^ reverse else order):
            os.environ["DEEPINFER_M4_ROW_TOPK"] = str(int(mode == "m4_row_topk"))
            state = SimpleNamespace()
            prof = {} if i == -4 else None
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            ids = ix.run_flash_indexer(attn, q, w, vis, keys, len(keys), state, profile=prof)
            if source:
                mx.eval(ids, state.candidate_blocks)
            else:
                mx.eval(ids)
            us = (perf_counter_ns() - start) / 1000
            extra = mx.get_peak_memory() - before
            if prof is not None:
                assert prof["dense_mode"] == [mode], prof
            np.testing.assert_array_equal(np.asarray(ids), tokens)
            if source:
                np.testing.assert_array_equal(np.asarray(state.candidate_blocks), blocks)
            del ids, state
            if i >= 0:
                times[mode].append(round(us, 1))
                peaks[mode] = max(peaks[mode], extra)
    print(json.dumps(dict(**meta, rows=len(q), keys=len(keys), source=source, reverse=reverse,
                          pairs=pairs, mlx=mx.__version__, device=mx.device_info()["device_name"],
                          median_us={m: round(median(t), 2) for m, t in times.items()},
                          peak_extra_bytes=peaks, exact=True, trials_us=times)), flush=True)


def replay(path, rows, pairs, reverse):
    with np.load(path, allow_pickle=False) as data:
        q, w = [mx.array(data[k][-rows:]).view(mx.bfloat16) for k in ("q", "w")]
        vis = mx.array(data["visible"][-rows:], mx.int32)
        keys = mx.array(data["keys"]).view(mx.bfloat16)[:int(data["visible"][-1])]
        tokens = data["topk"][-rows:]
    mx.eval(q, w, vis, keys)
    os.environ["DEEPINFER_M4_RADIX_SPLIT"] = "0"
    scores = ix._dense_slc_scores(q, w, keys)
    np.testing.assert_array_equal(np.asarray(ix.radix_topk_sorted(scores, vis, 512)), tokens)
    blocks = np.array(ix.select_candidate_block_ids(scores, vis, 2048, 8))
    # Compare the actual BF16 bits on all visible positions of the changed slabs.
    # The incomplete tail always stays on the original MLX path.
    n = len(keys) // ix.SLC_KEY_TILE * ix.SLC_KEY_TILE
    dense = ix._m4_max_dense_scores(q, w, keys[:n], vis, single=rows % 4 != 0)
    mismatch = scores[:, :n].view(mx.uint16) != dense.view(mx.uint16)
    assert not mx.any(mismatch & (mx.arange(n) < vis[:, None])).item()
    del scores, dense, mismatch
    for split in (reverse, not reverse):
        os.environ["DEEPINFER_M4_RADIX_SPLIT"] = str(int(split))
        for expected in ((blocks, None) if reverse else (None, blocks)):
            measure(q, w, vis, keys, tokens, expected, pairs, reverse, capture=path.name, split=split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.pairs <= 0 or args.pairs % 2:
        parser.error("AB/BA requires a positive even number of pairs")
    if mx.device_info().get("device_name") != "Apple M4" or mx.default_device() != mx.gpu:
        parser.error("requires a base M4 Metal GPU")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        parser.error("unset DEEPINFER_* overrides before comparing")
    mx.set_cache_limit(96 << 20)
    with TemporaryDirectory() as tmp:
        unpack(DEFAULT, Path(tmp))
        cases = [(p, r) for p in sorted(Path(tmp).glob("m4-layer2-*.npz")) for r in range(9, 16)]
        for path, rows in cases[::-1] if args.reverse else cases:
            replay(path, rows, args.pairs, args.reverse)
