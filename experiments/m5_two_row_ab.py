"""Replay Layer 2 on base M5. Run with PYTHONPATH=. in a fresh process."""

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

FLAG = "DEEPINFER_M5_TWO_ROW"
ATTN = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                                         candidate_block_size=8, candidate_topk_blocks=2048),
                       uses_candidates=False, is_candidate_source=False)


def check_or_time(q, w, keys, vis, truth, pairs, reverse):
    # Include the layout check, synchronization, selection and eval in every trial.
    # Read IDs and assert the route outside timing.
    times = {"stock": [], "split": []}
    peaks = dict.fromkeys(times, 0)
    for i in range(-4 if pairs else -1, pairs):
        for mode in (("split", "stock") if (i % 2) ^ reverse else ("stock", "split")):
            os.environ[FLAG] = "1" if mode == "split" else "0"
            profile = {}
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            ids = ix.run_flash_indexer(ATTN, q, w, vis, keys, len(keys), None, profile=profile)
            mx.eval(ids)
            ns = perf_counter_ns() - start
            extra = mx.get_peak_memory() - before
            assert profile["dense_mode"] == ["short_m5_two_row" if mode == "split" else "short_query_fast"]
            np.testing.assert_array_equal(np.asarray(ids), truth)
            del ids
            if i >= 0:
                times[mode].append(ns)
                peaks[mode] = max(peaks[mode], extra)
    if pairs:
        return dict(pairs=pairs, median_ns={m: median(t) for m, t in times.items()},
                    peak_extra_bytes=peaks, trials_ns=times)


def replay(path, pairs, reverse):
    with np.load(path, allow_pickle=False) as data:
        qs, ws = [mx.array(data[k]).view(mx.bfloat16) for k in ("q", "w")]
        keys = mx.array(data["keys"]).view(mx.bfloat16)
        visible, truth = data["visible"], data["topk"]
    mx.eval(qs, ws, keys)
    assert len(qs) % 2 == 0
    positions = list(range(0, len(qs), 2))
    if pairs:
        # Sample the first, middle and last pair, with different effective widths.
        positions = [positions[0], positions[len(positions) // 2], positions[-1]]
    total = 0
    for pos in positions[::-1] if reverse else positions:
        sl = slice(pos, pos + 2)
        q, w, vis = qs[sl], ws[sl], mx.array(visible[sl], mx.int32)
        mx.eval(q, w, vis)
        width = min(len(keys), int(visible[sl].max()))
        assert 131072 <= width <= 262272 and ix._m5_two_row_layout(q, w, keys)
        stock = ix._dense_slc_scores(q, w, keys[:width])
        split = ix._m5_two_row_scores(q, w, keys[:width])
        np.testing.assert_array_equal(np.asarray(stock.view(mx.uint16)), np.asarray(split.view(mx.uint16)))
        total += stock.size
        del stock, split
        log = check_or_time(q, w, keys, vis, truth[sl], pairs, reverse)
        if pairs:
            print(json.dumps(dict(capture=path.name, start=pos, width=width, exact=True, **log)), flush=True)
    if not pairs:
        print(json.dumps(dict(capture=path.name, rows=len(qs), scores=total, ordered_ids_per_mode=truth.size,
                              exact=True)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=40, help="0 validates all rows without timing")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--captures", type=Path, help="already unpacked frontier directory")
    args = parser.parse_args()
    if args.pairs < 0 or args.pairs % 2:
        parser.error("use an even number of pairs or zero")
    if (not ix._on_m5_gpu() or mx.device_info()["device_name"] != "Apple M5"
            or not ix._m5_split_k_backend()
            or (mx.__version__ == "0.32.4" and not ix._m5_split_k_order().item())):
        parser.error("requires base M5 and thin NAX GEMM on MLX 0.32.4 or 0.33.0")
    if any(key.startswith("DEEPINFER_") for key in os.environ):
        parser.error("unset DEEPINFER_* overrides")
    mx.set_cache_limit(96 << 20)
    with TemporaryDirectory() as tmp:
        root = args.captures or Path(tmp)
        if not args.captures:
            unpack(DEFAULT, root)
        captures = ["262144", "393216", "524288", "393216-coherent16"]
        for name in captures[::-1] if args.reverse else captures:
            replay(root / f"m4-layer2-{name}.npz", args.pairs, args.reverse)


if __name__ == "__main__":
    main()
