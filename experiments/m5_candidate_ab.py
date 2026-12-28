"""Replay candidate consumers with Layer-2 proxies from the public frontier bundle.

Run twice, once with --reverse. Each output line contains one case and raw times.
This measures scoring through ordered global IDs, not model throughput.
"""

import argparse
import json
import os
import platform
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix


FLAG = "DEEPINFER_M5_CANDIDATE_TOPK"
DEFAULT = Path(__file__).resolve().parents[1] / "paper/logs/night18/captures"


def load(bundle, prefix):
    with np.load(bundle / "m4-layer2-524288.npz", allow_pickle=False) as base:
        keys = base["keys"]
        if prefix == 524288:
            values = {name: base[name] for name in ("q", "w", "visible", "topk")}
        else:
            with np.load(bundle / f"m4-layer2-{prefix}-delta.npz", allow_pickle=False) as delta:
                keys = np.concatenate((keys[:prefix // 2], delta["keys_tail"]))
                values = {name: delta[name] for name in ("q", "w", "visible", "topk")}
    return values, mx.array(keys).view(mx.bfloat16)


def reference_select(scores, blocks):
    rows = len(blocks)
    ids = ix.radix_topk_sorted(scores, mx.full((rows,), 16384, mx.int32), 512, pad_to=512)
    return ix._candidate_positions()(
        inputs=[blocks, ids], grid=(rows * 512, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, 512)], output_dtypes=[mx.int32])[0]


def fused_select(scores, blocks):
    rows = len(blocks)
    return ix._m5_candidate_topk_kernel()(
        inputs=[scores, blocks], grid=(rows * 512, 1, 1), threadgroup=(512, 1, 1),
        output_shapes=[(rows, 512)], output_dtypes=[mx.int32])[0]


def measure(arms, reference, pairs, reverse):
    results = {name: [] for name in arms}
    peak = {name: 0 for name in arms}
    # Balance position and carry-over in the three-way ablation, not just
    # the order of the two endpoints with four_only always in the middle.
    orders = list(permutations(arms))
    if reverse:
        orders.reverse()
    for turn in range(-6, pairs):
        for name in orders[turn % len(orders)]:
            os.environ[FLAG] = "1" if name == "m5" else "0"
            active = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            ids = arms[name]()
            mx.eval(ids)
            ms = (perf_counter_ns() - start) / 1e6
            if turn >= 0:
                results[name].append(ms)
                peak[name] = max(peak[name], mx.get_peak_memory() - active)
            np.testing.assert_array_equal(np.asarray(ids), reference)
            del ids
    return {name: dict(median_ms=median(times), ms=times, extra_mlx_bytes=peak[name])
            for name, times in results.items()}


def replay(values, keys, rows, pairs, reverse):
    q, w = [mx.array(values[k][-rows:]).view(mx.bfloat16) for k in ("q", "w")]
    visible = mx.array(values["visible"][-rows:])
    dense = ix._dense_block_scores(q, w, keys, visible)
    blocks = ix.select_candidate_block_ids(dense, visible, 2048)
    full = ix.radix_topk_sorted(dense, visible, 512)
    mx.eval(blocks, full)
    np.testing.assert_array_equal(np.asarray(full), values["topk"][-rows:])
    del dense, full
    args = q, w, keys, blocks, visible
    os.environ[FLAG] = "1"
    if not ix._use_m5_candidate_topk(*args, 512):
        raise ValueError("The M5 path is not selected for this device or shape")
    scores = ix._gathered_scores(*args)
    four = ix._gathered_scores(*args, m5_four=True)
    mx.eval(scores, four)
    np.testing.assert_array_equal(np.asarray(scores.view(mx.uint16)), np.asarray(four.view(mx.uint16)))
    del four
    ref = np.array(reference_select(scores, blocks))
    np.testing.assert_array_equal(ref, values["topk"][-rows:])
    selection = measure({
        "original": lambda: reference_select(scores, blocks),
        "m5": lambda: fused_select(scores, blocks),
    }, ref, pairs, reverse)

    def consumer():
        return ix.score_candidate_blocks_topk(*args, 512)

    # Isolate how much comes from reusing the scorer in PR #27.
    component = measure({
        "original": consumer,
        "four_only": lambda: reference_select(ix._gathered_scores(*args, m5_four=True), blocks),
        "m5": consumer,
    }, ref, pairs, reverse)
    return dict(rows=rows, keys=len(keys), exact_score_bits=True, exact_ids=True,
                select_remap=selection, consumer=component)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT)
    parser.add_argument("--pairs", type=int, default=36)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.pairs < 6 or args.pairs % 6:
        parser.error("use a positive multiple of six for balanced orders")
    for name in ("DEEPINFER_RADIX_SCAN4", "DEEPINFER_RADIX_BANDS", "DEEPINFER_M4_PRO_GATHER"):
        os.environ.pop(name, None)
    for prefix in (262144, 393216, 524288):
        values, keys = load(args.bundle, prefix)
        for rows in (16, 24, 32, 48, 64, 96, 127):
            result = replay(values, keys, rows, args.pairs, args.reverse)
            print(json.dumps(dict(device=mx.device_info()["device_name"], macos=platform.mac_ver()[0],
                                  mlx=mx.__version__, numpy=np.__version__, prefix=prefix,
                                  reverse=args.reverse, pairs=args.pairs, **result)), flush=True)


if __name__ == "__main__":
    main()
