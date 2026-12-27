"""Replay the M4 Top-512 study on M5 Pro and check the cut-off against local default IDs.

Run in a fresh single-threaded Python process with PYTHONPATH=.:scripts.
Only this experiment selects private helpers. No device identity is changed.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from unpack_frontier_captures import DEFAULT, unpack

K = 512
TILE = ix.SLC_KEY_TILE
STOCK_SCORE = ix._dense_slc_scores
STOCK_SELECT = ix.radix_topk_sorted


def packed(scores, visible, k, pad_to=None):
    """Only invoked on the measured long slabs. Refuse any unexpected fallback."""
    rows, width = scores.shape
    assert scores.dtype == mx.bfloat16 and 1 <= rows <= 16
    assert 131072 <= width <= 262272 and k == K and pad_to in (None, K)
    return ix._packed_radix_topk(scores, visible.astype(mx.int32), K)


def fused(q, w, keys, *args, **kwargs):
    if len(keys) < TILE:
        # The single-SIMD helper delegates its last non-full slab here.
        return STOCK_SCORE(q, w, keys, *args, **kwargs)
    assert not args and not kwargs and 2 <= len(q) <= 8
    return ix._m4_short_dense_scores(q, w, keys)


def diff(ids, target):
    a = np.asarray(ids)
    if a.shape != target.shape:
        raise ValueError("unexpected ID shape")
    return int(np.count_nonzero(a != target))


def timed(fn, modes, stock, recorded, pairs, **meta):
    times = {name: [] for name in modes}
    peaks = dict.fromkeys(modes, 0)
    errors = {}
    for i in range(-4, pairs):
        for mode in modes if i % 2 == 0 else modes[::-1]:
            score = fused if mode in ("short", "both") else STOCK_SCORE
            if mode in ("mpp", "mpp_packed"):
                score = ix._mpp_dense_scores
            select = packed if mode in ("packed", "both", "mpp_packed") else STOCK_SELECT
            # Install outside the timed region. The full run retains the normal
            # host visibility read, slab trimming, orchestration and final fence.
            with patch.object(ix, "_dense_slc_scores", score), patch.object(ix, "radix_topk_sorted", select):
                start_bytes = mx.get_active_memory()
                mx.reset_peak_memory()
                start = perf_counter_ns()
                ids = fn()
                mx.eval(ids)
                us = (perf_counter_ns() - start) / 1000
                extra = mx.get_peak_memory() - start_bytes
            counts = [diff(ids, stock), diff(ids, recorded)]
            if errors.setdefault(mode, counts) != counts:
                raise ValueError("mismatch count changed across repetitions")
            if i >= 0:
                times[mode].append(round(us, 1))
                peaks[mode] = max(peaks[mode], extra)
            del ids
    record = dict(**meta, pairs=pairs, median_us={m: round(median(t), 2) for m, t in times.items()},
                  peak_extra_bytes=peaks, mismatches_vs_stock_and_capture=errors, trials_us=times)
    print(json.dumps(record), flush=True)


def capture_case(path, rows, pairs, *, trim=False):
    with np.load(path, allow_pickle=False) as data:
        q, w = [mx.array(data[n][-rows:]).view(mx.bfloat16) for n in ("q", "w")]
        keys = mx.array(data["keys"]).view(mx.bfloat16)
        vis = mx.array(data["visible"][-rows:], mx.int32)
        capture = data["topk"][-rows:]
        effective = int(data["visible"][-rows:].max())
        if trim:
            keys = keys[:effective]
    if effective != len(keys) or int(vis[-1].item()) != effective:
        raise ValueError("reference and indexer must use the same slab")
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=K, index_n_heads=32, index_head_dim=128,
                           candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    mx.eval(q, w, keys, vis)
    scores = STOCK_SCORE(q, w, keys)
    mx.eval(scores)
    stock = np.asarray(STOCK_SELECT(scores, vis, K)).copy()
    meta = dict(capture=path.name, rows=rows, keys=len(keys), visible_max=effective,
                mlx=mx.__version__, device=mx.device_info()["device_name"])
    timed(lambda x=scores: ix.radix_topk_sorted(x, vis, K), ("stock", "packed"),
          stock, capture, pairs, part="select", **meta)
    del scores

    modes = ("stock", "packed")
    if 2 <= rows <= 8:
        modes += ("short", "both")
    if rows <= 8:
        modes += ("mpp", "mpp_packed")
    timed(lambda: ix.run_flash_indexer(attn, q, w, vis, keys, len(keys), None),
          modes, stock, capture, pairs, part="indexer", **meta)


def tiled_single(q, w, keys):
    """Explicit MLX tiles. Stock single-row scoring uses a different kernel."""
    return mx.concatenate([STOCK_SCORE(q, w, keys[i:i + TILE])
                           for i in range(0, len(keys), TILE)], axis=-1)


def all_rows(path):
    with np.load(path, allow_pickle=False) as data:
        q, w, keys = (mx.array(data[n]).view(mx.bfloat16) for n in ("q", "w", "keys"))
        vis = mx.array(data["visible"], mx.int32)
        recorded = data["topk"]
    mx.eval(q, w, keys, vis)
    for rows in (1, 2, 4, 8):
        if len(q) % rows:
            raise ValueError("expected complete groups")
        total = 0
        errors = {}
        for i in range(0, len(q), rows):
            sl = slice(i, i + rows)
            v = vis[sl]
            slab = keys[:int(mx.max(v).item())]
            ref = STOCK_SCORE(q[sl], w[sl], slab)
            mpp = ix._mpp_dense_scores(q[sl], w[sl], slab)
            tiled = tiled_single(q[sl], w[sl], slab) if rows == 1 else ref
            baseline = np.asarray(STOCK_SELECT(ref, v, K)).copy()
            total += ref.size
            for name, scores in (("mpp", mpp), ("tiled", tiled), ("stock", ref)):
                ids = STOCK_SELECT(scores, v, K)
                packed_ids = ix._packed_radix_topk(scores, v, K)
                mx.eval(scores, ids, packed_ids)
                bits = np.asarray(scores.view(mx.uint16))
                counts = dict(bits_vs_stock=diff(bits, np.asarray(ref.view(mx.uint16))),
                              ids_vs_stock=diff(ids, baseline), ids_vs_capture=diff(ids, recorded[sl]),
                              packed_vs_stock=diff(packed_ids, baseline), packed_vs_own=diff(packed_ids, np.asarray(ids)))
                sums = errors.setdefault(name, dict.fromkeys(counts, 0))
                for metric, count in counts.items():
                    sums[metric] += count
        print(json.dumps(dict(part="all_rows", capture=path.name, rows=rows, queries=len(q),
                              scores=total, mismatches=errors)), flush=True)


def cancellation(rows, tail, dim, interior):
    """The 511 sure winners leave one contested slot. One dot cancels."""
    n = 131072 + tail
    q = np.zeros((rows, 32, 128), np.float32)
    w = np.zeros((rows, 32), np.float32)
    keys = np.zeros((n, 128), np.float32)
    q[:, 0] = w[:, 0] = 1
    keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    slot = 131071 if interior else n - 1
    keys[slot, [0, 64, dim]] = [1, -1, 2**-26]
    q, w, keys = (mx.array(x, mx.bfloat16) for x in (q, w, keys))
    visible = mx.full((rows,), n, mx.int32)
    scores = STOCK_SCORE(q, w, keys)
    baseline = np.asarray(STOCK_SELECT(scores, visible, K)).copy()
    variants = {"stock": scores, "mpp_direct": ix._mpp_dense_scores(q, w, keys)}
    if rows == 1:
        variants["tiled"] = tiled_single(q, w, keys)
    if 2 <= rows <= 8:
        variants["short"] = ix._m4_short_dense_scores(q, w, keys)
    result = {}
    for name, values in variants.items():
        ids = np.asarray(STOCK_SELECT(values, visible, K))
        packed_ids = ix._packed_radix_topk(values, visible, K)
        result[name] = dict(probe_score=float(values[0, slot].item()), last_id=int(ids[0, -1]),
                            vs_stock=diff(ids, baseline), packed_vs_same_scores=diff(packed_ids, ids))
    print(json.dumps(dict(part="cancellation", rows=rows, tail=tail, dim=dim,
                          slot=slot, results=result)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--captures", type=Path, help="already unpacked frontier inputs")
    parser.add_argument("--reverse", action="store_true", help="visit the shapes in reverse order")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--controls-only", action="store_true")
    group.add_argument("--check-all", action="store_true", help="check every row without timing")
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        parser.error("use positive even pairs")
    if mx.device_info()["device_name"] != "Apple M5 Pro" or mx.default_device() != mx.gpu:
        parser.error("requires M5 Pro Metal")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        parser.error("unset DEEPINFER_* before replay")
    mx.set_cache_limit(96 << 20)
    if not args.check_all:
        for rows in (*range(1, 9), 16):
            for tail in (1, 7, 31, 32, 33, 64, 127, 128):
                cancellation(rows, tail, 65, False)
                cancellation(rows, tail, 66, False)
            cancellation(rows, 128, 66, True)
    if args.controls_only:
        return
    with TemporaryDirectory() as tmp:
        root = args.captures or Path(tmp)
        if not args.captures:
            unpack(DEFAULT, root)
        if args.check_all:
            for p in (262144, 393216, 524288):
                all_rows(root / f"m4-layer2-{p}.npz")
            return
        cases = [(f"m4-layer2-{p}.npz", r, False)
                 for p in (262144, 393216, 524288) for r in (1, 2, 4, 8, 9, 16)]
        cases.append(("m4-layer2-393216-coherent16.npz", 16, True))
        for name, rows, trim in reversed(cases) if args.reverse else cases:
            capture_case(root / name, rows, args.pairs, trim=trim)


if __name__ == "__main__":
    main()
