"""Replay M1 Pro Tier 1 inputs with balanced order. Run with PYTHONPATH=. and no DEEPINFER_* overrides.

python experiments/m1_pro_fragments_ab.py > forward.jsonl
python experiments/m1_pro_fragments_ab.py --reverse > reverse.jsonl
"""
import argparse
import itertools
import json
import os
import platform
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

FLAGS = ("DEEPINFER_M1_PRO_PAIRS", "DEEPINFER_M1_PRO_FRAGMENTS")


def select(mode):
    for flag, requested in zip(FLAGS, ("pairs", "fragments")):
        os.environ[flag] = "1" if mode == requested else "0"


def check_scores(q, w, keys):
    # Compare every BF16 word, even past each row's causal cutoff. Limit the reference
    # scratch to one original tile at a time, including the exact remainder shape.
    got = ix._m1_pro_fragment_scores(q, w, keys)
    mx.eval(got)
    for start in range(0, len(keys), ix.SLC_KEY_TILE):
        sl = slice(start, start + ix.SLC_KEY_TILE)
        expected = ix._dense_slc_scores(q, w, keys[sl])
        if not mx.array_equal(got[:, sl].view(mx.uint16), expected.view(mx.uint16)).item():
            raise AssertionError(f"BF16 mismatch in tile at {start}")
    return got.size


def replay(path, cycles, reverse):
    with np.load(path, allow_pickle=False) as d:
        q, w, keys = [mx.array(d[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
        vis = mx.array(d["visible"], mx.int32)
        truth = d["topk"]
    mx.eval(q, w, keys, vis)
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                           candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    select("stock")
    words = check_scores(q, w, keys) if len(q) == 256 else 0
    modes = ("stock", "pairs", "fragments")
    order = list(itertools.permutations(modes))
    if reverse:
        order.reverse()
    trials = {m: [] for m in modes}
    # One untimed forward/backward pair. Each timed cycle visits all six orders.
    for i, sequence in enumerate([order[0], order[-1]] + order * cycles):
        for mode in sequence:
            select(mode)
            profile = {}
            mx.synchronize()
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            ids = ix.run_flash_indexer(attn, q, w, vis, keys, len(keys), None, profile=profile)
            mx.eval(ids)
            us = (perf_counter_ns() - start) / 1000
            extra = mx.get_peak_memory() - before
            np.testing.assert_array_equal(np.asarray(ids), truth)
            del ids
            route = profile.get("dense_mode", [])
            if ("m1_pro_fragments" in route) != (len(q) == 256 and mode == "fragments"):
                raise AssertionError((mode, path.name, route))
            if i >= 2:
                trials[mode].append(dict(us=us, extra_bytes=extra, route=route,
                                         host_syncs=profile.get("host_syncs", 0)))
    print(json.dumps(dict(capture=path.name, rows=len(q), keys=len(keys), device=mx.device_info()["device_name"],
                          macos=platform.mac_ver()[0], mlx=mx.__version__, python=platform.python_version(),
                          reverse=reverse, cycles=cycles, bf16_words_checked=words, ids_per_call=truth.size,
                          order=order, exact=True, trials=trials,
                          median_us={m: median(t["us"] for t in v) for m, v in trials.items()})), flush=True)
    mx.clear_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=2, help="six timed trials per mode per cycle")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.cycles < 1 or any(k.startswith("DEEPINFER_") for k in os.environ):
        parser.error("Use a positive cycle count in a clean environment.")
    if (not mx.metal.is_available() or mx.default_device() != mx.gpu
            or mx.device_info().get("device_name") != "Apple M1 Pro"):
        parser.error("Requires an M1 Pro running Metal.")
    mx.set_cache_limit(128 << 20)
    with TemporaryDirectory() as tmp:
        unpack(DEFAULT, Path(tmp))
        for name in reversed(CAPTURES) if args.reverse else CAPTURES:
            replay(Path(tmp) / name, args.cycles, args.reverse)


if __name__ == "__main__":
    main()
