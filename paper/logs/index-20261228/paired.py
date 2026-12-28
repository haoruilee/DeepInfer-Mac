"""Reproduce paired.jsonl with reviewed copies of #28 and #45.

See docs/review_index_1228_zh.md for snapshot revisions and input setup.
The indexer_pr31 baseline ("stock") already includes the #31 scorer.
"""
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
import importlib.util
import json
import os
import sys

import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix


def module(name):
    spec = importlib.util.spec_from_file_location("deepinfer_mac.model." + name, here / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def measure(fn, truth, reference, candidate, pairs, **meta):
    times = {m: [] for m in (reference, candidate)}
    peaks = dict.fromkeys(times, 0)
    for i in range(-4, pairs):
        for mode in times if i % 2 == 0 else reversed(times):
            os.environ["DEEPINFER_M4_RADIX_SPLIT"] = "0" if mode == "stock" else "1"
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            result = fn(mode)
            mx.eval(result)
            us = (perf_counter_ns() - start) / 1000
            peak = mx.get_peak_memory() - before
            np.testing.assert_array_equal(np.asarray(result), truth)
            del result
            if i >= 0:
                times[mode].append(round(us, 1))
                peaks[mode] = max(peaks[mode], peak)
    print(json.dumps(dict(**meta, pairs=pairs, median_us={m: round(median(t), 2) for m, t in times.items()},
                          peak_extra_bytes=peaks, exact=True, trials_us=times)), flush=True)


def replay(path, rows, pairs):
    with np.load(path, allow_pickle=False) as raw:
        q, w = [mx.array(raw[t][-rows:]).view(mx.bfloat16) for t in ("q", "w")]
        keys = mx.array(raw["keys"]).view(mx.bfloat16)
        v = mx.array(raw["visible"][-rows:], mx.int32)
        truth = raw["topk"][-rows:]
    width = int(v.max().item())
    keys = keys[:width]
    meta = dict(capture=path.name, rows=rows, keys=width, mlx=mx.__version__,
                device=mx.device_info()["device_name"])
    mx.eval(keys, q, w, v)
    scores = ix._dense_slc_scores(q, w, keys)
    mx.eval(scores)

    def select(mode, x=scores):
        if mode == "pr28":
            return pr28._short_radix_topk(x, v, 512)
        if mode == "pr45":
            return pr45.radix_topk_sorted(x, v, 512)
        return ix.radix_topk_sorted(x, v, 512)

    measure(select, truth, "pr28" if rows <= 8 else "pr45", "packed", pairs, part="select", **meta)
    del select, scores
    if 2 <= rows <= 8:
        attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                               candidate_block_size=8, candidate_topk_blocks=2048),
                               uses_candidates=False, is_candidate_source=False)
        os.environ["DEEPINFER_M4_SHORT_DENSE"] = "1"
        measure(lambda mode: ix.run_flash_indexer(attn, q, w, v, keys, width, None),
                truth, "stock", "packed", pairs, part="indexer_pr31", **meta)


if __name__ == "__main__":
    assert mx.device_info()["device_name"] == "Apple M4" and mx.default_device() == mx.gpu
    assert not any(k.startswith("DEEPINFER_") for k in os.environ)
    here = Path(sys.argv[1])
    pr45, pr28 = module("legacy"), module("pr28")
    mx.set_cache_limit(96 << 20)
    for path in sorted((here / "captures").glob("m4-layer2-*.npz")):
        for rows in (1, 2, 4, 8, 9, 16):
            replay(path, rows, 40)
