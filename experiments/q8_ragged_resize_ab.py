"""Run from the project root using python -m experiments.q8_ragged_resize_ab.

No model weights. Exercise RollingKVState.pos at its actual growth boundary.
The two paths share exactly the same immutable input arrays.
To time the pre-patch engine, save its scripts/qwen_slab_engine.py alongside it
as scripts/qwen_slab_engine_base.py and pass --upstream.
"""
import argparse
import json
import os
import platform
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from scripts.qwen_slab_engine import RollingKVState


FLAG = "DEEPINFER_Q8_RAGGED_RESIZE"
ARGS = SimpleNamespace(n_kv_heads=4, head_dim=128)
# Physical row IDs and number of tokens below the longest live row.
CASES = [
    ("short", 48, 64, list(range(16)), list(range(16))),
    ("mixed", 48, 256, list(range(8)), [0, 13, 32, 45, 50, 61, 111, 189]),
    ("pairs", 48, 256, list(range(8)), [0, 64, 0, 64, 0, 64, 0, 64]),
    ("gaps", 48, 512, [0, 2, 3, 7], [0, 39, 217, 39]),
    ("long", 4, 4096, [0, 1], [0, 513]),
    ("uniform-control", 48, 256, list(range(8)), [0] * 8),
]


def measure(src, live, positions, enabled, baseline):
    os.environ[FLAG] = str(int(enabled))
    cls = RollingKVState if enabled else baseline
    w = cls(ARGS, 0, src.hi, kv_bits=8)
    w.capacity, w.max_cap = src.capacity, src.max_cap
    w.k_cache, w.v_cache = src.k_cache.copy(), src.v_cache.copy()
    w.slots, w.positions = list(live), positions.copy()
    w.ragged = len(set(positions)) > 1
    mx.synchronize()
    mx.reset_peak_memory()
    active = mx.get_active_memory()
    begin = perf_counter_ns()
    cursor = w.pos
    mx.synchronize()
    ms = (perf_counter_ns() - begin) / 1e6
    peak = mx.get_peak_memory() - active
    assert w.max_cap > src.max_cap and w.slots == list(range(len(live)))
    assert (cursor.limit if w.ragged else cursor + 1) == src.max_cap + 1
    return w, ms, peak


def run(case, repeat, baseline):
    name, layers, cap, live, offsets = case
    src = RollingKVState(ARGS, 0, layers, kv_bits=8)
    src.max_cap, src.capacity = cap, max(live) + 1
    positions = cap - np.array(offsets, dtype=np.int32)
    shape = (src.capacity, ARGS.n_kv_heads, cap, src.width)
    for i in range(layers):
        for cache in (src.k_cache, src.v_cache):
            cache[i] = mx.random.uniform(shape=shape).view(mx.uint32)
            mx.eval(cache[i])
    off, on = [measure(src, live, positions, flag, baseline)[0] for flag in (False, True)]
    for i in range(layers):
        assert mx.array_equal(off.k_cache[i], on.k_cache[i]).item()
        assert mx.array_equal(off.v_cache[i], on.v_cache[i]).item()
    assert off.retained_copy_bytes == on.retained_copy_bytes
    assert on.retained_copy_bytes == 2 * layers * ARGS.n_kv_heads * src.width * 4 * int(positions.sum())
    del off, on
    mx.clear_cache()
    data = []
    for pair in range(-3, 12):
        order = [0, 1] if (pair + repeat) % 2 == 0 else [1, 0]
        row = {}
        for mode in order:
            state, ms, peak = measure(src, live, positions, mode, baseline)
            row['on' if mode else 'off'] = [ms, peak]
            del state
        if pair >= 0:
            data.append(row)
    timings = [median(t[m][0] for t in data) for m in ('off', 'on')]
    print(json.dumps(dict(case=name, repeat=repeat, layers=layers, live=live, cap=cap,
                          lengths=positions.tolist(), compared_arrays=layers * 2, median_ms=timings,
                          reduction_pct=100 * (1 - timings[1] / timings[0]),
                          samples_ms_bytes=data)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    baseline = RollingKVState
    if args.upstream:
        from scripts.qwen_slab_engine_base import RollingKVState as baseline
    print(json.dumps(dict(os=platform.mac_ver()[0], python=platform.python_version(), upstream=args.upstream,
                          mlx=mx.__version__, numpy=np.__version__, seed=260126)))
    mx.random.seed(260126)
    for repeat in range(2):
        for case in CASES[::1 if not repeat else -1]:
            run(case, repeat, baseline)
            mx.clear_cache()


if __name__ == "__main__":
    main()
