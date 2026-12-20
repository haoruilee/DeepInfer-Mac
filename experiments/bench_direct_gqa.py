"""Alternate staged and direct BF16 page reads on synthetic Qwen-shaped rows.

Run PYTHONPATH=. python experiments/bench_direct_gqa.py from the repository root.
Repeat with --reverse for a second seed, reversed case order and opposite first arm.
Each sample times one PageCursor.attend through mx.eval, including the K/V write.
"""

import json
import os
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from deepinfer_mac import paged_attention as pa


def rand(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def case(name, positions, borrowed, seed, reverse, kv=4, pairs=24):
    mx.random.seed(seed)
    rows, heads, dim = len(positions), 8*kv, 128
    sizes = [p//pa.PAGE+1-borrowed for p in positions]
    assert min(sizes) >= 1
    ids = iter(np.random.default_rng(seed).permutation(sum(sizes)).tolist())
    shared = [-p-2 for p in range(borrowed)]
    blocks = [shared + [next(ids) for _ in range(n)] + [-1]*(max(sizes)-n) for n in sizes]
    table = mx.array(blocks, mx.int32)
    cursors = []
    for mode in ("0", "1"):
        with patch.dict(os.environ, DEEPINFER_DIRECT_GQA=mode):
            cursors.append(pa.PageCursor(np.array(positions, np.int32), table))
    q = rand(rows, heads, 1, dim)
    k, v = (rand(rows, kv, 1, dim) for _ in range(2))
    pool = [rand(sum(sizes)*pa.PAGE, kv, dim) for _ in range(2)]
    prefix = [rand(1, kv, borrowed*pa.PAGE+3, dim) for _ in range(2)] if borrowed else []
    mx.eval(q, k, v, table, *(c.writes for c in cursors), *pool, *prefix)
    trials = [[], []]
    ref = None
    for i in range(-4, pairs):
        for arm in ((1, 0) if (i+reverse)%2 else (0, 1)):
            cursor = cursors[arm]
            t = perf_counter_ns()
            out = cursor.attend(q, k, v, *pool, prefix or None)
            mx.eval(out)
            us = (perf_counter_ns()-t)/1000
            if ref is None:
                ref = out
            assert mx.array_equal(out.view(mx.uint16), ref.view(mx.uint16)).item()
            if i >= 0:
                trials[arm].append(round(us))
    for row, pos in enumerate(positions):
        def gather(j):
            idx = table[row, borrowed:borrowed+sizes[row]]
            x = pool[j].reshape(-1, pa.PAGE, kv, dim)[idx].reshape(-1, kv, dim)
            assert mx.array_equal(x[pos-borrowed*pa.PAGE], (k, v)[j][row, :, 0]).item()
            x = x.transpose(1, 0, 2)[None]
            if borrowed:
                x = mx.concatenate([prefix[j][:, :, :borrowed*pa.PAGE], x], axis=2)
            return x[:, :, :pos+1].astype(mx.float32)
        target = mx.fast.scaled_dot_product_attention(
            q[row:row+1].astype(mx.float32), gather(0), gather(1), scale=dim**-0.5)
        np.testing.assert_allclose(np.asarray(ref[row].astype(mx.float32)),
                                   np.asarray(target[0]), rtol=0.005, atol=1e-5)
    print(json.dumps(dict(case=name, seed=seed, reverse=reverse, outputs=ref.size, positions=positions,
                          borrowed_pages=borrowed, direct=cursors[1].direct_gqa,
                          order=["default", "opt_in"],
                          median_us=list(map(median, trials)), us=trials), separators=(",", ":")),
          flush=True)


if __name__ == "__main__":
    mx.set_cache_limit(128 << 20)
    cases = [("edge", [4096]*4, 0), ("one", [8192], 0), ("four", [8192]*4, 0),
             ("eight", [8192]*8, 0), ("long", [32768]*4, 0), ("wide", [16384]*4, 0),
             ("ragged", [4096, 6127, 8192, 12288], 0),
             ("mixed", [127, 4095, 4096, 8193], 0), ("prefix", [8192, 8195, 8255, 8256], 128)]
    reverse = int("--reverse" in sys.argv)
    jobs = list(enumerate(cases))
    for i, args in (reversed(jobs) if reverse else jobs):
        case(*args, 1400+i+100*reverse, reverse)
