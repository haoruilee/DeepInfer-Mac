"""Hot shared-document attention replay. Run with PYTHONPATH=. from the repo root."""

import argparse
import itertools
import json
import os
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from deepinfer_mac.paged_attention import PAGE, PageCursor, find_cascade_groups

FLAG = "DEEPINFER_CASCADE_BF16_2X2"


def prepare(rows, pages, borrowed, layers):
    """Each layer has separate BF16 K and V inputs. No checkpoint or slot writes."""
    shared = [-2 - i for i in range(pages)] if borrowed else list(range(pages))
    offset = 0 if borrowed else pages
    blocks = [shared + [offset + i] for i in range(rows)]
    pos = pages * PAGE + np.resize([10, 17, 24, 31], rows) - 1
    groups = find_cascade_groups(blocks, pos)
    assert len(groups) == 1 and groups[0]["shared_len"] == pages
    table = mx.array(blocks, dtype=mx.int32)
    routes = {}
    for name, flag in (("old", "0"), ("tile", "1"), ("pa", "0")):
        with patch.dict(os.environ, {FLAG: flag}):
            cur = PageCursor(pos, table, cascade_groups=groups if name != "pa" else None)
            mx.eval(cur.offsets, cur.writes)
            routes[name] = cur._attend_cascade if name != "pa" else cur._attend_single_rows
    data = []

    def rand(*shape):
        return mx.random.normal(shape).astype(mx.bfloat16)

    for _ in range(layers):
        keys, values = (rand((offset + rows) * PAGE, 4, 128) for _ in range(2))
        prefix = [rand(1, 4, pages * PAGE, 128) for _ in range(2)] if borrowed else None
        q = rand(rows, 32, 1, 128)
        mx.eval(q, keys, values, prefix or [])
        data.append((q, keys, values, prefix))
    return routes, data


def measure(rows, pages, borrowed, layers=12):
    routes, inputs = prepare(rows, pages, borrowed, layers)

    def run(name):
        op = routes[name]
        t = perf_counter_ns()
        outputs = [op(*args) for args in inputs]
        mx.eval(outputs)
        ns = perf_counter_ns() - t
        return ns, outputs

    # Compile all three before comparison. The PA reduction order differs.
    buffers = {name: run(name)[1] for name in routes}
    max_pa_diff = 0.0
    for a, b, c in zip(buffers["old"], buffers["tile"], buffers["pa"], strict=True):
        assert a.shape == b.shape == c.shape == (rows, 32, 1, 128)
        assert a.dtype == b.dtype == c.dtype == mx.bfloat16
        np.testing.assert_array_equal(np.asarray(a.view(mx.uint16)), np.asarray(b.view(mx.uint16)))
        diff = float(mx.max(mx.abs(a.astype(mx.float32) - c.astype(mx.float32))).item())
        assert np.isfinite(diff) and diff < 0.01
        max_pa_diff = max(max_pa_diff, diff)

    times = []
    for order in itertools.permutations(routes):
        for sequence in (order, order[::-1]):
            times.append({name: run(name)[0] for name in sequence})
    mid = {name: median(r[name] for r in times) / (1000 * layers) for name in routes}
    return dict(mlx=mx.__version__, rows=rows, pages=pages, borrowed=borrowed, layers=layers,
                compared=rows * 32 * 128 * layers, max_pa_diff=max_pa_diff,
                us_per_layer=mid, samples_ns=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    mx.random.seed(380)
    if args.smoke:
        print(json.dumps(measure(3, 8, False, 2)))
        print(json.dumps(measure(5, 9, True, 2)))
    else:
        for rows, pages, borrowed in [
            (2, 16, False), (3, 64, False), (4, 96, False), (5, 128, True),
            (4, 420, True), (8, 420, True), (4, 857, True), (8, 857, True),
            (16, 420, True), (32, 420, True),
        ]:
            print(json.dumps(measure(rows, pages, borrowed)), flush=True)
