"""Compare a single paged Q8 decode layer on scattered synthetic pages.

PYTHONPATH=. python experiments/qwen_paged_q8_pairs_ab.py --rows 4 --tokens 8193
"""
import argparse
import json
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from deepinfer_mac.paged_attention import PAGE, PageCursor
from deepinfer_mac.qwen_quantized_kv import quantize_pair


def measure(rows, tokens, prefix_pages, simds, seed, rounds, repeats):
    mx.random.seed(seed)
    heads, kv, dim = 32, 4, 128

    def rand(*shape):
        return mx.random.normal(shape).astype(mx.bfloat16)

    def packed(length):
        return quantize_pair(*(rand(1, kv, length, dim) for _ in range(2)))

    # Every row writes its final token into a private page.
    private = (tokens + PAGE - 1) // PAGE - prefix_pages
    if min(private, tokens, rows, rounds, repeats) < 1 or prefix_pages < 0:
        raise ValueError("Use positive sizes and leave the final page private")
    ids = np.random.default_rng(seed).permutation(rows * private).reshape(rows, private)
    prefix = None
    if prefix_pages:
        shared = np.tile(-2 - np.arange(prefix_pages), (rows, 1))
        ids = np.concatenate([shared, ids], axis=1)
        prefix = packed(prefix_pages * PAGE)
        mx.eval(*prefix)

    chunks = []
    remaining = rows * private * PAGE
    while remaining:
        count = min(16384, remaining)
        chunk = [mx.contiguous(x[0].transpose(1, 0, 2)) for x in packed(count)]
        mx.eval(*chunk)
        chunks.append(chunk)
        remaining -= count
    keys, values = (mx.concatenate(parts, axis=0) for parts in zip(*chunks))
    q = rand(rows, heads, 1, dim)
    k, v = (rand(rows, kv, 1, dim) for _ in range(2))
    cursor = PageCursor([tokens - 1] * rows, mx.array(ids, mx.int32), simds_override=simds)
    mx.eval(keys, values, q, k, v, cursor.writes)
    del chunks, chunk

    # Each call writes the same K/V into the same slots. Include the quantization,
    # scatter, attention, partition merge and synchronization in both timings.
    def run():
        out = cursor.attend(q, k, v, keys, values, prefix)
        mx.eval(out)
        return out

    outputs = []
    for mode in (False, True):
        cursor.q8_pair_reads = mode
        for _ in range(8):
            run()
        outputs.append(run().view(mx.uint16))
    if not mx.array_equal(*outputs).item():
        raise AssertionError("BF16 output bits differ")

    samples = {False: [], True: []}
    for r in range(rounds):
        for paired in (False, True, True, False) if r % 2 == 0 else (True, False, False, True):
            cursor.q8_pair_reads = paired
            start = perf_counter_ns()
            for _ in range(repeats):
                run()
            samples[paired].append((perf_counter_ns() - start) / (1000 * repeats))

    base, paired = (median(samples[key]) for key in (False, True))
    return dict(mlx=mx.__version__, output_bits_equal=True, baseline_us=base, paired_us=paired,
                latency_drop_pct=100 * (1 - paired / base), baseline_samples_us=samples[False],
                paired_samples_us=samples[True])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=8193)
    parser.add_argument("--prefix-pages", type=int, default=0)
    parser.add_argument("--simds", type=int, default=4, choices=(4, 8))
    parser.add_argument("--seed", type=int, default=458)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=8)
    args = vars(parser.parse_args())
    print(json.dumps(dict(args, **measure(**args))))
