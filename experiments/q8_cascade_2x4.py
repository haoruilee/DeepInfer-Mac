"""Compare ordinary PA, stock Cascade and opt-in Q8 Cascade on synthetic Qwen inputs.

Run from the repository root with PYTHONPATH=.:scripts python experiments/q8_cascade_2x4.py
The output is JSONL. Each row contains all measured wall times in nanoseconds.
"""
import argparse
from itertools import permutations
import json
import os
import random
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx

from deepinfer_mac.paged_attention import PagedWave, QuantizedPrefixKV
from deepinfer_mac.qwen_quantized_kv import quantize_pair
from scripts.qwen_slab_engine import SeqKV

FLAG = "DEEPINFER_CASCADE_Q8_2X4"


def draw(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def batch(prefix_tokens, rows, layers):
    model = SimpleNamespace(lo=0, hi=layers, a=SimpleNamespace(n_kv_heads=4, head_dim=128))
    qk, qv = {}, {}
    for i in range(layers):
        qk[i], qv[i] = quantize_pair(draw(1, 4, prefix_tokens, 128), draw(1, 4, prefix_tokens, 128))
        mx.eval(qk[i], qv[i])
    prefix = QuantizedPrefixKV(prefix_tokens, qk, qv, 128)
    requests = []
    for row in range(rows):
        size = 11 + row
        keys = {i: draw(1, 4, size, 128) for i in range(layers)}
        values = {i: draw(1, 4, size, 128) for i in range(layers)}
        kv = SeqKV(prefix_tokens + size, keys, values, base=prefix)
        tokens = [1] * prefix_tokens + [100 + row] * size
        requests.append(SimpleNamespace(position=len(tokens), kv=kv, prompt_tokens=tokens))
    wave = PagedWave(model, kv_bits=8)
    wave.bind(requests)
    return wave


def run(tokens, rows, layers, cycles, seed):
    mx.random.seed(seed)
    rng = random.Random(seed)
    wave = batch(tokens, rows, layers)
    prefix = [wave.prefix.q8_layer(i) if wave.prefix is not None else None for i in wave.layers]
    times = {name: [] for name in ("pa", "stock", "select")}
    orders = list(permutations(times))
    differences = {name: 0 for name in ("pa", "select")}
    for cycle in range(cycles + 1):
        rng.shuffle(orders)
        for order in orders:
            inputs = [(draw(rows, 32, 1, 128), draw(rows, 4, 1, 128), draw(rows, 4, 1, 128))
                      for _ in wave.layers]
            # Reserve any new page once. Each arm times a fresh cursor over the
            # same table, identical writes, and one sync for all attention layers.
            wave.cascade = False
            _ = wave.pos
            mx.eval(wave.table, list(wave.k_cache.values()), list(wave.v_cache.values()), inputs)
            outputs = {}
            for name in order:
                os.environ[FLAG] = "1" if name == "select" else "0"
                wave.cascade = name != "pa"
                wave._cursor = None
                start = perf_counter_ns()
                cursor = wave.pos
                out = [cursor.attend(*inputs[i], wave.k_cache[i], wave.v_cache[i], prefix[i])
                       for i in wave.layers]
                mx.eval(out)
                elapsed = perf_counter_ns() - start
                assert len(cursor.cascade_groups) == int(wave.cascade)
                assert cursor.cascade_q8_2x4 == (name == "select")
                if cycle:
                    times[name].append(elapsed)
                outputs[name] = mx.stack(out).view(mx.uint16)
            for name in differences:
                differences[name] += int(mx.sum(outputs[name] != outputs["stock"]).item())
            assert differences["select"] == 0, (tokens, rows, differences)
            wave.advance()
    return dict(prefix=tokens, rows=rows, layers=layers, seed=seed, borrowed=wave.borrowed,
                median_ms={k: round(median(v) / 1e6, 4) for k, v in times.items()},
                different_bf16_words_including_warmup=differences, times_ns=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--cycles", type=int, default=6, help="Each cycle includes all 6 orders.")
    parser.add_argument("--rows", type=int, nargs="+", default=[4, 3, 8, 2])
    parser.add_argument("--tokens", type=int, nargs="+", default=[6140, 12376, 26912, 54909])
    parser.add_argument("--seed", type=int, default=7331)
    args = parser.parse_args()
    mx.set_cache_limit(96 << 20)
    for width in args.rows:
        for length in args.tokens:
            print(json.dumps(run(length, width, args.layers, args.cycles, args.seed)), flush=True)


if __name__ == "__main__":
    main()
