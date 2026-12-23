"""Alternate standalone Q8 prefill calls on the same cached, synthetic paged history.

Run from the repo root: PYTHONPATH=. python experiments/qwen_q8_join_ab.py
Measures one attention layer, excluding cache construction, JIT warm-up and correctness checks.
"""

import argparse
import json
import os
from statistics import median
from time import perf_counter_ns

import mlx.core as mx

from deepinfer_mac.paged_attention import PagedQ8PrefixKV
from deepinfer_mac.qwen_quantized_kv import direct_read_q8_prefill


def tensor(tokens, heads):
    return mx.random.normal((1, tokens, heads, 128)).astype(mx.bfloat16).transpose(0, 2, 1, 3)


def measure(length, chunk, reps, seed):
    mx.random.seed(seed)
    with PagedQ8PrefixKV(128) as cache:
        for start in range(0, length, 4096):
            size = min(4096, length - start)
            cache.append_bf16_layer(0, tensor(size, 4), tensor(size, 4), eval_new=True)
            cache.commit(start + size)
        slabs = cache.q8_slab_chunks(0)
        q, k, v = tensor(chunk, 32), tensor(chunk, 4), tensor(chunk, 4)
        mx.eval(q, k, v, slabs)

        def call(enabled):
            os.environ["DEEPINFER_Q8_JOIN"] = str(enabled)
            active = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            out = direct_read_q8_prefill(q, k, v, slabs)
            mx.eval(out)
            ms = (perf_counter_ns() - start) / 1e6
            return out, ms, mx.get_peak_memory() - active

        reference = call(0)[0].view(mx.uint16)
        mx.eval(reference)
        call(1)
        trials = []
        for rep in range(reps):
            for enabled in ((0, 1) if rep % 2 == 0 else (1, 0)):
                out, ms, peak = call(enabled)
                mismatches = mx.sum(out.view(mx.uint16) != reference).item()
                trials.append(dict(rep=rep, join=enabled, ms=ms, peak_delta_bytes=peak,
                                   bit_mismatches=mismatches))
                del out
        summary = {}
        for enabled, name in enumerate(("baseline", "join")):
            arm = [t for t in trials if t["join"] == enabled]
            summary[name] = dict(median_ms=median(t["ms"] for t in arm),
                                 max_peak_delta_bytes=max(t["peak_delta_bytes"] for t in arm))
        print(json.dumps(dict(history=length, chunk=chunk, slabs=len(slabs), seed=seed,
                              mlx=mx.__version__, summary=summary, trials=trials)), flush=True)
        if any(t["bit_mismatches"] for t in trials):
            raise RuntimeError("BF16 output mismatch; see the emitted trials")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[6140, 26909, 54909])
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=606)
    args = parser.parse_args()
    if args.reps <= 0 or args.chunk <= 0 or not all(0 < n <= 65536 for n in args.lengths):
        parser.error("Use positive reps and chunk, and 1..65536 history tokens (up to 16 slabs).")
    mx.set_cache_limit(256 << 20)
    for length in args.lengths:
        measure(length, args.chunk, args.reps, args.seed)
