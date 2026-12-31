"""Interleaved PromptPages.store and tiny resident Backend.generate replay.

From the checkout root, extract the trusted baseline into an empty scratch dir:
  scratch=$(mktemp -d)
  git show 13205ab5:deepinfer_mac/qwen_pages.py > "$scratch/original_pages.py"
  PYTHONPATH=.:scripts:tests:"$scratch" python experiments/qwen_prompt_pages_ab.py
"""
import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import mlx.core as mx
from original_pages import PromptPages as Baseline
from test_qwen_online import tokenized_slab

from deepinfer_mac import qwen_server as server
from deepinfer_mac.paged_attention import QuantizedPrefixKV
from deepinfer_mac.qwen_pages import PromptPages


ARMS = {"A": Baseline, "B": PromptPages}


def compare(name, run, reps):
    rows = []
    expected = None
    for rep in range(-2, reps):
        for arm in ("AB" if rep % 2 == 0 else "BA"):
            metrics, result = run(ARMS[arm])
            if expected is None:
                expected = result
            assert result == expected, (name, arm, result, expected)
            if rep >= 0:
                rows.append(dict(rep=rep, arm=arm, **metrics))
    summary = {a: {k: median(r[k] for r in rows if r["arm"] == a) for k in metrics}
               for a in ARMS}
    print(json.dumps(dict(case=name, result=expected, medians=summary, trials=rows)), flush=True)


def make_kv(n, bits):
    def field():
        return {i: mx.random.normal((1, 4, n, 128), dtype=mx.bfloat16) for i in range(48)}

    kv = server.qwen.SeqKV(n, field(), field())
    mx.eval(kv.k, kv.v)
    if bits == 8:
        return QuantizedPrefixKV.from_seq_kv(kv, range(48), 128, reclaim=True)
    return kv


def stores(n, bits, prefixes, reps):
    tokens = list(range(n))
    kv = make_kv(n, bits)

    def run(cls):
        cache = cls()
        if prefix:
            cache.store(None, tokens[:prefix], kv, 7 if prefix == n else None)
        mx.synchronize()
        active = mx.get_active_memory()
        mx.reset_peak_memory()
        start = perf_counter_ns()
        ids = cache.store(None, tokens, kv, 7)
        mx.synchronize()
        elapsed = perf_counter_ns() - start
        # A no-allocation hit can leave the reset peak counter at zero.
        extra = max(active, mx.get_peak_memory()) - active
        hit = cache.lookup_complete(None, tokens)
        return dict(store_ns=elapsed, extra_bytes=extra), (ids, cache.used, hit and hit[0])

    for prefix in prefixes:
        compare(f"store/{bits}/{n}/prefix{prefix}", run, reps)


def generate(root, reps, bits):
    backend = server.Backend(root, 0.01, 0, None, paged=(bits == 8), kv_bits=bits,
                             q8_prefill_mode="paged_write" if bits == 8 else None)
    assert backend.resident

    def run(cls):
        server.PromptPages = cls
        backend.session = None
        backend.pages = cls()
        mx.synchronize()
        start = perf_counter_ns()
        stream = backend.generate(chat)
        event = next(stream)
        first = perf_counter_ns()
        events = [event, *stream]
        mx.synchronize()
        stop = perf_counter_ns()
        assert backend.reused == 0 and event[0]
        token = backend.session.first_token
        # Only the contiguous backend caches exact terminal tokens.
        if not backend.paged:
            backend.session = None
            replay = list(backend.generate(chat))
            assert replay == events and backend.reused == n
        return dict(first_ns=first - start, total_ns=stop - start), (token, events, backend.pages.used)

    try:
        for size in (128, 1024, 2048):
            chat = server.Chat(messages=[dict(role="user", content="29 " * size)], max_tokens=3)
            n = len(backend.encode(chat)[1])
            compare(f"resident/{bits}/{n}", run, reps)
    finally:
        server.PromptPages = PromptPages
        backend.model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=16)
    args = parser.parse_args()
    if args.reps < 2 or args.reps % 2:
        parser.error("use an even number of repetitions >= 2")
    mx.random.seed(42)
    for bits in (16, 8):
        for n, prefixes in [(64, [0]), (1024, [0]), (2051, [0, 1024, 2051]), (4096, [0])]:
            stores(n, bits, prefixes, args.reps)
            mx.clear_cache()
    with TemporaryDirectory() as tmp:
        with redirect_stdout(sys.stderr):
            root = tokenized_slab.__wrapped__(Path(tmp))
        for bits in (16, 8):
            generate(root, args.reps, bits)
