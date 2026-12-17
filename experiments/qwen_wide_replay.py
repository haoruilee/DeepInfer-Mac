"""Replay a fixed 16-request decode burst at two microbatch widths."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import mlx.core as mx

from deepinfer_mac.qwen_server import Backend, Chat, RollingBatch, Row

TOPICS = ("binary trees", "ocean tides", "photosynthesis", "inflation", "volcanoes",
          "prime numbers", "solar panels", "musical harmony", "orbital mechanics",
          "enzyme catalysis", "thermal insulation", "cellular automata", "key signatures",
          "labor markets", "tidal locks", "neural networks")


def replay(root, width, count, cache):
    mx.set_cache_limit(128 << 20)
    backend = Backend(root, cache, 0, None)
    emit = Row.emit
    requests = [Chat(messages=[dict(role="user", content=f"Explain {topic} in five detailed paragraphs.")],
                     max_tokens=count) for topic in TOPICS]
    tokens, first = [[] for _ in requests], [None for _ in requests]

    def record(self, row, token, b, events):
        if not tokens[row]:
            first[row] = perf_counter() - start
        tokens[row].append(token)
        return emit(self, row, token, b, events)

    try:
        list(backend.generate(Chat(messages=[dict(role="user", content="Hello")], max_tokens=2)))
        stats = backend.model.store.stats
        before = stats.copy()
        mx.reset_peak_memory()
        Row.emit = record
        start = perf_counter()
        steps = []
        for lo in range(0, len(requests), width):
            batch = RollingBatch(backend, expert_affinity=True)
            began = perf_counter()
            admitted = list(enumerate(requests[lo:lo + width], lo))
            try:
                turns = 0
                while admitted or batch.prefills or batch.rows:
                    batch.advance(admitted, [])
                    admitted = []
                    turns += 1
                    if not turns % 16:
                        print(f"width {width} wave {lo} step {turns} at {perf_counter() - start:.1f}s",
                              file=sys.stderr, flush=True)
            finally:
                batch.close()
            steps.append(perf_counter() - began)
        elapsed = perf_counter() - start
        total = sum(map(len, tokens))
        print(json.dumps(dict(width=width, cache_gib=cache, generated=total, elapsed=elapsed,
                              tok_s=total / elapsed, first_tokens_s=first, waves_s=steps, ids=tokens,
                              peak_mlx_bytes=mx.get_peak_memory(),
                              counters={k: v - before[k] for k, v in stats.items()})), flush=True)
    finally:
        Row.emit = emit
        backend.model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--width", type=int, choices=(8, 16), required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--cache-gb", type=float, default=0.5)
    a = p.parse_args()
    replay(a.model.expanduser(), a.width, a.tokens, a.cache_gb)
