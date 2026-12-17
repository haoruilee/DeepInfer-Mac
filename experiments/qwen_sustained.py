"""Measure streamed Qwen prefill and sustained decode separately, with committed token IDs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from deepinfer_mac.qwen_server import Backend, Chat, RollingBatch


TOPICS = ("binary trees", "ocean tides", "photosynthesis", "inflation",
          "volcanoes", "prime numbers", "solar panels", "musical harmony")


def replay(root, count):
    backend = Backend(root, 0.5, 0, None)
    batch = RollingBatch(backend, expert_affinity=True)
    stats = backend.model.store.stats
    try:
        list(backend.generate(Chat(messages=[dict(role="user", content="Hello")], max_tokens=2)))
        requests = [(i, Chat(messages=[dict(role="user", content=f"Explain {topic} in five detailed paragraphs.")],
                             max_tokens=count)) for i, topic in enumerate(TOPICS)]
        before = stats.copy()
        start = perf_counter()
        batch.advance(requests, [])
        first = perf_counter()
        initial = stats.copy()
        if batch.prefills or len(batch.rows) != len(requests):
            raise ValueError("expected a single joint prefill and a full decode wave")
        ids = [[batch.rows[i].token] for i, _ in requests]
        while batch.rows:
            active = batch.rows.copy()
            batch.advance([], [])
            for i, row in active.items():
                ids[i].append(row.token)
        seconds = perf_counter() - first
        generated = sum(len(row) - 1 for row in ids)
        print(json.dumps(dict(prefill_s=first-start, prefill_bytes=initial["bytes"]-before["bytes"],
                              decode_s=seconds, decode_tokens=generated, tok_s=generated/seconds,
                              decode_bytes=stats["bytes"]-initial["bytes"],
                              decode_wait_s=stats["wait_s"]-initial["wait_s"], ids=ids)))
    finally:
        batch.close()
        backend.model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    replay(args.model.expanduser(), args.tokens)
