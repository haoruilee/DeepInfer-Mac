"""Score independent streaming order lookups. Each client contributes three queries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import requests


def query(base, i):
    # Distinct tables and questions, one answer each. No shared system document.
    size = 6 + 3 * (i % 4)
    target = (7 * i + 2) % size
    values = [100 + (113 * i + 37 * j) % 900 for j in range(size)]
    table = "\n".join(f"order {1000 + i * 100 + j}: {v} units" for j, v in enumerate(values))
    order = 1000 + i * 100 + target
    prompt = f"Packing list {i}:\n{table}\nHow many units for order {order}? Reply with the number only."
    payload = {"model": "deepseek-flash", "temperature": 0, "max_tokens": 8, "stream": True,
               "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": prompt}]}
    parts = []
    ttft = None
    start = perf_counter()
    with requests.post(base + "/v1/chat/completions", json=payload, stream=True, timeout=(5, 1800)) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(chunk_size=1):
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                break
            for choice in json.loads(line[6:])["choices"]:
                content = choice["delta"].get("content")
                if content:
                    if ttft is None:
                        ttft = perf_counter() - start
                    parts.append(content)
        else:
            raise RuntimeError(f"request {i} ended without [DONE]")
    answer = "".join(parts).strip()
    return dict(id=i, replica=resp.headers.get("x-deepinfer-replica"), expected=str(values[target]), answer=answer, correct=answer == str(values[target]),
                first_text_s=ttft, total_s=perf_counter() - start)


def benchmark(base, clients=4):
    def stats():
        r = requests.get(base + "/stats", timeout=10)
        r.raise_for_status()
        data = r.json()
        if "replicas" in data and data["online"] != len(data["replicas"]):
            raise RuntimeError("incomplete gateway counters: a replica is unreachable")
        return data["scheduler"]

    before = stats()
    start = perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        rows = list(pool.map(lambda i: query(base, i), range(3 * clients)))
    seconds = perf_counter() - start
    after = stats()
    correct = sum(r["correct"] for r in rows)
    visible = [r["first_text_s"] for r in rows if r["first_text_s"] is not None]
    return dict(seconds=seconds, correct=correct, correct_per_hour=3600 * correct / seconds,
                empty=len(rows) - len(visible),
                median_first_text_s=float(np.median(visible)) if visible else None,
                p95_total_s=float(np.percentile([r["total_s"] for r in rows], 95)),
                expert_bytes=after["store_bytes"] - before["store_bytes"],
                before=before, after=after, requests=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    result = benchmark(f"http://127.0.0.1:{args.port}", args.clients)
    args.output.write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k not in ("requests", "before", "after")})
