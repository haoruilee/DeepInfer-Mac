"""Score independent streaming order lookups. Default workload: three queries per client."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import requests


def order(i, task):
    # Distinct tables and questions, one answer each. No shared system document.
    size = 6 + 3 * (i % 4)
    target = (7 * i + 2) % size
    values = [100 + (113 * i + 37 * j) % 900 for j in range(size)]
    table = "\n".join(f"order {1000 + i * 100 + j}: {v} units" for j, v in enumerate(values))
    order = 1000 + i * 100 + target
    prompt = f"Packing list {i}:\n{table}\nHow many units for order {order}? Reply with the number only."
    answer = values[target]
    if task in ("reconcile", "reconcile_digits"):
        changes = [(target, -17 - i % 41), ((target + 1) % size, 52),
                   (target, 5 + i % 11), ((target + 3) % size, -19)]
        updates = "\n".join(f"order {1000 + i * 100 + j}: {delta:+d}" for j, delta in changes)
        prompt = (f"Packing list {i}:\n{table}\nSigned adjustments in units:\n{updates}\n"
                  f"After all adjustments, how many units for order {order}? Reply with the number only.")
        if task == "reconcile_digits":
            prompt += " Output just the final integer. No equation, arithmetic steps, units or punctuation."
        answer += sum(delta for j, delta in changes if j == target)
    return prompt, str(answer)


def query(base, i, task, model, thinking, max_tokens):
    prompt, expected = order(i, task)
    payload = {"model": model, "temperature": 0, "max_tokens": max_tokens, "stream": True,
               **thinking, "messages": [{"role": "user", "content": prompt}]}
    finish_reason = None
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
                finish_reason = choice.get("finish_reason") or finish_reason
                content = choice["delta"].get("content")
                if content:
                    if ttft is None:
                        ttft = perf_counter() - start
                    parts.append(content)
        else:
            raise RuntimeError(f"request {i} ended without [DONE]")
    answer = "".join(parts).strip()
    return dict(id=i, replica=resp.headers.get("x-deepinfer-replica"), expected=expected,
                answer=answer, finish_reason=finish_reason, correct=answer == expected,
                first_text_s=ttft, total_s=perf_counter() - start)


def benchmark(base, clients=4, *, requests_count=None, start_id=0, task="lookup",
              model="deepseek-flash", backend="deepinfer", max_tokens=8):
    thinking = {"think": False} if backend == "ds4" else {"thinking": {"type": "disabled"}}
    count = 3 * clients if requests_count is None else requests_count
    if count < 1 or start_id < 0:
        raise ValueError("need a positive request count and nonnegative start ID")

    def stats():
        if backend != "deepinfer":
            return None
        r = requests.get(base + "/stats", timeout=10)
        r.raise_for_status()
        data = r.json()
        if "replicas" in data and data["online"] != len(data["replicas"]):
            raise RuntimeError("incomplete gateway counters: a replica is unreachable")
        return data["scheduler"]

    before = stats()
    start = perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        rows = list(pool.map(lambda i: query(base, i, task, model, thinking, max_tokens),
                             range(start_id, start_id + count)))
    seconds = perf_counter() - start
    after = stats()
    correct = sum(r["correct"] for r in rows)
    visible = [r["first_text_s"] for r in rows if r["first_text_s"] is not None]
    return dict(task=task, max_tokens=max_tokens, model=model, backend=backend, clients=clients,
                seconds=seconds, correct=correct, correct_per_hour=3600 * correct / seconds,
                empty=len(rows) - len(visible),
                median_first_text_s=float(np.median(visible)) if visible else None,
                p95_total_s=float(np.percentile([r["total_s"] for r in rows], 95)),
                expert_bytes=after["store_bytes"] - before["store_bytes"] if after else None,
                before=before, after=after, requests=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, help="fixed workload size across concurrency levels")
    parser.add_argument("--start-id", type=int, default=0, help="first packing list ID")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--task", choices=["lookup", "reconcile", "reconcile_digits"], default="lookup")
    parser.add_argument("--backend", choices=["deepinfer", "ds4"], default="deepinfer")
    parser.add_argument("--model", default="deepseek-flash", help="model name accepted by the server")
    args = parser.parse_args()
    result = benchmark(f"http://127.0.0.1:{args.port}", args.clients,
                       requests_count=args.requests, start_id=args.start_id, task=args.task,
                       backend=args.backend, model=args.model, max_tokens=args.max_tokens)
    args.output.write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k not in ("requests", "before", "after")})
