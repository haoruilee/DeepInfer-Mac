"""Compare split and mixed expert sweeps on a staggered real-model workload.

Both arms use identical admission cycles, attention/KV paths, head batching
and token limits. The split control changes only the mixed layer traversal.
Run: PYTHONPATH=. python experiments/qwen_mixed_sweep_ab.py SLAB
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx

from deepinfer_mac.qwen_server import Backend, Chat, RollingBatch, Row, qwen


CASES = [
    ("Copy only the following numbers: 11 12 13 14 15 16", 5, "11 12 13"),
    ("Copy only the following numbers: 21 22 23 24 25 26", 6, "21 22 23"),
    ("Copy only the following numbers: 31 32 33 34 35 36", 5, "31 32 33"),
    ("What is the chemical symbol for gold? Return only the answer.", 5, "Au"),
    ("What is the capital of Japan? Return only the answer.", 5, "Tokyo"),
]


WIDE = [
    ("Copy only the following numbers: " + " ".join(str(j) for j in range(i, i + 6)),
     7 + i % 3, f"{i} {i + 1} {i + 2}")
    for i in range(11, 91, 10)
] + CASES[-2:]


def split(model, h, lens, histories, wave, decode, *, group_fresh=False):
    h, caches, sigs = qwen.prefill_stage_batch(
        model, h, lens, histories=histories, group_fresh=group_fresh)
    hd = qwen.step_stage_wave(model, wave, decode)
    return h, caches, sigs, hd


def replay(backend, sweep, cases, initial):
    store = backend.model.store
    store.clear_cache()
    before = store.stats.copy()
    mixed_before = backend.mixed_steps
    batch = RollingBatch(backend)
    chats = [Chat(messages=[dict(role="user", content=prompt)], max_tokens=limit)
             for prompt, limit, _ in cases]
    ids = [[] for _ in chats]
    text = ["" for _ in chats]
    complete = [0.0 for _ in chats]
    cycle = 0
    mixed_times, mixed_bytes = [], []
    emit = Row.emit

    def record(state, row, token, backend, events):
        ids[row].append(token)
        return emit(state, row, token, backend, events)

    mx.reset_peak_memory()
    start = perf_counter()
    try:
        with patch.object(qwen, "mixed_prefill_decode_stage", sweep), patch.object(Row, "emit", record):
            while cycle == 0 or batch.rows or batch.prefills:
                pending = list(enumerate(chats[:initial])) if cycle == 0 else (
                    list(enumerate(chats[initial:], start=initial)) if cycle == 1 else [])
                count, traffic, then = backend.mixed_steps, store.stats["bytes"], perf_counter()
                events = batch.advance(pending, [])
                if backend.mixed_steps > count:
                    mixed_times.append(perf_counter() - then)
                    mixed_bytes.append(store.stats["bytes"] - traffic)
                for row, piece, done in events:
                    text[row] += piece
                    if done:
                        complete[row] = perf_counter() - start
                cycle += 1
    finally:
        batch.close()
    elapsed = perf_counter() - start
    return dict(seconds=elapsed, bytes=store.stats["bytes"] - before["bytes"],
                wait_s=store.stats["wait_s"] - before["wait_s"], mixed_steps=backend.mixed_steps - mixed_before,
                mixed_seconds=mixed_times, mixed_bytes=mixed_bytes, tokens=ids, texts=text,
                completed_seconds=complete, peak_mlx_bytes=mx.get_peak_memory(),
                correct=[reply.strip().startswith(answer) for reply, (_, _, answer) in zip(text, cases, strict=True)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slab", type=Path)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--latency-budget-ms", type=float, default=None,
                        help="Enable mixed-length prefill/decode latency budget (#25)")
    opts = parser.parse_args()
    cases, initial = (WIDE, 8) if opts.wide else (CASES, 3)
    mx.set_cache_limit(128 << 20)
    backend = Backend(opts.slab.expanduser(), 0.5, 0, None,
                      prefill_chunk=512 if opts.wide else None,
                      latency_budget_ms=opts.latency_budget_ms)
    mixed = qwen.mixed_prefill_decode_stage
    try:
        warm = Chat(messages=[dict(role="user", content="Hello!")], max_tokens=2)
        list(backend.generate(warm))
        print(json.dumps(dict(kind="environment", mlx=version("mlx"), device=mx.device_info(),
                              model="Qwen3-30B-A3B", cache_gib=0.5, layers=len(backend.model.layers),
                              cases=cases, admission_cycles=[0] * initial + [1] * (len(cases) - initial))), flush=True)
        runs = {"split": [], "mixed": []}
        for name, sweep in (("split", split), ("mixed", mixed), ("mixed", mixed), ("split", split)):
            result = replay(backend, sweep, cases, initial)
            runs[name].append(result)
            print(json.dumps(dict(kind="run", arm=name, **result)), flush=True)
        same = all(r["tokens"] == runs["split"][0]["tokens"] for series in runs.values() for r in series)
        print(json.dumps(dict(kind="summary", exact_tokens=same,
                              speedup=mean(r["seconds"] for r in runs["split"])/mean(r["seconds"] for r in runs["mixed"]),
                              mixed_speedup=mean(sum(r["mixed_seconds"]) for r in runs["split"])/mean(
                                  sum(r["mixed_seconds"]) for r in runs["mixed"]),
                              byte_ratio=mean(r["bytes"] for r in runs["split"])/mean(r["bytes"] for r in runs["mixed"]),
                              mixed_byte_ratio=mean(sum(r["mixed_bytes"]) for r in runs["split"])/mean(
                                  sum(r["mixed_bytes"]) for r in runs["mixed"]))), flush=True)
    finally:
        backend.model.close()


if __name__ == "__main__":
    main()
