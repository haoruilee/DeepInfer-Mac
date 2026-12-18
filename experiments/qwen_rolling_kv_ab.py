"""Real-weight KV admission/compaction comparison on Qwen3-30B layers 0–3.

Construct a 4,096-token KV prefix with the real model, then replay identical
staggered admissions, departures, replacements and teacher-forced decode.
The control uses the pre-existing contiguous-wave allocation policy.
"""
import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.qwen_server import RollingBatch, qwen as q


SCHEDULE = [
    {0: (4094, 4096), 1: (3500, 4096), 2: (2048, 128), 3: (512, 128)},
    {3: None},
    {3: (384, 128)},
    {1: None},
    {1: (128, 128)},
    {0: None},
    {0: (1024, 128)},
    {2: (512, 128)},
    {3: None},
    {3: (4096, 4096)},
    {0: None, 1: None},
    {0: (256, 128), 1: (512, 128)},
]


class SplitArena(RollingBatch):
    """Contiguous-wave control from d8d7664; charge committed survivor copies."""

    def __init__(self, backend):
        super().__init__(backend)
        self.copy_bytes = 0

    def bind_contiguous(self, model):
        if self.wave is not None:
            fits = set(self.order) == self.rows.keys() and all(
                s.position + s.remaining <= self.wave.max_cap for s in self.rows.values())
            if not fits:
                for index, row in enumerate(self.order):
                    if row not in self.rows or self.rows[row].kv is not None:
                        continue
                    state = self.rows[row]
                    n = state.position
                    state.kv = q.SeqKV(n, *(
                        {i: x[index:index+1, :, :n, :] for i, x in cache.items()}
                        for cache in (self.wave.k_cache, self.wave.v_cache)))
                    self.copy_bytes += n * (model.hi - model.lo) * model.a.n_kv_heads * model.a.head_dim * 4
                self.wave = None
        if self.wave is None:
            self.order = list(self.rows)
            caches = [state.kv for state in self.rows.values()]
            self.wave = q.WaveKVState(model.a, caches, [1] * len(caches), model.lo, model.hi,
                                      max_new=max(s.remaining for s in self.rows.values()),
                                      ragged=len({kv.length for kv in caches}) > 1)
        else:
            self.wave.ragged = True
            self.wave.pos = np.array([self.rows[r].position for r in self.order], dtype=np.int32)
            for i, row in enumerate(self.order):
                if self.rows[row].kv is not None:
                    self.wave.swap_slot(i, 1, self.rows[row].kv, model.a)


def replay(model, slots, prefix, tokens, rolling):
    batch = (RollingBatch if rolling else SplitArena)(SimpleNamespace(model=model, kv_bits=16))
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    active = mx.get_active_memory()
    bind_s, decode_s, capacities, hidden, kv_samples = [], [], [], [], []
    peak_arena = 0
    for step, changes in enumerate(SCHEDULE):
        for row, config in changes.items():
            if config is None:
                batch.rows.pop(row)
            else:
                length, remaining = config
                batch.rows[row] = SimpleNamespace(position=length, remaining=remaining, kv=prefix.prefix(length))
        start = perf_counter()
        batch.bind_contiguous(model)
        bind_s.append(perf_counter() - start)
        for row in batch.order:
            batch.rows[row].kv = None
        inputs = model.embed([tokens[(step * 4 + row) % len(tokens)] for row in batch.order])
        start = perf_counter()
        h = q.step_stage_wave(model, batch.wave, inputs, resident_slots=slots)
        mx.eval(h)
        decode_s.append(perf_counter() - start)
        capacities.append(batch.wave.max_cap)
        peak_arena = max(peak_arena, batch.wave.nbytes())
        for j, row in enumerate(batch.order):
            batch.rows[row].position += 1
            batch.rows[row].remaining -= 1
        order = sorted(range(len(batch.order)), key=batch.order.__getitem__)
        hidden.append(np.array(h[mx.array(order)].astype(mx.float32)))
        # Sample the live histories and current write for each layer and row.
        for cache in (batch.wave.k_cache, batch.wave.v_cache):
            for i in model.layers:
                for j in order:
                    n = batch.rows[batch.order[j]].position
                    physical = batch.wave.slots[j] if rolling else j
                    kv_samples.append(np.array(cache[i][physical, :, mx.array([0, n//2, n-1])].astype(mx.float32)))
    result = dict(bind_seconds=bind_s, decode_seconds=decode_s, capacity_tokens=capacities,
                  retained_copy_bytes=batch.wave.retained_copy_bytes if rolling else batch.copy_bytes,
                  peak_arena_bytes=peak_arena, peak_mlx_bytes=mx.get_peak_memory(),
                  initial_active_mlx_bytes=active)
    return result, hidden + kv_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slab", type=Path)
    opts = parser.parse_args()
    mx.set_cache_limit(128 << 20)
    model = q.QwenSlabModel(opts.slab.expanduser(), cache_gb=1.5, stage_range=(0, 4),
                            need_head=False, cold_start=False)
    try:
        slots = model.resident_slot_table()
        source = Path(__file__).resolve().parent.parent / "paper/logs/night18/qwen30-resident-32.jsonl"
        record = next(r for r in map(json.loads, source.read_text().splitlines())
                      if r.get("run") == "qwen-product32r-fixed-32")
        prompt = record["input_ids"][0]
        ids = (prompt * ((4096 + len(prompt) - 1) // len(prompt)))[:4096]
        prefix = None
        for start in range(0, len(ids), 512):
            _, prefix = q._extend_resident(model, slots, ids[start:start+512], prefix)
            mx.eval(*prefix.k.values(), *prefix.v.values())
        tokens = record["ids"][0]
        print(json.dumps(dict(kind="environment", mlx=version("mlx"), device=mx.device_info(), layer_range=[0, 4],
                              prefix_tokens=prefix.length, real_weights=True, schedule=SCHEDULE)), flush=True)
        control = None
        runs = {"split": [], "rolling": []}
        for arm, rolling in (("split", False), ("rolling", True), ("rolling", True), ("split", False)):
            result, audit = replay(model, slots, prefix, tokens, rolling)
            if control is None:
                control = audit
            result["max_hidden_or_kv_sample_error"] = max(float(np.max(np.abs(x-y)))
                                                            for x, y in zip(control, audit, strict=True))
            runs[arm].append(result)
            print(json.dumps(dict(kind="run", arm=arm, **result)), flush=True)
        print(json.dumps(dict(kind="summary", refill_speedup=mean(sum(r["bind_seconds"]) for r in runs["split"]) /
                              mean(sum(r["bind_seconds"]) for r in runs["rolling"]),
                              combined_speedup=mean(sum(r["bind_seconds"])+sum(r["decode_seconds"]) for r in runs["split"]) /
                              mean(sum(r["bind_seconds"])+sum(r["decode_seconds"]) for r in runs["rolling"]),
                              copy_ratio=mean(r["retained_copy_bytes"] for r in runs["split"]) /
                              mean(r["retained_copy_bytes"] for r in runs["rolling"]),
                              arena_ratio=mean(r["peak_arena_bytes"] for r in runs["split"]) /
                              mean(r["peak_arena_bytes"] for r in runs["rolling"]))), flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
