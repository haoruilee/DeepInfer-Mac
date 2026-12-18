"""Compare the resident decode changes on actual Qwen3-30B weights, four layers.

Run from the repository root:
PYTHONPATH=. python experiments/qwen_metal_decode_ab.py "$SLAB"

Teacher-forced tokens and prompts are taken from the published 32-row run.
Stage timing excludes model loading, prompt prefill and the first eight steps.
It measures a component of generation, rather than whole-model throughput.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import mlx.core as mx
import numpy as np

from scripts import qwen_slab_engine as q


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "paper/logs/night18/qwen30-resident-32.jsonl"
RUN = "qwen-product32r-fixed-32"
STEPS = 96
WARMUP = 8


@mx.compile
def legacy_ffn(h, logits, table, normalize, projections):
    weights, ids = q._route_topk(logits, 8, normalize)
    return q._qwen_moe_group_ffn(h[:, None, None, :], table[ids], weights, *projections,
                                grouped=False, decode=True)


def legacy_wide_step(model, state, h, slots):
    pos = q.RaggedCursor(state.pos, model.a.n_kv_heads) if state.ragged else state.pos
    eps = model.a.rms_norm_eps
    for i, layer in model.layers.items():
        h = h + layer.attn.decode_step(mx.fast.rms_norm(h, layer.in_norm, eps),
                                      state.k_cache[i], state.v_cache[i], pos)
        normed = mx.fast.rms_norm(h, layer.post_norm, eps)
        projections = layer.store.slabs[layer.key].moe_projections()
        h = h + legacy_ffn(normed, layer.gate(normed), slots[i],
                           model.a.norm_topk_prob, projections)
    state.advance()
    return h


def wave(model, kvs, count):
    return q.WaveKVState(model.a, kvs, [1] * len(kvs), model.lo, model.hi, count + 2,
                         ragged=len({kv.length for kv in kvs}) > 1)


def replay(model, kvs, tokens, slots, separated, legacy, audit=False):
    rows = len(kvs)
    originals = [(layer.attn, layer.attn.project_qkv) for layer in model.layers.values()]
    if legacy:
        for (attn, _), projections in zip(originals, separated, strict=True):
            attn.project_qkv = lambda x, *, decode=False, p=projections: tuple(proj(x) for proj in p)
    try:
        state = wave(model, kvs, STEPS)
        hidden = []
        for j in range(STEPS):
            if j == WARMUP:
                start = perf_counter()
            h = model.embed([row[j] for row in tokens])
            if legacy and rows > 1:
                h = legacy_wide_step(model, state, h, slots)
            else:
                h = q.step_stage_wave(model, state, h, resident_slots=slots)
            mx.eval(h)
            if audit:
                hidden.append(np.array(h.astype(mx.float32)))
        ms = (perf_counter() - start) * 1000 / (STEPS - WARMUP)
        if audit:
            return hidden + [np.array(x.astype(mx.float32))
                             for cache in (state.k_cache, state.v_cache) for x in cache.values()]
        return ms
    finally:
        for attn, original in originals:
            attn.project_qkv = original


def router_ab(model, slots, kvs, tokens):
    state = wave(model, kvs, 2)
    layer = model.layers[model.lo]
    pos = q.RaggedCursor(state.pos, model.a.n_kv_heads) if state.ragged else state.pos
    h = model.embed([row[0] for row in tokens])
    h += layer.attn.decode_step(mx.fast.rms_norm(h, layer.in_norm, model.a.rms_norm_eps),
                                state.k_cache[layer.layer_id], state.v_cache[layer.layer_id], pos)
    normed = mx.fast.rms_norm(h, layer.post_norm, model.a.rms_norm_eps)
    logits = layer.gate(normed)
    mx.eval(logits)
    table = slots[layer.layer_id]

    @mx.compile
    def before(x):
        weights, ids = q._route_topk(x, 8, True)
        rhs = table[ids]
        return weights, rhs, q._q4_decode_plan(rhs)

    @mx.compile
    def after(x):
        weights, rhs = q._route_eight(x, table, True)
        return weights, rhs, q._q4_decode_plan(rhs)

    def timed(fn):
        for _ in range(8):
            mx.eval(fn(logits))
        start = perf_counter()
        for _ in range(256):
            mx.eval(fn(logits))
        return (perf_counter() - start) * 1e6 / 256

    ref, actual = before(logits), after(logits)
    exact = all(mx.array_equal(a, b).item() for a, b in zip(ref, actual, strict=True))
    _, counts = np.unique(np.array(ref[1]).reshape(-1), return_counts=True)
    timings = {"generic": [], "simd": []}
    for name, fn in (("generic", before), ("simd", after), ("simd", after), ("generic", before)):
        timings[name].append(timed(fn))
    return dict(exact=exact, active_experts=len(counts), max_fanout=int(counts.max()),
                groups4=int(((counts + 3) // 4).sum()), groups8=int(((counts + 7) // 8).sum()),
                microseconds=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slab", type=Path)
    slab = parser.parse_args().slab.expanduser()
    record = next(r for r in map(json.loads, SOURCE.read_text().splitlines()) if r.get("run") == RUN)
    mx.set_cache_limit(128 << 20)
    model = q.QwenSlabModel(slab, cache_gb=1.5, stage_range=(0, 4),
                            need_head=False, cold_start=False)
    try:
        assert (model.a.dim, model.a.n_experts, model.a.top_k) == (2048, 128, 8)
        slots = model.resident_slot_table()
        # The baseline uses the original independent projection buffers,
        # rather than inheriting the packed candidate's storage layout.
        separated = []
        for i in model.layers:
            dense = mx.load(str(slab / "dense" / f"L{i:02d}.safetensors"))
            projections = [q.QwenLinear(dense, f"self_attn.{name}_proj") for name in ("q", "k", "v")]
            mx.eval(*(x for p in projections for x in (p.w, p.s, p.b)))
            separated.append(projections)
        print(json.dumps(dict(kind="environment", revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            mlx=version("mlx"), macos=platform.mac_ver()[0], device=mx.device_info(),
            model="Qwen3-30B-A3B affine 4-bit", real_weights=True, layer_range=[0, 4],
            source=str(SOURCE.relative_to(ROOT)), source_run=RUN, measured_steps=STEPS - WARMUP)), flush=True)
        for rows in (1, 16, 24, 32):
            prompts, tokens = record["input_ids"][:rows], record["ids"][:rows]
            lens = [len(p) for p in prompts]
            _, kvs, _ = q.prefill_stage_batch(
                model, model.embed([t for p in prompts for t in p]), lens,
                resident_slots=slots, group_fresh=True)
            for kv in kvs:
                mx.eval(*kv.k.values(), *kv.v.values())
            if rows > 1:
                print(json.dumps(dict(kind="router_plan", rows=rows,
                                      **router_ab(model, slots, kvs, tokens))), flush=True)
            before = replay(model, kvs, tokens, slots, separated, True, audit=True)
            after = replay(model, kvs, tokens, slots, separated, False, audit=True)
            error = max(float(np.max(np.abs(a - b))) for a, b in zip(before, after, strict=True))
            times = {"before": [], "after": []}
            for name, legacy in (("before", True), ("after", False), ("after", False), ("before", True)):
                times[name].append(replay(model, kvs, tokens, slots, separated, legacy))
            print(json.dumps(dict(kind="four_layer_decode", rows=rows,
                                  candidate="packed_qkv" if rows == 1 else "simd_router_and_packed_views",
                                  max_hidden_and_kv_diff=error, milliseconds=times,
                                  speedup=float(np.mean(times["before"]) / np.mean(times["after"])),
                                  peak_mlx_bytes=mx.get_peak_memory())), flush=True)
            if error:
                raise RuntimeError("the component replay changed hidden or KV values")
    finally:
        model.close()


if __name__ == "__main__":
    main()
