"""Screen capacity-masked four-layer compilation against fused layer blocks.

The candidate attends to a fixed-size KV arena with a dynamic position
mask. Both arms use the production fused front, router and post block.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from scripts import qwen_slab_engine as q


@mx.compile
def block(h, keys, values, pos, mask, layers, eps):
    out_k, out_v = [], []
    for kc, vc, params in zip(keys, values, layers, strict=True):
        in_norm, packed, cuts, qn, kn, logbase, out, post_norm, gate, slots, normalize, projections = params
        query, key, value = q._resident_decode_front(h, in_norm, packed, cuts, qn, kn, pos, logbase, eps)
        kc = mx.slice_update(kc, key, pos, axes=[2])
        vc = mx.slice_update(vc, value, pos, axes=[2])
        out_k.append(kc)
        out_v.append(vc)
        o = mx.fast.scaled_dot_product_attention(query, kc, vc, scale=128**-0.5, mask=mask)
        attention = q._qwen_linear(o.transpose(0, 2, 1, 3).reshape(1, -1), *out)
        h = q._resident_post_decode(h, attention, post_norm, eps, gate, slots, normalize, projections)
    return h, out_k, out_v


def layer_parameters(model, plan):
    params = []
    for _, layer, slots, projections in plan:
        attn, gate = layer.attn, layer.gate
        packed, out = attn.qkv_proj, attn.o_proj
        params.append((layer.in_norm, (packed.w, packed.s, packed.b), attn.qkv_cuts,
                       attn.q_norm, attn.k_norm, attn.rope_log2, (out.w, out.s, out.b),
                       layer.post_norm, (gate.w, gate.s, gate.b), slots,
                       model.a.norm_topk_prob, projections))
    return params


def replay(model, plan, params, prefix, ids, candidate, capacity, audit=False):
    wave = q.WaveKVState(model.a, [prefix], [1], model.lo, model.hi, len(ids)+2,
                         max_cap_override=capacity or None)
    mask_positions = mx.arange(wave.max_cap)[None, None, None, :]
    hidden, previous = [], None
    for j, token in enumerate(ids):
        if j == 8:
            if previous is not None:
                mx.eval(previous)
                previous = None
            start = perf_counter()
        h = model.embed([token])
        then = perf_counter()
        if candidate:
            pos = mx.array([wave.pos], mx.int32)
            h, k, v = block(h, list(wave.k_cache.values()), list(wave.v_cache.values()), pos,
                             mask_positions <= pos, params, model.a.rms_norm_eps)
            wave.k_cache = dict(zip(model.layers, k, strict=True))
            wave.v_cache = dict(zip(model.layers, v, strict=True))
            wave.advance()
        else:
            h = q._single_step(plan, wave, h, model.a)
        if audit:
            mx.eval(h)
            hidden.append(np.array(h.astype(mx.float32)))
        else:
            mx.async_eval(h)
            if previous is not None:
                mx.eval(previous)
            previous = h
        if j == 0:
            mx.eval(h)
            first_ms = (perf_counter()-then)*1000
    if previous is not None:
        mx.eval(previous)
    return (perf_counter()-start)*1000/(len(ids)-8), first_ms, hidden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slab", type=Path)
    parser.add_argument("--capacity", type=int, default=256)
    args = parser.parse_args()
    mx.set_cache_limit(128<<20)
    model = q.QwenSlabModel(args.slab.expanduser(), cache_gb=1.5, stage_range=(0, 4),
                            need_head=False, cold_start=False)
    try:
        path = Path(__file__).resolve().parent.parent / "paper/logs/night18/qwen30-resident-32.jsonl"
        record = next(r for r in map(json.loads, path.read_text().splitlines())
                      if r.get("run") == "qwen-product32r-fixed-32")
        slots = model.resident_slot_table()
        _, prefix = q._extend_resident(model, slots, record["input_ids"][0])
        mx.eval(*prefix.k.values(), *prefix.v.values())
        ids = record["ids"][0]
        plan = q._bind_single(model, slots, mx.array([ids[0]]))
        params = layer_parameters(model, plan)
        before = replay(model, plan, params, prefix, ids, False, args.capacity, audit=True)
        after = replay(model, plan, params, prefix, ids, True, args.capacity, audit=True)
        print(json.dumps(dict(kind="audit", max_hidden_diff=max(float(np.max(np.abs(a-b)))
              for a, b in zip(before[2], after[2], strict=True)), first_ms=[before[1], after[1]])), flush=True)
        for candidate in (False, True, True, False, False, True):
            ms, first, _ = replay(model, plan, params, prefix, ids, candidate, args.capacity)
            print(json.dumps(dict(kind="run", arm="block" if candidate else "layers",
                                  milliseconds=ms, first_ms=first)), flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
