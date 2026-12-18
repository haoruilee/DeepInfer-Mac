"""Profile one resident 30B stream. Phase timings include dispatch and synchronization.

PYTHONPATH=. python experiments/qwen_decode_profile.py SLAB
For a native trace, set MTL_CAPTURE_ENABLED=1 and pass --trace PATH.gputrace.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from scripts import qwen_slab_engine as q


def profile(model, ids, trace):
    slots = model.resident_slot_table()
    a = model.a
    eps = a.rms_norm_eps
    h, kv = q._extend_resident(model, slots, ids)
    first = mx.argmax(model.head(mx.fast.rms_norm(h[-1:], model.norm, eps)), axis=-1)
    plan = q._bind_single(model, slots, first)
    if not plan or any(p[1] is not None or p[0][3] != 4 for _, _, _, p in plan):
        raise ValueError("requires the resident packed Qwen3-30B-A3B Q4 path")

    def wave():
        return q.WaveKVState(a, [kv], [1], model.lo, model.hi, max_new=10)

    mx.eval(first)
    list(q._decode_steps(model, wave(), slots, first, 2))
    ws = wave()
    if trace:
        mx.metal.start_capture(str(trace))
    try:
        start = perf_counter()
        reference = [row[0] for row, _ in q._decode_steps(model, ws, slots, first, 8)]
        elapsed = perf_counter() - start
    finally:
        if trace:
            mx.metal.stop_capture()

    costs = Counter()

    def measure(name, fn):
        start = perf_counter()
        result = fn()
        mx.eval(result)
        costs[name] += perf_counter() - start
        return result

    token = first
    ws = wave()
    for step, expected in enumerate(reference):
        if step == 1:
            costs.clear()  # discard phase compilation
        h = measure("embed", lambda: model.embed(token))
        for i, layer, table, projections in plan:
            ao = measure("attention", lambda: layer.attn.resident_decode_step(
                h, layer.in_norm, ws.k_cache[i], ws.v_cache[i], ws.pos))
            h = measure("post_attention_moe", lambda: layer.resident_single_decode(h, ao, table, projections))
        ws.advance()
        token, _ = measure("head_argmax", lambda: q._resident_decode_head(
            h, model.norm, (model.head.w, model.head.s, model.head.b), eps))
        if token.item() != expected:
            raise RuntimeError(f"instrumented decode diverged at step {step}")
    return dict(ids=reference, pipelined_ms_per_token=elapsed * 1000 / len(reference),
                synchronized_ms_per_token={k: v * 1000 / (len(reference)-1) for k, v in costs.items()},
                peak_mlx_bytes=mx.get_peak_memory())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.root / "tokenizer.json"))
    ids = tokenizer.encode("Explain how a binary tree stores data.").ids
    model = q.QwenSlabModel(args.root, cache_gb=16)
    try:
        print(json.dumps(profile(model, ids, args.trace)))
    finally:
        model.close()
