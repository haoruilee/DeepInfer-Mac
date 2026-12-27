"""Synthetic four-layer Q8 decode, with no model download.

Run with --length 8192 --seed 607 --repeats 12. Each timing covers eight
batched decode steps, including writes, attention, projections and argmax.
"""
import argparse
import json
import sys
from statistics import median
from time import perf_counter_ns
from unittest.mock import call, patch

import mlx.core as mx
import numpy as np

from deepinfer_mac.paged_attention import PAGE
from deepinfer_mac import qwen_quantized_kv as Q8

B, H, KV, D, WIDTH, LAYERS, STEPS = 4, 32, 4, 128, 64, 4, 8


def rand(shape, key, fan=1):
    return (mx.random.normal(shape, key=mx.random.key(key)) * fan**-0.5).astype(mx.bfloat16)


def layer(i, length, seed):
    chunks = []
    chunk = 4 * PAGE
    for p in range(0, length, chunk):  # bound live BF16 history during setup
        shape = (B, KV, min(chunk, length - p), D)
        key = seed + (i + 1) * 100_000 + 2 * (p // chunk)
        chunks.append(Q8.quantize_pair(rand(shape, key), rand(shape, key + 1)))
        mx.eval(*chunks[-1])
    qkv = rand((WIDTH, (H + 2 * KV) * D), seed + 2 * i + 2, WIDTH)
    proj = rand((H * D, WIDTH), seed + 2 * i + 3, H * D)
    kc, vc = (mx.concatenate(xs, axis=2) for xs in zip(*chunks))
    mx.eval(qkv, proj, kc, vc)
    return qkv, proj, kc, vc


def rotated(x, pos):
    x = mx.fast.rms_norm(x.reshape(B, -1, 1, D), None, 1e-6)
    return mx.fast.rope(x, D, traditional=False, base=10000.0, scale=1.0, offset=pos)


def bits(x):
    if x.dtype in (mx.float32, mx.bfloat16):
        assert np.isfinite(np.asarray(x.astype(mx.float32))).all()
    return np.asarray(x.view(mx.uint16 if x.dtype == mx.bfloat16 else mx.uint32)).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=607)
    parser.add_argument("--length", type=int, default=8192, help="last visible KV length")
    parser.add_argument("--repeats", type=int, default=12, help="paired rounds, preferably even")
    args = parser.parse_args()
    if not __debug__ or not 2055 <= args.length <= 16384 or args.repeats < 2 or args.repeats % 2:
        parser.error("Enable assertions and use length 2055..16384 and a positive even number of pairs")
    mx.reset_peak_memory()
    embed = rand((256, WIDTH), args.seed)
    head = rand((WIDTH, 256), args.seed + 1, WIDTH).astype(mx.float32)
    layers = [layer(i, args.length, args.seed) for i in range(LAYERS)]
    slots = mx.arange(B, dtype=mx.int32)

    def run(fast_peak, trace=False, stale=False):
        ids, saved = slots + 13, {}
        for _, _, kc, vc in layers:
            kc[:, :, -STEPS:] = vc[:, :, -STEPS:] = 0
            mx.eval(kc, vc)
        mx.eval(ids, head, embed)
        mx.synchronize()
        start = perf_counter_ns()
        for t, p in enumerate(range(args.length - STEPS, args.length)):
            x, step = embed[ids], {}
            for i, (qkv, proj, kc, vc) in enumerate(layers):
                q, k, v = mx.split(mx.fast.rms_norm(x, None, 1e-6) @ qkv, [H * D, (H + KV) * D], axis=-1)
                q, k, v = rotated(q, p), rotated(k, p), v.reshape(B, KV, 1, D)
                pk, pv = Q8.quantize_pair(k, v)
                kc[:, :, p:p + 1], vc[:, :, p:p + 1] = pk, pv
                pos = p - int(stale and t == i == 0)  # omit the newest KV once as a negative control
                out = Q8.attention(q, kc, vc, mx.full((B,), pos, mx.int32), slots, pos + 1, fast_peak=fast_peak)
                update = out.reshape(B, H * D) @ proj
                x = x + update
                if trace:
                    values = dict(q=q, k=k, v=v, pk=pk, pv=pv, attn=out, proj=update, h=x)
                    step.update({f"{i}/{key}": a for key, a in values.items()})
            logits = mx.fast.rms_norm(x, None, 1e-6).astype(mx.float32) @ head
            ids = mx.argmax(logits, axis=-1).astype(mx.int32)
            mx.eval(logits, ids, *step.values())
            if trace:
                step.update(logits=logits, ids=ids)
                saved.update({f"{t}/{k}": bits(a) for k, a in step.items()})
        mx.synchronize()
        ms = (perf_counter_ns() - start) / 1e6
        saved.update(logits=bits(logits), ids=bits(ids))
        for i, (_, _, kc, vc) in enumerate(layers):
            for key, buf in (("pk", kc), ("pv", vc)):
                tail = saved[f"{i}/{key}"] = np.asarray(buf)[:, :, -STEPS:].copy()
                if trace:
                    written = [saved[f"{t}/{i}/{key}"] for t in range(STEPS)]
                    np.testing.assert_array_equal(tail, np.concatenate(written, axis=2))
        return ms, saved

    with patch.object(Q8, "_attention_kernel", wraps=Q8._attention_kernel) as select:
        _, ref = run(False, trace=True)
        np.testing.assert_equal(run(True, trace=True)[1], ref)
        # A silent fallback would also look bit-exact.
        assert select.call_args_list == [call(flag) for flag in (False, True) for _ in range(LAYERS * STEPS)]
    _, stale = run(False, trace=True, stale=True)
    changed = {k: int(np.count_nonzero(ref[k] != stale[k])) for k in ("0/0/attn", "0/1/pk", "0/logits", "0/ids")}
    assert changed["0/0/attn"] > 0
    rows = []
    for r in range(-2, args.repeats):  # warm both untraced paths before alternating AB/BA
        row = {}
        for flag in ((False, True) if r % 2 == 0 else (True, False)):
            row["on" if flag else "off"], result = run(flag)
            for key in result:
                np.testing.assert_array_equal(result[key], ref[key], err_msg=key)
        if r >= 0:
            rows.append(row)
    ratios = [row["off"] / row["on"] for row in rows]
    summary = dict(off_ms=median(r["off"] for r in rows), on_ms=median(r["on"] for r in rows),
                   paired_speedup=median(ratios), wins=sum(x > 1 for x in ratios), peak_bytes=mx.get_peak_memory())
    tokens = [ref[f"{t}/ids"].tolist() for t in range(STEPS)]
    print(json.dumps(dict(**vars(args), device=mx.device_info()["device_name"], mlx=mx.__version__,
                          bitwise=True, ids_by_step=tokens, negative_control=changed,
                          order="off/on, on/off", summary=summary, raw_ms=rows), allow_nan=False))
    print(f"Bitwise PASS, {summary['paired_speedup']:.3f}x, {summary['wins']}/{len(rows)} wins", file=sys.stderr)


if __name__ == "__main__":
    main()
