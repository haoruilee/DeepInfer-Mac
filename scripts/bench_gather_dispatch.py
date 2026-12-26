#!/usr/bin/env python3
"""Model-free check of which kernel MLX gives a sorted `gather_qmm` over slab slots.

`GatherQMM::eval_gpu` takes the batched `gather_qmm_rhs` kernel only when `M == 1`, `B >= 16`, the
indices are sorted and `B // E >= 4`, where `B` is the number of pairs and `E` the number of matrices in
the weight array. The engines pass a whole slab, so `E` is the cache's slot count, not the number of
experts the call touches. This script times one projection for `B` pairs over 16 experts while the
weight array holds `E` slots, again with only the 16-slot span passed (`x[lo:hi]`, a view), and again with
16 slots spread over the array gathered into a compact one (the copy is inside the timed call).

    python scripts/bench_gather_dispatch.py                 # Qwen3-30B-A3B gate/up, 4-bit
    python scripts/bench_gather_dispatch.py --model deepseek # DeepSeek-V4.1-Flash w1 (2304 x 5120), 4-bit
    python scripts/bench_gather_dispatch.py --model deepseek --ffn --pairs 512 --slots 215
                                                             # the DeepSeek engine's own `_slab_ffn`, all three projections
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

SHAPES = {"qwen": (1536, 2048), "deepseek": (2304, 5120)}  # (output rows, input dim) of the projection timed


def bench(rows: int, dim: int, pairs: int, slots: int, *, window: bool, reps: int, scattered: bool = False) -> tuple[float, np.ndarray]:
    """One projection. `scattered`: the 16 experts sit in slots spread over the whole array and are gathered
    into a compact array inside the timed call (what the engines' window does when the slots are not adjacent)."""
    rng = np.random.default_rng(0)
    q = mx.array(rng.integers(0, 2**32, size=(slots, rows, dim * 4 // 32), dtype=np.uint32))
    s = mx.array((rng.standard_normal((slots, rows, dim // 64)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    b = mx.array((rng.standard_normal((slots, rows, dim // 64)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    x = mx.array(np.random.default_rng(1).standard_normal((pairs, 1, dim)).astype(np.float32)).astype(mx.bfloat16)
    lo = (slots - 16) // 2
    rhs = np.repeat(np.arange(lo, lo + 16), pairs // 16).astype(np.uint32)
    mx.eval(q, s, b, x)
    spread = np.linspace(0, slots - 1, 16).astype(np.uint32)

    def once():
        if scattered:
            take = mx.array(spread)
            return mx.gather_qmm(x, q[take], s[take], b[take], rhs_indices=mx.array(rhs - lo),
                                 transpose=True, group_size=64, bits=4, sorted_indices=True)
        if window:
            return mx.gather_qmm(x, q[lo:lo + 16], s[lo:lo + 16], b[lo:lo + 16], rhs_indices=mx.array(rhs - lo),
                                 transpose=True, group_size=64, bits=4, sorted_indices=True)
        return mx.gather_qmm(x, q, s, b, rhs_indices=mx.array(rhs), transpose=True, group_size=64, bits=4,
                             sorted_indices=True)

    for _ in range(3):
        mx.eval(once())
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(once())
        times.append(time.perf_counter() - t)
    return float(np.median(times)) * 1e3, np.array(once().astype(mx.float32))


def bench_ffn(pairs: int, slots: int, *, window: bool, reps: int, scattered: bool = False) -> tuple[float, np.ndarray]:
    """`deepinfer_mac.model.model._slab_ffn` as `MoE._experts_into` calls it for a prefill group of 16 experts.

    `scattered`: the 16 experts sit in slots spread over the whole slab and are gathered into compact
    arrays inside the timed call.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deepinfer_mac.model.model import _slab_ffn

    inter, dim = SHAPES["deepseek"]
    rng = np.random.default_rng(0)

    def proj(out_rows: int, in_dim: int):
        bf16 = lambda: mx.array((rng.standard_normal((slots, out_rows, in_dim // 64)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
        return mx.array(rng.integers(0, 2**32, size=(slots, out_rows, in_dim * 4 // 32), dtype=np.uint32)), bf16(), bf16(), 4

    p = [proj(inter, dim), proj(inter, dim), proj(dim, inter)]
    x = mx.array(np.random.default_rng(1).standard_normal((pairs, 1, dim)).astype(np.float32)).astype(mx.bfloat16)
    wk = mx.full((pairs, 1, 1), 1 / 6, dtype=mx.float32)
    lo = (slots - 16) // 2
    rhs = np.repeat(np.arange(lo, lo + 16), pairs // 16).astype(np.uint32)
    if window:
        p, rhs = [(*(a[lo:lo + 16] for a in q[:3]), 4) for q in p], rhs - lo
    limit = mx.array(10.0, mx.float32)
    mx.eval(x, wk, *(a for q in p for a in q[:3]))
    spread = np.linspace(0, slots - 1, 16).astype(np.uint32)
    local = np.repeat(np.arange(16), pairs // 16).astype(np.uint32)

    def once():
        if not scattered:
            return _slab_ffn(x, mx.array(rhs), wk, limit, *p)
        take = mx.array(spread)
        return _slab_ffn(x, mx.array(local), wk, limit, *[(*(a[take] for a in q[:3]), 4) for q in p])
    for _ in range(3):
        mx.eval(once())
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(once())
        times.append(time.perf_counter() - t)
    return float(np.median(times)) * 1e3, np.array(once())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=sorted(SHAPES), default="qwen")
    ap.add_argument("--pairs", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--slots", type=int, nargs="+", default=[121, 242, 809],
                    help="slab sizes to time besides B/4 and B/4+1 (Qwen: 0.3, 0.6 and 2 GiB)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--ffn", action="store_true", help="DeepSeek only: time the engine's `_slab_ffn` (w1, w3, w2; 19.9 MB a slot)")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    if args.ffn and args.model != "deepseek":
        ap.error("--ffn times the DeepSeek engine's _slab_ffn; pass --model deepseek")
    rows, dim = SHAPES[args.model]
    out = {"mlx": mx.__version__, "machine": platform.machine(), "model": args.model, "what": "_slab_ffn" if args.ffn else "one projection",
           "rows": []}
    for pairs in args.pairs:
        for slots in sorted({16, pairs // 4, pairs // 4 + 1, *args.slots}):
            if slots < 16:
                continue
            if args.ffn:
                whole_ms, whole = bench_ffn(pairs, slots, window=False, reps=args.reps)
                span_ms, span = bench_ffn(pairs, slots, window=True, reps=args.reps)
            else:
                whole_ms, whole = bench(rows, dim, pairs, slots, window=False, reps=args.reps)
                span_ms, span = bench(rows, dim, pairs, slots, window=True, reps=args.reps)
            row = {"pairs": pairs, "slots": slots, "batched_kernel": pairs // slots >= 4, "whole_slab_ms": round(whole_ms, 3),
                   "span_ms": round(span_ms, 3), "bit_identical": bool(np.array_equal(whole, span)),
                   "max_abs_diff_over_max_abs": round(float(np.abs(whole - span).max() / np.abs(whole).max()), 5)}
            if slots > 16:
                row["gathered_ms"] = round((bench_ffn(pairs, slots, window=False, reps=args.reps, scattered=True) if args.ffn else
                                            bench(rows, dim, pairs, slots, window=False, reps=args.reps, scattered=True))[0], 3)
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
