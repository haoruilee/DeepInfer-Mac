"""Routed-expert FFN throughput on synthetic 4-bit experts (GPU only, no model load): how many
(row, expert) pairs per second the batched-decode MoE path can compute as rows per expert grow,
and how alternatives compare. A pair costs 3 * 5120 * 2304 MACs = 70.8 GFLOP per 1000 pairs.

  qmm      the runtime's path: one quantized_matmul per projection and expert
  dequant  dequantize each expert's three matrices once (as its rows are needed), dense matmul
Usage: bench_expert_ffn.py [E=24] [ROWS=8,32,64,128,256,512]
"""
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac.model.model import _per_expert_ffn, _swiglu_c  # noqa: E402
from deepinfer_mac.model.ops import act_quant  # noqa: E402

E = int(sys.argv[1]) if len(sys.argv) > 1 else 24
ROWS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "8,32,64,128,256,512").split(",")]
D, M = 5120, 2304
GF = 2 * 3 * D * M / 1e9  # GFLOP per pair


def qexp(o, i):
    ws = [mx.quantize((mx.random.normal((o, i)) * 0.02), group_size=64, bits=4) for _ in range(E)]
    out = tuple(mx.stack([w[j] for w in ws]) for j in range(3)) + (4,)
    mx.eval(*out[:3])
    return out


p1, p3, p2 = qexp(M, D), qexp(M, D), qexp(D, M)
lim = mx.array(10.0, dtype=mx.float32)


def run_qmm(x, wk, slots):
    return _per_expert_ffn(x, wk, slots, p1, p3, p2, 10.0, x.dtype)


def run_dequant(x, wk, slots, dt=mx.bfloat16):
    n = x.shape[0] // E
    outs = []
    for e in range(E):
        dq = lambda p: mx.dequantize(p[0][e], p[1][e], p[2][e], group_size=64, bits=4).astype(dt)  # noqa: E731
        xe = x[e * n:(e + 1) * n].astype(dt)
        h = act_quant((wk[e * n:(e + 1) * n] * _swiglu_c(xe @ dq(p1).T, xe @ dq(p3).T, lim)).astype(x.dtype))
        outs.append((h.astype(dt) @ dq(p2).T).astype(mx.float32))
    return mx.concatenate(outs)


def bench(f, *a, n=3):
    mx.eval(f(*a))
    t = time.perf_counter()
    for _ in range(n):
        mx.eval(f(*a))
    return (time.perf_counter() - t) / n


print(f"{E} experts; GFLOP per pair {GF:.4f}")
for n in ROWS:
    x = act_quant((mx.random.normal((E * n, D))).astype(mx.bfloat16))
    wk = mx.random.uniform(shape=(E * n, 1)).astype(mx.float32)
    slots = np.repeat(np.arange(E), n)
    mx.eval(x, wk)
    res = {"qmm": bench(run_qmm, x, wk, slots), "dequant bf16": bench(run_dequant, x, wk, slots),
           "dequant fp16": bench(lambda *a: run_dequant(*a, dt=mx.float16), x, wk, slots),
           "dequant fp32": bench(lambda *a: run_dequant(*a, dt=mx.float32), x, wk, slots)}
    a, b = run_qmm(x, wk, slots), run_dequant(x, wk, slots, dt=mx.float32)
    err = float(mx.abs(a - b).max() / mx.abs(a).max())
    print(f"rows/expert {n:4d}: " + "  ".join(f"{k} {E*n/t:7.0f} pairs/s ({E*n/t*GF:5.0f} GFLOPS)" for k, t in res.items()) + f"  rel diff {err:.1e}", flush=True)
