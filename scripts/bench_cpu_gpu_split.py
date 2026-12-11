"""Can the CPU carry the dense half of a layer while the GPU runs the routed experts?
Synthetic weights at the model's shapes (GPU + Accelerate only, no model load).

One layer for R rows on one of two expert-parallel Macs:
  dense part   wq_a 5120->1280, wq_b 1280->32768, shared expert (3 x 5120<->2304)   [every row]
  routed part  6 * R pairs over 192 experts (this Mac's half, both Macs' rows)       [4-bit qmm]
  core         attention over K keys                                                  [GPU]
Times: the GPU doing all of it; then the GPU on routed + core while a CPU thread does the dense
part in fp32 sgemm. The CPU needs fp32 weights: the mxfp8 -> fp32 conversion of the layer's dense
matrices is timed too (it would run once per layer and step).
Usage: bench_cpu_gpu_split.py [R=1024] [K=192]
"""
import sys
import threading
import time

import mlx.core as mx
import numpy as np

R = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
K = int(sys.argv[2]) if len(sys.argv) > 2 else 192
D, M, QR, QD, EXP, NSYN = 5120, 2304, 1280, 32768, 192, 24
bf = mx.bfloat16


def q8(o, i):
    w = mx.quantize(mx.random.normal((o, i)) * 0.02, group_size=32, bits=8, mode="mxfp8")
    mx.eval(*w)
    return w


def mm8(x, w):
    return mx.quantized_matmul(x, *w, transpose=True, group_size=32, bits=8, mode="mxfp8")


wqa, wqb, s1, s3, s2 = q8(QR, D), q8(QD, QR), q8(M, D), q8(M, D), q8(D, M)
ex = [[mx.quantize(mx.random.normal(s) * 0.02, group_size=64, bits=4) for s in ((M, D), (M, D), (D, M))] for _ in range(NSYN)]
mx.eval(ex)
x = mx.random.normal((R, D)).astype(bf)
rows_per = 2 * R * 6 // 2 // EXP  # both Macs' rows, half the experts here
xe = mx.random.normal((rows_per, D)).astype(bf)
g = mx.random.normal((R, K, 512)).astype(bf)
qh = mx.random.normal((R, 64, 512)).astype(bf)
mx.eval(x, xe, g, qh)


def gpu_dense():
    q = mm8(mm8(x, wqa).astype(bf), wqb)
    h = (mm8(x, s1) * mx.sigmoid(mm8(x, s3))).astype(bf)
    return q, mm8(h, s2)


def gpu_routed():
    out = []
    for e in range(EXP):
        q1, q3, q2 = ex[e % NSYN]
        mm = lambda v, q: mx.quantized_matmul(v, *q, transpose=True, group_size=64, bits=4)  # noqa: E731
        out.append(mm((mm(xe, q1) * mx.sigmoid(mm(xe, q3))).astype(bf), q2))
    return out


def gpu_core():
    s = (qh @ g.swapaxes(-1, -2)).astype(mx.float32) * 512**-0.5
    return (mx.softmax(s, axis=-1).astype(bf) @ g).astype(bf)


def timeit(f, n=3):
    mx.eval(f())
    t = time.perf_counter()
    for _ in range(n):
        mx.eval(f())
    return (time.perf_counter() - t) / n


t_dense, t_routed, t_core = timeit(gpu_dense), timeit(gpu_routed), timeit(gpu_core)
print(f"R={R} rows, {rows_per} rows/expert, K={K}")
print(f"GPU alone, per layer: dense {t_dense*1e3:.0f} ms + routed {t_routed*1e3:.0f} ms + core {t_core*1e3:.0f} ms = {(t_dense+t_routed+t_core)*1e3:.0f} ms"
      f"  -> {R/(t_dense+t_routed+t_core)/40:.1f} tok/s for 40 layers")

# CPU side: fp32 copies of the layer's dense matrices, then sgemm
t = time.perf_counter()
cw = [np.array(mx.dequantize(*w, group_size=32, bits=8, mode="mxfp8").astype(mx.float32)) for w in (wqa, wqb, s1, s3, s2)]
t_conv = time.perf_counter() - t
xn = np.array(x.astype(mx.float32))


def cpu_dense():
    q = (xn @ cw[0].T) @ cw[1].T
    a, b = xn @ cw[2].T, xn @ cw[3].T
    return q, (a / (1 + np.exp(-b))) @ cw[4].T


cpu_dense()
t = time.perf_counter()
for _ in range(3):
    cpu_dense()
t_cpu = (time.perf_counter() - t) / 3
print(f"CPU alone: dense {t_cpu*1e3:.0f} ms; converting the layer's dense weights to fp32 via the GPU {t_conv*1e3:.0f} ms")

stop, cnt = [], [0]


def cpu_loop():
    while not stop:
        cpu_dense()
        cnt[0] += 1


th = threading.Thread(target=cpu_loop)
th.start()
time.sleep(0.5)
cnt[0] = 0
t = time.perf_counter()
N = 4
for _ in range(N):
    mx.eval(gpu_routed(), gpu_core())
dt = time.perf_counter() - t
c = cnt[0]
stop.append(1)
th.join()
t_gpu_co, t_cpu_co = dt / N, dt / max(c, 1)
layer = max(t_gpu_co, t_cpu_co)
print(f"together, per layer: GPU routed + core {t_gpu_co*1e3:.0f} ms | CPU dense {t_cpu_co*1e3:.0f} ms  -> layer {layer*1e3:.0f} ms"
      f"  -> {R/layer/40:.1f} tok/s for 40 layers ({(t_dense+t_routed+t_core)/layer:.2f}x the GPU alone)")
