import time, mlx.core as mx
def bench(f, n=5):
    mx.eval(f()); t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    return (time.perf_counter() - t) / n * 1e3
B, H, D = 512, 64, 512
for K in (192, 640):
    q = mx.random.normal((B, H, D)).astype(mx.bfloat16); g = mx.random.normal((B, K, D)).astype(mx.bfloat16); mx.eval(q, g)
    def core(dt, rb):
        outs = []
        for b in range(0, B, rb):
            qq, gg = q[b:b+rb].astype(dt), g[b:b+rb].astype(dt)
            s = (qq @ gg.swapaxes(-1, -2)).astype(mx.float32) * D**-0.5
            p = mx.softmax(s, axis=-1)
            outs.append((p.astype(dt) @ gg).astype(mx.bfloat16))
        return mx.concatenate(outs)
    gf = 2 * 2 * B * H * D * K / 1e9
    for dt in (mx.float32, mx.bfloat16, mx.float16):
        for rb in (64, 512):
            t = bench(lambda: core(dt, rb)); print(f"K={K} {str(dt):22s} row block {rb:3d}: {t:7.1f} ms  ({gf/t*1e3:5.0f} GFLOPS)")
# projections: 5120->1280 then 1280->32768 dense, 512 rows
x = mx.random.normal((B, 1280)).astype(mx.bfloat16); w = mx.random.normal((32768, 1280)).astype(mx.bfloat16); mx.eval(x, w)
t = bench(lambda: x @ w.T); print(f"wq_b dense bf16 {t:.1f} ms ({2*B*1280*32768/1e9/t*1e3:.0f} GFLOPS)")
wq = mx.quantize(w.astype(mx.float32), group_size=32, bits=8, mode="mxfp8"); mx.eval(*wq)
t = bench(lambda: mx.quantized_matmul(x, *wq, transpose=True, group_size=32, bits=8, mode="mxfp8")); print(f"wq_b mxfp8 qmm  {t:.1f} ms ({2*B*1280*32768/1e9/t*1e3:.0f} GFLOPS)")
