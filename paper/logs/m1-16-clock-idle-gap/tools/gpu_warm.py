"""Keep the GPU busy from a separate process: tiny Metal jobs back to back, or with a sleep between them.

    python gpu_warm.py N SLEEP_US SECONDS     # N x N bf16 matmul per job

Prints one JSON line with the number of jobs when it ends or is terminated.
"""
import json
import signal
import sys
import time

import mlx.core as mx

n, sleep_us, seconds = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
a = mx.random.normal((n, n)).astype(mx.bfloat16)
b = mx.random.normal((n, n)).astype(mx.bfloat16)
mx.eval(a, b)
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
jobs, t0 = 0, time.perf_counter()
while not stop and time.perf_counter() - t0 < seconds:
    mx.eval(a @ b)
    jobs += 1
    if sleep_us:
        time.sleep(sleep_us * 1e-6)
dt = time.perf_counter() - t0
print(json.dumps(dict(n=n, sleep_us=sleep_us, jobs=jobs, seconds=round(dt, 2), period_us=round(dt / max(jobs, 1) * 1e6, 1))), flush=True)
