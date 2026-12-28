"""Keep a performance core awake while a streamed layer waits for Metal.

A streamed MoE layer has to bring its router's output back to the CPU before it can pick expert
rows, so the compute thread waits for Metal in every layer and works for well under a millisecond
in between. On a 16 GiB M1, once the performance cores have all been idle for about 0.2 ms, macOS
runs the next short stretch of work at a fraction of the clock or on an efficiency core. A small
expert cache hides this, because the read-ahead threads keep waking a performance core. A cache
large enough to remove most reads exposes it, and decode stops improving with cache size.

`KeepWarm.array` is `np.array` with a helper thread active for exactly as long as the caller is
blocked. The helper sleeps 20 us at a time and does nothing else: no I/O and no arithmetic. All it
has to do is wake on a performance core more often than the performance cores may sit idle.

A helper on the efficiency cores does not hold the clock up, and neither does raising the compute
thread's QoS class. `scripts/bench_cpu_idle_gap.py` measures the idle time a Mac tolerates, without
a model. The helpers that read from the SSD or spin instead of sleeping, which separated this cause
from I/O, are in `experiments/keep_warm_variants.py`; the option cannot select them.

Opt-in: `DEEPINFER_KEEP_WARM=1`.
"""

from __future__ import annotations

import os
import threading
import time

import numpy as np

TICK_SECONDS = 20e-6


class KeepWarm:
    def __init__(self):
        self.ticks = 0
        self._state = threading.Lock()
        self._active = 0
        self._busy = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    def array(self, x) -> np.ndarray:
        """`np.array(x)` for a lazy MLX array; the helper is active until the result is back."""
        with self._state:
            closed = self._closed
            if not closed:
                if self._thread is None:
                    worker = threading.Thread(target=self._run, name="keep-warm", daemon=True)
                    worker.start()
                    self._thread = worker
                self._active += 1
                self._busy.set()
        if closed:
            return np.array(x)
        try:
            return np.array(x)
        finally:
            with self._state:
                self._active -= 1
                # A concurrent close must leave the shutdown wakeup set,
                # even if the helper is still finishing its last tick.
                if not self._active and not self._closed:
                    self._busy.clear()

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        with self._state:
            self._closed = True
            self._busy.set()
            worker = self._thread
        if worker is not None:
            worker.join()

    def _wake(self) -> None:
        time.sleep(TICK_SECONDS)  # a timer wake on a performance core; no I/O, no arithmetic
        self.ticks += 1

    def _run(self) -> None:
        while True:
            self._busy.wait()
            while self._busy.is_set():
                if self._closed:
                    return
                self._wake()


def from_env() -> KeepWarm | None:
    mode = os.environ.get("DEEPINFER_KEEP_WARM", "").strip().lower()
    return KeepWarm() if mode in ("1", "true", "yes", "on", "tick") else None
