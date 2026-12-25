"""Keep the performance cores clocked up while a streamed layer waits for Metal.

A streamed MoE layer has to bring its router's output back to the CPU before it can pick expert
rows, so the compute thread waits for Metal in every layer and runs in bursts well under a
millisecond. On a 16 GiB M1, macOS clocks that thread up while the SSD is being read and lets it
fall once the expert cache is large enough that reads go away, so decode stops improving with
cache size.

`KeepWarm.array` is `np.array` with a helper thread active for exactly as long as the caller is
blocked. Given a file, the helper reads it with `F_NOCACHE` and uses almost no CPU; without one
it does throwaway arithmetic with the GIL released and costs up to one busy core. Raising the
compute thread's QoS class does not hold the clock up, and neither does spinning on the
efficiency cores.

Opt-in: `DEEPINFER_KEEP_WARM=1` reads, `DEEPINFER_KEEP_WARM=spin` spins.
"""

from __future__ import annotations

import fcntl
import hashlib
import mmap
import os
import threading
from pathlib import Path

import numpy as np

READ_BYTES = 16 << 10


class KeepWarm:
    def __init__(self, read_from: Path | None = None):
        self.read_from = read_from  # None: spin instead of reading
        self.reads = 0
        self._busy = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    def array(self, x) -> np.ndarray:
        """`np.array(x)` for a lazy MLX array; the helper is active until the result is back."""
        if self._closed:
            return np.array(x)
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="keep-warm", daemon=True)
            self._thread.start()
        self._busy.set()
        try:
            return np.array(x)
        finally:
            self._busy.clear()

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        self._closed = True
        self._busy.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        fd = None
        if self.read_from is not None:
            fd = os.open(self.read_from, os.O_RDONLY)
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            last, buffer, offset = os.fstat(fd).st_size - READ_BYTES, mmap.mmap(-1, READ_BYTES), 0
        try:
            while True:
                self._busy.wait()
                while self._busy.is_set():
                    if self._closed:
                        return
                    if fd is None:
                        hashlib.pbkdf2_hmac("sha256", b"k", b"s", 400)  # about 0.1 ms, releases the GIL
                        continue
                    os.preadv(fd, [buffer], offset)  # releases the GIL
                    self.reads += 1
                    offset = offset + READ_BYTES if offset + READ_BYTES <= last else 0
        finally:
            if fd is not None:
                os.close(fd)


def from_env(read_from: Path) -> KeepWarm | None:
    mode = os.environ.get("DEEPINFER_KEEP_WARM", "").strip().lower()
    if mode in ("1", "true", "yes", "on", "read"):
        return KeepWarm(read_from)
    return KeepWarm() if mode == "spin" else None
