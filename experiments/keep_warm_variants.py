#!/usr/bin/env python3
"""Diagnostic helpers for the P-core clock: SSD reads or a spinning core in place of the sleeping helper.

`DEEPINFER_KEEP_WARM=1` starts `deepinfer_mac.cpu_warm.KeepWarm`, which only sleeps. The two helpers here
did the same job by other means in the runs that separated the cause from I/O
(`paper/logs/m1-16-clock-idle-gap`), and exist to repeat those runs. No option selects them: this script
installs one into every `QwenSlabModel` built by the driver it runs.

  python experiments/keep_warm_variants.py read experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9
  python experiments/keep_warm_variants.py spin experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9

- `read` reads 16 KiB blocks of the last layer's expert file with `F_NOCACHE`, one after another, for as long
  as the compute thread waits for Metal.
- `spin` does throwaway arithmetic with the GIL released and costs up to one busy core.
"""
from __future__ import annotations

import fcntl
import hashlib
import mmap
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from deepinfer_mac.cpu_warm import KeepWarm  # noqa: E402

READ_BYTES = 16 << 10


class ReadWarm(KeepWarm):
    def __init__(self, read_from: Path):
        super().__init__()
        self.read_from = read_from
        self.reads = 0
        self._file = None

    def _wake(self) -> None:
        if self._file is None:
            fd = os.open(self.read_from, os.O_RDONLY)
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            self._file = [fd, mmap.mmap(-1, READ_BYTES), 0, os.fstat(fd).st_size - READ_BYTES]
        fd, buffer, offset, last = self._file
        os.preadv(fd, [buffer], offset)  # releases the GIL
        self.reads += 1
        self._file[2] = offset + READ_BYTES if offset + READ_BYTES <= last else 0

    def close(self) -> None:
        super().close()
        if self._file is not None:
            os.close(self._file[0])
            self._file = None


class SpinWarm(KeepWarm):
    def _wake(self) -> None:
        hashlib.pbkdf2_hmac("sha256", b"k", b"s", 400)  # about 0.1 ms, releases the GIL


def install(variant: str) -> None:
    """Every `QwenSlabModel` built after this call uses the `read` or `spin` helper."""
    import qwen_slab_engine as engine

    build = engine.QwenSlabModel.__init__

    def build_with_variant(model, *args, **kwargs):
        build(model, *args, **kwargs)
        if model.keep_warm is not None:
            model.keep_warm.close()
        last = model.root / "experts" / f"L{max(model.layers):02d}.bin"
        model.keep_warm = ReadWarm(last) if variant == "read" else SpinWarm()
        for layer in model.layers.values():
            layer.keep_warm = model.keep_warm

    engine.QwenSlabModel.__init__ = build_with_variant


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("read", "spin"):
        sys.exit(__doc__)
    variant, driver = sys.argv[1], Path(sys.argv[2]).resolve()
    install(variant)
    sys.argv = [str(driver), *sys.argv[3:]]
    sys.path.insert(0, str(driver.parent))
    runpy.run_path(str(driver), run_name="__main__")
