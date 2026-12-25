"""DeepSeek index captures (experiments/dosa_captured_ab.py) on a 16 GiB Mac, with the memory the model itself would hold.

The repo's Tier 1 command replays the captured DeepSeek index inputs in an otherwise empty process. In a real
run the dense weights (7.6 GiB) and the expert slabs (1.07 GiB at the planner's minimum) are already active, and
`run_flash_indexer` picks its dense path from `mx.get_active_memory()` against the machine's recommended working
set. `--ballast-gib` holds that much incompressible MLX memory before the replay so the same branch is taken.

    python index_modes.py REPO [--ballast-gib 8.7] [--mode block --mode default ...] [--reps 6] [--overlay DIR]

Modes are those of dosa_captured_ab.MODES, plus:

- `chunked@N`: chunked with DEEPINFER_DENSE_CHUNK_KEYS=N;
- `pairs`: the tiled path with the pair-wise evaluation of DEEPINFER_M1_PRO_PAIRS (PR #24); its device check is
  answered with "Apple M1 Pro" for that mode only, to see what the path does on another chip;
- `X+wide`: mode X with DEEPINFER_BLOCK_WIDE_REDUCE=1. It needs `--overlay`, a directory holding a `deepinfer_mac`
  package that has the option and is imported instead of REPO's, unless REPO has it;
- `queue` (DEEPINFER_INDEXER_QUEUE=1, PR #15) and `bands` (tiled with DEEPINFER_RADIX_BANDS=1, PR #22).

`--tick-us 20` keeps a thread sleeping 20 us at a time for the whole run (the helper of DEEPINFER_KEEP_WARM=tick).
`--cache-limit-gib` sets MLX's buffer cache limit: 0.5 is what the harness uses, 1.0 what the engine uses.

Prints one header line, then the JSON lines of dosa_captured_ab.measure with `ballast_gib`, the swap in use and
the MLX peak above the ballast added. Run from the repo's virtualenv.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("repo", type=Path)
p.add_argument("--ballast-gib", type=float, default=0.0)
p.add_argument("--mode", action="append")
p.add_argument("--capture", action="append")
p.add_argument("--reps", type=int, default=6)
p.add_argument("--scan4", action="store_true", help="DEEPINFER_RADIX_SCAN4=1 for every arm")
p.add_argument("--tick-us", type=float, default=0.0)
p.add_argument("--cache-limit-gib", type=float, default=0.5, help="MLX buffer cache limit: 0.5 is the harness's, 1.0 the engine's")
p.add_argument("--overlay", type=Path, help="a directory whose deepinfer_mac package is used instead of the repo's")
a = p.parse_args()
sys.path[:0] = [str(a.repo), str(a.repo / "experiments")]
if a.overlay:
    sys.path.insert(0, str(a.overlay))
if a.scan4:
    os.environ["DEEPINFER_RADIX_SCAN4"] = "1"

import threading  # noqa: E402
import time  # noqa: E402

import mlx.core as mx  # noqa: E402

import dosa_captured_ab as ab  # noqa: E402
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return float(out.split("used =")[1].split("M")[0])


def mode_env(name: str) -> dict:
    if name.startswith("chunked@"):
        return dict(ab.MODES["chunked"], DEEPINFER_DENSE_CHUNK_KEYS=name.split("@")[1])
    if name == "pairs":
        return {"DEEPINFER_DOSA_MIN_KEYS": str(1 << 30), "DEEPINFER_DENSE_MODE": "auto", "DEEPINFER_M1_PRO_PAIRS": "1"}
    if name.endswith("+wide"):  # the opt-in of the overlay
        return dict(mode_env(name[:-5]), DEEPINFER_BLOCK_WIDE_REDUCE="1")
    if name == "queue":  # PR #15, opt-in; yields to the pressure rule
        return {"DEEPINFER_DOSA_MIN_KEYS": str(1 << 30), "DEEPINFER_DENSE_MODE": "auto", "DEEPINFER_INDEXER_QUEUE": "1"}
    if name == "bands":  # PR #22, opt-in selection kernel, on the tiled path
        return dict(ab.MODES["tiled"], DEEPINFER_RADIX_BANDS="1")
    return ab.MODES[name]


ab._MANAGED_ENV = tuple(ab._MANAGED_ENV) + ("DEEPINFER_M1_PRO_PAIRS", "DEEPINFER_BLOCK_WIDE_REDUCE", "DEEPINFER_INDEXER_QUEUE", "DEEPINFER_RADIX_BANDS")
real_device_info = mx.device_info
mx.device_info = lambda: (dict(real_device_info(), device_name="Apple M1 Pro")
                          if os.environ.get("DEEPINFER_M1_PRO_PAIRS") == "1" else real_device_info())

if a.tick_us:
    def tick(nap=a.tick_us / 1e6):
        while True:
            time.sleep(nap)
    threading.Thread(target=tick, daemon=True).start()

mx.set_cache_limit(int(a.cache_limit_gib * 2**30))
info = real_device_info()
ballast = []
left = int(a.ballast_gib * 2**30)
while left > 0:  # incompressible, touched pages, in 256 MiB arrays
    n = min(left, 256 << 20)
    ballast.append(mx.random.randint(0, 256, (n,), dtype=mx.uint8))
    mx.eval(ballast[-1])
    left -= n
mx.clear_cache()
base = mx.get_active_memory()
modes = a.mode or ["tiled", "block", "block_recompute", "chunked", "default", "dosa_pp"]
print(json.dumps(dict(header=True, device=info.get("device_name"), memory_gib=info["memory_size"] / 2**30,
                      recommended_gib=round(info["max_recommended_working_set_size"] / 2**30, 2),
                      ballast_gib=a.ballast_gib, active_gib=round(base / 2**30, 2), modes=modes, reps=a.reps,
                      scan4=a.scan4, tick_us=a.tick_us, cache_limit_gib=a.cache_limit_gib, swap_used_mb=swap_used_mb(), mlx=mx.__version__,
                      indexer=str(Path(sys.modules["deepinfer_mac.model.flash_indexer_mlx"].__file__).parent.parent.parent.name),
                      indexer_sha1=hashlib.sha1(Path(sys.modules["deepinfer_mac.model.flash_indexer_mlx"].__file__).read_bytes()).hexdigest()[:12])),
      flush=True)
with TemporaryDirectory(prefix="deepinfer-index-") as directory:
    out = Path(directory)
    unpack(DEFAULT, out)
    for capture in a.capture or ab.CAPTURES:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ab.measure(out / capture, a.reps, {m: mode_env(m) for m in modes})
        for line in buf.getvalue().splitlines():
            row = json.loads(line)
            row.update(ballast_gib=a.ballast_gib, scan4=a.scan4, tick_us=a.tick_us, cache_limit_gib=a.cache_limit_gib, swap_used_mb=swap_used_mb(),
                       cache_gib=round(mx.get_cache_memory() / 2**30, 3),
                       peak_above_ballast_gib=round((row["peak_mlx_bytes"] - base) / 2**30, 3),
                       paths=sorted({str(t["profile"].get("dense_mode")) for t in row["trials"]}))
            print(json.dumps(row), flush=True)
