"""One arm of the keep-warm power run.

A fresh process loads the slab with DEEPINFER_KEEP_WARM as the caller set it, then answers the six Tier 2 prompts
back to back with the expert cache kept across requests: once each to fill the cache, then again in the same order
for a fixed length of time. Every request is stamped with wall-clock times, so the 5-second telemetry log that runs
beside it can be cut to the arm. Prints one JSON line per request.

  DEEPINFER_KEEP_WARM=1 python experiments/kw_power.py ~/models/qwen3-30b-a3b-slab --cache 9 --arm p1-read
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import resource
import subprocess
import time
from pathlib import Path


def swap_used_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([0-9.]+)([MG])", out)
    return float(m.group(1)) * (1024 if m.group(2) == "G" else 1) if m else float("nan")


def keep_warm_mode(model):
    """False, "read", "tick" or "spin": what the engine's keep-warm helper does in this process."""
    warm = getattr(model, "keep_warm", None)
    if warm is None:
        return False
    if getattr(warm, "tick", False):
        return "tick"
    return "read" if getattr(warm, "read_from", None) is not None else "spin"


def core_counts():
    """The calling thread's (instructions, cycles, cpu seconds) on performance and on efficiency cores."""

    class Counts(ctypes.Structure):
        _fields_ = [("instructions", ctypes.c_uint64), ("cycles", ctypes.c_uint64), ("user", ctypes.c_uint64), ("system", ctypes.c_uint64)]

    class Timebase(ctypes.Structure):
        _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

    lib = ctypes.CDLL("/usr/lib/system/libsystem_kernel.dylib")
    tb, buf = Timebase(), (Counts * 2)()
    lib.mach_timebase_info(ctypes.byref(tb))
    lib.thread_selfcounts(4, ctypes.byref(buf), ctypes.sizeof(buf))  # THSC_TIME_CPI_PER_PERF_LEVEL
    return [(b.instructions, b.cycles, (b.user + b.system) * tb.numer / tb.denom / 1e9) for b in buf]


def core_delta(before, after) -> dict:
    out = {}
    for name, x, y in zip(("performance", "efficiency"), before, after):
        instructions, cycles, seconds = (b - a for a, b in zip(x, y))
        out[name] = dict(cpu_s=seconds, cycles=cycles, instructions=instructions, ghz=cycles / seconds / 1e9 if seconds > 1e-3 else None)
    return out


def cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)  # every thread of this process
    return usage.ru_utime + usage.ru_stime


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slab", type=Path)
    parser.add_argument("--cache", type=float, required=True, help="expert cache in GiB")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--timed-s", type=float, default=300, help="length of the timed phase after the fill round")
    parser.add_argument("--swap-limit-mb", type=float, default=512, help="end the arm once swap grows by this much")
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()

    import mlx.core as mx

    from deepinfer_mac.qwen_server import Backend, Chat
    from qwen_ssd_decode_ab import CASES, replay

    def emit(record):
        print(json.dumps(record), flush=True)

    mx.set_cache_limit(128 << 20)
    load_start = time.time()
    backend = Backend(args.slab.expanduser(), args.cache, 0, None)
    model, store = backend.model, backend.model.store
    names = list(CASES)
    try:
        list(backend.generate(Chat(messages=[dict(role="user", content="Hello!")], max_tokens=2)))
        swap_start = swap_used_mb()
        emit(dict(kind="arm", arm=args.arm, cache_gib=args.cache, keep_warm=keep_warm_mode(model),
                  env=os.environ.get("DEEPINFER_KEEP_WARM", ""), tokens=args.tokens, timed_s=args.timed_s, cases=names,
                  t_load_start=load_start, t_ready=time.time(), swap_used_mb=swap_start,
                  mlx_active_bytes=mx.get_active_memory()))
        clear_cache, index, timed_start = store.clear_cache, 0, None
        while True:
            phase = "fill" if index < len(names) else "timed"
            if phase == "timed" and timed_start is None:
                timed_start = time.time()
            if timed_start is not None and time.time() - timed_start >= args.timed_s:
                break
            name = names[index % len(names)]
            if index:
                store.clear_cache = lambda: None  # keep the experts of earlier requests, as a server that stays up does
            cpu, cores, started = cpu_seconds(), core_counts(), time.time()
            result = replay(backend, CASES[name], args.tokens)
            ended = time.time()
            cores, cpu = core_delta(cores, core_counts()), cpu_seconds() - cpu
            store.clear_cache = clear_cache
            swap = swap_used_mb()
            emit(dict(kind="run", arm=args.arm, phase=phase, order=index, case=name, cache_gib=args.cache,
                      keep_warm=keep_warm_mode(model), t_start=started, t_end=ended, process_cpu_s=cpu,
                      compute_thread=cores, keep_warm_reads=getattr(model.keep_warm, "reads", None), keep_warm_ticks=getattr(model.keep_warm, "ticks", None),
                      decode_tok_s=(len(result["tokens"]) - 1) / result["decode_s"] if result["decode_s"] else None,
                      swap_used_mb=swap, power=os.popen("pmset -g batt").read().splitlines()[0], **result))
            index += 1
            if swap - swap_start > args.swap_limit_mb:
                emit(dict(kind="guard", arm=args.arm, reason="swap_limit", swap_delta_mb=swap - swap_start))
                break
    finally:
        model.close()


if __name__ == "__main__":
    main()
