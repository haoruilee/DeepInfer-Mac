"""Expert-cache sweep for Macs whose RAM is smaller than the model (e.g. 16 GiB with Qwen3-30B-A3B).

Wraps the Tier 2 measurement in `qwen_ssd_decode_ab.replay` unchanged and adds what a tight-memory
host needs around it: one fresh process per cache size, a cold page cache before each arm, swap /
compressor / footprint snapshots around every request, and a guard that ends an arm once it starts
swapping instead of letting it write to the SSD for minutes.

  python experiments/entry_mac_sweep.py sweep ~/models/qwen3-30b-a3b-slab --cache 0.5 --cache 4 --cache 8 \
      --tokens 64 --repeat 2 --out experiments/results/entry-mac.jsonl

`--persist` keeps the expert cache across the requests of one arm (the upstream replay clears it
before every request), which is what a server that stays up sees.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from importlib.metadata import version
from pathlib import Path

SWAP_GUARD_EXIT, TTFT_GUARD_EXIT = 75, 76
VM_KEYS = {"Pageouts": "pageouts", "Pageins": "pageins", "Swapouts": "swapouts", "Swapins": "swapins",
           "Compressions": "compressions", "Decompressions": "decompressions",
           "Pages occupied by compressor": "compressor_pages"}


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def swap_used_mb() -> float:
    m = re.search(r"used = ([0-9.]+)([MG])", sh("sysctl", "-n", "vm.swapusage"))
    return float(m.group(1)) * (1024 if m.group(2) == "G" else 1) if m else float("nan")


def vm_counters() -> dict:
    out = sh("vm_stat")
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    found = {VM_KEYS[k]: int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.$", out, re.M) if k in VM_KEYS}
    found["compressor_bytes"] = found.pop("compressor_pages", 0) * page
    return found


class _RUsageV2(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
        "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time",
        "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins",
        "child_elapsed_abstime", "diskio_bytesread", "diskio_byteswritten")]


_libproc = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib", use_errno=True)


def process_usage(pid: int | None = None) -> dict:
    """This process's physical footprint and cumulative disk bytes, as Activity Monitor accounts them."""
    info = _RUsageV2()
    if _libproc.proc_pid_rusage(pid or os.getpid(), 2, ctypes.byref(info)) != 0:
        return {}
    return dict(footprint_bytes=info.phys_footprint, disk_read_bytes=info.diskio_bytesread,
                disk_written_bytes=info.diskio_byteswritten)


def system_snapshot() -> dict:
    return dict(swap_used_mb=swap_used_mb(), load1=os.getloadavg()[0],
                pressure_level=int(sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level") or 0),
                **vm_counters(), **process_usage())


def diff(after: dict, before: dict) -> dict:
    return {k: after[k] - before[k] for k in before if k in after and k not in ("pressure_level", "footprint_bytes", "load1")}


class Guard(threading.Thread):
    """Samples swap and footprint once a second; ends the process when an arm starts swapping or stalls."""

    def __init__(self, swap_limit_mb: float, ttft_limit_s: float, emit):
        super().__init__(daemon=True)
        self.swap_limit_mb, self.ttft_limit_s, self.emit = swap_limit_mb, ttft_limit_s, emit
        self.swap_start = swap_used_mb()
        self.peak_footprint = 0
        self.peak_swap_delta = 0.0
        self.waiting_since = None  # set while a request has produced no token yet
        self.context = {}

    def run(self):
        while True:
            time.sleep(1.0)
            self.peak_footprint = max(self.peak_footprint, process_usage().get("footprint_bytes", 0))
            self.peak_swap_delta = max(self.peak_swap_delta, swap_used_mb() - self.swap_start)
            stalled = self.waiting_since is not None and time.perf_counter() - self.waiting_since > self.ttft_limit_s
            if self.peak_swap_delta > self.swap_limit_mb or stalled:
                self.emit(dict(kind="guard", reason="first_token_timeout" if stalled else "swap_limit",
                               swap_delta_mb=self.peak_swap_delta, peak_footprint_bytes=self.peak_footprint,
                               **self.context))
                os._exit(TTFT_GUARD_EXIT if stalled else SWAP_GUARD_EXIT)


QOS_CLASSES = dict(interactive=0x21, initiated=0x19, default=0x15, utility=0x11, background=0x09)


def set_qos(name):
    """Set the calling thread's pthread QoS class; returns the class before and after (0 is unspecified)."""
    import ctypes

    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    lib.pthread_self.restype = ctypes.c_void_p

    def current():
        cls, rel = ctypes.c_uint(), ctypes.c_int()
        lib.pthread_get_qos_class_np(ctypes.c_void_p(lib.pthread_self()), ctypes.byref(cls), ctypes.byref(rel))
        return cls.value

    before = current()
    if name:
        lib.pthread_set_qos_class_self_np(QOS_CLASSES[name], 0)
    return before, current()


def keep_warm_mode(model):
    """False, "read" or "spin": what the engine's keep-warm helper does in this process."""
    warm = getattr(model, "keep_warm", None)
    if warm is None:
        return False
    return "read" if getattr(warm, "read_from", None) is not None else "spin"


def keep_busy(threads: int):
    """Start helper threads that keep a core busy without holding the GIL (a key-derivation loop that touches almost no memory).

    The compute thread sleeps while Metal runs each layer, so on an otherwise idle machine the performance
    cluster's clock drops between its short bursts. Returns a list; append to it to stop the helpers."""
    import hashlib

    stop: list = []

    def spin():
        while not stop:
            hashlib.pbkdf2_hmac("sha256", b"k", b"s", 20000)  # a few ms of pure CPU with the GIL released; touches almost no memory

    for _ in range(threads):
        threading.Thread(target=spin, daemon=True).start()
    return stop


def core_counts():
    """The calling thread's (instructions, cycles, cpu seconds) on performance and on efficiency cores."""
    import ctypes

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


def worker(args) -> None:
    import mlx.core as mx

    from deepinfer_mac.qwen_server import Backend, Chat, qwen as q
    from qwen_ssd_decode_ab import CASES, replay

    def emit(record):
        print(json.dumps(record), flush=True)

    slab = args.slab.expanduser()
    q.flush_apfs_vnode_ubc(slab / "experts")  # Backend loads with cold_start=False
    guard = Guard(args.swap_limit_mb, args.first_token_limit_s, emit)
    guard.context = dict(cache_gib=args.cache[0], arm=args.arm)
    guard.start()
    mx.set_cache_limit(128 << 20)
    qos_before, qos_after = set_qos(args.qos)
    busy_stop = keep_busy(args.keep_busy)
    if args.wired_limit_gib is not None:
        info = (getattr(mx, "device_info", None) or mx.metal.device_info)()  # 0: the device's recommended working set
        mx.set_wired_limit(int(args.wired_limit_gib * (1 << 30)) if args.wired_limit_gib > 0 else info["max_recommended_working_set_size"])
    load_start = time.perf_counter()
    backend = Backend(slab, args.cache[0], 0, None)
    model, store = backend.model, backend.model.store
    try:
        list(backend.generate(Chat(messages=[dict(role="user", content="Hello!")], max_tokens=2)))
        emit(dict(kind="arm", arm=args.arm, cache_gib=args.cache[0], slots=store.slabs["L00"].slots,
                  record_bytes=store.layouts["L00"].nbytes, policy=store.POLICY, page_cache=store.PAGE_CACHE,
                  persist=args.persist, load_s=time.perf_counter() - load_start, wired_limit_gib=args.wired_limit_gib,
                  qos=args.qos, qos_before=qos_before, qos_after=qos_after, keep_busy=args.keep_busy,
                  keep_warm=keep_warm_mode(model),
                  mlx_active_bytes=mx.get_active_memory(), mlx_cache_bytes=mx.get_cache_memory(), **system_snapshot()))
        clear_cache = store.clear_cache
        for index, name in enumerate(args.case):
            if args.persist and index:
                store.clear_cache = lambda: None  # keep experts from earlier requests of this arm
            before = system_snapshot()
            guard.waiting_since = time.perf_counter()
            cores = core_counts()
            result = replay(backend, CASES[name], args.tokens)
            cores = core_delta(cores, core_counts())
            guard.waiting_since = None
            store.clear_cache = clear_cache
            after = system_snapshot()
            emit(dict(kind="run", arm=args.arm, case=name, order=index, cache_gib=args.cache[0], persist=args.persist,
                      keep_busy=args.keep_busy, keep_warm=keep_warm_mode(model), qos=args.qos,
                      compute_thread=cores, power=sh("pmset", "-g", "batt").splitlines()[0],
                      decode_tok_s=(len(result["tokens"]) - 1) / result["decode_s"] if result["decode_s"] else None,
                      system=diff(after, before), footprint_bytes=after.get("footprint_bytes"),
                      peak_footprint_bytes=guard.peak_footprint, pressure_level=after["pressure_level"],
                      load1_before=before["load1"], load1_after=after["load1"], **result))
    finally:
        busy_stop.append(True)
        model.close()


def environment(args) -> dict:
    import mlx.core as mx

    repo = Path(__file__).resolve().parents[1]
    return dict(kind="environment", chip=sh("sysctl", "-n", "machdep.cpu.brand_string"), model=sh("sysctl", "-n", "hw.model"),
                memory_bytes=int(sh("sysctl", "-n", "hw.memsize")), macos=platform.mac_ver()[0],
                mlx=version("mlx"), device=mx.device_info(), git=sh("git", "-C", str(repo), "rev-parse", "--short", "HEAD"),
                power=sh("pmset", "-g", "batt").splitlines()[0], swap_used_mb=swap_used_mb(),
                disk_free_gb=round(os.statvfs(args.slab.expanduser()).f_bavail * os.statvfs(args.slab.expanduser()).f_frsize / 1e9, 1),
                tokens=args.tokens, cases=args.case, persist=args.persist, repeat=args.repeat,
                swap_limit_mb=args.swap_limit_mb, first_token_limit_s=args.first_token_limit_s,
                wired_limit_gib=args.wired_limit_gib)


def sweep(args) -> None:
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    sizes = sorted(set(args.cache))
    tripped: dict[float, int] = {}
    with out.open("a") as log:
        def write(line: str):
            log.write(line if line.endswith("\n") else line + "\n")
            log.flush()

        write(json.dumps(environment(args)))
        for repeat in range(args.repeat):
            for size in sizes if repeat % 2 == 0 else sizes[::-1]:  # A B .. B A across repeats
                if any(size >= bad for bad in tripped):
                    continue  # a smaller cache already swapped or stalled
                arm = f"c{size:g}-r{repeat}" + (f"-w{args.wired_limit_gib:g}" if args.wired_limit_gib is not None else "") + (f"-q{args.qos}" if args.qos else "") + (f"-k{args.keep_busy}" if args.keep_busy else "") + {"0": "", "1": "-read", "spin": "-spin"}[args.keep_warm]
                cmd = [sys.executable, __file__, "worker", str(args.slab), "--cache", str(size), "--tokens", str(args.tokens),
                       "--arm", arm, "--swap-limit-mb", str(args.swap_limit_mb),
                       "--first-token-limit-s", str(args.first_token_limit_s)]
                cmd += [x for name in args.case for x in ("--case", name)] + (["--persist"] if args.persist else [])
                cmd += ["--wired-limit-gib", str(args.wired_limit_gib)] if args.wired_limit_gib is not None else []
                cmd += ["--qos", args.qos] if args.qos else []
                cmd += ["--keep-busy", str(args.keep_busy)] if args.keep_busy else []
                env = dict(os.environ, DEEPINFER_KEEP_WARM=args.keep_warm)
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env)
                for line in proc.stdout:
                    if line.startswith("{"):
                        write(line)
                code = proc.wait()
                print(f"[sweep] {arm}: exit {code}", flush=True)
                if code in (SWAP_GUARD_EXIT, TTFT_GUARD_EXIT):
                    tripped[size] = code
                elif code:
                    write(json.dumps(dict(kind="error", arm=arm, cache_gib=size, exit=code)))
        write(json.dumps(summarize(out)))


def summarize(path: Path) -> dict:
    """Greedy token IDs must not depend on the cache size; report where they do."""
    runs = [r for r in map(json.loads, path.read_text().splitlines()) if r.get("kind") == "run"]
    by_case: dict[str, set] = {}
    for r in runs:
        by_case.setdefault(r["case"], set()).add(tuple(r["tokens"]))
    return dict(kind="summary", runs=len(runs), token_ids_identical={k: len(v) == 1 for k, v in by_case.items()},
                swap_free_runs=sum(r["system"].get("swapouts", 0) == 0 and r["system"].get("swap_used_mb", 0) <= 0 for r in runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("sweep", "worker"))
    parser.add_argument("slab", type=Path)
    parser.add_argument("--cache", type=float, action="append", required=True, help="expert cache in GiB; repeat for a sweep")
    parser.add_argument("--case", action="append", help="prompt name from qwen_ssd_decode_ab.CASES (default: its four)")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--persist", action="store_true", help="keep the expert cache across the requests of an arm")
    parser.add_argument("--qos", choices=tuple(QOS_CLASSES), help="pthread QoS class for the compute thread (default: inherit from the launcher)")
    parser.add_argument("--keep-warm", nargs="?", const="1", default="0", choices=("0", "1", "spin"),
                        help="run the arms with this DEEPINFER_KEEP_WARM (deepinfer_mac/cpu_warm.py): 1 reads, spin spins")
    parser.add_argument("--keep-busy", type=int, default=0, help="helper threads that keep a core busy during the run (0: none)")
    parser.add_argument("--wired-limit-gib", type=float, help="call mx.set_wired_limit with this many GiB before loading (default: MLX's own)")
    parser.add_argument("--swap-limit-mb", type=float, default=4096, help="end an arm once swap grows by this much")
    parser.add_argument("--first-token-limit-s", type=float, default=1800)
    parser.add_argument("--arm", default="")
    parser.add_argument("--out", type=Path, default=Path("experiments/results/entry-mac-sweep.jsonl"))
    args = parser.parse_args()
    args.case = args.case or ["explain", "story", "code", "zh"]
    worker(args) if args.mode == "worker" else sweep(args)


if __name__ == "__main__":
    main()
