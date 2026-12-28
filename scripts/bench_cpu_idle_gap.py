#!/usr/bin/env python3
"""How long may the performance cores sit idle before macOS lets their clock fall?

One thread alternates a fixed amount of work with a sleep, the way a compute thread does that waits
for the GPU between short bursts. For every sleep length the script reports the clock the work ran
at (cycles per second of CPU time on performance cores, from `thread_selfcounts`) and how long one
burst took. `--tick 50` adds a second thread that does nothing but sleep 50 us at a time.

No model, no root, standard library only. Apple silicon.

  python scripts/bench_cpu_idle_gap.py                 # one burst length, 14 sleep lengths: about 45 s
  python scripts/bench_cpu_idle_gap.py --tick 50       # the same with a helper that wakes every 50 us
  python scripts/bench_cpu_idle_gap.py --grid          # burst length x sleep length: about 2 minutes
"""
import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import threading
import time

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--burst-ms", type=float, nargs="+", default=[0.3], help="work per burst, in ms at the full clock")
ap.add_argument("--gap-us", type=float, nargs="+",
                default=[0, 20, 50, 100, 150, 200, 300, 400, 500, 750, 1000, 2000, 5000, 20000], help="sleep between bursts")
ap.add_argument("--grid", action="store_true", help="bursts of 0.03 to 10 ms against sleeps of 50 us to 5 ms")
ap.add_argument("--seconds", type=float, default=2.0, help="measured time per row")
ap.add_argument("--settle", type=float, default=0.8, help="time run before each row is measured")
ap.add_argument("--tick", type=float, default=0, metavar="US", help="run a helper thread that sleeps this long, over and over")
ap.add_argument("--tick-qos", choices=["default", "utility", "background"], help="QoS class of the helper thread")
ap.add_argument("--tick-process", action="store_true", help="run the helper in a child process instead of a thread")
ap.add_argument("--tick-child", type=float, help=argparse.SUPPRESS)
ap.add_argument("--label", default="", help="free text copied into the output")
ap.add_argument("--json", action="store_true", help="also print one JSON line per row")
a = ap.parse_args()

if a.tick_child:  # the helper of --tick-process
    nap = a.tick_child / 1e6
    while os.getppid() != 1:
        for _ in range(2000):
            time.sleep(nap)
    sys.exit(0)

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_kern = ctypes.CDLL("/usr/lib/system/libsystem_kernel.dylib")
QOS = dict(default=0x15, utility=0x11, background=0x09)


class _Counts(ctypes.Structure):
    _fields_ = [("instructions", ctypes.c_uint64), ("cycles", ctypes.c_uint64), ("user", ctypes.c_uint64), ("system", ctypes.c_uint64)]


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_tb = _Timebase()
_kern.mach_timebase_info(ctypes.byref(_tb))


def counts():
    """This thread's (instructions, cycles, CPU seconds) on performance cores and on efficiency cores."""
    buf = (_Counts * 2)()
    if _kern.thread_selfcounts(4, ctypes.byref(buf), ctypes.sizeof(buf)):  # 4: time and counters per performance level
        return None
    return [(b.instructions, b.cycles, (b.user + b.system) * _tb.numer / _tb.denom / 1e9) for b in buf]


def qos_now():
    cls, rel = ctypes.c_uint(), ctypes.c_int()
    _libc.pthread_self.restype = ctypes.c_void_p
    _libc.pthread_get_qos_class_np(ctypes.c_void_p(_libc.pthread_self()), ctypes.byref(cls), ctypes.byref(rel))
    return cls.value


def burst(n):
    x = 0
    for i in range(n):
        x += i
    return x


def sysctl(name):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def row(n, gap_us):
    nap = gap_us / 1e6
    end = time.perf_counter() + a.settle
    while time.perf_counter() < end:
        burst(n)
        if nap:
            time.sleep(nap)
    c0, t0, busy, bursts = counts(), time.perf_counter(), 0.0, 0
    end = t0 + a.seconds
    while True:
        s = time.perf_counter()
        burst(n)
        e = time.perf_counter()
        busy += e - s
        bursts += 1
        if nap:
            time.sleep(nap)
        if e >= end:
            break
    t1, c1 = time.perf_counter(), counts()
    out = dict(gap_us=gap_us, bursts=bursts, burst_us=busy / bursts * 1e6, idle_us=(t1 - t0 - busy) / bursts * 1e6, ghz=None, p_share=None, ipc=None)
    if c0 and c1:
        cpu_p, cpu_e = c1[0][2] - c0[0][2], c1[1][2] - c0[1][2]
        if cpu_p > 1e-3:
            out["ghz"] = (c1[0][1] - c0[0][1]) / cpu_p / 1e9
            out["ipc"] = (c1[0][0] - c0[0][0]) / max(1, c1[0][1] - c0[0][1])
        out["p_share"] = cpu_p / max(1e-9, cpu_p + cpu_e)
        if cpu_e > 1e-3:
            out["e_ghz"] = (c1[1][1] - c0[1][1]) / cpu_e / 1e9
    return out


stop = []
ticks = [0]


def ticker():
    if a.tick_qos:
        _libc.pthread_set_qos_class_self_np(QOS[a.tick_qos], 0)
    nap = a.tick / 1e6
    while not stop:
        time.sleep(nap)
        ticks[0] += 1


child = None
if a.tick and a.tick_process:
    child = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--tick-child", str(a.tick)])
elif a.tick:
    threading.Thread(target=ticker, daemon=True).start()

# How many loop iterations make one millisecond at the full clock: run flat out, then time a slice.
end = time.perf_counter() + 1.0
while time.perf_counter() < end:
    burst(20000)
per_ms = 0.0
for _ in range(5):  # the fastest of five slices, so a slice that was interrupted does not shorten every burst
    s = time.perf_counter()
    for _ in range(20):
        burst(20000)
    per_ms = max(per_ms, 20 * 20000 / (time.perf_counter() - s) / 1000)



def launcher():
    """Name of the nearest ancestor that is not a shell: sshd, Terminal, launchd, ... (environment variables can be inherited)."""
    pid = os.getppid()
    for _ in range(12):
        out = subprocess.run(["ps", "-o", "ppid=,comm=", "-p", str(pid)], capture_output=True, text=True).stdout.split(None, 1)
        if len(out) < 2:
            break
        name = os.path.basename(out[1].strip()).lstrip("-").split(":")[0]
        if name not in ("bash", "zsh", "sh", "fish", "login", "caffeinate", "nohup", "env", "time", "python", "python3", "Python") and not name.startswith("python"):
            return name
        pid = int(out[0])
    return "unknown"


launched = launcher()
helper = "none" if not a.tick else f"sleeps of {a.tick:g} us in a {'child process' if a.tick_process else 'thread'}" + (f" at {a.tick_qos} QoS" if a.tick_qos else "")
info = dict(model=sysctl("hw.model"), chip=sysctl("machdep.cpu.brand_string"), macos=platform.mac_ver()[0], python=platform.python_version(),
            power=subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.split("\n")[0].replace("Now drawing from ", "").strip("'"),
            launched_from=launched, helper=helper, label=a.label, loop_iterations_per_ms=round(per_ms), main_thread_qos=hex(qos_now()))
print(f"# {info['model']} ({info['chip']}), macOS {info['macos']}, {info['power']}, launched from {launched}, helper: {helper}" + (f", {a.label}" if a.label else ""))
if a.json:
    print(json.dumps(dict(kind="setup", **info)))

bursts_ms = [0.03, 0.1, 0.3, 1, 3, 10] if a.grid else a.burst_ms
gaps = [50, 200, 500, 1000, 5000] if a.grid else a.gap_us
print("| work per burst | sleep asked, us | idle per cycle, us | one burst took, us | clock on P cores, GHz | CPU time on P cores | x slower than no sleep |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for b in bursts_ms:
    n = max(1, int(per_ms * b))
    base = row(n, 0)
    for g in ([0] if a.grid else []) + list(gaps):
        r = base if g == 0 and not a.grid else row(n, g)
        if g == 0:
            base = r
        ghz = f"{r['ghz']:.2f}" if r["ghz"] else "-"
        share = f"{r['p_share']:.0%}" if r["p_share"] is not None else "-"
        print(f"| {b:g} ms | {g:g} | {r['idle_us']:.0f} | {r['burst_us']:.0f} | {ghz} | {share} | {r['burst_us'] / base['burst_us']:.2f} |", flush=True)
        if a.json:
            print(json.dumps(dict(kind="row", burst_ms=b, helper=helper, launched_from=launched, label=a.label, ticks=ticks[0], **r)), flush=True)
    again = row(n, 0)
    print(f"| {b:g} ms | 0 (again) | {again['idle_us']:.0f} | {again['burst_us']:.0f} | {again['ghz'] or 0:.2f} | - | {again['burst_us'] / base['burst_us']:.2f} |", flush=True)
stop.append(1)
if child:
    child.terminate()
    child.wait()
