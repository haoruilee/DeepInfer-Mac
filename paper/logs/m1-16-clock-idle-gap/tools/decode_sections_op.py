"""Main-thread time split of one 64-token decode at a given expert-cache size (no profiler).

  python decode_sections.py <slab> <cache GiB> [case] [repeats]      (run from the repository root)
Wraps a few store and engine entry points with wall-clock counters that only count on the compute
thread, replays the prompt with the cache cleared (as qwen_ssd_decode_ab.replay does), and prints
one JSON line per repeat.  Sections nest: get_slots contains lookahead, lookahead and demand
contain prefetch_locked, prefetch_locked contains the slot walk.
"""
import json, os, resource, sys, threading, time
from pathlib import Path

sys.path.insert(0, "experiments")
sys.path.insert(0, "scripts")
import mlx.core as mx
import numpy
from deepinfer_mac.qwen_server import Backend, Chat, qwen as q
from deepinfer_mac import batch as BT
from qwen_ssd_decode_ab import CASES, replay

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("slab", type=Path)
ap.add_argument("cache", type=float)
ap.add_argument("case", nargs="?", default="explain")
ap.add_argument("repeats", nargs="?", type=int, default=2)
ap.add_argument("--use-gib", type=float, help="allocate the slab at <cache> but hand out only this many GiB of its slots")
ap.add_argument("--ballast-gib", type=float, default=0.0, help="extra Metal buffer kept alive and never used by any kernel")
ap.add_argument("--warm", action="store_true", help="keep the expert cache between repeats instead of clearing it")
ap.add_argument("--wired-gib", type=float, help="mx.set_wired_limit before the model loads")
ap.add_argument("--qos", choices=("interactive", "initiated", "default", "utility", "background"), help="pthread QoS class for the compute thread")
ap.add_argument("--tag", help="free label for how this process was launched (recorded as is)")
ap.add_argument("--rt-ms", type=float, help="real-time (time-constraint) policy for the compute thread with this period in ms")
ap.add_argument("--rt-comp", type=float, default=0.5, help="computation budget as a fraction of the period")
ap.add_argument("--workgroup-ms", type=float, help="join an os_workgroup interval and declare this per-token deadline in ms")
ap.add_argument("--spin", type=int, default=0, help="helper threads that keep a core busy without holding the GIL")
ap.add_argument("--spin-kind", choices=("sha256", "pbkdf2", "pread", "sleep"), default="sha256", help="pbkdf2 touches almost no memory; pread only reads the SSD (F_NOCACHE), almost no CPU; sleep only blocks and wakes")
ap.add_argument("--spin-read-kib", type=int, default=256, help="pread: bytes per read")
ap.add_argument("--spin-sleep-ms", type=float, default=0.0, help="pread: pause between reads")
ap.add_argument("--spin-file", help="pread: read this file instead of experts/L47.bin (e.g. /dev/zero, or a file on a RAM disk)")
ap.add_argument("--spin-window-mib", type=int, help="pread: cycle over this many MiB (needed for a raw device, whose size reads as 0)")
ap.add_argument("--spin-cached", action="store_true", help="pread: no F_NOCACHE and a 4 MiB window, so the page cache serves every read after the first pass")
ap.add_argument("--spin-sleep-us", type=float, default=50.0, help="sleep: length of each sleep in microseconds")
ap.add_argument("--ext-reader", choices=("sibling",), help="sibling: a child process reads the SSD (16 KiB, F_NOCACHE) for the whole decode; no helper thread here")
ap.add_argument("--spin-gate", choices=("gpu",), help="gpu: the helper is busy only while the compute thread waits for Metal")
ap.add_argument("--spin-duty", type=float, default=1.0, help="fraction of each 4 ms period the helper is busy")
ap.add_argument("--readahead", type=int, help="expert rows each layer may read ahead of demand (engine default 16); 0 turns every speculative read off")
ap.add_argument("--spin-qos", choices=("interactive", "initiated", "default", "utility", "background"), help="QoS class of the helper threads")
a = ap.parse_args()
slab_dir, cache, case, repeats = a.slab.expanduser(), a.cache, a.case, a.repeats
if a.wired_gib:
    mx.set_wired_limit(int(a.wired_gib * 2**30))
import ctypes, hashlib
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.pthread_self.restype = ctypes.c_void_p


def qos_now():
    cls, rel = ctypes.c_uint(), ctypes.c_int()
    _libc.pthread_get_qos_class_np(ctypes.c_void_p(_libc.pthread_self()), ctypes.byref(cls), ctypes.byref(rel))
    return cls.value


_kern = ctypes.CDLL("/usr/lib/system/libsystem_kernel.dylib")


class _TC(ctypes.Structure):
    _fields_ = [("instructions", ctypes.c_uint64), ("cycles", ctypes.c_uint64), ("user_mach", ctypes.c_uint64), ("system_mach", ctypes.c_uint64)]


class _TB(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_tb = _TB()
_kern.mach_timebase_info(ctypes.byref(_tb))


def core_counts():
    """This thread's (instructions, cycles, cpu seconds) on performance cores and on efficiency cores."""
    buf = (_TC * 2)()
    _kern.thread_selfcounts(4, ctypes.byref(buf), ctypes.sizeof(buf))  # THSC_TIME_CPI_PER_PERF_LEVEL
    return [(b.instructions, b.cycles, (b.user_mach + b.system_mach) * _tb.numer / _tb.denom / 1e9) for b in buf]


def core_delta(a, b):
    out = {}
    for name, x, y in zip(("p", "e"), a, b):
        di, dc, dt = y[0] - x[0], y[1] - x[1], y[2] - x[2]
        out[name] = dict(cpu_s=round(dt, 3), ghz=round(dc / dt / 1e9, 2) if dt > 1e-3 else None, ipc=round(di / dc, 2) if dc else None,
                         instructions_g=round(di / 1e9, 2))
    return out


qos_before = qos_now()
if a.qos:
    _libc.pthread_set_qos_class_self_np(dict(interactive=0x21, initiated=0x19, default=0x15, utility=0x11, background=0x09)[a.qos], 0)
qos_after = qos_now()
_kern.mach_absolute_time.restype = ctypes.c_uint64


def ticks(ms):
    return int(ms * 1e6 * _tb.denom / _tb.numer)


rt_rc = None
if a.rt_ms:
    class _RT(ctypes.Structure):
        _fields_ = [("period", ctypes.c_uint32), ("computation", ctypes.c_uint32), ("constraint", ctypes.c_uint32), ("preemptible", ctypes.c_int)]

    _libc.pthread_mach_thread_np.restype = ctypes.c_uint32
    _port = _libc.pthread_mach_thread_np(ctypes.c_void_p(_libc.pthread_self()))
    _policy = _RT(ticks(a.rt_ms), ticks(a.rt_ms * a.rt_comp), ticks(a.rt_ms), 1)
    rt_rc = _kern.thread_policy_set(_port, 2, ctypes.byref(_policy), 4)  # THREAD_TIME_CONSTRAINT_POLICY

wg, wg_rc = None, {}
if a.workgroup_ms:
    _at = ctypes.CDLL("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", use_errno=True)
    _wl = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    _at.AudioWorkIntervalCreate.restype = ctypes.c_void_p
    _at.AudioWorkIntervalCreate.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    _wl.os_workgroup_join.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _wl.os_workgroup_interval_start.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
    _wl.os_workgroup_interval_finish.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    wg = _at.AudioWorkIntervalCreate(b"deepinfer.decode", 32, None)  # OS_CLOCK_MACH_ABSOLUTE_TIME
    _wg_token = ctypes.create_string_buffer(128)
    wg_rc["create"] = bool(wg)
    wg_rc["join"] = _wl.os_workgroup_join(wg, _wg_token) if wg else None
    wg_rc["start_fail"] = wg_rc["finish_fail"] = 0


def wg_start():
    if wg:
        now = _kern.mach_absolute_time()
        if _wl.os_workgroup_interval_start(wg, now, now + ticks(a.workgroup_ms), None):
            wg_rc["start_fail"] += 1
            wg_rc["start_errno"] = ctypes.get_errno()


def wg_finish():
    if wg and _wl.os_workgroup_interval_finish(wg, None):
        wg_rc["finish_fail"] += 1
        wg_rc["finish_errno"] = ctypes.get_errno()


spin_stop = []
spin_reads = [0, 0]  # count, bytes


gate = threading.Event()


def open_read_file():
    """(fd, bytes per read, bytes of the file to cycle over, page-aligned buffer) for the pread helper."""
    import fcntl, mmap
    path = Path(a.spin_file).expanduser() if a.spin_file else Path(a.slab).expanduser() / "experts" / "L47.bin"
    fd = os.open(path, os.O_RDONLY)
    n = a.spin_read_kib << 10
    size = os.fstat(fd).st_size
    if not size:  # a raw device: reads are unbuffered already
        size = (a.spin_window_mib or 64) << 20
    elif not a.spin_cached:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    if a.spin_cached:
        size = min(size, 4 << 20)
    elif a.spin_window_mib:
        size = min(size, a.spin_window_mib << 20)
    return fd, n, size, mmap.mmap(-1, n)


def spin():
    if a.spin_qos:
        _libc.pthread_set_qos_class_self_np(dict(interactive=0x21, initiated=0x19, default=0x15, utility=0x11, background=0x09)[a.spin_qos], 0)
    if a.spin_kind == "sleep":  # blocks and wakes like the reader, with no I/O and almost no CPU
        nap = a.spin_sleep_us / 1e6
        while not spin_stop:
            if a.spin_gate:
                gate.wait(0.05)
                while gate.is_set():
                    time.sleep(nap)
                    spin_reads[0] += 1
            else:
                time.sleep(nap)
                spin_reads[0] += 1
        return
    if a.spin_gate and a.spin_kind == "pread":  # reads only while the compute thread waits for Metal
        fd, n, size, buf = open_read_file()
        off = 0
        while not spin_stop:
            gate.wait(0.05)
            while gate.is_set():
                spin_reads[1] += os.preadv(fd, [buf], off)
                spin_reads[0] += 1
                off = off + n if off + 2 * n <= size else 0
                if a.spin_sleep_ms:  # with --spin-cached: block as long as a device read would, without the device
                    time.sleep(a.spin_sleep_ms / 1000)
        os.close(fd)
        return
    if a.spin_gate:
        while not spin_stop:
            gate.wait(0.05)
            while gate.is_set():
                hashlib.pbkdf2_hmac("sha256", b"k", b"s", 400)  # about 0.1 ms, GIL released
        return
    if a.spin_kind == "pread":  # SSD reads that bypass the page cache, like the engine's expert readers
        fd, n, size, buf = open_read_file()
        off = 0
        while not spin_stop:
            spin_reads[1] += os.preadv(fd, [buf], off)  # GIL released
            spin_reads[0] += 1
            off = off + n if off + 2 * n <= size else 0
            if a.spin_sleep_ms:
                time.sleep(a.spin_sleep_ms / 1000)
        os.close(fd)
        return
    if a.spin_kind == "pbkdf2":
        while not spin_stop:
            start = time.perf_counter()
            hashlib.pbkdf2_hmac("sha256", b"k", b"s", max(1000, int(20000 * a.spin_duty)))  # about 4 ms x duty on an M1 P-core, GIL released
            if a.spin_duty < 1.0:
                time.sleep(max(0.0, (time.perf_counter() - start) * (1 / a.spin_duty - 1)))
        return
    if a.spin_duty >= 1.0:
        block = bytes(8 << 20)
        while not spin_stop:
            hashlib.sha256(block).digest()  # releases the GIL while hashing
        return
    block, period = bytes(256 << 10), 0.004
    while not spin_stop:
        start = time.perf_counter()
        while time.perf_counter() - start < period * a.spin_duty:
            hashlib.sha256(block).digest()
        rest = period - (time.perf_counter() - start)
        if rest > 0:
            time.sleep(rest)


if a.spin and a.spin_kind == "pread":
    os.close(open_read_file()[0])  # fail here, not in the helper thread, when the file is missing
for _ in range(a.spin):
    threading.Thread(target=spin, daemon=True).start()
ext = None
if a.ext_reader:
    import subprocess
    ext = subprocess.Popen([sys.executable, str(Path(__file__).with_name("ssd_reader.py")),
                            str(Path(a.slab).expanduser() / "experts" / "L47.bin"), str(a.spin_read_kib)],
                           stdout=subprocess.PIPE, text=True)
MAIN = threading.get_ident()
acc = {}
marks = []  # (start, end) of every wait for Metal on the compute thread


def spread(values):
    """Percentiles in microseconds, and the share of values above 200 us."""
    if not values:
        return None
    v = sorted(values)
    pick = lambda p: round(v[min(len(v) - 1, int(p * len(v)))] * 1e6)  # noqa: E731
    return dict(n=len(v), p10=pick(0.10), p25=pick(0.25), p50=pick(0.50), p75=pick(0.75), p90=pick(0.90), p99=pick(0.99),
                mean=round(sum(v) / len(v) * 1e6), over_200us=round(sum(x > 200e-6 for x in v) / len(v), 3), total_s=round(sum(v), 3))


def timed(owner, name, label):
    fn = getattr(owner, name)

    def wrap(*a, **k):
        if threading.get_ident() != MAIN:
            return fn(*a, **k)
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            d = acc.setdefault(label, [0, 0.0])
            d[0] += 1
            d[1] += time.perf_counter() - t
    setattr(owner, name, wrap)


class NP:  # engine-module numpy shim: np.array(mx_array) is where the compute thread waits for Metal
    def __getattr__(self, n):
        return getattr(numpy, n)

    @staticmethod
    def array(*a, **k):
        t = time.perf_counter()
        gate.set()
        try:
            return numpy.array(*a, **k)
        finally:
            gate.clear()
            end = time.perf_counter()
            marks.append((t, end))
            d = acc.setdefault("np_array_sync", [0, 0.0])
            d[0] += 1
            d[1] += end - t


q.flush_apfs_vnode_ubc(slab_dir / "experts")
if a.spin_file and not a.spin_cached and Path(a.spin_file).suffix == ".bin":
    q.flush_apfs_vnode_ubc(Path(a.spin_file).expanduser().parent)  # F_NOCACHE alone would still read pages left by the write
mx.set_cache_limit(128 << 20)
backend = Backend(slab_dir, cache, 0, None)
try:
    store = backend.model.store
    S = type(store)
    big = store.slabs["L00"]
    allocated_slots = big.slots
    if a.use_gib:
        big.slots = int(allocated_slots * a.use_gib / cache)
        big.free = list(range(big.slots))
    ballast = None
    if a.ballast_gib:
        ballast = mx.zeros((int(a.ballast_gib * 2**30) // 4,), dtype=mx.uint32)
        mx.eval(ballast)
    list(backend.generate(Chat(messages=[dict(role="user", content="Hello!")], max_tokens=2)))
    replay(backend, CASES[case], 64)
    for name, label in (("get_slots", "get_slots"), ("_queue_lookahead_locked", "lookahead"), ("_prefetch_locked", "prefetch_locked"),
                        ("reserve", "reserve"), ("reserve_add", "reserve_add"), ("demand", "demand_enter")):
        if hasattr(S, name):
            timed(S, name, label)
    if os.environ.get("FASTWALK"):
        def fast(self, slab, protect=frozenset()):  # same result as Store._evictable, one pass, no per-record future lookup
            pinned = slab.pins[0] | slab.pins[1] | set(slab.busy) | protect
            blocked = {k for k, f in self.inflight.items() if f is not None and not f.done()}
            if blocked:
                return [(k, s) for k, s in slab.lru.items() if s not in pinned and k not in blocked]
            return [(k, s) for k, s in slab.lru.items() if s not in pinned]
        S._evictable = fast
    walk = S._evictable
    take = S._take_slots

    def evictable(self, slab, protect=frozenset()):
        d = acc.setdefault("walks", [0, 0.0])
        d[0] += 1
        return walk(self, slab, protect)

    def take_slots(self, slab, count, optional, protect, key):  # generator: time spent producing slots
        gen = take(self, slab, count, optional, protect, key)
        d = acc.setdefault("take_slots", [0, 0.0])
        d[0] += 1
        while True:
            t = time.perf_counter()
            try:
                slot = next(gen)
            except StopIteration:
                d[1] += time.perf_counter() - t
                return
            d[1] += time.perf_counter() - t
            yield slot
    S._evictable, S._take_slots = evictable, take_slots
    timed(BT, "_update_anchors", "update_anchors")
    q.np = NP()
    timed(type(next(iter(backend.model.layers.values()))), "ffn_forward", "ffn_forward")
    model = backend.model
    if a.readahead is not None:
        for layer in model.layers.values():
            layer.readahead = a.readahead
        if not a.readahead:
            model.activation_readahead = 0
    prompt = backend.encode(Chat(messages=[dict(role="user", content=CASES[case])], max_tokens=64))[1]
    for i in range(repeats):
        if not a.warm or i == 0:
            store.clear_cache()
            for layer in model.layers.values():
                layer.forecast = q._ActivationForecast()
        acc.clear()
        stream = q.slab_greedy_steps(model, prompt, 64)
        tokens, intervals = [], []
        previous = time.perf_counter()
        try:
            wg_start()
            for token, _ in stream:
                wg_finish()
                wg_start()
                now = time.perf_counter()
                intervals.append(now - previous)
                previous = now
                if not tokens:
                    stats0, acc0 = store.stats.copy(), {k: list(v) for k, v in acc.items()}
                    ru0, cpu0 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
                    cores0 = core_counts()
                    reads0 = list(spin_reads)
                    mark0 = len(marks)
                tokens.append(token)
                if token == backend.eos:
                    break
        finally:
            wg_finish()
            stream.close()
        ru1, cpu1 = resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
        cores1 = core_counts()
        reads1 = list(spin_reads)
        store.spec_pool.submit(lambda: None).result()
        stats1 = store.stats.copy()
        seen = marks[mark0:]
        metal_wait_us = spread([e - b for b, e in seen])
        between_waits_us = spread([seen[j + 1][0] - seen[j][1] for j in range(len(seen) - 1)])
        dec = {k: (v[0] - acc0.get(k, [0, 0.0])[0], v[1] - acc0.get(k, [0, 0.0])[1]) for k, v in sorted(acc.items())}
        decode_s, wait_s = sum(intervals[1:]), stats1["wait_s"] - stats0["wait_s"]
        print(json.dumps(dict(cache_gib=cache, case=case, repeat=i, fastwalk=bool(os.environ.get('FASTWALK')), slots=big.slots, allocated_slots=allocated_slots, request_limit=big.request_limit, cached=len(big.lru), use_gib=a.use_gib, readahead=a.readahead, ballast_gib=a.ballast_gib, qos=a.qos, qos_before=qos_before, qos_after=qos_after, tag=a.tag, rt_ms=a.rt_ms, rt_comp=a.rt_comp if a.rt_ms else None, rt_rc=rt_rc, workgroup_ms=a.workgroup_ms, workgroup=dict(wg_rc) if wg_rc else None, spin=a.spin, spin_duty=a.spin_duty, spin_qos=a.spin_qos, spin_gate=a.spin_gate, spin_kind=a.spin_kind if a.spin else None, spin_reads=reads1[0] - reads0[0], spin_read_gib=round((reads1[1] - reads0[1]) / 2**30, 3), spin_read_kib=a.spin_read_kib, spin_sleep_ms=a.spin_sleep_ms, spin_file=a.spin_file, spin_cached=a.spin_cached, spin_window_mib=a.spin_window_mib, spin_sleep_us=a.spin_sleep_us if a.spin_kind == "sleep" else None, ext_reader=a.ext_reader, np_sync_s=round(dec.get("np_array_sync", (0, 0.0))[1], 3), metal_wait_us=metal_wait_us, between_waits_us=between_waits_us, warm=a.warm, wired_gib=a.wired_gib, active_gib=round(mx.get_active_memory() / 2**30, 2), peak_gib=round(mx.get_peak_memory() / 2**30, 2),
                              first_s=round(intervals[0], 3), decode_s=round(decode_s, 3), wait_s=round(wait_s, 3),
                              other_s=round(decode_s - wait_s, 3), main_cores=core_delta(cores0, cores1), main_cpu_s=round(cpu1 - cpu0, 3), proc_user_s=round(ru1.ru_utime - ru0.ru_utime, 3), proc_sys_s=round(ru1.ru_stime - ru0.ru_stime, 3), minflt=ru1.ru_minflt - ru0.ru_minflt, majflt=ru1.ru_majflt - ru0.ru_majflt, nvcsw=ru1.ru_nvcsw - ru0.ru_nvcsw, nivcsw=ru1.ru_nivcsw - ru0.ru_nivcsw, misses=stats1["misses"] - stats0["misses"],
                              hits=stats1["hits"] - stats0["hits"], evicted=stats1.get("lifecycle_evict", 0) - stats0.get("lifecycle_evict", 0),
                              spec_gib=round((stats1["spec_bytes"] - stats0["spec_bytes"]) / 2**30, 3), tokens=tokens,
                              decode_sections={k: dict(calls=v[0], s=round(v[1], 3)) for k, v in dec.items()})), flush=True)
finally:
    spin_stop.append(1)
    if ext:
        ext.terminate()
        print(json.dumps(dict(kind="ext_reader", how=a.ext_reader, read_kib=a.spin_read_kib, report=ext.communicate()[0].strip())), flush=True)
    backend.model.close()
