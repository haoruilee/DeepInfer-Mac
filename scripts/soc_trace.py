#!/usr/bin/env python3
"""Non-root Apple-silicon SoC trace: GPU / CPU-cluster performance-state residency, energy, die
temperature and thermal-pressure level.

`powermetrics` needs root; the same counters are readable from user space through libIOReport
(GPU and CPU performance states, the energy model), the HID temperature sensors and the
`com.apple.system.thermalpressurelevel` notify key. This module reads them with ctypes only.

  python -I scripts/soc_trace.py --list                      # channels, state names, sensors
  python -I scripts/soc_trace.py --interval 0.25 > soc.jsonl   # one JSON line per interval

Other scripts can use `SocSampler` to sample in a background thread.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import re
import signal
import subprocess
import threading
import time

vp = C.c_void_p
UTF8 = 0x08000100
IDLE_STATES = ("IDLE", "DOWN", "OFF")
ENERGY_CHANNELS = ("GPU Energy", "CPU Energy", "ECPU", "PCPU", "DRAM")
GROUPS = (
    ("Energy Model", None),
    ("CPU Stats", "CPU Complex Performance States"),
    ("GPU Stats", "GPU Performance States"),
)

_LIBS = None


def _sig(fn, res, args):
    fn.restype, fn.argtypes = res, args


def _libs():
    """Load CoreFoundation / IOReport / IOKit once; raises OSError off macOS."""
    global _LIBS
    if _LIBS is not None:
        return _LIBS
    cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ior = C.CDLL("/usr/lib/libIOReport.dylib")
    iok = C.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    libc = C.CDLL(None)
    _sig(cf.CFStringCreateWithCString, vp, [vp, C.c_char_p, C.c_uint32])
    _sig(cf.CFStringGetCString, C.c_bool, [vp, C.c_char_p, C.c_long, C.c_uint32])
    _sig(cf.CFDictionaryGetValue, vp, [vp, vp])
    _sig(cf.CFDictionaryGetCount, C.c_long, [vp])
    _sig(cf.CFDictionaryCreateMutableCopy, vp, [vp, C.c_long, vp])
    _sig(cf.CFDictionaryCreate, vp, [vp, C.POINTER(vp), C.POINTER(vp), C.c_long, vp, vp])
    _sig(cf.CFNumberCreate, vp, [vp, C.c_long, vp])
    _sig(cf.CFArrayGetCount, C.c_long, [vp])
    _sig(cf.CFArrayGetValueAtIndex, vp, [vp, C.c_long])
    _sig(cf.CFRelease, None, [vp])
    _sig(ior.IOReportCopyChannelsInGroup, vp, [vp, vp, C.c_uint64, C.c_uint64, C.c_uint64])
    _sig(ior.IOReportMergeChannels, None, [vp, vp, vp])
    _sig(ior.IOReportCreateSubscription, vp, [vp, vp, C.POINTER(vp), C.c_uint64, vp])
    _sig(ior.IOReportCreateSamples, vp, [vp, vp, vp])
    _sig(ior.IOReportCreateSamplesDelta, vp, [vp, vp, vp])
    _sig(ior.IOReportChannelGetGroup, vp, [vp])
    _sig(ior.IOReportChannelGetSubGroup, vp, [vp])
    _sig(ior.IOReportChannelGetChannelName, vp, [vp])
    _sig(ior.IOReportChannelGetUnitLabel, vp, [vp])
    _sig(ior.IOReportStateGetCount, C.c_int32, [vp])
    _sig(ior.IOReportStateGetNameForIndex, vp, [vp, C.c_int32])
    _sig(ior.IOReportStateGetResidency, C.c_int64, [vp, C.c_int32])
    _sig(ior.IOReportSimpleGetIntegerValue, C.c_int64, [vp, C.c_int32])
    _sig(iok.IOHIDEventSystemClientCreate, vp, [vp])
    _sig(iok.IOHIDEventSystemClientSetMatching, C.c_int, [vp, vp])
    _sig(iok.IOHIDEventSystemClientCopyServices, vp, [vp])
    _sig(iok.IOHIDServiceClientCopyProperty, vp, [vp, vp])
    _sig(iok.IOHIDServiceClientCopyEvent, vp, [vp, C.c_int64, C.c_int32, C.c_int64])
    _sig(iok.IOHIDEventGetFloatValue, C.c_double, [vp, C.c_int32])
    _LIBS = (cf, ior, iok, libc)
    return _LIBS


def _cfs(text: str):
    return _libs()[0].CFStringCreateWithCString(None, text.encode(), UTF8)


def _pys(ref) -> str:
    if not ref:
        return ""
    buf = C.create_string_buffer(256)
    return buf.value.decode() if _libs()[0].CFStringGetCString(ref, buf, 256, UTF8) else ""


def dvfs_tables() -> dict[str, list[int]]:
    """Raw performance-state frequency tables from the device tree (`GPU` is in Hz; index = P-state)."""
    out: dict[str, list[int]] = {}
    try:
        txt = subprocess.run(["ioreg", "-p", "IODeviceTree", "-n", "pmgr", "-r", "-w0"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return out
    for key, name in (("voltage-states1-sram", "ECPU"), ("voltage-states5-sram", "PCPU"), ("voltage-states9", "GPU")):
        m = re.search(r'"%s" = <([0-9a-f]+)>' % re.escape(key), txt)
        if m:
            raw = bytes.fromhex(m.group(1))
            out[name] = [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw) - 7, 8)]
    return out


def gpu_on_time_mhz(residency: dict[str, float], gpu_hz: list[int]) -> tuple[float, float, float]:
    """-> (residency-weighted MHz over powered-on time, share of on-time in the top state, on fraction)."""
    on = {n: r for n, r in residency.items() if n not in IDLE_STATES and r > 0}
    total = sum(on.values())
    if total <= 0 or not gpu_hz:
        return 0.0, 0.0, 0.0
    top = len(gpu_hz) - 1
    mhz = sum(gpu_hz[min(top, int(n[1:]))] / 1e6 * r for n, r in on.items()) / total
    return mhz, on.get(f"P{top}", 0.0) / total, total / (total + sum(r for n, r in residency.items() if n in IDLE_STATES))


class SocReader:
    """Delta reader over IOReport plus temperature / thermal-pressure probes."""

    def __init__(self):
        cf, ior, iok, libc = _libs()
        merged = None
        for group, sub in GROUPS:
            ch = ior.IOReportCopyChannelsInGroup(_cfs(group), _cfs(sub) if sub else None, 0, 0, 0)
            if not ch:
                continue
            if merged is None:
                merged = ch
            else:
                ior.IOReportMergeChannels(merged, ch, None)
                cf.CFRelease(ch)
        if merged is None:
            raise OSError("no IOReport channels")
        self._chan = cf.CFDictionaryCreateMutableCopy(None, cf.CFDictionaryGetCount(merged), merged)
        cf.CFRelease(merged)
        out = vp()
        self._sub = ior.IOReportCreateSubscription(None, self._chan, C.byref(out), 0, None)
        if not self._sub:
            raise OSError("IOReportCreateSubscription failed")
        self._key = _cfs("IOReportChannels")
        self.tables = dvfs_tables()
        self._sensors = self._temp_sensors()
        self._ptok = C.c_int(0)
        if libc.notify_register_check(b"com.apple.system.thermalpressurelevel", C.byref(self._ptok)) != 0:
            self._ptok = None
        self._prev = ior.IOReportCreateSamples(self._sub, self._chan, None)
        self._t_prev = time.time()

    def _temp_sensors(self):
        cf, _, iok, _ = _libs()
        page, usage = C.c_int32(0xFF00), C.c_int32(5)
        keys = (vp * 2)(_cfs("PrimaryUsagePage"), _cfs("PrimaryUsage"))
        vals = (vp * 2)(cf.CFNumberCreate(None, 3, C.byref(page)), cf.CFNumberCreate(None, 3, C.byref(usage)))
        kcb = C.addressof(C.c_char.in_dll(cf, "kCFTypeDictionaryKeyCallBacks"))
        vcb = C.addressof(C.c_char.in_dll(cf, "kCFTypeDictionaryValueCallBacks"))
        client = iok.IOHIDEventSystemClientCreate(None)
        if not client:
            return []
        iok.IOHIDEventSystemClientSetMatching(client, cf.CFDictionaryCreate(None, keys, vals, 2, kcb, vcb))
        services = iok.IOHIDEventSystemClientCopyServices(client)
        if not services:
            return []
        return [(_pys(iok.IOHIDServiceClientCopyProperty(sv, _cfs("Product"))), sv)
                for sv in (cf.CFArrayGetValueAtIndex(services, i) for i in range(cf.CFArrayGetCount(services)))]

    def temperatures(self, raw: bool = False) -> dict[str, float]:
        """Hottest reading per sensor family in deg C (`die` = PMU tdie*, `gpu` / `pcpu` / `ecpu` where present)."""
        cf, _, iok, _ = _libs()
        fam: dict[str, float] = {}
        for name, sv in self._sensors:
            ev = iok.IOHIDServiceClientCopyEvent(sv, 15, 0, 0)
            if not ev:
                continue
            v = iok.IOHIDEventGetFloatValue(ev, 15 << 16)
            cf.CFRelease(ev)
            if not 0.0 < v < 150.0:
                continue
            key = name if raw else ("gpu" if "GPU" in name else "pcpu" if "pACC" in name else "ecpu" if "eACC" in name
                                    else "nand" if "NAND" in name else "die" if "tdie" in name else None)
            if key:
                fam[key] = max(fam.get(key, 0.0), round(v, 1))
        return fam

    def thermal_pressure(self):
        """macOS thermal-pressure level (0 = nominal) or None."""
        if self._ptok is None:
            return None
        st = C.c_uint64(0)
        return int(st.value) if _libs()[3].notify_get_state(self._ptok, C.byref(st)) == 0 else None

    def channels(self):
        """[(group, subgroup, channel, unit, [state names])] for --list."""
        cf, ior, _, _ = _libs()
        cur = ior.IOReportCreateSamples(self._sub, self._chan, None)
        arr = cf.CFDictionaryGetValue(cur, self._key)
        out = []
        for i in range(cf.CFArrayGetCount(arr)):
            it = cf.CFArrayGetValueAtIndex(arr, i)
            n = ior.IOReportStateGetCount(it) if _pys(ior.IOReportChannelGetGroup(it)) != "Energy Model" else 0
            out.append((_pys(ior.IOReportChannelGetGroup(it)), _pys(ior.IOReportChannelGetSubGroup(it)),
                        _pys(ior.IOReportChannelGetChannelName(it)), _pys(ior.IOReportChannelGetUnitLabel(it)).strip(),
                        [_pys(ior.IOReportStateGetNameForIndex(it, j)) for j in range(max(0, n))]))
        cf.CFRelease(cur)
        return out

    def sample(self, temps: bool = False) -> dict:
        """Counters accumulated since the previous call."""
        cf, ior, _, _ = _libs()
        cur = ior.IOReportCreateSamples(self._sub, self._chan, None)
        t = time.time()
        delta = ior.IOReportCreateSamplesDelta(self._prev, cur, None)
        dt = max(1e-6, t - self._t_prev)
        rec: dict = {"t": round(t, 3), "dt": round(dt, 4)}
        arr = cf.CFDictionaryGetValue(delta, self._key)
        for i in range(cf.CFArrayGetCount(arr)):
            it = cf.CFArrayGetValueAtIndex(arr, i)
            group, name = _pys(ior.IOReportChannelGetGroup(it)), _pys(ior.IOReportChannelGetChannelName(it))
            if group == "Energy Model":
                scale = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}.get(_pys(ior.IOReportChannelGetUnitLabel(it)).strip())
                if name in ENERGY_CHANNELS and scale is not None:
                    key = "W_" + name.replace(" Energy", "")
                    rec[key] = round(ior.IOReportSimpleGetIntegerValue(it, 0) * scale / dt, 3)
            elif (group == "GPU Stats" and name == "GPUPH") or (group == "CPU Stats" and name in ("ECPU", "PCPU")):
                st = [(_pys(ior.IOReportStateGetNameForIndex(it, j)), ior.IOReportStateGetResidency(it, j))
                      for j in range(ior.IOReportStateGetCount(it))]
                tot = sum(r for _, r in st) or 1
                rec[name] = {
                    "active": round(sum(r for n, r in st if n not in IDLE_STATES) / tot, 4),
                    "res": {n: round(r / tot, 4) for n, r in st if r * 1000 >= tot},
                }
        if temps:
            rec["temp_c"] = self.temperatures()
            rec["pressure"] = self.thermal_pressure()
        cf.CFRelease(delta)
        cf.CFRelease(self._prev)
        self._prev, self._t_prev = cur, t
        return rec


class SocSampler:
    """Background-thread sampler: `with SocSampler(0.25) as s: ...; s.samples`."""

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.reader = SocReader()
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        n = 0
        while not self._stop.wait(self.interval_s):
            self.samples.append(self.reader.sample(temps=n % 4 == 0))
            n += 1

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2.0)


def summarize(samples: list[dict], gpu_hz: list[int], t0: float, t1: float) -> dict:
    """GPU clock / power / temperature over the samples that end inside [t0, t1]."""
    sel = [s for s in samples if t0 <= s["t"] <= t1 and "GPUPH" in s]
    tot = sum(s["dt"] for s in sel)
    if tot <= 0:
        return {}
    res: dict[str, float] = {}
    for s in sel:
        for n, r in s["GPUPH"]["res"].items():
            res[n] = res.get(n, 0.0) + r * s["dt"] / tot
    mhz, top, on = gpu_on_time_mhz(res, gpu_hz)
    temps = [max(s["temp_c"].values()) for s in sel if s.get("temp_c")]
    pressure = [s["pressure"] for s in sel if s.get("pressure") is not None]
    return {
        "gpu_mhz": round(mhz, 1), "gpu_top_state_pct": round(100 * top, 1), "gpu_on": round(on, 3),
        "gpu_w": round(sum(s.get("W_GPU", 0.0) * s["dt"] for s in sel) / tot, 2),
        "temp_max_c": max(temps) if temps else None, "pressure_max": max(pressure) if pressure else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--interval", type=float, default=0.25)
    a = ap.parse_args()
    reader = SocReader()
    if a.list:
        for group, sub, name, unit, states in reader.channels():
            print(group, "|", sub or "-", "|", name, "|", unit or states)
        print("dvfs tables (raw):", json.dumps(reader.tables))
        print("temperature sensors:", json.dumps(reader.temperatures(raw=True)))
        print("thermal pressure level:", reader.thermal_pressure())
        return
    stop: list[int] = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print(json.dumps({"meta": "soc_trace", "interval_s": a.interval, "dvfs_raw": reader.tables}), flush=True)
    n = 0
    while not stop:
        time.sleep(a.interval)
        print(json.dumps(reader.sample(temps=n % 4 == 0)), flush=True)
        n += 1


if __name__ == "__main__":
    main()
