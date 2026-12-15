"""Lightweight 5-second non-root hardware telemetry logger for Apple Silicon Macs.

Records to ~/runs/telemetry.jsonl (one JSON line every 5 s, <0.1% CPU):
  - thermal_state: macOS NSProcessInfo.thermalState (0=Nominal, 1=Fair, 2=Serious, 3=Critical)
  - gpu_util_pct, renderer_pct, tiler_pct, gpu_mem_gb: IOAccelerator PerformanceStatistics
  - chassis_temp_c, batt_pct, watts_batt, ac_power: AppleSmartBattery sensor telemetry
  - load_1m, load_5m: host load average
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import time

OUT = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "runs" / "telemetry.jsonl"
INTERVAL = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
THERMAL_NAMES = {0: "Nominal", 1: "Fair", 2: "Serious", 3: "Critical"}


def _init_objc_thermal():
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        cls = objc.objc_getClass(b"NSProcessInfo")
        sel_pi = objc.sel_registerName(b"processInfo")
        sel_ts = objc.sel_registerName(b"thermalState")
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        pi = msg_ptr(cls, sel_pi)
        return lambda: int(msg_long(pi, sel_ts))
    except Exception:
        return lambda: -1


def _ioreg_plist(cls_name: str) -> list[dict]:
    raw = subprocess.run(["ioreg", "-a", "-r", "-d", "1", "-c", cls_name], capture_output=True).stdout
    if not raw:
        return []
    try:
        data = plistlib.loads(raw)
        return data if isinstance(data, list) else [data]
    except Exception:
        return []


def sample(get_thermal) -> dict:
    ts = int(time.time())
    t_code = get_thermal()
    l1, l5, _ = os.getloadavg()
    rec: dict = {
        "ts": ts,
        "thermal_code": t_code,
        "thermal_state": THERMAL_NAMES.get(t_code, "Unknown"),
        "load_1m": round(l1, 2),
        "load_5m": round(l5, 2),
    }
    for item in _ioreg_plist("IOAccelerator"):
        ps = item.get("PerformanceStatistics")
        if isinstance(ps, dict):
            rec["gpu_util_pct"] = ps.get("Device Utilization %", 0)
            rec["renderer_pct"] = ps.get("Renderer Utilization %", 0)
            rec["tiler_pct"] = ps.get("Tiler Utilization %", 0)
            if "In use system memory" in ps:
                rec["gpu_in_use_gb"] = round(ps["In use system memory"] / 2**30, 2)
            if "Alloc system memory" in ps:
                rec["gpu_alloc_gb"] = round(ps["Alloc system memory"] / 2**30, 2)
            break
    for item in _ioreg_plist("AppleSmartBattery"):
        raw_t = item.get("Temperature")
        if isinstance(raw_t, int) and raw_t > 0:
            # AppleSmartBattery reports deci-Kelvin (~2900..3300) or centi-Celsius (~2000..5500 on newer SMC).
            temp_c = (raw_t / 10.0 - 273.15) if 2500 <= raw_t <= 3600 else (raw_t / 100.0)
            rec["chassis_temp_c"] = round(temp_c, 2)
            rec["raw_temp"] = raw_t
        cur, mx_c = item.get("CurrentCapacity"), item.get("MaxCapacity")
        if isinstance(cur, int) and isinstance(mx_c, int) and mx_c > 0:
            rec["batt_pct"] = round(100.0 * cur / mx_c, 1) if mx_c != 100 else cur
        v, a = item.get("Voltage"), item.get("InstantAmperage", item.get("Amperage"))
        if isinstance(v, int) and isinstance(a, int):
            if a > (1 << 63):
                a -= 1 << 64
            rec["batt_w"] = round(-v * a / 1e6, 2)
        rec["ac_power"] = bool(item.get("ExternalConnected", False))
        ptd = item.get("PowerTelemetryData")
        if isinstance(ptd, dict):  # whole-board load from the PMU, as bench_energy_efficiency.read_pmu_mw
            rec["sys_load_w"] = round(ptd.get("SystemLoad", 0) / 1000.0, 3)
            rec["acc_load"] = ptd.get("AccumulatedSystemLoad", 0)
            rec["acc_cnt"] = ptd.get("SystemLoadAccumulatorCount", 0)
        break
    return rec


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    get_thermal = _init_objc_thermal()
    with OUT.open("a", buffering=1) as f:
        while True:
            try:
                f.write(json.dumps(sample(get_thermal)) + "\n")
            except Exception:
                pass
            time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
