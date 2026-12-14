"""Zero-root Apple Silicon SoC, Unified Memory, Metal GPU, ANS NVMe NAND, and PMU Power Profiler.

Captures in-process hardware telemetry before, during (at 0.5 s intervals), and after inference runs:
  1. Metal GPU (`IOAccelerator -> PerformanceStatistics`): Device/Renderer/Tiler utilization %,
     wired GPU system memory (`In use system memory`, `Alloc system memory`).
  2. Board Power & Thermals (`AppleSmartBattery -> PowerTelemetryData` & `NSProcessInfo.thermalState`):
     direct whole-board `SystemLoad` (W), hardware `AccumulatedSystemLoad` integral, chassis virtual
     temperature (degC), and macOS thermal pressure state distribution (`Nominal`/`Fair`/`Serious`).
  3. Physical NVMe Flash (`IOBlockStorageDriver -> Statistics`): 64-bit hardware NAND read/write bytes
     and I/O operation counts (verifying `F_NOCACHE` physical read volume, mean transfer size, and
     zero swap write amplification).
  4. Unified Memory VM Breakdown (`vm_stat`): wired, active, file-backed UBC page cache, `vm_compressor`
     footprint, and `Pageouts`/`Swapouts` deltas.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import plistlib
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

THERMAL_NAMES = {0: "Nominal", 1: "Fair", 2: "Serious", 3: "Critical"}
_RE_VM_PAGE = re.compile(r"page size of (\d+) bytes")
_RE_SYSLOAD = re.compile(r'"SystemLoad"\s*=\s*(\d+)')
_RE_ACCLOAD = re.compile(r'"AccumulatedSystemLoad"\s*=\s*(\d+)')
_RE_ACCCNT = re.compile(r'"SystemLoadAccumulatorCount"\s*=\s*(\d+)')
_RE_VTEMP = re.compile(r'"VirtualTemperature"\s*=\s*(\d+)')
_RE_TEMP = re.compile(r'"Temperature"\s*=\s*(\d+)')
_RE_EXTCONN = re.compile(r'"ExternalConnected"\s*=\s*(Yes|No)')


def flush_apfs_vnode_ubc(experts_dir: Path, keys: list[str] | None = None) -> int:
    """Evict any lingering macOS XNU Unified Buffer Cache (`v_ubcinfo`) pages on `.bin` files
    (e.g. left behind by `rsync` or prior `mmap` runs) without root/`purge` by atomically
    replacing each `.bin` with a zero-byte APFS `clonefile(2)` CoW inode (`<0.05s`, 0 extra disk bytes).

    On macOS XNU (`vfs_cluster.c`), `fcntl(fd, F_NOCACHE, 1)` only suppresses caching of *newly*
    faulted pages; if the vnode already holds resident UBC pages from an earlier buffered write or
    `mmap`, `preadv` would otherwise hit RAM instead of physical NVMe NAND. Rotating the APFS inode
    via `clonefile(2)` + `os.replace` guarantees 100% cold physical NAND reads verified by
    `IOBlockStorageDriver` hardware counters.
    """
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        libc.clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        libc.clonefile.restype = ctypes.c_int
    except Exception:  # noqa: BLE001
        return 0

    ed = Path(experts_dir)
    targets = [ed / f"{k}.bin" for k in keys] if keys else sorted(ed.glob("*.bin"))
    flushed = 0
    for p in targets:
        if not p.exists():
            continue
        tmp = p.with_suffix(".bin.cold")
        if tmp.exists():
            tmp.unlink()
        rc = libc.clonefile(str(p).encode(), str(tmp).encode(), 0)
        if rc == 0:
            os.replace(tmp, p)
            flushed += 1
        elif tmp.exists():
            tmp.unlink()
    return flushed


def _make_thermal_reader():
    try:
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        cls = objc.objc_getClass(b"NSProcessInfo")
        sel_pi = objc.sel_registerName(b"processInfo")
        sel_ts = objc.objc_registerName(b"thermalState") if hasattr(objc, "objc_registerName") else objc.sel_registerName(b"thermalState")
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        pi = msg_ptr(cls, sel_pi)
        return lambda: int(msg_long(pi, sel_ts))
    except Exception:  # noqa: BLE001
        return lambda: 0


def read_nand_counters() -> dict[str, int]:
    r_bytes = w_bytes = r_ops = w_ops = 0
    try:
        raw = subprocess.check_output(["ioreg", "-a", "-r", "-c", "IOBlockStorageDriver"], timeout=3.0)
        tree = plistlib.loads(raw)

        def _walk(node):
            nonlocal r_bytes, w_bytes, r_ops, w_ops
            if isinstance(node, dict):
                st = node.get("Statistics")
                if isinstance(st, dict) and "Bytes (Read)" in st:
                    r_bytes += int(st.get("Bytes (Read)", 0))
                    w_bytes += int(st.get("Bytes (Write)", 0))
                    r_ops += int(st.get("Operations (Read)", 0))
                    w_ops += int(st.get("Operations (Write)", 0))
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list):
                for item in node:
                    _walk(item)

        _walk(tree)
    except Exception:  # noqa: BLE001
        pass
    return {
        "read_bytes": r_bytes,
        "write_bytes": w_bytes,
        "read_ops": r_ops,
        "write_ops": w_ops,
    }


def read_vm_stat() -> dict[str, float | int]:
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=2.0)
        m = _RE_VM_PAGE.search(out)
        page = int(m.group(1)) if m else 16384
        kv: dict[str, int] = {}
        for line in out.splitlines()[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                v_clean = v.strip().rstrip(".")
                if v_clean.isdigit():
                    kv[k.strip()] = int(v_clean)
        to_gib = page / float(2**30)
        return {
            "free_gib": round(kv.get("Pages free", 0) * to_gib, 3),
            "active_gib": round(kv.get("Pages active", 0) * to_gib, 3),
            "wired_gib": round(kv.get("Pages wired down", 0) * to_gib, 3),
            "file_backed_ubc_gib": round(kv.get("File-backed pages", 0) * to_gib, 3),
            "compressor_gib": round(kv.get("Pages occupied by compressor", 0) * to_gib, 3),
            "pageins": int(kv.get("Pageins", 0)),
            "pageouts": int(kv.get("Pageouts", 0)),
            "swapins": int(kv.get("Swapins", 0)),
            "swapouts": int(kv.get("Swapouts", 0)),
        }
    except Exception:  # noqa: BLE001
        return {}


def read_gpu_and_pmu(get_thermal) -> dict:
    rec: dict = {"ts": round(time.time(), 3)}
    t_code = get_thermal()
    rec["thermal_code"] = t_code
    rec["thermal_state"] = THERMAL_NAMES.get(t_code, "Unknown")
    try:
        l1, _, _ = os.getloadavg()
        rec["cpu_load_1m"] = round(l1, 2)
    except Exception:  # noqa: BLE001
        pass

    try:
        raw_acc = subprocess.check_output(["ioreg", "-a", "-r", "-d", "1", "-c", "IOAccelerator"], timeout=2.0)
        items = plistlib.loads(raw_acc)
        if isinstance(items, dict):
            items = [items]
        for it in items:
            ps = it.get("PerformanceStatistics")
            if isinstance(ps, dict):
                rec["gpu_util_pct"] = float(ps.get("Device Utilization %", 0))
                rec["renderer_util_pct"] = float(ps.get("Renderer Utilization %", 0))
                rec["tiler_util_pct"] = float(ps.get("Tiler Utilization %", 0))
                if "In use system memory" in ps:
                    rec["gpu_in_use_gib"] = round(float(ps["In use system memory"]) / (2**30), 3)
                if "Alloc system memory" in ps:
                    rec["gpu_alloc_gib"] = round(float(ps["Alloc system memory"]) / (2**30), 3)
                break
    except Exception:  # noqa: BLE001
        pass

    try:
        out_bat = subprocess.check_output(
            ["ioreg", "-r", "-w0", "-d", "1", "-c", "AppleSmartBattery"], text=True, timeout=2.0
        )
        m_sl = _RE_SYSLOAD.search(out_bat)
        if m_sl:
            sl = int(m_sl.group(1))
            if sl > 0:
                rec["board_watts"] = round(sl / 1000.0, 3)
        m_al = _RE_ACCLOAD.search(out_bat)
        m_ac = _RE_ACCCNT.search(out_bat)
        if m_al and m_ac:
            rec["accum_load"] = int(m_al.group(1))
            rec["accum_cnt"] = int(m_ac.group(1))
        m_vt = _RE_VTEMP.search(out_bat) or _RE_TEMP.search(out_bat)
        if m_vt:
            vt = int(m_vt.group(1))
            if vt > 0:
                tc = (vt / 10.0 - 273.15) if 2500 <= vt <= 3600 else (vt / 100.0)
                rec["temp_c"] = round(tc, 2)
        m_ec = _RE_EXTCONN.search(out_bat)
        if m_ec:
            rec["ac_connected"] = m_ec.group(1) == "Yes"
    except Exception:  # noqa: BLE001
        pass
    return rec


def analyze_moe_routing_histogram(hist: np.ndarray, top_k: int) -> dict:
    """Compute per-layer expert load imbalance, Gini skew, Shannon entropy, and hot-expert share
    from an `[n_layers, n_experts]` token-dispatch count matrix."""
    if hist.size == 0 or hist.sum() == 0:
        return {}
    n_layers, n_experts = hist.shape
    active_per_layer = (hist > 0).sum(axis=1).astype(np.float64)
    imbalances = []
    entropies = []
    top10_shares = []
    ginis = []
    k_top10 = max(1, int(round(0.10 * n_experts)))

    for l_idx in range(n_layers):
        row = hist[l_idx].astype(np.float64)
        tot = row.sum()
        if tot <= 0:
            continue
        mean_c = tot / float(n_experts)
        imbalances.append(float(row.max() / max(mean_c, 1e-12)))
        p = row / tot
        nz = p[p > 0]
        entropies.append(float(-np.sum(nz * np.log2(nz))))
        s_desc = np.sort(row)[::-1]
        top10_shares.append(float(s_desc[:k_top10].sum() / tot * 100.0))
        s_asc = s_desc[::-1]
        idx = np.arange(1, n_experts + 1, dtype=np.float64)
        ginis.append(float((2.0 * np.sum(idx * s_asc) / (n_experts * tot)) - (n_experts + 1.0) / n_experts))

    return {
        "n_layers_sampled": int(n_layers),
        "n_experts": int(n_experts),
        "top_k": int(top_k),
        "total_expert_dispatches": int(hist.sum()),
        "active_experts_per_layer_mean": round(float(active_per_layer.mean()), 2),
        "active_experts_per_layer_min": int(active_per_layer.min()),
        "active_experts_per_layer_max": int(active_per_layer.max()),
        "active_expert_fraction": round(float(active_per_layer.mean() / n_experts), 4),
        "expert_load_imbalance_I_exp_mean": round(float(np.mean(imbalances)), 3) if imbalances else 1.0,
        "expert_load_imbalance_I_exp_max": round(float(np.max(imbalances)), 3) if imbalances else 1.0,
        "top10pct_experts_token_share_pct": round(float(np.mean(top10_shares)), 2) if top10_shares else 0.0,
        "gini_skew_mean": round(float(np.mean(ginis)), 4) if ginis else 0.0,
        "routing_entropy_bits_mean": round(float(np.mean(entropies)), 3) if entropies else 0.0,
        "routing_entropy_max_bits": round(float(np.log2(n_experts)), 3),
    }


class HardwareProfiler:
    """In-process context manager recording SoC GPU, PMU power, thermals, NAND I/O, and VM stats."""

    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._get_thermal = _make_thermal_reader()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict] = []
        self.t0 = 0.0
        self.t1 = 0.0
        self.nand0: dict[str, int] = {}
        self.nand1: dict[str, int] = {}
        self.vm0: dict = {}
        self.vm1: dict = {}

    def _loop(self):
        while not self._stop.is_set():
            self.samples.append(read_gpu_and_pmu(self._get_thermal))
            self._stop.wait(self.interval_s)

    def start(self) -> "HardwareProfiler":
        self.t0 = time.perf_counter()
        self.nand0 = read_nand_counters()
        self.vm0 = read_vm_stat()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.samples.append(read_gpu_and_pmu(self._get_thermal))
        self.t1 = time.perf_counter()
        self.nand1 = read_nand_counters()
        self.vm1 = read_vm_stat()
        return self.summary()

    def summary(self) -> dict:
        dt = max(1e-6, self.t1 - self.t0)
        nr = max(0, self.nand1.get("read_bytes", 0) - self.nand0.get("read_bytes", 0))
        nw = max(0, self.nand1.get("write_bytes", 0) - self.nand0.get("write_bytes", 0))
        nro = max(0, self.nand1.get("read_ops", 0) - self.nand0.get("read_ops", 0))
        nwo = max(0, self.nand1.get("write_ops", 0) - self.nand0.get("write_ops", 0))

        gpus = [s["gpu_util_pct"] for s in self.samples if "gpu_util_pct" in s]
        rends = [s["renderer_util_pct"] for s in self.samples if "renderer_util_pct" in s]
        gmem = [s["gpu_in_use_gib"] for s in self.samples if "gpu_in_use_gib" in s]
        watts = [s["board_watts"] for s in self.samples if "board_watts" in s]
        temps = [s["temp_c"] for s in self.samples if "temp_c" in s]
        tstates = [s.get("thermal_state", "Unknown") for s in self.samples]

        # Hardware PMU accumulator integral if counter advanced
        pmu_acc_w = None
        acc_pts = [(s["accum_load"], s["accum_cnt"]) for s in self.samples if "accum_load" in s and "accum_cnt" in s]
        if len(acc_pts) >= 2 and acc_pts[-1][1] > acc_pts[0][1]:
            dl = acc_pts[-1][0] - acc_pts[0][0]
            dc = acc_pts[-1][1] - acc_pts[0][1]
            if dl > 0 and dc > 0:
                pmu_acc_w = round((dl / float(dc)) / 1000.0, 3)

        th_counts: dict[str, float] = {}
        if tstates:
            for name in ("Nominal", "Fair", "Serious", "Critical"):
                cnt = sum(1 for x in tstates if x == name)
                if cnt > 0 or name == "Nominal":
                    th_counts[f"{name.lower()}_pct"] = round(100.0 * cnt / len(tstates), 1)

        out = {
            "duration_s": round(dt, 3),
            "num_hw_samples": len(self.samples),
            "gpu": {
                "util_mean_pct": round(float(np.mean(gpus)), 1) if gpus else 0.0,
                "util_p50_pct": round(float(np.percentile(gpus, 50)), 1) if gpus else 0.0,
                "util_p95_pct": round(float(np.percentile(gpus, 95)), 1) if gpus else 0.0,
                "util_max_pct": round(float(np.max(gpus)), 1) if gpus else 0.0,
                "renderer_mean_pct": round(float(np.mean(rends)), 1) if rends else 0.0,
                "in_use_peak_gib": round(float(np.max(gmem)), 3) if gmem else 0.0,
            },
            "power_and_thermal": {
                "board_watts_mean": round(float(np.mean(watts)), 2) if watts else 0.0,
                "board_watts_p50": round(float(np.percentile(watts, 50)), 2) if watts else 0.0,
                "board_watts_p95": round(float(np.percentile(watts, 95)), 2) if watts else 0.0,
                "board_watts_max": round(float(np.max(watts)), 2) if watts else 0.0,
                "pmu_accumulator_watts": pmu_acc_w,
                "temp_start_c": temps[0] if temps else None,
                "temp_end_c": temps[-1] if temps else None,
                "temp_peak_c": max(temps) if temps else None,
                "thermal_distribution": th_counts,
            },
            "nand_io": {
                "physical_read_gb": round(nr / 1e9, 3),
                "physical_write_mb": round(nw / 1e6, 3),
                "read_ops": int(nro),
                "write_ops": int(nwo),
                "mean_read_kb_per_op": round((nr / 1024.0) / nro, 1) if nro > 0 else 0.0,
                "sustained_physical_read_gbs": round((nr / 1e9) / dt, 3),
                "write_to_read_ratio_pct": round(100.0 * nw / nr, 5) if nr > 0 else 0.0,
            },
            "unified_memory_vm": {
                "wired_before_gib": self.vm0.get("wired_gib", 0.0),
                "wired_after_gib": self.vm1.get("wired_gib", 0.0),
                "file_backed_ubc_before_gib": self.vm0.get("file_backed_ubc_gib", 0.0),
                "file_backed_ubc_after_gib": self.vm1.get("file_backed_ubc_gib", 0.0),
                "file_backed_ubc_delta_gib": round(
                    self.vm1.get("file_backed_ubc_gib", 0.0) - self.vm0.get("file_backed_ubc_gib", 0.0), 3
                ),
                "compressor_before_gib": self.vm0.get("compressor_gib", 0.0),
                "compressor_after_gib": self.vm1.get("compressor_gib", 0.0),
                "pageouts_delta": int(self.vm1.get("pageouts", 0) - self.vm0.get("pageouts", 0)),
                "swapouts_delta": int(self.vm1.get("swapouts", 0) - self.vm0.get("swapouts", 0)),
            },
        }
        return out
