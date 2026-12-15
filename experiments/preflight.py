"""Checks one Mac before the suite (experiments/e0_smoke.sh preflight runs it on every Mac): prints one
JSON line, and exits non-zero when something would invalidate or break the runs.

  .venv/bin/python experiments/preflight.py --peers 192.168.2.1,... [--model-dir ~/models/dsv41-mac]
        [--files experiments/data/pool.jsonl,...] [--min-free-gb 40]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def code_hash() -> str:
    h = hashlib.sha256()
    for d in ("deepinfer_mac", "scripts"):
        for p in sorted((REPO / d).rglob("*.py")):
            if "__pycache__" not in p.parts:
                h.update(p.relative_to(REPO).as_posix().encode())
                h.update(p.read_bytes())
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peers", default="")
    ap.add_argument("--model-dir", default=os.environ.get("DEEPINFER_HF_MODEL_DIR", "~/models/dsv41-mac"))
    ap.add_argument("--files", default="")
    ap.add_argument("--min-free-gb", type=float, default=40.0)
    args = ap.parse_args()
    problems, warnings = [], []
    r: dict = {"host": platform.node(), "chip": sh("sysctl -n machdep.cpu.brand_string"),
               "mem_gb": round(int(sh("sysctl -n hw.memsize") or 0) / 2**30, 1), "macos": platform.mac_ver()[0],
               "python": platform.python_version(), "clock": time.time(), "code": code_hash()}
    try:
        import mlx.core as mx

        r["mlx"] = mx.__version__
    except Exception as e:  # noqa: BLE001
        problems.append(f"mlx import: {e}")
    try:
        sys.path.insert(0, str(REPO))
        importlib.import_module("deepinfer_mac")
    except Exception as e:  # noqa: BLE001
        problems.append(f"deepinfer_mac import: {e}")

    root = Path(args.model_dir).expanduser()
    lay = root / "layout.json"
    if not lay.exists():
        problems.append(f"no {lay}")
    else:
        experts = json.loads(lay.read_text())["experts"]
        r["layout_sha"] = hashlib.sha256(lay.read_bytes()).hexdigest()[:12]
        missing = [k for k in experts if k.startswith("L") and not (root / "experts" / f"{k}.bin").exists()]
        if missing:
            problems.append(f"missing expert files: {missing[:5]}")
        r["layouts"] = sorted({f"{v['bits_w1']}{v['bits_w3']}{v['bits_w2']}" for v in experts.values()})
        r["layer_bits"] = {k: f"{v['bits_w1']}{v['bits_w3']}{v['bits_w2']}" for k, v in experts.items() if k.startswith("L")}
        try:
            from deepinfer_mac import format as F

            n_exp = json.loads((root / "inference_config.json").read_text())["n_routed_experts"]
            wrong = []
            for k, v in experts.items():
                f = root / "experts" / f"{k}.bin"
                want = n_exp * F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"]).stride
                if k.startswith("L") and f.exists() and f.stat().st_size != want:
                    wrong.append(f"{k} {f.stat().st_size} != {want}")
            if wrong:
                problems.append(f"expert files of the wrong size for layout.json: {wrong[:4]}")
        except Exception as e:  # noqa: BLE001
            warnings.append(f"expert file sizes not checked: {e}")
    free = int(sh(f"df -k {Path.home()} | awk 'NR==2{{print $4}}'") or 0) / 2**20
    r["free_gb"] = round(free, 1)
    if free < args.min_free_gb:
        problems.append(f"only {free:.0f} GB free (need {args.min_free_gb:g} for logs, traces and swap headroom)")
    batt = sh("pmset -g batt")
    r["ac_power"] = "AC Power" in batt
    if not r["ac_power"]:
        problems.append("on battery: plug in (battery power changes DVFS and invalidates thermal results)")
    lpm = re.search(r"lowpowermode\s+(\d)", sh("pmset -g"))
    r["low_power_mode"] = int(lpm.group(1)) if lpm else None
    if r["low_power_mode"]:
        problems.append("Low Power Mode is on (System Settings > Battery)")
    swap = re.search(r"used = ([0-9.]+)M", sh("sysctl -n vm.swapusage"))
    r["swap_used_mb"] = float(swap.group(1)) if swap else None
    if r["swap_used_mb"] and r["swap_used_mb"] > 1024:
        warnings.append(f"{r['swap_used_mb']:.0f} MB swap in use: reboot before the suite")
    busy = sh("pgrep -f 'scripts/batch_(single|pipe|ep).py' | wc -l")
    if busy and int(busy) > 0:
        problems.append(f"{busy} inference job(s) already running")
    heavy = sh("ps -Ao %cpu=,comm= | sort -rn | head -3")
    r["top_cpu"] = heavy.splitlines()
    for line in heavy.splitlines():
        parts = line.split(None, 1)
        if parts and float(parts[0]) > 50 and "python" not in line.lower():
            warnings.append(f"busy process: {line.strip()}")
    for f in [x for x in args.files.split(",") if x]:
        p = (REPO / f) if not Path(f).is_absolute() else Path(f)
        if not p.exists() or p.stat().st_size == 0:
            problems.append(f"missing {f} (run experiments/datasets.py, then sync_code)")
        else:
            with p.open() as fp:
                r[f"lines:{Path(f).name}"] = sum(1 for _ in fp)
    unreachable = []
    for ip in [x for x in args.peers.split(",") if x]:
        if subprocess.run(["ping", "-c", "1", "-t", "2", ip], capture_output=True).returncode != 0:
            unreachable.append(ip)
    if unreachable:
        problems.append(f"mesh peers unreachable: {unreachable}")
    r["problems"], r["warnings"] = problems, warnings
    print(json.dumps(r))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
