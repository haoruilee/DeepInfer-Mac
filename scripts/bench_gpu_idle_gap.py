#!/usr/bin/env python3
"""Model-free probe: does the macOS GPU governor down-clock GPU work that has short waits in it?

A streamed stage alternates GPU bursts with short blocking reads. This script reproduces that shape
with no model: fixed GPU work units (one fp16 matmul each) in several pacing patterns, while
`soc_trace.SocSampler` records the GPU performance state, power and die temperature (no root).

  dense          units back to back
  io<P>          a <P> ms sleep after every unit (the short waits)
  ...+gap<G>     additionally one contiguous <G> ms sleep every --every-s seconds

  python scripts/bench_gpu_idle_gap.py                       # about four minutes
  python scripts/bench_gpu_idle_gap.py --patterns io8,io8+gap200 --out probe.json

For each pattern it prints the unit time and GPU clock over seconds 2-8 and after second 25, and
the unit time of every second.
`PIPE_GPU_IDLE_GAP_MS` in `scripts/qwen_slab_engine.py` applies the `+gap` pacing to a real stage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PATTERN = re.compile(r"(dense|io(\d+(?:\.\d+)?))(?:\+gap(\d+(?:\.\d+)?))?")
DEFAULT_PATTERNS = "dense,io8,io8+gap200,io8+gap100,io20"
LATE_S = 25.0       # the base M4 leaves its top GPU state about 20 s after a pattern starts


def parse_pattern(text: str) -> tuple[float, float]:
    """`io8+gap200` -> (pause_s after every unit, gap_s every period)."""
    m = PATTERN.fullmatch(text.strip())
    if not m:
        raise ValueError(f"bad pattern {text!r}: expected dense | io<ms>, optionally +gap<ms>")
    return float(m.group(2) or 0.0) / 1e3, float(m.group(3) or 0.0) / 1e3


def run_pattern(unit, pause_s: float, gap_s: float, every_s: float, seconds: float,
                clock=time.time, sleep=time.sleep, timer=time.perf_counter) -> list[dict]:
    """One row per second: {t, since_s, units, unit_ms, duty}."""
    rows: list[dict] = []
    t_start = last_gap = sec_start = clock()
    n_units, busy = 0, 0.0
    while clock() - t_start < seconds:
        t0 = timer()
        unit()
        busy += timer() - t0
        n_units += 1
        if pause_s:
            sleep(pause_s)
        if gap_s and clock() - last_gap >= every_s:
            sleep(gap_s)
            last_gap = clock()
        now = clock()
        if now - sec_start >= 1.0:
            rows.append({"t": round(now, 3), "since_s": round(now - t_start, 2), "units": n_units,
                         "unit_ms": round(1e3 * busy / n_units, 3), "duty": round(busy / (now - sec_start), 3)})
            sec_start, n_units, busy = now, 0, 0.0
    return rows


def window(rows: list[dict], lo: float, hi: float) -> dict:
    """Unit-weighted mean unit time and mean duty over rows with lo <= since_s <= hi."""
    sel = [r for r in rows if lo <= r["since_s"] <= hi]
    n = sum(r["units"] for r in sel)
    if not n:
        return {}
    return {"unit_ms": round(sum(r["unit_ms"] * r["units"] for r in sel) / n, 2),
            "duty": round(sum(r["duty"] for r in sel) / len(sel), 3),
            "t0": sel[0]["t"] - 1.0, "t1": sel[-1]["t"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns", default=DEFAULT_PATTERNS)
    ap.add_argument("--seconds", type=float, default=40.0, help="per pattern, more than 30; the clock drops after about 20 s")
    ap.add_argument("--cool-s", type=float, default=15.0, help="idle before each pattern")
    ap.add_argument("--every-s", type=float, default=3.0, help="period of the +gap sleep")
    ap.add_argument("--n", type=int, default=3072, help="matmul size of one work unit")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    patterns = [(p, *parse_pattern(p)) for p in a.patterns.split(",")]

    import mlx.core as mx
    import soc_trace

    x = mx.random.normal((a.n, a.n)).astype(mx.float16)
    y = mx.random.normal((a.n, a.n)).astype(mx.float16)
    mx.eval(x, y)

    def unit():
        mx.eval(x @ y)

    for _ in range(5):
        unit()

    try:
        sampler = soc_trace.SocSampler(0.25)
    except OSError as e:
        print(f"[gap-bench] no SoC trace ({e}); unit times only", flush=True)
        sampler = None
    gpu_hz = sampler.reader.tables.get("GPU", []) if sampler else []
    out = {"n": a.n, "every_s": a.every_s, "seconds": a.seconds, "gpu_table_mhz": [round(f / 1e6) for f in gpu_hz], "patterns": {}}
    print(f"[gap-bench] GPU states (MHz): {out['gpu_table_mhz']}", flush=True)
    print("pattern        window       unit ms  duty | GPU MHz  top%   on   GPU W  max C  pressure", flush=True)

    def run_all():
        for name, pause_s, gap_s in patterns:
            time.sleep(a.cool_s)
            rows = run_pattern(unit, pause_s, gap_s, a.every_s, a.seconds)
            rec = {"rows": rows}
            for label, lo, hi in (("first", 2.0, 8.0), ("last", LATE_S, a.seconds + 5.0)):
                w = window(rows, lo, hi)
                if not w:
                    continue
                soc = soc_trace.summarize(sampler.samples, gpu_hz, w.pop("t0"), w.pop("t1")) if sampler else {}
                rec[label] = {**w, **soc}
                print("%-14s %-11s %7.2f  %4.2f | %7s  %4s  %4s  %5s  %5s  %s" % (
                    name, "2-8 s" if label == "first" else "after %g s" % LATE_S, w["unit_ms"], w["duty"],
                    soc.get("gpu_mhz", "-"), soc.get("gpu_top_state_pct", "-"), soc.get("gpu_on", "-"),
                    soc.get("gpu_w", "-"), soc.get("temp_max_c", "-"), soc.get("pressure_max", "-")), flush=True)
            if "first" in rec and "last" in rec:
                rec["slowdown_x"] = round(rec["last"]["unit_ms"] / rec["first"]["unit_ms"], 3)
            print("%-14s ms per unit, each second: %s" % (name, " ".join("%d" % round(x["unit_ms"]) for x in rows)), flush=True)
            out["patterns"][name] = rec

    if sampler:
        with sampler:
            run_all()
    else:
        run_all()
    for name, rec in out["patterns"].items():
        if "slowdown_x" in rec:
            print(f"[gap-bench] {name}: unit time x{rec['slowdown_x']:.2f} from seconds 2-8 to after second {LATE_S:g}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        print(f"[gap-bench] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
