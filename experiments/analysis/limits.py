"""E0 memory limits -> results/e0_limits.json and results/config.local.suggested.sh.

  python experiments/analysis/limits.py [results] [--budget-gib 20] [--quality-steps 768]

Reads the e0_lim_* runs of experiments/e0_smoke.sh limits:
  e0_lim_chunk<c>        one Mac prefilling the 256 longest graded prompts c at a time: prefill peak memory
  e0_lim_rows<r>_q       r rows with the KV state sized for QUALITY_STEPS (BATCH_ALLOC_STEPS): E3's memory
  e0_lim_rows<r>_a64     r rows sized for 64 steps: E1's largest data-parallel replica
  e0_lim_cache_<arm>_<g> one replica (dp), a 4-stage pipeline (pp) or the 2-stage pipelines (hy) at a
                         g GB expert cache, KV sized for 64 steps, C = 1024
A setting fits when MLX's peak stays under --budget-gib, the VM compressor holds under --max-compressor-gb
and swap grew by less than --max-swap-mb on every Mac of the run (results/e0_swap.tsv). The quality row
limit comes from a straight-line fit of peak memory against rows, because the KV state is allocated up
front (deepinfer_mac.batch.RaggedBatchState) and decode adds a roughly constant working buffer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_runs  # noqa: E402

COMPRESSOR = re.compile(r"compressor ([0-9.]+) GB")


def swap_growth(results: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    f = results / "e0_swap.tsv"
    if f.exists():
        for line in f.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 4:
                try:
                    grow = float(parts[3]) - float(parts[2])
                except ValueError:
                    continue
                out[parts[0]] = max(out.get(parts[0], 0.0), grow)
    return out


def pipe_compressor(run) -> float:
    worst = 0.0
    for log in run.dir.glob("h*/*.log"):
        vals = COMPRESSOR.findall(log.read_text(errors="replace"))
        if vals:
            worst = max(worst, float(vals[-1]))
    return worst


def measure(run, swap: dict[str, float]) -> dict:
    outs = run.outputs
    r = {"tag": run.tag, "status": run.manifest.get("status"), "errors": len(run.errors), "swap_mb": swap.get(run.tag)}
    if not outs:
        return r
    if "step_peak_gib" in outs[0] or outs[0].get("mode") == "single":
        o = max(outs, key=lambda o: o.get("peak_gib", 0))
        r.update(rows=o["rows"], peak_gib=max(o.get("step_peak_gib") or [o["peak_gib"]]), compressor_gb=o.get("compressor_gb"),
                 prefill_peak_gib=o.get("prefill_peak_gib"), prefill_compressor_gb=o.get("prefill_compressor_gb"),
                 prefill_s=o.get("prefill_s"), prefill_tokens=o.get("prefill_tokens_total"), tok_s=o.get("tok_s_steady"),
                 cache_gb=o.get("cache_gb"), alloc_steps=o.get("alloc_steps"))
    else:
        r.update(peak_gib=max(o["peak_GB"] for o in outs), compressor_gb=pipe_compressor(run),
                 cache_gb=outs[0].get("cache_gb"), prefill_s=max(o.get("prefill_s", 0) for o in outs),
                 tok_s=next((o["tok_s_second_half"] for o in outs if "tok_s_second_half" in o), None))
    return r


def fits(r: dict, args, peak_key: str = "peak_gib", comp_key: str = "compressor_gb") -> bool:
    if r.get("status") != "ok" or r.get(peak_key) is None:
        return False
    return (r[peak_key] <= args.budget_gib and (r.get(comp_key) or 0) <= args.max_compressor_gb
            and (r.get("swap_mb") or 0) <= args.max_swap_mb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--budget-gib", type=float, default=20.0)
    ap.add_argument("--max-compressor-gb", type=float, default=0.5)
    ap.add_argument("--max-swap-mb", type=float, default=256.0)
    ap.add_argument("--quality-steps", type=int, default=768)
    args = ap.parse_args()
    res = Path(args.results)
    swap = swap_growth(res)
    runs = {r.tag: measure(r, swap) for r in load_runs(res, "e0_lim_*")}
    out: dict = {"budget_gib": args.budget_gib, "max_compressor_gb": args.max_compressor_gb, "max_swap_mb": args.max_swap_mb,
                 "runs": runs}
    sug: dict[str, str] = {}

    chunk = {int(m.group(1)): r for t, r in runs.items() if (m := re.fullmatch(r"e0_lim_chunk(\d+)", t))}
    ok = [c for c, r in chunk.items() if fits(r, args, "prefill_peak_gib", "prefill_compressor_gb")]
    out["prefill_chunk"] = {"tested": sorted(chunk), "fit": sorted(ok), "chosen": max(ok) if ok else None}
    if ok:
        sug["PREFILL_CHUNK"] = str(max(ok))

    q = {int(m.group(1)): r for t, r in runs.items() if (m := re.fullmatch(r"e0_lim_rows(\d+)_q", t))}
    pts = [(n, r["peak_gib"]) for n, r in sorted(q.items()) if r.get("peak_gib") is not None]
    rows_out: dict = {"quality_steps": args.quality_steps, "tested_quality": {n: q[n].get("peak_gib") for n in sorted(q)},
                      "fit_quality": sorted(n for n, r in q.items() if fits(r, args))}
    if len(pts) >= 2:
        n_, p_ = np.array(pts, float).T
        b, a = np.polyfit(n_, p_, 1)
        rows_out["peak_fit_gib"] = {"intercept": round(float(a), 3), "per_row": round(float(b), 6)}
        if b > 0:
            lim = int((args.budget_gib - a) / b)
            rows_out["quality_rows_fit"] = lim
            rows_out["quality_rows"] = (lim // 64) * 64
    elif rows_out["fit_quality"]:
        rows_out["quality_rows"] = max(rows_out["fit_quality"])
    a64 = {int(m.group(1)): r for t, r in runs.items() if (m := re.fullmatch(r"e0_lim_rows(\d+)_a64", t))}
    rows_out["tested_64_steps"] = {n: a64[n].get("peak_gib") for n in sorted(a64)}
    thr = sorted(n for n, r in a64.items() if fits(r, args)) + rows_out["fit_quality"]
    if thr:
        rows_out["max_rows_per_mac"] = max(thr)
        sug["MAX_ROWS_PER_MAC"] = str(max(thr))
    if rows_out.get("quality_rows"):
        sug["QUALITY_ROWS"] = str(rows_out["quality_rows"])
    out["rows"] = rows_out

    out["cache"] = {}
    for arm, var in (("dp", "DP_MAX_CACHE"), ("pp", "PP_MAX_CACHE"), ("hy", "HY_MAX_CACHE")):
        c = {float(m.group(1)): r for t, r in runs.items() if (m := re.fullmatch(rf"e0_lim_cache_{arm}_(\d+(?:\.\d+)?)", t))}
        good = sorted(g for g, r in c.items() if fits(r, args))
        out["cache"][arm] = {"tested": {g: {k: c[g].get(k) for k in ("peak_gib", "compressor_gb", "swap_mb", "tok_s")} for g in sorted(c)},
                             "max": max(good) if good else None}
        if good:
            sug[var] = f"{max(good):g}"

    (res / "e0_limits.json").write_text(json.dumps(out, indent=1, default=str))
    lines = ["# Suggested by experiments/analysis/limits.py from E0. Review, then copy into experiments/config.local.sh."]
    lines += [f'{k}={v}' for k, v in sug.items()]
    (res / "config.local.suggested.sh").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: out[k] for k in ("prefill_chunk", "rows", "cache")}, indent=1, default=str))
    print("\n".join(lines))
    missing = [v for v in ("PREFILL_CHUNK", "MAX_ROWS_PER_MAC", "QUALITY_ROWS", "DP_MAX_CACHE", "PP_MAX_CACHE", "HY_MAX_CACHE")
               if v not in sug]
    if missing:
        print(f"no fitting setting found for: {', '.join(missing)} (see runs above; lower the tested values)")
    print(f"-> {res / 'e0_limits.json'}, {res / 'config.local.suggested.sh'}")


if __name__ == "__main__":
    main()
