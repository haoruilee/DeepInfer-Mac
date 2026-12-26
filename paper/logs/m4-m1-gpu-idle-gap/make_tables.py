#!/usr/bin/env python3
"""Rebuild tables.md from the raw files in this folder.

  python paper/logs/m4-m1-gpu-idle-gap/make_tables.py > paper/logs/m4-m1-gpu-idle-gap/tables.md

Every number in README.md comes from this output. A run's GPU clock is the residency-weighted
frequency over the time the GPU was powered on, taken from the SoC trace recorded beside it.
"""
import gzip
import json
import re
import statistics as st
from pathlib import Path

D = Path(__file__).resolve().parent
RUNS = json.loads((D / "runs.json").read_text())
SINGLE = re.compile(r"^(\d+\.\d+) \[single\] step +(\d+)/\d+: +([\d.]+)s .*SSD ([\d.]+) GB \(wait ([\d.]+)s\)")
PIPE = re.compile(r"^(\d+\.\d+) \[rank (\d)\] wave (\d) step +(\d+): stage +([\d.]+)s idle +([\d.]+)s SSD +([\d.]+) GB \(wait +([\d.]+)s\)")
IDLE = ("OFF", "IDLE", "DOWN")


def load_soc(path):
    samples, hz = [], []
    with gzip.open(path, "rt") as f:
        for line in f:
            d = json.loads(line)
            if "meta" in d:
                hz = d["dvfs_raw"].get("GPU", [])
            elif "GPUPH" in d:
                samples.append(d)
    return samples, hz


def soc_stats(samples, hz, t0, t1):
    sel = [s for s in samples if t0 <= s["t"] <= t1]
    tot = sum(s["dt"] for s in sel)
    if tot <= 0:
        return None
    res = {}
    for s in sel:
        for n, r in s["GPUPH"]["res"].items():
            res[n] = res.get(n, 0.0) + r * s["dt"] / tot
    on = {n: r for n, r in res.items() if n not in IDLE}
    on_tot = sum(on.values()) or 1e-9
    top = len(hz) - 1
    temps = [max(s["temp_c"].values()) for s in sel if s.get("temp_c")]
    pres = [s["pressure"] for s in sel if s.get("pressure") is not None]
    return {
        "mhz": sum(hz[min(top, int(n[1:]))] / 1e6 * r for n, r in on.items()) / on_tot,
        "top": 100 * on.get(f"P{top}", 0.0) / on_tot,
        "on": on_tot,
        "w": sum(s.get("W_GPU", 0.0) * s["dt"] for s in sel) / tot,
        "temp": max(temps) if temps else float("nan"),
        "pressure": max(pres) if pres else -1,
    }


def gap_label(r):
    if not r["gap_ms"]:
        return "off"
    return "%d ms" % r["gap_ms"] + (" / %g s" % r["every_s"] if r["every_s"] else " / step") + ("*" if r.get("period_rule") else "")


def mean_sd(xs, fmt="%.1f"):
    return fmt % xs[0] if len(xs) == 1 else (fmt + " ± " + fmt + " (n=%d)") % (st.mean(xs), st.stdev(xs), len(xs))


def probe_tables():
    print("## 1. Model-free probe (`scripts/bench_gpu_idle_gap.py`)\n")
    print("One work unit is a 3072×3072 fp16 matmul. `ioP` sleeps P ms after every unit; `+gapG` adds one")
    print("G ms sleep per period. Each pattern runs after 15 s of idle, for 40 s (80 s for the 15 s and 30 s periods).")
    print("`slow seconds` counts seconds whose unit time was at least 1.5× the mean of seconds 2–8.\n")
    for mac in ("m4", "m1"):
        print(f"### {'Base M4 (MacBook Pro 14, fan), 24 GiB' if mac == 'm4' else 'Base M1 (MacBook Pro 13, fan), 16 GiB'}\n")
        print("| pattern | gap period | unit ms, 2–8 s | unit ms, after 25 s | × | slow seconds | GPU MHz, 2–8 s | GPU MHz, after 25 s | GPU W, after 25 s | max °C | pressure |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in [x for x in RUNS if x["kind"] == "probe" and x["mac"] == mac]:
            tag = r["id"].split(".")[0]
            rows = [json.loads(l) for l in (D / "probe" / f"{tag}.{mac}.bench.jsonl").read_text().splitlines() if '"units"' in l]
            samples, hz = load_soc(D / "probe" / f"{tag}.{mac}.soc.jsonl.gz")
            for pat in r["patterns"]:
                pr = [x for x in rows if x["pattern"] == pat]
                if not pr:
                    continue
                t_start = pr[0]["t"] - pr[0]["since_s"]
                out = []
                for lo, hi in ((t_start + 2, t_start + 8), (t_start + 25, pr[-1]["t"])):
                    sel = [x for x in pr if lo <= x["t"] <= hi]
                    n = sum(x["units"] for x in sel)
                    out.append((sum(x["unit_ms"] * x["units"] for x in sel) / n, soc_stats(samples, hz, lo, hi)))
                (u0, s0), (u1, s1) = out
                slow = sum(1 for x in pr if x["unit_ms"] >= 1.5 * u0)
                period = "%g s" % r["every_s"] if "+gap" in pat else "–"
                print("| `%s` | %s | %.1f | %.1f | %.2f | %d/%d | %.0f | %.0f | %.1f | %.0f | %d |" % (
                    pat, period, u0, u1, u1 / u0, slow, len(pr), s0["mhz"], s1["mhz"], s1["w"], max(s0["temp"], s1["temp"]), max(s0["pressure"], s1["pressure"])))
        print()


def probe_seconds():
    print("### Second by second on the M4: unit time in ms, one number per second\n")
    print("A gap is taken when the period has passed since the last one, so with period T the gaps fall near T, 2T, 3T… s.\n")
    print("| pattern | gap period | ms per unit in each second |")
    print("|---|---|---|")
    for r in [x for x in RUNS if x["kind"] == "probe" and x["mac"] == "m4"]:
        tag = r["id"].split(".")[0]
        rows = [json.loads(l) for l in (D / "probe" / f"{tag}.m4.bench.jsonl").read_text().splitlines() if '"units"' in l]
        for pat in r["patterns"]:
            if pat == "dense":
                continue
            series = " ".join("%d" % round(x["unit_ms"]) for x in rows if x["pattern"] == pat)
            print("| `%s` | %s | `%s` |" % (pat, "%g s" % r["every_s"] if "+gap" in pat else "–", series))
    print()


def shipped_probe():
    files = {mac: D / "probe" / f"bench_gpu_idle_gap.{mac}.json" for mac in ("m4", "m1")}
    if not all(f.exists() for f in files.values()):
        return
    print("### The script as shipped (last runs of the day, one Mac at a time; the M4 started warm)\n")
    print("| Mac | pattern | unit ms, 2–8 s | unit ms, after 25 s | × | GPU MHz, 2–8 s | GPU MHz, after 25 s | GPU W, after 25 s | max °C |")
    print("|---|---|---|---|---|---|---|---|---|")
    for mac, f in files.items():
        for name, rec in json.loads(f.read_text())["patterns"].items():
            a, b = rec["first"], rec["last"]
            print("| %s | `%s` | %.1f | %.1f | %.2f | %.0f | %.0f | %.1f | %.0f |" % (
                mac.upper(), name, a["unit_ms"], b["unit_ms"], rec["slowdown_x"], a["gpu_mhz"], b["gpu_mhz"], b["gpu_w"], max(a["temp_max_c"], b["temp_max_c"])))
    print()


def longer_waits_probe():
    f = D / "probe" / "bench_gpu_idle_gap.longer_waits.m4.json"
    if not f.exists():
        return
    print("### Longer waits with the gap (M4, 15:00, one run each, gap every 3 s)\n")
    print("| pattern | duty | unit ms, 2–8 s | unit ms, after 25 s | GPU MHz, after 25 s | seconds with a unit over 25 ms |")
    print("|---|---|---|---|---|---|")
    for name, rec in json.loads(f.read_text())["patterns"].items():
        a, b = rec["first"], rec["last"]
        slow = ["%d" % round(x["since_s"]) for x in rec["rows"] if x["unit_ms"] > 25]
        print("| `%s` | %.2f | %.1f | %.1f | %.0f | %s |" % (name, b["duty"], a["unit_ms"], b["unit_ms"], b["gpu_mhz"], ", ".join(slow) or "none"))
    print()


def single_rows():
    out = []
    for r in [x for x in RUNS if x["kind"] == "single"]:
        steps = [(float(m[1]), float(m[3]), float(m[4]), float(m[5])) for m in
                 (SINGLE.match(l) for l in (D / "single" / f"{r['id']}.log").read_text().splitlines()) if m]
        samples, hz = load_soc(D / "single" / f"{r['id']}.soc.jsonl.gz")
        half = steps[len(steps) // 2:]
        sec = st.mean(x[1] for x in half)
        s = soc_stats(samples, hz, half[0][0] - half[0][1], half[-1][0])
        whole = soc_stats(samples, hz, steps[0][0] - steps[0][1], steps[-1][0])
        out.append({**r, "sec": sec, "tok_s": 256 / sec, "wait": st.mean(x[3] for x in half), "soc": s, "temp": whole["temp"],
                    "pressure": whole["pressure"], "steps_list": steps, "samples": samples, "hz": hz})
    return out


def single_tables():
    rows = single_rows()
    print("## 2. Qwen3-30B-A3B on the M4 alone (256 rows, 16 prompts, 0.6 GiB slab)\n")
    print("`s/step` and `tok/s` are second-half means and include the gap. `gap` is `PIPE_GPU_IDLE_GAP_MS` / `PIPE_GPU_IDLE_GAP_EVERY_S`.")
    print("`*` marks period runs made before 12:05 with an earlier rule: the first gap came one period after the start, and a")
    print("natural wait of 200 ms restarted the period. Every-step runs are the same under both rules.\n")
    print("| run | started | steps | gap | s/step | tok/s | blocked on reads s | GPU MHz | top state % | GPU on | GPU W | max °C | pressure |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        s = r["soc"]
        print(("| `%s` | %s | %d | %s | %.3f | %.1f | %.2f | %.0f | %.0f | %.2f | %.2f | %.0f | %d |" % (
            r["id"], r["started"], r["steps"], gap_label(r), r["sec"], r["tok_s"], r["wait"], s["mhz"], s["top"], s["on"], s["w"], r["temp"], r["pressure"]
        )).replace("| nan | -1 |", "| – | – |"))
    print("\n### By setting (24-step runs)\n")
    print("| gap | tok/s | GPU MHz | GPU W | runs |")
    print("|---|---|---|---|---|")
    groups = {}
    for r in rows:
        if r["steps"] == 24:
            groups.setdefault((r["gap_ms"], r["every_s"]), []).append(r)
    for key in sorted(groups):
        g = groups[key]
        print("| %s | %s | %s | %s | %s |" % (gap_label(g[0]), mean_sd([x["tok_s"] for x in g]), mean_sd([x["soc"]["mhz"] for x in g], "%.0f"), mean_sd([x["soc"]["w"] for x in g], "%.2f"), ", ".join("%.1f" % x["tok_s"] for x in g)))
    print("\n### Step by step: where the clock goes (first run without a gap)\n")
    base = next(r for r in rows if not r["gap_ms"] and r["steps"] == 24)
    print("| step | s | SSD wait s | compute s | GPU MHz | top state % | GPU on | GPU W | compute × MHz |")
    print("|---|---|---|---|---|---|---|---|---|")
    for i, (t1, sec, gb, wait) in enumerate(base["steps_list"]):
        s = soc_stats(base["samples"], base["hz"], t1 - sec, t1)
        print("| %d | %.2f | %.2f | %.2f | %.0f | %.0f | %.2f | %.1f | %.0f |" % (i, sec, wait, sec - wait, s["mhz"], s["top"], s["on"], s["w"], (sec - wait) * s["mhz"]))
    longs = [r for r in rows if r["steps"] > 24]
    if longs:
        print("\n### Long runs, by quarter\n")
        print("| run | gap | quarter | s/step | GPU MHz | GPU W | max die °C |")
        print("|---|---|---|---|---|---|---|")
        for r in longs:
            n = len(r["steps_list"])
            for q in range(4):
                part = r["steps_list"][q * n // 4:(q + 1) * n // 4]
                s = soc_stats(r["samples"], r["hz"], part[0][0] - part[0][1], part[-1][0])
                print("| `%s` | %s | %d | %.3f | %.0f | %.2f | %.0f |" % (r["id"], gap_label(r), q + 1, st.mean(x[1] for x in part), s["mhz"], s["w"], s["temp"]))
    print()


def hold_table():
    """How long the top GPU state lasted after each gap, for the runs with one gap per 21 s."""
    print("### After each gap: how long the top state lasted (M4 alone, one 200 ms gap per 21 s)\n")
    print("Gap times are rebuilt from the step start times with the engine's rule (first step, then the first step")
    print("that starts 21 s after the previous gap ended). `held` runs from the gap to the first 0.75 s spent")
    print("with under 30 % of GPU on-time in the top state.\n")
    print("| run | gap at s | clock before the gap | top state back after s | held s |")
    print("|---|---|---|---|---|")
    for r in [x for x in RUNS if x["kind"] == "single" and x["every_s"] == 21]:
        steps = [(float(m[1]), float(m[3])) for m in
                 (SINGLE.match(l) for l in (D / "single" / f"{r['id']}.log").read_text().splitlines()) if m]
        samples, hz = load_soc(D / "single" / f"{r['id']}.soc.jsonl.gz")
        top = f"P{len(hz) - 1}"

        def share(x):
            on = 1.0 - x["GPUPH"]["res"].get("OFF", 0.0)
            return x["GPUPH"]["res"].get(top, 0.0) / on if on > 0.02 else None

        starts = [t - d for t, d in steps]
        gaps, last = [], float("-inf")
        for k, t0 in enumerate(starts):
            if k and t0 - last >= r["every_s"]:
                gaps.append(t0)
                last = t0 + r["gap_ms"] / 1e3
        for g in gaps:
            before = [share(x) for x in samples if g - 1.0 <= x["t"] <= g + 0.05 and share(x) is not None]
            after = [(x["t"], share(x)) for x in samples if g + 0.5 < x["t"] <= steps[-1][0] and share(x) is not None]
            back = next((t for t, v in after if v >= 0.7), None)
            end, run = None, 0
            for t, v in after:
                run = run + 1 if v < 0.3 else 0
                if run >= 3:
                    end = t - 0.75
                    break
            print("| `%s` | %.1f | %s | %s | %s |" % (
                r["id"], g - starts[0], "low" if before and sum(before) / len(before) < 0.3 else "high",
                "–" if back is None else "%.1f" % (back - g),
                "%.1f" % (end - g) if end else "to the end of the run (%.0f)" % (steps[-1][0] - g)))
    print()


def pipe_row(r):
    """Engine record and trace statistics of one two-Mac run, per Mac."""
    out = {"tok": None}
    for rank, mac in ((0, "m4"), (1, "m1")):
        lines = (D / "pipe" / f"{r['id']}.r{rank}.log").read_text().splitlines()
        steps = [(float(m[1]), float(m[5]), float(m[6]), float(m[7]), float(m[8])) for m in (PIPE.match(l) for l in lines) if m]
        rec = {}
        for l in lines:
            if " {" in l[:20] and '"stage_s"' in l:
                rec = json.loads(l.split(" ", 1)[1])
                out["tok"] = rec.get("tok_s_second_half", out["tok"])
        samples, hz = load_soc(D / "pipe" / f"{r['id']}.{mac}.soc.jsonl.gz")
        half = steps[len(steps) // 2:]
        low = slow = 0
        for t1, stage, _, gb, wait in steps:
            one = soc_stats(samples, hz, t1 - stage, t1 + 0.13)
            if one and one["mhz"] < 1200:
                low += 1
            elif one and gb / max(wait, 1e-6) < 3.6:
                slow += 1
        out[mac] = {"rec": rec, "soc": soc_stats(samples, hz, half[0][0] - half[0][1], half[-1][0]),
                    "temp": soc_stats(samples, hz, steps[0][0] - steps[0][1], steps[-1][0])["temp"],
                    "low": low, "slow": slow, "n": len(steps)}
    return out


def pipe_tables():
    print("## 3. M4 + M1 pipeline, traced (256 rows × 2 waves, 0.6 GiB slab per Mac, Wi-Fi)\n")
    print("The gap is set on the M4 only. tok/s, stage and idle are the engine's second-half means; the gap is not part of stage or idle.")
    print("`low clock` counts M4 stage steps whose on-time GPU clock was under 1200 MHz, over the whole run.")
    print("`slow reads` counts M4 stage steps at 1200 MHz or more whose blocked-read rate fell under 3.6 GB/s (usual: 4.5–4.9).")
    print("`*` marks a period run made with the earlier period rule (see README).\n")
    print("| run | started | M4 / M1 layers | gap (M4) | steps | tok/s | M4 stage s | of which blocked on reads s | M4 idle s | M4 GPU MHz | M4 GPU W | low clock | slow reads | M1 stage s | M1 idle s | M1 GPU MHz | M1 top % | max °C M4 / M1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    summary = {}
    for r in [x for x in RUNS if x["kind"] == "pipe" and not x.get("study")]:
        row = pipe_row(r)
        a, b, tok = row["m4"], row["m1"], row["tok"]
        k = r["m4_layers"]
        print("| `%s` | %s | %d / %d | %s | %d | %.1f | %.2f | %.2f | %.2f | %.0f | %.2f | %d/%d | %d/%d | %.2f | %.2f | %.0f | %.0f | %.0f / %.0f |" % (
            r["id"], r["started"], k, 48 - k, gap_label(r), r["steps"], tok, a["rec"]["stage_s"], a["rec"]["ssd_wait_s"], a["rec"]["idle_s"],
            a["soc"]["mhz"], a["soc"]["w"], a["low"], a["n"], a["slow"], a["n"], b["rec"]["stage_s"], b["rec"]["idle_s"],
            b["soc"]["mhz"], b["soc"]["top"], a["temp"], b["temp"]))
        summary.setdefault((r["steps"], k, r["gap_ms"], r["every_s"], gap_label(r)), []).append((tok, a["soc"]["mhz"], a["slow"]))
    print("\n### By length, split and setting\n")
    print("† marks a run with two or more slow-read steps.\n")
    print("| steps | M4 / M1 layers | gap (M4) | tok/s per run | M4 GPU MHz per run |")
    print("|---|---|---|---|---|")
    for (steps, k, _, _, g), v in sorted(summary.items()):
        print("| %d | %d / %d | %s | %s | %s |" % (steps, k, 48 - k, g, ", ".join("%.1f%s" % (x[0], "†" if x[2] >= 2 else "") for x in v), ", ".join("%.0f" % x[1] for x in v)))
    print()


def sweep_tables():
    data = json.loads((D / "sweep" / "untraced.json").read_text())
    print("## 4. Split sweep without the trace (`python -m experiments.four_mac`, cfabcb3, no gap)\n")
    print("| M4 / M1 layers | tok/s per run | M4 stage s | M4 idle s | M1 stage s | M1 idle s |")
    print("|---|---|---|---|---|---|")
    by = {}
    for row in data:
        rk = row["ranks"]
        if len(rk) != 2 or rk[0]["rows"] != 256 or row["case"] in ("qwen-affinity-on", "qwen-schedule-flexgen"):
            continue
        k = int(rk[0]["layers"].split("-")[1]) + 1
        by.setdefault(k, []).append(rk)
    for k in sorted(by):
        v = by[k]
        print("| %d / %d | %s | %s | %s | %s | %s |" % (
            k, 48 - k, ", ".join("%.1f" % x[1]["tok_s_second_half"] for x in v), ", ".join("%.2f" % x[0]["stage_s"] for x in v),
            ", ".join("%.2f" % x[0]["idle_s"] for x in v), ", ".join("%.2f" % x[1]["stage_s"] for x in v), ", ".join("%.2f" % x[1]["idle_s"] for x in v)))
    print("\nM4 alone in the same campaign (`qwen-weak-1`, 256 rows, 0.6 GiB slab), step times in s:\n")
    for row in data:
        if row["case"] == "qwen-weak-1":
            secs = [re.search(r": +([\d.]+)s", l).group(1) for l in row["ranks"][0]["step_lines"] if l.startswith("[single]")]
            print("`" + " ".join(secs) + "`")
    print()


def budget_tables():
    runs = [x for x in RUNS if x["kind"] == "pipe" and x.get("study") == "budget"]
    if not runs:
        return
    print("## 5. Per-node cache budgets on the M4 + M1 pair (`--cache-gb` per rank, the PR #17 schema)\n")
    print("Same workload as section 3, one session. `hit` is the engine's slab hit rate, `GPU on` the share of the second half")
    print("during which the GPU was powered. The gap, where set, is on the M4 only.\n")
    print("| run | started | cache GiB M4 / M1 | M4 / M1 layers | gap (M4) | steps | tok/s | M4 stage s | M4 read wait s | M4 idle s | M4 hit | M4 GPU MHz | M4 GPU on | M4 GPU W | M1 stage s | M1 read wait s | M1 idle s | M1 hit | M1 GPU MHz | M1 GPU on | max °C M4 / M1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    by, own, cells, model = {}, {"m4": {}, "m1": {}}, {}, {"m4": [], "m1": []}
    for r in runs:
        row = pipe_row(r)
        a, b, tok = row["m4"], row["m1"], row["tok"]
        k, (c0, c1) = r["m4_layers"], r["cache_gib"]
        if not r["gap_ms"]:
            cells.setdefault((c0 + c1, -c0, c0, c1, k, r["steps"]), []).append(tok)
        print("| `%s` | %s | %g / %g | %d / %d | %s | %d | %.1f | %.2f | %.2f | %.2f | %.2f | %.0f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.0f | %.2f | %.0f / %.0f |" % (
            r["id"], r["started"], c0, c1, k, 48 - k, gap_label(r), r["steps"], tok,
            a["rec"]["stage_s"], a["rec"]["ssd_wait_s"], a["rec"]["idle_s"], a["rec"]["slab_hit_rate"], a["soc"]["mhz"], a["soc"]["on"], a["soc"]["w"],
            b["rec"]["stage_s"], b["rec"]["ssd_wait_s"], b["rec"]["idle_s"], b["rec"]["slab_hit_rate"], b["soc"]["mhz"], b["soc"]["on"], a["temp"], b["temp"]))
        label = "%d / %d%s%s" % (k, 48 - k, "" if not r["gap_ms"] else ", gap", "" if r["steps"] == 14 else ", %d steps" % r["steps"])
        by.setdefault((c0, c1), []).append((r["steps"], r["gap_ms"], k, label, tok))
        if not r["gap_ms"] and r["steps"] == 14:
            for mac, x, c, n in (("m4", a, c0, k), ("m1", b, c1, 48 - k)):
                own[mac].setdefault(c, []).append((n, 1e3 * x["rec"]["stage_s"] / n, 1e3 * x["rec"]["ssd_wait_s"] / n, x["soc"]["on"], x["soc"]["mhz"]))
                model[mac].append((c, n, x["rec"], x["soc"]["mhz"], r["id"]))
    print("\n### By budget\n")
    print("| cache GiB M4 / M1 | total GiB | 29 / 19, no gap, 14 steps: tok/s | other runs: split and tok/s |")
    print("|---|---|---|---|")
    for (c0, c1), v in sorted(by.items(), key=lambda kv: (kv[0][0] + kv[0][1], -kv[0][0])):
        base = [x[4] for x in v if x[0] == 14 and not x[1] and x[2] == 29]
        rest = {}
        for x in sorted((x for x in v if not (x[0] == 14 and not x[1] and x[2] == 29)), key=lambda x: (x[0], x[2], x[1])):
            rest.setdefault(x[3], []).append(x[4])
        print("| %g / %g | %g | %s | %s |" % (c0, c1, round(c0 + c1, 2), ", ".join("%.1f" % t for t in base) or "–",
                                           "; ".join("%s: %s" % (k, ", ".join("%.1f" % t for t in ts)) for k, ts in rest.items()) or "–"))
    print("\n### Cells measured more than once (no gap)\n")
    print("Runs from 15:29 on were made while macOS media analysis was running: on the M1 throughout (0.9–1.8 cores), on the M4 until 15:37 (0.6–0.9 cores).\n")
    print("| cache GiB M4 / M1 | M4 / M1 layers | steps | tok/s per run, in time order | mean ± sd |")
    print("|---|---|---|---|---|")
    for (_, _, c0, c1, k, steps), v in sorted(cells.items()):
        if len(v) > 1:
            print("| %g / %g | %d / %d | %d | %s | %s |" % (c0, c1, k, 48 - k, steps, ", ".join("%.1f" % t for t in v), mean_sd(v)))
    print("\n### Stage time per layer against a Mac's own cache (no-gap, 14-step runs of this section)\n")
    print("| Mac | own cache GiB | layers held | stage ms per layer | read wait ms per layer | stage minus read wait, ms per layer | GPU on | GPU MHz |")
    print("|---|---|---|---|---|---|---|---|")
    for mac, name in (("m4", "M4"), ("m1", "M1")):
        for c in sorted(own[mac]):
            v = sorted(own[mac][c])
            print("| %s | %g | %s | %s | %s | %s | %s | %s |" % (
                name, c, ", ".join("%d" % x[0] for x in v), ", ".join("%.1f" % x[1] for x in v), ", ".join("%.1f" % x[2] for x in v),
                ", ".join("%.1f" % (x[1] - x[2]) for x in v), ", ".join("%.2f" % x[3] for x in v), ", ".join("%.0f" % x[4] for x in v)))
    print("\n### The read-overlap term of `deepinfer_mac.scaling.stage_time` against these runs\n")
    print("The model has `io_stall = max(0.025 s/GB × read, read / ssd_gbs − overlap × t_cmp)`, with `overlap` 0.76–0.80 in every preset.")
    print("Here `t_cmp` is the Mac's stage time per layer at 4 GiB (no blocking reads) times its layers, `stall` is stage minus that,")
    print("and the SSD rate is the volume of blocking misses over the blocked time of the same run. `fitted overlap` solves the formula")
    print("for the measured stall; it is not given where the M4 was below 1200 MHz (the stall then includes the clock) or where no read blocked.\n")
    print("| Mac | own cache GiB | layers | read GB per step | of it async-prefetched % | SSD GB/s while blocked | read / ssd s | t_cmp s | stall, measured s | stall, model at 0.78 s | fitted overlap | run |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    fits = {"m4": [], "m1": []}
    for mac, name in (("m4", "M4"), ("m1", "M1")):
        ref = [x[2]["stage_s"] / x[1] for x in model[mac] if x[0] == 4.0]
        tau = st.mean(ref)
        for c, n, rec, mhz, rid in sorted(model[mac], key=lambda x: (x[0], x[1], x[2]["stage_s"])):
            sb, gb, wait = rec["store_breakdown"], rec["ssd_gb_per_wave"], rec["ssd_wait_s"]
            miss = sb["async_prefetch_hits"] + sb["blocking_misses"]
            tcmp, stall = tau * n, rec["stage_s"] - tau * n
            if wait > 0.02 and sb["blocking_misses"]:
                ssd = gb * sb["blocking_misses"] / miss / wait
                raw = gb / ssd
                pred = "%.2f" % max(0.025 * gb, raw - 0.78 * tcmp)
                low = mac == "m4" and mhz < 1200
                fit = "–" if low else "%.2f" % ((raw - stall) / tcmp)
                if c >= 4:
                    fit = "–"           # a few blocking misses only; no read volume to fit
                elif not low:
                    fits[mac].append((c, (raw - stall) / tcmp, stall, max(0.025 * gb, raw - 0.78 * tcmp)))
                ssd_s, raw_s = "%.2f" % ssd, "%.2f" % raw
            else:
                ssd_s = raw_s = fit = "–"
                pred = "%.2f" % (0.025 * gb)
            print("| %s | %g | %d | %.2f | %.0f | %s | %s | %.2f | %+.2f | %s | %s | `%s` |" % (
                name, c, n, gb, 100 * sb["async_prefetch_hits"] / max(1, miss), ssd_s, raw_s, tcmp, stall, pred, fit, rid.split("-")[0]))
    v = [f[1] for f in fits["m4"]]
    print("\nM4, %d runs at %g–%g GiB with the clock up: fitted overlap %.2f–%.2f, mean %.2f, median %.2f." % (
        len(v), min(f[0] for f in fits["m4"]), max(f[0] for f in fits["m4"]), min(v), max(v), st.mean(v), st.median(v)))
    for c in sorted({f[0] for f in fits["m4"]}):
        w = [f for f in fits["m4"] if f[0] == c]
        print("At %g GiB (%d runs) the measured stall is %.2f–%.2f s and the model at 0.78 gives %.2f–%.2f s." % (
            c, len(w), min(f[2] for f in w), max(f[2] for f in w), min(f[3] for f in w), max(f[3] for f in w)))
    v1 = [f for f in fits["m1"]]
    print("M1, %d runs with blocking reads: measured stall %+.2f to %+.2f s against %.2f–%.2f s from the model at 0.78; the M1 never stalls, so its overlap is not identified beyond the values shown, which are lower bounds." % (
        len(v1), min(f[2] for f in v1), max(f[2] for f in v1), min(f[3] for f in v1), max(f[3] for f in v1)))
    print()


def planner_tables():
    """Feed each no-gap 14-step run to the repository's next-start planner and compare its pick with what was measured there."""
    import sys
    sys.path.insert(0, str(D.parents[2]))
    from deepinfer_mac import scaling as SC

    cal = []        # (cache, m4_layers, tok/s, [rank records])
    for r in RUNS:
        if r["kind"] != "pipe" or r["gap_ms"] or r["steps"] != 14:
            continue
        recs = []
        for rank in (0, 1):
            for l in (D / "pipe" / f"{r['id']}.r{rank}.log").read_text().splitlines():
                if " {" in l[:20] and '"stage_s"' in l:
                    recs.append(json.loads(l.split(" ", 1)[1]))
        cal.append((tuple(r["cache_gib"]), r["m4_layers"], recs[1]["tok_s_second_half"],
                    [{"rank": x["rank"], "layers": x["stage_layers"], "stage_s": x["stage_s"], "ssd_wait_s": x["ssd_wait_s"],
                      "GB_per_stage": x["ssd_gb_per_wave"], "steps": x["steps"], "waves": x["waves"]} for x in recs]))
    for row in json.loads((D / "sweep" / "untraced.json").read_text()):
        rk = row["ranks"]
        if len(rk) != 2 or rk[0]["rows"] != 256 or row["case"] in ("qwen-affinity-on", "qwen-schedule-flexgen"):
            continue
        cal.append(((0.6, 0.6), int(rk[0]["layers"].split("-")[1]) + 1, rk[1]["tok_s_second_half"],
                    [{"rank": x["rank"], "layers": x["layers"], "stage_s": x["stage_s"], "ssd_wait_s": x["ssd_wait_s"],
                      "GB_per_stage": x["ssd_gb_per_wave"], "steps": 14, "waves": x["waves"]} for x in rk]))
    measured = {}
    for cache, k, tok, _ in cal:
        measured.setdefault((cache, k), []).append(tok)

    print("## 6. The next-start planner (`deepinfer_mac.scaling.plan_next_start_stages`, roadmap item 28) on these runs\n")
    print("Each no-gap 14-step run is given to the planner as its two rank records. `predicted` is the run's tok/s times")
    print("the planner's own ratio of slowest stage before and after. `measured at the pick` lists every no-gap 14-step run")
    print("at that split and budget.\n")
    print("| cache GiB M4 / M1 | calibrated at | runs | tok/s there | planner picks | predicted tok/s | measured at the pick | measured mean against predicted |")
    print("|---|---|---|---|---|---|---|---|")
    same, rows = 0, {}
    for cache, k, tok, recs in cal:
        plan = SC.plan_next_start_stages(SC.extract_second_half_samples(recs))
        p0, p1 = plan["calibration"]["node_profiles"]
        same += abs(p0["comp_s_per_unit"] - p1["comp_s_per_unit"]) < 1e-12
        pick = plan["stages"][0][1] - plan["stages"][0][0]
        rows.setdefault((cache, k, pick), []).append((tok, tok * plan["baseline_slowest_s"] / plan["predicted_slowest_s"]))
    for (cache, k, pick), v in sorted(rows.items(), key=lambda kv: (kv[0][0][0] + kv[0][0][1], -kv[0][0][0], kv[0][1], kv[0][2])):
        got = measured.get((cache, pick), [])
        toks, preds = [x[0] for x in v], [x[1] for x in v]
        if pick == k:
            pred, at, err = "stays", "–", "–"
        else:
            pred = "%.1f" % preds[0] if len(preds) == 1 else "%.1f–%.1f" % (min(preds), max(preds))
            at = ", ".join("%.1f" % t for t in got) or "not measured"
            err = "%+.1f %%" % (100 * (st.mean(got) / st.mean(preds) - 1)) if got else "–"
        print("| %g / %g | %d / %d | %d | %s | %d / %d | %s | %s | %s |" % (
            cache[0], cache[1], k, 48 - k, len(v), ", ".join("%.1f" % t for t in toks), pick, 48 - pick, pred, at, err))
    print("\nIn %d of %d calibrations the planner's two node profiles carry the same `comp_s_per_unit`: the calibration divides each" % (same, len(cal)))
    print("rank's compute time by its layers' relative weights, and those weights are that rank's own per-layer time over the mean.\n")


if __name__ == "__main__":
    print("# Tables — GPU idle gap on a base M4 and a base M1\n")
    print("Generated by `make_tables.py` from the files in this folder.\n")
    probe_tables()
    probe_seconds()
    shipped_probe()
    longer_waits_probe()
    single_tables()
    hold_table()
    pipe_tables()
    sweep_tables()
    budget_tables()
    planner_tables()
