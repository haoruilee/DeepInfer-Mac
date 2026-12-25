"""Every table of the README, from the files in this folder.

  python make_tables.py

probe/    clock_gap_probe.py --json, one file per run (no model)
model/    decode_sections_ctl.py and decode_sections_op.py: one prompt, 63 decoded tokens, 9 GiB unless a row says otherwise
microburst/  microburst_cpu_gpu.py, one JSON per process (no model)
engine/   the shipped driver (repro, tickperiod) and kw_power.py (smoke) with DEEPINFER_KEEP_WARM unset / tick / 1
"""
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PROBE, MODEL, ENGINE = HERE / "probe", HERE / "model", HERE / "engine"


def records(path):
    return [json.loads(line) for line in open(path) if line.startswith("{")] if path.exists() else []


# ---- probe/: no model

def probe_runs():
    runs, setups = defaultdict(list), {}
    for path in sorted(PROBE.glob("*.md")):
        rows, setup = {}, None
        for r in records(path):
            if r["kind"] == "setup":
                setup = r
            else:
                rows[(r["burst_ms"], r["gap_us"])] = r
        if setup and rows:
            name = re.sub(r"-\d+$", "", path.stem)
            runs[name].append(rows)
            setups[name] = setup
    return runs, setups


def probe_cell(runs, name, key):
    got = [(rows[key], rows[(key[0], 0)]) for rows in runs[name] if key in rows]
    if not got:
        return "-"
    slow = mean(g["burst_us"] / b["burst_us"] for g, b in got)
    share = mean(g["p_share"] for g, _ in got)
    ghz = [g["ghz"] for g, _ in got if g["ghz"]]
    clock = f"{mean(ghz):.2f} GHz" if ghz and share > 0.02 else "E cores"
    where = "" if share > 0.98 or share <= 0.02 else f", {share:.0%} on P"
    return f"{clock}{where}, ×{slow:.2f}"


def probe_tables():
    runs, setups = probe_runs()
    order = ["ssh-none", "ssh-tick50", "ssh-tick100", "ssh-tick150", "ssh-tick200", "ssh-tick50-process", "ssh-tick50-utility", "ssh-tick50-background",
             "term-front", "term-back"]
    one = [n for n in order if n in runs] + [n for n in runs if n not in order and "grid" not in n]
    out = ["| run | launched from | helper | main thread QoS | runs |", "|---|---|---|---|---:|"]
    for n in one:
        s = setups[n]
        out.append(f"| {n} | {s['launched_from']} | {s['helper']} | {s.get('main_thread_qos', '-')} | {len(runs[n])} |")
    gaps = sorted({k[1] for n in one for rows in runs[n] for k in rows if k[0] == 0.3})
    out += ["", "| sleep asked, µs | idle per cycle, µs | " + " | ".join(one) + " |", "|---:|---:|" + "---|" * len(one)]
    for g in gaps:
        idle = mean(rows[(0.3, g)]["idle_us"] for rows in runs["ssh-none"] if (0.3, g) in rows)
        out.append(f"| {g:g} | {idle:.0f} | " + " | ".join(probe_cell(runs, n, (0.3, g)) for n in one) + " |")
    for n in [n for n in runs if "grid" in n]:
        s = setups[n]
        bursts = sorted({k[0] for rows in runs[n] for k in rows})
        gaps = sorted({k[1] for rows in runs[n] for k in rows})
        out += ["", f"Grid `{n}`: launched from {s['launched_from']}, helper: {s['helper']}.", "",
                "| work per burst | " + " | ".join("no sleep" if g == 0 else f"sleep {g:g} µs" for g in gaps) + " |", "|---:|" + "---|" * len(gaps)]
        for b in bursts:
            out.append(f"| {b:g} ms | " + " | ".join(probe_cell(runs, n, (b, g)) for g in gaps) + " |")
    return "\n".join(out)


# ---- model/: controls

def helper_label(r):
    tag = r.get("tag") or ""
    if tag.endswith("termreader"):
        return "SSD reads in a process started from Terminal.app, all the time"
    if r.get("ext_reader"):
        return "SSD reads in a child process, all the time"
    if not r["spin"]:
        return None
    when = "" if r["spin_gate"] else ", all the time"
    qos = f", helper at {r['spin_qos']} QoS" if r.get("spin_qos") else ""
    if r["spin_kind"] == "sleep":
        return f"sleeps of {r['spin_sleep_us']:g} µs{when}{qos}"
    f = r.get("spin_file")
    if r.get("spin_cached"):
        return f"page-cache reads, each followed by a {r['spin_sleep_ms'] * 1000:g} µs sleep{when}{qos}"
    if f and "rdisk" in f:
        return f"reads from a RAM disk{when}{qos}"
    if f:
        return f"SSD reads of a file that is not part of the model{when}{qos}"
    return f"SSD reads of an expert file{when}{qos}"


def model_rows(names):
    rows = defaultdict(list)
    for name in names:
        for r in records(MODEL / f"{name}.jsonl"):
            if "decode_s" in r:
                rows[((r.get("tag") or "").rsplit("-", 1)[0], r["cache_gib"], helper_label(r))].append(r)
    return rows


def tok_s(r):
    return (len(r["tokens"]) - 1) / r["decode_s"]


def model_line(label, rs):
    tok = [tok_s(r) for r in rs]
    ghz = [r["main_cores"]["p"]["ghz"] for r in rs if r["main_cores"]["p"]["ghz"]]
    e = mean(r["main_cores"]["e"]["cpu_s"] / max(1e-9, r["main_cores"]["e"]["cpu_s"] + r["main_cores"]["p"]["cpu_s"]) for r in rs)
    gated = bool(rs[0].get("spin_gate"))
    rate = [r["spin_reads"] / (r["np_sync_s"] if gated else r["decode_s"]) for r in rs if r.get("spin_reads")]
    return (f"| {label} | {len(rs)} | {mean(tok):.2f} ({min(tok):.2f}–{max(tok):.2f}) | {mean(ghz):.2f} ({min(ghz):.2f}–{max(ghz):.2f}) | {e:.0%} | "
            f"{mean(r['main_cpu_s'] for r in rs):.2f} | {f'{mean(rate):,.0f}' if rate else '-'} | {mean(r['proc_sys_s'] for r in rs):.2f} |")


HEAD = ["| helper | runs | decode tok/s | compute thread on P cores, GHz | its CPU time on E cores | its CPU s | helper wakes per s | process system CPU s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
CONTROLS = ["ctlA", "ctlB", "ctlC", "ctlD", "ctlS"]


def controls_table():
    rows = model_rows(CONTROLS)
    out = list(HEAD)
    plain = rows.pop(("ssh", 9.0, None))
    out.append(model_line("none", plain))
    doses = sorted((k for k in rows if k[2].startswith("sleeps of") and "QoS" not in k[2] and "all the time" not in k[2]), key=lambda k: float(k[2].split()[2]))
    rest = [k for k in rows if k not in doses]
    for k in rest:
        out.append(model_line(k[2] + ("" if "all the time" in k[2] else ", while waiting for Metal"), rows[k]))
    seqs = {tuple(r["tokens"]) for name in CONTROLS + ["ctlT", "ctlU", "ctlV", "ctlW"] for r in records(MODEL / f"{name}.jsonl") if "tokens" in r}
    out2 = ["| helper sleeps, µs | its period, µs | runs | decode tok/s | compute thread on P cores, GHz | its CPU s |", "|---:|---:|---:|---:|---:|---:|"]
    for k in doses:
        rs = rows[k]
        period = mean(1e6 * r["np_sync_s"] / r["spin_reads"] for r in rs)
        tok = [tok_s(r) for r in rs]
        ghz = [r["main_cores"]["p"]["ghz"] for r in rs]
        out2.append(f"| {float(k[2].split()[2]):g} | {period:.0f} | {len(rs)} | {mean(tok):.2f} ({min(tok):.2f}–{max(tok):.2f}) | {mean(ghz):.2f} ({min(ghz):.2f}–{max(ghz):.2f}) | "
                    f"{mean(r['main_cpu_s'] for r in rs):.2f} |")
    tok = [tok_s(r) for r in plain]
    ghz = [r["main_cores"]["p"]["ghz"] for r in plain]
    out2.append(f"| no helper | - | {len(plain)} | {mean(tok):.2f} ({min(tok):.2f}–{max(tok):.2f}) | {mean(ghz):.2f} ({min(ghz):.2f}–{max(ghz):.2f}) | {mean(r['main_cpu_s'] for r in plain):.2f} |")
    return "\n".join(out), "\n".join(out2), len(seqs)


def launch_table():
    rows = model_rows(["ctlT", "ctlU", "ctlV", "ctlW"] + CONTROLS)
    out = ["| launched from | runs | decode tok/s | compute thread on P cores, GHz | its CPU time on E cores | its CPU s |", "|---|---:|---:|---:|---:|---:|"]
    for key, label in ((("terminal-front", 9.0, None), "Terminal.app, its window frontmost"), (("terminal-back", 9.0, None), "Terminal.app, Finder frontmost"),
                       (("ssh", 9.0, None), "ssh")):
        rs = rows.get(key)
        if rs:
            cells = model_line(label, rs).split(" | ")
            out.append(" | ".join(cells[:6]) + " |")
    return "\n".join(out)


def e_share(rs):
    return mean(r["main_cores"]["e"]["cpu_s"] / max(1e-9, r["main_cores"]["e"]["cpu_s"] + r["main_cores"]["p"]["cpu_s"]) for r in rs)


def operating_table():
    """ctlE, ctlF: the waits for Metal. A wait over 0.2 ms is a real one; the rest return at once because the array was already evaluated."""
    rows = defaultdict(list)
    for name in ("ctlE", "ctlF"):
        for r in records(MODEL / f"{name}.jsonl"):
            if "decode_s" in r and r.get("metal_wait_us"):
                rows[(r["cache_gib"], bool(r["spin"]))].append(r)
    out = ["| cache GiB | helper | runs | decode tok/s | compute thread on P cores, GHz | waits for Metal over 0.2 ms, per token | their median, ms | "
           "compute-thread CPU per such wait, ms | experts read on demand, per token | read ahead in background threads, GiB |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (cache, helper), rs in sorted(rows.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        n = mean(len(r["tokens"]) - 1 for r in rs)
        real = [r["metal_wait_us"]["n"] * r["metal_wait_us"]["over_200us"] for r in rs]
        # half of all waits are real, so the 75th percentile of all waits is the median of the real ones
        out.append(f"| {cache:g} | {'sleeps of 50 µs' if helper else 'none'} | {len(rs)} | {mean(tok_s(r) for r in rs):.2f} | {mean(r['main_cores']['p']['ghz'] for r in rs):.2f} | "
                   f"{mean(real) / n:.0f} | {mean(r['metal_wait_us']['p75'] for r in rs) / 1000:.2f} | {mean(1e3 * r['main_cpu_s'] / w for r, w in zip(rs, real)):.2f} | "
                   f"{mean(r['misses'] for r in rs) / n:.1f} | {mean(r['spec_gib'] for r in rs):.1f} |")
    return "\n".join(out) if rows else "(no ctlE/ctlF)"


def readahead_table():
    """ctlG, ctlH: the engine's read-ahead switched off, so that no thread reads while the compute thread waits for Metal."""
    rows = defaultdict(list)
    for name in ("ctlG", "ctlH"):
        for r in records(MODEL / f"{name}.jsonl"):
            if "decode_s" in r:
                rows[(r["cache_gib"], r.get("readahead") is None, bool(r["spin"]))].append(r)
    if not rows:
        return "(no ctlG/ctlH)"
    out = ["| cache GiB | read-ahead | helper | runs | decode tok/s | compute thread on P cores, GHz | its CPU time on E cores | experts read on demand, per token | "
           "read ahead in background threads, GiB |", "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for (cache, default, helper), rs in sorted(rows.items(), key=lambda kv: (kv[0][0], not kv[0][1], kv[0][2])):
        n = mean(len(r["tokens"]) - 1 for r in rs)
        tok = [tok_s(r) for r in rs]
        ghz = [r["main_cores"]["p"]["ghz"] for r in rs]
        out.append(f"| {cache:g} | {'engine default' if default else 'off'} | {'sleeps of 50 µs' if helper else 'none'} | {len(rs)} | {mean(tok):.2f} ({min(tok):.2f}–{max(tok):.2f}) | "
                   f"{mean(ghz):.2f} ({min(ghz):.2f}–{max(ghz):.2f}) | {e_share(rs):.0%} | {mean(r['misses'] for r in rs) / n:.1f} | {mean(r['spec_gib'] for r in rs):.1f} |")
    seqs = {tuple(r["tokens"]) for name in ("ctlE", "ctlF", "ctlG", "ctlH") for r in records(MODEL / f"{name}.jsonl") if "tokens" in r}
    return "\n".join(out + ["", f"distinct output token sequences over ctlE–ctlH: {len(seqs)}"])


# ---- engine/: the option itself

def driver_runs(folder):
    rows, seqs = defaultdict(list), defaultdict(set)
    for path in sorted((ENGINE / folder).glob("c*-r*.jsonl")):
        cache, arm, _ = path.stem.split("-")
        for r in records(path):
            if r.get("kind") == "run":
                rows[float(cache[1:]), arm].append((len(r["tokens"]) - 1) / r["decode_s"])
                seqs[r["case"]].add(tuple(r["tokens"]))
    return rows, seqs


def pct(x):
    return "0%" if round(x * 100) == 0 else f"{x:+.0%}"


def repro_table(folder="repro"):
    rows, seqs = driver_runs(folder)
    if not rows:
        return f"(no engine/{folder})"
    out = ["| cache GiB | decode tok/s: unset | `DEEPINFER_KEEP_WARM=tick` | `DEEPINFER_KEEP_WARM=1` | requests per arm |", "|---:|---:|---:|---:|---:|"]
    for g in sorted({cache for cache, _ in rows}):
        off, tick, read = (rows[g, a] for a in ("off", "tick", "read"))
        out.append(f"| {g:g} | {mean(off):.2f} | {mean(tick):.2f} ({pct(mean(tick) / mean(off) - 1)}) | {mean(read):.2f} ({pct(mean(read) / mean(off) - 1)}) | {len(off)} |")
    return "\n".join(out + ["", f"distinct output token sequences per prompt: {dict((k, len(v)) for k, v in sorted(seqs.items()))}"])


def tick_period_table():
    """engine/tickperiod: the shipped driver at 9 GiB with the tick helper sleeping 50, 20 or 5 us (experiment-only override)."""
    rows, seqs = driver_runs("tickperiod")
    if not rows:
        return "(no engine/tickperiod)"
    names = {"off": "unset", "tick50": "tick, sleeps of 50 µs (wakes every 78 µs)", "tick20": "tick, sleeps of 20 µs (every 32 µs)", "tick5": "tick, sleeps of 5 µs (every 10 µs)",
             "read": "`DEEPINFER_KEEP_WARM=1`, 16 KiB reads (every 57 µs)"}
    off = mean(rows[9.0, "off"])
    out = ["| helper | requests | decode tok/s | against unset |", "|---|---:|---:|---:|"]
    for arm, label in names.items():
        v = rows.get((9.0, arm))
        if v:
            out.append(f"| {label} | {len(v)} | {mean(v):.2f} ({min(v):.2f}–{max(v):.2f}) | {pct(mean(v) / off - 1)} |")
    return "\n".join(out + ["", f"distinct output token sequences per prompt: {dict((k, len(v)) for k, v in sorted(seqs.items()))}"])


# ---- microburst/: the burst of bench_keepwarm_vs_slack.py with CPU-only and GPU-only keep-warm

ARMS = {"idle_sleep": ("main thread sleeps (upstream baseline)", "idle", "idle"),
        "gpu_keep_warm": ("main thread submits Metal jobs back to back (upstream keep-warm)", "waits on Metal", "busy"),
        "cpu_tick": ("main thread sleeps, a helper sleeps 50 µs at a time", "woken every 78 µs", "idle"),
        "cpu_busy": ("main thread spins on the clock", "spinning", "idle"),
        "gpu_async": ("one Metal job for 80% of the gap, main thread sleeps", "idle", "busy")}


def microburst_table(folder=None):
    folder = folder or HERE / "microburst"
    runs = [json.load(open(path)) for path in sorted(folder.glob("mb-*.json"))]
    if not runs:
        return "(no microburst)"
    arms = [r for run in runs for r in run["arms"]]
    out = []
    for gap in sorted({r["gap_ms"] for r in arms}, reverse=True):
        out += [f"Gap {gap:g} ms. {len(runs)} processes × {runs[0]['setup']['rounds']} rounds × {runs[0]['setup']['trials']} bursts per arm.", "",
                "| in the gap | CPU | GPU | burst ms (range of round means) | process CPU per burst, ms | of it on P cores | P clock, GHz | against the baseline |",
                "|---|---|---|---:|---:|---:|---:|---:|"]
        base = None
        for arm, (label, cpu, gpu) in ARMS.items():
            rs = [r for r in arms if r["arm"] == arm and r["gap_ms"] == gap]
            if not rs:
                continue
            m = [r["mean_ms"] for r in rs]
            base = base or mean(m)
            share = mean(r["p_share"] or 0 for r in rs)
            ghz = [r["p_ghz"] for r in rs if r["p_ghz"]]
            out.append(f"| {label} | {cpu} | {gpu} | {mean(m):.2f} ({min(m):.2f}–{max(m):.2f}) | {mean(r['cpu_ms_per_burst'] for r in rs):.2f} | {share:.0%} | "
                       f"{f'{mean(ghz):.2f}' if ghz and share > 0.02 else '-'} | ×{base / mean(m):.2f} |")
        out.append("")
    return "\n".join(out).rstrip()


GPU_ARMS = {"none": ("none", "nothing"), "none-gpu256": ("none", "256×256 matmuls back to back"),
            "tick": ("sleeps of 50 µs", "nothing"), "tick-gpu256": ("sleeps of 50 µs", "256×256 matmuls back to back"),
            "tick-gpu256s200": ("sleeps of 50 µs", "256×256 matmuls, 200 µs sleep after each"),
            "tick-gpu1024": ("sleeps of 50 µs", "1024×1024 matmuls back to back")}


def gpuwarm_table():
    """model/gpuwarm: decode at 9 GiB while a second process keeps the GPU busy (tools/gpu_warm.py)."""
    folder = MODEL / "gpuwarm"
    out = ["| helper in the engine | second process runs on the GPU | one job every, ms | runs | decode tok/s | compute thread on P cores, GHz | median wait for Metal, ms |",
           "|---|---|---:|---:|---:|---:|---:|"]
    seqs = set()
    for arm, (helper, gpu) in GPU_ARMS.items():
        rs = [r for r in records(folder / f"{arm}.jsonl") if "decode_s" in r]
        if not rs:
            continue
        seqs |= {tuple(r["tokens"]) for r in rs}
        warm = [r for path in sorted(folder.glob(f"{arm}-r*.warm.jsonl")) for r in records(path)]
        tok = [tok_s(r) for r in rs]
        out.append(f"| {helper} | {gpu} | {f'{mean(w['period_us'] for w in warm) / 1000:.2f}' if warm else '-'} | {len(rs)} | {mean(tok):.2f} ({min(tok):.2f}–{max(tok):.2f}) | "
                   f"{mean(r['main_cores']['p']['ghz'] for r in rs):.2f} | {mean(r['metal_wait_us']['p75'] for r in rs) / 1000:.2f} |")
    return "\n".join(out + ["", f"distinct output token sequences: {len(seqs)}"]) if len(out) > 2 else "(no model/gpuwarm)"


if __name__ == "__main__":
    print("### No model: clock against idle time\n"); print(probe_tables()); print()
    controls, doses, sequences = controls_table()
    print("### With the model: what the helper does (9 GiB, ssh)\n"); print(controls); print()
    print("### With the model: how often the helper wakes (9 GiB, ssh)\n"); print(doses); print()
    print("### With the model: how the process was launched (9 GiB, no helper)\n"); print(launch_table()); print()
    print(f"distinct output token sequences over every run above: {sequences}\n")
    print("### Where decode sits\n"); print(operating_table()); print()
    print("### Read-ahead off\n"); print(readahead_table()); print()
    print("### The shipped driver, helper as shipped (sleeps of 20 µs)\n"); print(repro_table("final")); print()
    print("### Tick period (9 GiB, shipped driver)\n"); print(tick_period_table()); print()
    print("### The shipped driver, first session (sleeps of 50 µs)\n"); print(repro_table()); print()
    print("### Micro-burst: CPU or GPU\n"); print(microburst_table()); print()
    print("### Decode with the GPU kept busy (9 GiB, ssh)\n"); print(gpuwarm_table())
