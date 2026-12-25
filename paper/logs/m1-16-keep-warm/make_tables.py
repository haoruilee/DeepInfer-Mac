"""Tables in README.md, computed from the JSONL files next to this script.

    python make_tables.py            # markdown to stdout

repro/   experiments/qwen_ssd_decode_ab.py as shipped, DEEPINFER_KEEP_WARM unset / =1, alternated
sweep/   tools/entry_mac_sweep.py, 6 prompts x 64 tokens, one fresh process per cache size
         ab3-{off,read,spin}      launched over ssh
         ab3gui-{off,read,spin}   launched from Terminal.app
probe/   tools/decode_sections.py, one prompt, decode only, per-section and per-core counters
         sec13   clock by cache size
         sec11   scheduler hints and CPU load at 9 GiB (sec8-sec10: launch method, taskpolicy)
         sec12, sec14   SSD reads at 9 GiB
long/    tools/entry_mac_context.py, one long prompt, DEEPINFER_KEEP_WARM off / on
         kw*      on = spin        kwread*   on = read
"""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWEEP, PROBE, LONG, REPRO = HERE / "sweep", HERE / "probe", HERE / "long", HERE / "repro"


def records(path):
    return [json.loads(line) for line in open(path) if line.startswith("{")] if path.exists() else []


# ---- sweep: off / read / spin, ssh and Terminal

def sweep(name):
    rows = defaultdict(list)
    for r in records(SWEEP / f"{name}.jsonl"):
        if r.get("kind") == "run":
            rows[r["cache_gib"]].append(r)
    return rows


def stats(rs):
    n = len(rs)
    ct = [r["compute_thread"] for r in rs]
    p_s = sum(c["performance"]["cpu_s"] for c in ct)
    e_s = sum(c["efficiency"]["cpu_s"] for c in ct)
    cycles = sum(c["performance"]["cycles"] + c["efficiency"]["cycles"] for c in ct)
    return dict(n=n, tok_s=sum(r["decode_tok_s"] for r in rs) / n, ghz=cycles / (p_s + e_s) / 1e9, e_share=e_s / (p_s + e_s))


def pct(x):
    return "0%" if round(x * 100) == 0 else f"{x:+.0%}"


def sweep_table():
    arms = ("off", "read", "spin")
    data = {(ctx, arm): sweep(f"{ctx}-{arm}") for ctx in ("ab3", "ab3gui") for arm in arms}
    if not all(data.values()):
        return "(sweep files missing)"
    out = ["| cache GiB | ssh: off | read | spin | Terminal: off | read | spin | clock GHz ssh: off / read / spin | Terminal: off / read / spin |",
           "|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for g in sorted(data["ab3", "off"]):
        cells, clocks = [], []
        for ctx in ("ab3", "ab3gui"):
            s = {arm: stats(data[ctx, arm][g]) for arm in arms}
            cells += [f"{s['off']['tok_s']:.2f}"] + [f"{s[a]['tok_s']:.2f} ({pct(s[a]['tok_s'] / s['off']['tok_s'] - 1)})" for a in ("read", "spin")]
            clocks.append(" / ".join(f"{s[a]['ghz']:.2f}" for a in arms))
        out.append(f"| {g:g} | " + " | ".join(cells) + " | " + " | ".join(clocks) + " |")
    runs = [r for rows in data.values() for rs in rows.values() for r in rs]
    seqs = defaultdict(set)
    for r in runs:
        seqs[r["case"]].add(tuple(r["tokens"]))
    modes = defaultdict(set)
    for (ctx, arm), rows in data.items():
        modes[arm] |= {r.get("keep_warm") for rs in rows.values() for r in rs}
    e_off = {ctx: [f"{stats(data[ctx, 'off'][g])['e_share']:.0%}" for g in sorted(data[ctx, "off"])] for ctx in ("ab3", "ab3gui")}
    out += ["", f"{len(runs)} runs; token sequences per prompt: {sorted(len(v) for v in seqs.values())}; "
                f"largest swap growth in a run: {max((r.get('system') or {}).get('swap_used_mb', 0) or 0 for r in runs):g} MB; "
                f"power: {sorted({r.get('power') for r in runs})}; helper per arm: { {a: sorted(map(str, m)) for a, m in modes.items()} }",
            f"compute-thread CPU time on E-cores with the option off, by cache size: ssh {e_off['ab3']}, Terminal {e_off['ab3gui']}"]
    return "\n".join(out)


# ---- probes

def describe(rs):
    n = len(rs)
    cores = [r["main_cores"] for r in rs]
    p, e = [c["p"] for c in cores], [c["e"] for c in cores]
    p_s, e_s = sum(x["cpu_s"] for x in p), sum(x["cpu_s"] for x in e)
    cycles = sum(x["cpu_s"] * (x["ghz"] or 0) for x in p + e)
    mean = lambda f: sum(f(r) for r in rs) / n
    return dict(tok=mean(lambda r: (len(r["tokens"]) - 1) / r["decode_s"]), ghz=cycles / (p_s + e_s), e=e_s / (p_s + e_s),
                instr=sum(x["instructions_g"] for x in p + e) / n, cpu=mean(lambda r: r["main_cpu_s"]),
                gpu=mean(lambda r: r["decode_sections"].get("np_array_sync", {}).get("s", 0)), wait=mean(lambda r: r["wait_s"]),
                other=mean(lambda r: r["proc_user_s"] + r["proc_sys_s"] - r["main_cpu_s"]),
                read=mean(lambda r: (r.get("spin_read_gib") or 0) / r["decode_s"]))


def clock_by_cache():
    by = defaultdict(list)
    for r in records(PROBE / "sec13.jsonl"):
        by[r["cache_gib"]].append(r)
    out = ["| cache GiB | tok/s | SSD wait s | Metal wait s | compute-thread CPU s | instructions (1e9) | clock GHz | on E-cores | CPU s in the process's other threads |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in sorted(by):
        d = describe(by[g])
        out.append(f"| {g:g} | {d['tok']:.2f} | {d['wait']:.2f} | {d['gpu']:.2f} | {d['cpu']:.2f} | {d['instr']:.1f} | {d['ghz']:.2f} | {d['e']:.0%} | {d['other']:.2f} |")
    return "\n".join(out)


def pick(name, cache=9, **want):
    """Probe records of one batch at one cache size whose fields equal `want` (missing or falsy fields count as None)."""
    return [r for r in records(PROBE / f"{name}.jsonl")
            if r["cache_gib"] == cache and all((r.get(k) or None) == v for k, v in want.items())]


PLAIN = dict(spin=None, qos=None, rt_ms=None, workgroup_ms=None)


def row(label, rs, cost=False):
    if not rs:
        return f"| {label} | missing |"
    d = describe(rs)
    tail = f" | {d['other']:.1f} | {d['read']:.2f} |" if cost else " |"
    return f"| {label} | {d['tok']:.1f} | {d['ghz']:.2f} | {d['e']:.0%}" + tail


def hints_table():
    tag = lambda name, t: [r for r in pick(name) if r.get("tag") == t]
    duty = lambda f: [r for r in pick("sec11", spin=1, spin_qos=None, spin_gate=None) if r.get("spin_duty") == f]
    return "\n".join([
        "| 9 GiB, one prompt, launched over ssh unless noted | tok/s | compute-thread clock GHz | on E-cores |", "|---|---:|---:|---:|",
        row("no change", pick("sec11", **PLAIN)),
        row("compute thread at QoS user-interactive", pick("sec11", qos="interactive", spin=None)),
        row("`taskpolicy -a`", tag("sec8", "ssh-app") + tag("sec10", "ssh-app")),
        row("`taskpolicy -l 0 -t 0`", tag("sec8", "ssh-tier0")),
        row("real-time (time-constraint) thread policy", pick("sec11", rt_ms=10.0, workgroup_ms=None)),
        row("`os_workgroup` interval with a per-token deadline", pick("sec11", workgroup_ms=30.0, rt_ms=None)),
        row("spinning helper thread on the efficiency cores", pick("sec11", spin=1, spin_qos="background")),
        row("spinning helper thread, 10% duty", duty(0.1)), row("spinning helper thread, 25% duty", duty(0.25)),
        row("spinning helper thread, 50% duty", duty(0.5)), row("spinning helper thread, always on", duty(1.0)),
        row("spinning helper thread, only during Metal waits", pick("sec11", spin=1, spin_gate="gpu")),
        row("no change, launched from Terminal.app", tag("sec9", "terminal-plain")),
    ])


def reads_table():
    read = lambda name, kib, sleep=None, gate=None: [r for r in pick(name, spin=1, spin_kind="pread", spin_gate=gate)
                                                     if r.get("spin_read_kib") == kib and (r.get("spin_sleep_ms") or None) == sleep]
    return "\n".join([
        "| 9 GiB, one prompt, launched over ssh | tok/s | compute-thread clock GHz | on E-cores | CPU s in the process's other threads | helper reads GiB/s |",
        "|---|---:|---:|---:|---:|---:|",
        row("no change", pick("sec12", **PLAIN) + pick("sec14", **PLAIN), True),
        row("reading helper, 256 KiB reads back to back", read("sec12", 256), True),
        row("reading helper, 256 KiB reads 1 ms apart", read("sec12", 256, 1.0), True),
        row("reading helper, 256 KiB reads 5 ms apart", read("sec12", 256, 5.0), True),
        row("reading helper, 16 KiB reads back to back", read("sec12", 16) + read("sec14", 16), True),
        row("reading helper, 16 KiB reads only during Metal waits", read("sec14", 16, gate="gpu"), True),
        row("spinning helper, only during Metal waits", pick("sec12", spin=1, spin_kind="pbkdf2", spin_gate="gpu"), True),
    ])


# ---- long prompts

def long_table():
    out = ["| prompt tokens | cache GiB | helper | first token s: off / on | decode tok/s: off / on | change | runs per arm |", "|---:|---:|---|---:|---:|---:|---:|"]
    seqs = defaultdict(set)
    for prefix, helper in (("kw", "spin"), ("kwread", "read")):
        by = defaultdict(lambda: defaultdict(list))
        for path in sorted(LONG.glob(f"{prefix}[0-9]*-kw[01].jsonl")):
            for r in records(path):
                if r.get("kind") == "run":
                    by[r["prompt_tokens"], r["cache_gib"]][bool(r.get("keep_warm"))].append(r)
                    seqs[r["prompt_tokens"]].add(tuple(r["tokens"]))
        for (tokens, cache), arms in sorted(by.items()):
            off, on = arms[False], arms[True]
            if not off or not on:
                continue
            m = lambda rs, k: sum(r[k] for r in rs) / len(rs)
            out.append(f"| {tokens:,} | {cache:g} | {helper} | {m(off, 'first_s'):.1f} / {m(on, 'first_s'):.1f} | {m(off, 'decode_tok_s'):.2f} / {m(on, 'decode_tok_s'):.2f} | "
                       f"{pct(m(on, 'decode_tok_s') / m(off, 'decode_tok_s') - 1)} | {len(off)} |")
    return "\n".join(out + ["", f"distinct output token sequences per prompt length: {dict((k, len(v)) for k, v in sorted(seqs.items()))}"])


# ---- upstream driver

def repro_table():
    rows, seqs = defaultdict(list), defaultdict(set)
    for path in sorted(REPRO.glob("c*-r*.jsonl")):
        cache, arm, _ = path.stem.split("-")
        for r in records(path):
            if r.get("kind") == "run":
                rows[float(cache[1:]), arm].append((len(r["tokens"]) - 1) / r["decode_s"])
                seqs[r["case"]].add(tuple(r["tokens"]))
    mean = lambda v: sum(v) / len(v)
    out = ["| cache GiB | decode tok/s: unset | `DEEPINFER_KEEP_WARM=1` | change | requests per arm |", "|---:|---:|---:|---:|---:|"]
    for g in sorted({cache for cache, _ in rows}):
        off, on = rows[g, "off"], rows[g, "on"]
        out.append(f"| {g:g} | {mean(off):.2f} | {mean(on):.2f} | {pct(mean(on) / mean(off) - 1)} | {len(off)} |")
    return "\n".join(out + ["", f"distinct output token sequences per prompt: {dict((k, len(v)) for k, v in sorted(seqs.items()))}"])


if __name__ == "__main__":
    print("### Upstream driver, option unset / set (ssh)\n"); print(repro_table()); print()
    print("### Clock of the compute thread by cache size (ssh, one prompt, mean of two runs)\n"); print(clock_by_cache())
    print("\n### Scheduler hints and CPU load at 9 GiB\n"); print(hints_table())
    print("\n### SSD reads at 9 GiB\n"); print(reads_table())
    print("\n### Sweep: off / read / spin\n"); print(sweep_table())
    print("\n### Long prompts\n"); print(long_table())
