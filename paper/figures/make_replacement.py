"""Numbers and figure for the replacement-policy study and the second-machine runs.

Inputs (paper/logs):
  expert_policies.json             offline replay of expert_trace_m3.json.gz (scripts/expert_policies.py)
  policy_ab_m3_{4p5,3p0}.json      matched LRU vs. cycle blocks (scripts/spec_ablation.py)
  policy_sweep_m3_<GiB>.json       the same at further cache sizes
  m3_matched.json / .matched.json  paper protocol on the M3, with the cycle row (scripts/paper_benchmark.py)
  m3_generation.json               end-to-end requests on the M3 (speculation + cycle)
Outputs: paper/results_replacement.tex, figures/replacement.pdf, logs/replacement_summary.json.
Run from the repository root: uv run --no-project --with matplotlib python paper/figures/make_replacement.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
LOGS, OUT = PAPER / "logs", PAPER / "figures"
GIB = 2**30
C_LRU, C_CYC, C_OPT, C_PART = "#b47a27", "#35699b", "#555555", "#8b6e9e"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.titlesize": 9,
                     "legend.fontsize": 7, "savefig.bbox": "tight"})


def load(name):
    return json.loads((LOGS / name).read_text())


def pct(x):
    return f"{100 * x:.1f}"


def block_stats(runs, name):
    rs = [r for r in runs if r["config"] == name]
    tokens = sum(len(r["ms"]) for r in rs)
    hits = sum(r["hits"] + r["prefetch_hits"] for r in rs)
    return {"blocks": len(rs), "tokens": tokens, "tok_s": tokens / (sum(sum(r["ms"]) for r in rs) / 1e3),
            "GiB_per_token": sum(r["bytes"] for r in rs) / GIB / tokens,
            "hit": hits / (hits + sum(r["misses"] for r in rs))}


def check_matched(runs, names):
    """Same inputs, start state and outputs in every block of a prompt-round."""
    base = {}
    for r in runs:
        key = (r["prompt"], r["round"])
        b = base.setdefault(key, r)
        assert r["input_ids"] == b["input_ids"] and r["start_cache_sha256"] == b["start_cache_sha256"]
        assert r["output_ids"] == r["expected_ids"] == b["output_ids"]
    for key in base:
        assert {r["config"] for r in runs if (r["prompt"], r["round"]) == key} == set(names), key


def paired(runs, a, b):
    """Per prompt-round elapsed-time ratio b / a."""
    t = {(r["prompt"], r["round"], r["config"]): sum(r["ms"]) for r in runs}
    keys = sorted({(p, q) for p, q, _ in t})
    return [t[p, q, b] / t[p, q, a] for p, q in keys]


def ab(name):
    d = load(name)
    runs = d["runs"]
    check_matched(runs, ["idle-window", "idle-window-cycle"])
    lru, cyc = block_stats(runs, "idle-window"), block_stats(runs, "idle-window-cycle")
    ratios = paired(runs, "idle-window", "idle-window-cycle")
    return {"reserved_GiB": d["cache_bytes_reserved"] / GIB, "lru": lru, "cycle": cyc,
            "gain": cyc["tok_s"] / lru["tok_s"] - 1, "bytes": 1 - cyc["GiB_per_token"] / lru["GiB_per_token"],
            "faster": sum(x < 1 for x in ratios), "n": len(ratios), "median_ratio": float(np.median(ratios))}


def main():
    macros = {}
    rep = load("expert_policies.json")
    pol = rep["policies"]

    def hit(p, s):
        return pol[p][str(float(s))]["hit"]

    macros.update(
        ReplayCases=str(len(rep["cases"])),
        ReuseNext=pct(rep["reuse"]["within_last_1"]), ReuseSixteen=pct(rep["reuse"]["within_last_16"]),
        LookaheadOne=pct(rep["lookahead_recall"]["1"]), LookaheadTwo=pct(rep["lookahead_recall"]["2"]),
        LookaheadThree=pct(rep["lookahead_recall"]["3"]),
        ReplayLRU=pct(hit("lru", 1)), ReplayPartition=pct(hit("lru-per-layer", 1)),
        ReplayLFU=pct(hit("lfu-decay-1k", 1)), ReplayTwoQ=pct(hit("2q", 1)),
        ReplayCycle=pct(hit("cycle-hl4", 1)), ReplayOpt=pct(hit("opt", 1)),
        ReplayLRUSmall=pct(hit("lru", 0.6)), ReplayCycleSmall=pct(hit("cycle-hl4", 0.6)),
        ReplayPartitionSmall=pct(hit("lru-per-layer", 0.6)), ReplayOptSmall=pct(hit("opt", 0.6)),
        ReplayCycleThreeQuarter=pct(hit("cycle-hl4", 0.75)),
        WarmupNone=pct(rep["warmup"]["0"]["first_steps"]["0"]),
        WarmupSixtyFour=pct(rep["warmup"]["64"]["first_steps"]["0"]),
        WarmupOverall=pct(rep["warmup"]["64"]["hit"]),
    )

    large, small = ab("policy_ab_m3_4p5.json"), ab("policy_ab_m3_3p0.json")
    for tag, r in (("Large", large), ("Small", small)):
        macros.update({
            f"Policy{tag}Cache": f"{r['reserved_GiB']:.3f}",
            f"Policy{tag}LRU": f"{r['lru']['tok_s']:.2f}", f"Policy{tag}Cycle": f"{r['cycle']['tok_s']:.2f}",
            f"Policy{tag}Gain": pct(r["gain"]), f"Policy{tag}Bytes": pct(r["bytes"]),
            f"Policy{tag}LRUHit": pct(r["lru"]["hit"]), f"Policy{tag}CycleHit": pct(r["cycle"]["hit"]),
            f"Policy{tag}Faster": f"{r['faster']} of {r['n']}",
        })

    sweep = {large["reserved_GiB"]: large, small["reserved_GiB"]: small}
    for p in sorted(LOGS.glob("policy_sweep_m3_*.json")):
        r = ab(p.name)
        sweep[r["reserved_GiB"]] = r
    xs = sorted(sweep)
    wins = [x for x in xs if sweep[x]["cycle"]["tok_s"] > sweep[x]["lru"]["tok_s"]]
    macros.update(SweepCapacities=str(len(xs)), SweepCycleWins=str(len(wins)),
                  SweepMin=f"{xs[0]:.0f}", SweepMax=f"{xs[-1]:.0f}",
                  SweepTopGain=pct(sweep[xs[-1]]["gain"]))

    PENDING = r"\textbf{??}"
    if not (LOGS / "m3_matched.json").exists():  # draft build: visible placeholders
        print("WARNING: m3_matched.json missing; placeholders emitted")
        st = {}
        macros.update(MThreeMatchedRows=PENDING + r" & & & & \\", MThreeMatchedTokens=PENDING,
                      MThreeMatchedBlocks=PENDING, MThreeMatchedCache=PENDING, MThreeSpecGain=PENDING,
                      MThreeCycleGain=PENDING, MThreeTotalGain=PENDING)
    else:
        st = m3_matched(macros)
    write(macros, pol, sweep, xs, st)


def m3_matched(macros):
    m = load("m3_matched.json")
    assert m.get("completed"), "incomplete M3 matched run"
    mm = m["matched"]
    names = list(mm["configs"])
    assert names == ["serial", "overlap", "idle-window", "idle-window-cycle"] and mm["warmup"] == 8
    check_matched(mm["runs"], names)
    st = {n: block_stats(mm["runs"], n) for n in names}
    for n in names:
        st[n]["ratio"] = float(np.median(paired(mm["runs"], "serial", n)))
    display = {"serial": "Serial", "overlap": "Overlap resident experts",
               "idle-window": "Add next-layer speculation", "idle-window-cycle": "Add cycle replacement"}
    macros["MThreeMatchedRows"] = "\n".join(
        f"{display[n]} & {st[n]['tok_s']:.2f} & {st[n]['ratio']:.2f} & {st[n]['GiB_per_token']:.2f} & {pct(st[n]['hit'])} \\\\"
        for n in names)
    macros.update(MThreeMatchedTokens=str(st["serial"]["tokens"]), MThreeMatchedBlocks=str(st["serial"]["blocks"]),
                  MThreeMatchedCache=f"{mm['cache_bytes_reserved'] / GIB:.3f}",
                  MThreeSpecGain=pct(st["idle-window"]["tok_s"] / st["overlap"]["tok_s"] - 1),
                  MThreeCycleGain=pct(st["idle-window-cycle"]["tok_s"] / st["idle-window"]["tok_s"] - 1),
                  MThreeTotalGain=pct(st["idle-window-cycle"]["tok_s"] / st["serial"]["tok_s"] - 1))
    # same work on both machines: per-token expert payload of the shared schedules
    m4 = load("laptop_matched.json")["matched"]["runs"]
    shared = ["serial", "overlap", "idle-window"]
    m4p = {n: block_stats(m4, n)["GiB_per_token"] for n in shared}
    gap = max(abs(m4p[n] - st[n]["GiB_per_token"]) for n in shared)
    swap = (m["host_before"]["swap_used_bytes"], m["host_after"]["swap_used_bytes"])
    macros.update(MThreePayloadGap=f"{gap * 1024:.0f}", MThreeSwapBefore=f"{swap[0] / 2**20:.2f}",
                  MThreeSwapAfter=f"{swap[1] / 2**20:.2f}")
    return st


def write(macros, pol, sweep, xs, st):

    gen_path = LOGS / "m3_generation.json"
    if gen_path.exists():
        g = load("m3_generation.json")
        assert g.get("completed") and g["schedule"] == "idle-window-cycle"
        label = {"explanation": "English", "code": "Python", "chinese": "Chinese",
                 "retrieval_1024": "Retrieval 1K", "retrieval_4096": "Retrieval 4K"}
        rows, speeds = [], []
        for r in g["runs"]:
            rate = f"{r['decode_tok_s']:.2f}" if r["expected_answer"] is None else "--"
            if r["expected_answer"] is None:
                speeds.append(r["decode_tok_s"])
            rows.append(f"{label[r['case']]} & {r['prompt_tokens']} & {r['output_tokens']} & {r['ttft_s']:.1f} & "
                        f"{rate} & {r['sampled_peak_footprint_bytes'] / GIB:.2f} \\\\")
        retrieval = [r for r in g["runs"] if r["expected_answer"] is not None]
        macros.update(MThreeGenerationRows="\n".join(rows),
                      MThreeSpeedRange=f"{min(speeds):.2f}--{max(speeds):.2f}",
                      MThreeRetrievalCorrect=f"{sum(r['answer_matches'] for r in retrieval)} of {len(retrieval)}",
                      MThreeLongTTFT=f"{max(g['runs'], key=lambda r: r['prompt_tokens'])['ttft_s']:.1f}")

    (PAPER / "results_replacement.tex").write_text(
        "% Generated by figures/make_replacement.py from completed logs; do not edit by hand.\n" +
        "\n".join("\\newcommand{\\" + k + "}{" + v + "}" for k, v in macros.items()) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    ax = axes[0]
    scales = sorted(float(s) for s in pol["lru"])
    for p, label, c, ls in (("opt", "Belady (offline bound)", C_OPT, ":"), ("cycle-hl4", "Cycle (ours)", C_CYC, "-"),
                            ("lru-per-layer", "LRU, per-layer partitions", C_PART, "-."), ("lru", "LRU (previous)", C_LRU, "--")):
        ax.plot(scales, [100 * pol[p][str(s)]["hit"] for s in scales], ls, color=c, lw=1.2, marker="o", ms=2.5, label=label)
    ax.axvline(1.0, color="#999", lw=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.set_xlabel("Expert capacity (relative to 4.5 GiB)")
    ax.set_ylabel("Decode hit rate (%)")
    ax.set_ylim(0, 90)
    ax.set_title("(a) Replay of recorded routing", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6.3)
    ax = axes[1]
    ax.plot(xs, [sweep[x]["lru"]["tok_s"] for x in xs], "--", color=C_LRU, marker="s", ms=3, lw=1.2, label="LRU")
    ax.plot(xs, [sweep[x]["cycle"]["tok_s"] for x in xs], "-", color=C_CYC, marker="o", ms=3, lw=1.2, label="Cycle")
    ax.set_xlabel("Reserved expert capacity (GiB)")
    ax.set_ylabel("Decode tokens/s")
    ax.set_ylim(0, None)
    ax.set_title("(b) Matched decode on the M3", loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "replacement.pdf")
    fig.savefig(OUT / "replacement.png", dpi=160)
    (LOGS / "replacement_summary.json").write_text(json.dumps(
        {"sweep": {f"{x:.3f}": sweep[x] for x in xs}, "m3_matched": st, "macros": macros}, indent=1) + "\n")
    print(json.dumps(macros, indent=1))


if __name__ == "__main__":
    main()
