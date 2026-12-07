"""Generate the narrative paper's numbers and figures from completed measurements."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "figures"
GIB = 2**30
LABELS = {"explanation": "English", "code": "Python", "chinese": "Chinese",
          "retrieval_1024": "Retrieval 1K", "retrieval_4096": "Retrieval 4K"}
COLORS = ["#35699b", "#b47a27", "#3c8571", "#8b6e9e", "#8c7771"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.titlesize": 9,
                     "legend.fontsize": 7, "savefig.bbox": "tight"})


def completed(name):
    data = json.loads((PAPER / "logs" / name).read_text())
    if not data.get("completed"):
        raise ValueError(f"Incomplete measurement: {name}")
    return data


def main():
    generation = completed("laptop_generation.json")
    experiment = completed("laptop_matched.json")
    audit = json.loads((PAPER / "logs" / "parameter_audit.json").read_text())
    matched = experiment["matched"]
    rows = generation["runs"]
    assert len(rows) == 5 and {r["case"] for r in rows} == set(LABELS)
    assert all(r["output_tokens"] > 0 and r["finished_eos"] for r in rows)
    assert generation["source_sha256"] == experiment["source_sha256"]
    short = [r for r in rows if r["expected_answer"] is None]
    long = max(rows, key=lambda r: r["prompt_tokens"])
    speeds = [r["decode_tok_s"] for r in short]
    retrieval = [r for r in rows if r["expected_answer"] is not None]
    correct = sum(r["answer_matches"] for r in retrieval)
    blocks = matched["runs"]
    names = list(matched["configs"])
    assert names == ["serial", "overlap", "idle-window"]
    assert matched["warmup"] == 8
    assert len(blocks) == 27 and all(len(r["ms"]) == 12 for r in blocks)
    base = {(r["prompt"], r["round"]): r for r in blocks if r["config"] == "serial"}
    assert set(base) == {(p, r) for p in range(3) for r in range(3)}
    for r in blocks:
        b = base[r["prompt"], r["round"]]
        assert r["input_ids"] == b["input_ids"]
        assert r["output_ids"] == r["expected_ids"] == b["output_ids"]
        assert r["start_cache_sha256"] == b["start_cache_sha256"]
    stats = {}
    for name in names:
        rs = [r for r in blocks if r["config"] == name]
        stats[name] = {
            "tokens": sum(len(r["ms"]) for r in rs),
            "blocks": len(rs),
            "seconds": sum(sum(r["ms"]) for r in rs)/1000,
            "ratios": [sum(r["ms"])/sum(base[r["prompt"], r["round"]]["ms"]) for r in rs],
            "GiB_per_token": sum(r["bytes"] for r in rs)/GIB/sum(len(r["ms"]) for r in rs),
        }
        stats[name]["tok_s"] = stats[name]["tokens"]/stats[name]["seconds"]
    ov, spec = stats["overlap"], stats["idle-window"]
    speed_delta = (spec["tok_s"] / ov["tok_s"] - 1)*100
    finding = (f"Adding next-layer speculation changes aggregate throughput from {ov['tok_s']:.2f} "
               f"to {spec['tok_s']:.2f} tokens/s, a {abs(speed_delta):.1f}\\% "
               f"{'increase' if speed_delta >= 0 else 'decrease'} relative to overlap alone.")
    macros = {
        "GenerationSpeedRange": f"{min(speeds):.2f}--{max(speeds):.2f}",
        "GenerationPeakFootprint": f"{max(r['sampled_peak_footprint_bytes'] for r in rows)/GIB:.2f}",
        "GenerationCache": f"{generation['cache_bytes_reserved']/GIB:.3f}",
        "LongPromptTokens": f"{long['prompt_tokens']:,}".replace(",", "{,}"),
        "LongPromptTTFT": f"{long['ttft_s']:.1f}",
        "SwapStart": f"{generation['host_before']['swap_used_bytes']/GIB:.2f}",
        "SwapEnd": f"{generation['host_after']['swap_used_bytes']/GIB:.2f}",
        "MatchedTokens": str(stats['serial']['tokens']),
        "MatchedBlocks": str(stats['serial']['blocks']),
        "MatchedCache": f"{matched['cache_bytes_reserved']/GIB:.3f}",
        "MatchedFinding": finding,
        "SpeculationGain": f"{speed_delta:.1f}",
        "SpeculationExtraPayload": f"{(spec['GiB_per_token']/ov['GiB_per_token']-1)*100:.1f}",
        "RetrievalOutcome": ("Both retrieval requests return the planted access code exactly."
                             if correct == len(retrieval) else
                             f"The planted code is recovered exactly in {correct} of {len(retrieval)} retrieval requests."),
    }
    generation_rows = []
    for r in rows:
        rate = f"{r['decode_tok_s']:.2f}" if r['expected_answer'] is None else "--"
        generation_rows.append(f"{LABELS[r['case']]} & {r['prompt_tokens']} & {r['output_tokens']} & "
                               f"{r['ttft_s']:.1f} & {rate} & {r['sampled_peak_footprint_bytes']/GIB:.2f} " + r"\\")
    display = {"serial": "Serial", "overlap": "Overlap resident experts", "idle-window": "Add next-layer speculation"}
    matched_rows = [f"{display[n]} & {stats[n]['tok_s']:.2f} & "
                    f"{np.median(stats[n]['ratios']):.2f} & {stats[n]['GiB_per_token']:.2f} " + r"\\" for n in names]
    macros.update(GenerationRows="\n".join(generation_rows), MatchedRows="\n".join(matched_rows))
    (PAPER / "results.tex").write_text("% Generated from completed measurement logs; do not edit by hand.\n" +
        "\n".join("\\newcommand{\\"+name+"}{"+value+"}" for name,value in macros.items()) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.5), gridspec_kw={"width_ratios": [1, 1.65]})
    ax = axes[0]
    values = [audit['converted_weight_bytes']/GIB, int(generation['hardware']['hw.memsize'])/GIB]
    ax.barh([1, 0], values, color=[COLORS[1], COLORS[0]], height=0.55)
    for y, v in zip([1, 0], values):
        ax.text(v+5, y, f"{v:.1f}" if v > 100 else f"{v:g}", va="center", fontsize=8)
    ax.set_yticks([1, 0], ["Checkpoint", "RAM"])
    ax.set_xlim(0, 395)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("Capacity (GiB)")
    ax.set_title("(a) Stored model and memory", loc="left")
    ax = axes[1]
    samples = generation['memory_samples']
    for name, color in zip(LABELS, COLORS):
        ss = [s for s in samples if s['phase'] == name]
        if not ss:
            continue
        x = np.array([s['elapsed_s'] for s in ss])/60
        ax.plot(x, [s['footprint_bytes']/GIB for s in ss], color=color, lw=1, label=LABELS[name])
        ax.axvline(x[0], color=color, alpha=0.25, lw=0.5)
    ax.axhline(24, color="#555", linestyle="--", lw=0.7)
    ax.text(0.98, 24.3, "Physical memory", transform=ax.get_yaxis_transform(), ha="right", fontsize=7)
    ax.set_ylim(0, max(26, generation['sampled_peak_footprint_bytes']/GIB+2))
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Process footprint (GiB)")
    ax.set_title("(b) Process footprint during requests", loc="left")
    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=6.5)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "working_set.pdf")
    fig.savefig(OUT / "working_set.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.9, 2.2))
    overlap_base = {(r['prompt'], r['round']): sum(r['ms'])
                    for r in blocks if r['config'] == 'overlap'}
    for pi, color in enumerate(COLORS[:3]):
        rs = [r for r in blocks if r['config'] == 'idle-window' and r['prompt'] == pi]
        ratios = [sum(r['ms'])/overlap_base[pi,r['round']] for r in rs]
        x = pi + np.linspace(-0.12, 0.12, len(ratios))
        ax.scatter(x, ratios, s=28, marker=["o", "s", "^"][pi], facecolor=color,
                   edgecolor="white", linewidth=0.4)
        ax.plot([pi-0.25,pi+0.25], [np.median(ratios)]*2, color="#222", lw=1.2)
    ax.axhline(1, color="#555", lw=0.6, linestyle="--")
    ax.set_xticks(range(3), ["English: tea", "English: compiler", "Chinese"])
    ax.set_ylabel("Speculation / overlap time")
    ax.set_ylim(0.7, 1.05)
    ax.set_xlim(-0.55, 2.55)
    ax.text(2.5, 1.012, "Equal time", ha="right", fontsize=7, color="#555")
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    fig.savefig(OUT / "matched_schedules.pdf")
    fig.savefig(OUT / "matched_schedules.png", dpi=160)
    plt.close(fig)
    (PAPER / "logs" / "paper_summary.json").write_text(json.dumps({
        "generation_source_sha256": generation['source_sha256'],
        "matched_source_sha256": experiment['source_sha256'], "schedules": stats,
        "generation_tokens": sum(r['output_tokens'] for r in rows),
        "retrieval_correct": correct}, indent=2) + "\n")
    print(json.dumps(macros, indent=2))


if __name__ == "__main__":
    main()
