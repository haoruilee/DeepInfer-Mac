"""Generate the single-laptop working-set and schedule comparisons in house style."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from house_style import PALETTE, apply_style, hatched_bars, new_panel, save_panel, style_legend  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "figures"
GIB = 2**30
LABELS = {
    "explanation": "English",
    "code": "Python",
    "chinese": "Chinese",
    "retrieval_1024": "Retrieval 1K",
    "retrieval_4096": "Retrieval 4K",
}
TRACE_COLORS = [
    PALETTE["blue"],
    PALETTE["blue_dark"],
    PALETTE["pink"],
    PALETTE["teal"],
    PALETTE["sweep"][2],
]


def completed(name: str) -> dict:
    data = json.loads((PAPER / "logs" / name).read_text())
    if not data.get("completed"):
        raise ValueError(f"Incomplete measurement: {name}")
    return data


def main() -> None:
    apply_style()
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
            "seconds": sum(sum(r["ms"]) for r in rs) / 1000,
            "ratios": [sum(r["ms"]) / sum(base[r["prompt"], r["round"]]["ms"]) for r in rs],
            "GiB_per_token": sum(r["bytes"] for r in rs) / GIB / sum(len(r["ms"]) for r in rs),
        }
        stats[name]["tok_s"] = stats[name]["tokens"] / stats[name]["seconds"]
    ov, spec = stats["overlap"], stats["idle-window"]
    speed_delta = (spec["tok_s"] / ov["tok_s"] - 1) * 100
    finding = (
        f"Adding next-layer speculation changes aggregate throughput from {ov['tok_s']:.2f} "
        f"to {spec['tok_s']:.2f} tokens/s, a {abs(speed_delta):.1f}\\% "
        f"{'increase' if speed_delta >= 0 else 'decrease'} relative to overlap alone."
    )
    macros = {
        "GenerationSpeedRange": f"{min(speeds):.2f}--{max(speeds):.2f}",
        "GenerationPeakFootprint": f"{max(r['sampled_peak_footprint_bytes'] for r in rows)/GIB:.2f}",
        "GenerationCache": f"{generation['cache_bytes_reserved']/GIB:.3f}",
        "LongPromptTokens": f"{long['prompt_tokens']:,}".replace(",", "{,}"),
        "LongPromptTTFT": f"{long['ttft_s']:.1f}",
        "SwapStart": f"{generation['host_before']['swap_used_bytes']/GIB:.2f}",
        "SwapEnd": f"{generation['host_after']['swap_used_bytes']/GIB:.2f}",
        "MatchedTokens": str(stats["serial"]["tokens"]),
        "MatchedBlocks": str(stats["serial"]["blocks"]),
        "MatchedCache": f"{matched['cache_bytes_reserved']/GIB:.3f}",
        "MatchedFinding": finding,
        "SpeculationGain": f"{speed_delta:.1f}",
        "SpeculationExtraPayload": f"{(spec['GiB_per_token']/ov['GiB_per_token']-1)*100:.1f}",
        "RetrievalOutcome": (
            "Both retrieval requests return the planted access code exactly."
            if correct == len(retrieval)
            else f"The planted code is recovered exactly in {correct} of {len(retrieval)} retrieval requests."
        ),
    }
    generation_rows = []
    for r in rows:
        rate = f"{r['decode_tok_s']:.2f}" if r["expected_answer"] is None else "--"
        generation_rows.append(
            f"{LABELS[r['case']]} & {r['prompt_tokens']} & {r['output_tokens']} & "
            f"{r['ttft_s']:.1f} & {rate} & {r['sampled_peak_footprint_bytes']/GIB:.2f} " + r"\\"
        )
    display = {
        "serial": "Serial",
        "overlap": "Overlap resident experts",
        "idle-window": "Add next-layer speculation",
    }
    matched_rows = [
        f"{display[n]} & {stats[n]['tok_s']:.2f} & "
        f"{np.median(stats[n]['ratios']):.2f} & {stats[n]['GiB_per_token']:.2f} " + r"\\"
        for n in names
    ]
    macros.update(GenerationRows="\n".join(generation_rows), MatchedRows="\n".join(matched_rows))
    (PAPER / "results.tex").write_text(
        "% Generated from completed measurement logs; do not edit by hand.\n"
        + "\n".join("\\newcommand{\\" + name + "}{" + value + "}" for name, value in macros.items())
        + "\n"
    )

    # Figure 3(a): Stored checkpoint vs. physical unified memory vs. peak footprint
    fig, ax = new_panel("half")
    ckpt_gib = audit["converted_weight_bytes"] / GIB
    ram_gib = int(generation["hardware"]["hw.memsize"]) / GIB
    peak_gib = max(r["sampled_peak_footprint_bytes"] for r in rows) / GIB
    ys = np.array([2, 1, 0])
    vals = [ckpt_gib, ram_gib, peak_gib]
    ax.barh(
        [2],
        [ckpt_gib],
        height=0.52,
        color=PALETTE["blue_light"],
        hatch="///",
        edgecolor=PALETTE["hatch_edge"],
        linewidth=1.0,
    )
    ax.barh([1], [ram_gib], height=0.52, color=PALETTE["pink_light"], edgecolor=PALETTE["pink_dark"], linewidth=1.0)
    ax.barh([0], [peak_gib], height=0.52, color=PALETTE["blue"], edgecolor=PALETTE["blue"], linewidth=0.8)
    for y, v in zip(ys, vals):
        ax.text(v + 7, y, f"{v:.1f} GiB" if v != 24 else "24.0 GiB", va="center", fontsize=13.0, fontweight="bold")
    ax.set_yticks(ys, ["Checkpoint", "Unified RAM", "Peak Footprint"])
    ax.set_xlim(0, 430)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.grid(False)
    ax.grid(axis="x", linestyle="--", linewidth=1.15, color=PALETTE["grid"])
    ax.set_xlabel("Storage / Memory (GiB)")
    save_panel(fig, OUT, "working_set_a")

    # Figure 3(b): Process memory footprint trace across the five requests
    fig, ax = new_panel("half")
    samples = generation["memory_samples"]
    ax.axhline(24.0, color=PALETTE["spine"], linestyle="--", lw=1.9, label="24 GiB RAM")
    for name, color in zip(LABELS, TRACE_COLORS):
        ss = [s for s in samples if s["phase"] == name]
        if not ss:
            continue
        x = np.array([s["elapsed_s"] for s in ss]) / 60.0
        ax.plot(x, [s["footprint_bytes"] / GIB for s in ss], color=color, lw=2.3, label=LABELS[name])
        ax.axvline(x[0], color=color, alpha=0.25, lw=1.0, ls=":")
    ax.set_ylim(0, 26.5)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Elapsed Time (min)")
    ax.set_ylabel("Process Footprint (GiB)")
    style_legend(ax, loc="lower right", ncol=2, fontsize=11.5)
    save_panel(fig, OUT, "working_set_b")

    # Figure 4: Matched-block next-layer speculation / resident-overlap time ratio
    fig, ax = new_panel("single")
    overlap_base = {(r["prompt"], r["round"]): sum(r["ms"]) for r in blocks if r["config"] == "overlap"}
    p_colors = [PALETTE["blue"], PALETTE["pink"], PALETTE["blue_dark"]]
    p_markers = ["o", "s", "^"]
    ax.axhline(1.0, color=PALETTE["spine"], lw=1.8, linestyle="--", label="Equal Time (1.00)")
    for pi in range(3):
        rs = [r for r in blocks if r["config"] == "idle-window" and r["prompt"] == pi]
        ratios = [sum(r["ms"]) / overlap_base[pi, r["round"]] for r in rs]
        x = pi + np.linspace(-0.13, 0.13, len(ratios))
        ax.scatter(
            x,
            ratios,
            s=85,
            marker=p_markers[pi],
            facecolor=p_colors[pi],
            edgecolor="white",
            linewidth=1.1,
            zorder=4,
        )
        med = float(np.median(ratios))
        ax.plot([pi - 0.24, pi + 0.24], [med, med], color="#1F1F1F", lw=2.6, zorder=5)
        ax.annotate(
            f"{med:.2f}",
            (pi + 0.26, med),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=12.5,
            fontweight="bold",
        )
    ax.set_xticks(range(3), ["English: Tea", "English: Compiler", "Chinese"])
    ax.set_ylabel("Relative Time (Spec. / Overlap)")
    ax.set_ylim(0.70, 1.06)
    ax.set_yticks([0.70, 0.80, 0.90, 1.00])
    ax.set_xlim(-0.55, 2.75)
    style_legend(ax, loc="lower right")
    save_panel(fig, OUT, "matched_schedules")

    (PAPER / "logs" / "paper_summary.json").write_text(
        json.dumps(
            {
                "generation_source_sha256": generation["source_sha256"],
                "matched_source_sha256": experiment["source_sha256"],
                "schedules": stats,
                "generation_tokens": sum(r["output_tokens"] for r in rows),
                "retrieval_correct": correct,
            },
            indent=2,
        )
        + "\n"
    )
    print("Generated results.tex, working_set_{a,b}.{pdf,png}, and matched_schedules.{pdf,png}")


if __name__ == "__main__":
    main()
