"""Generate LaTeX macros (`paper/results_fourmac.tex`) and three standalone house-style
panels from the December 18-19 four-Mac Thunderbolt campaign (`paper/logs/fourmac-20261219-ce9396d/`):

  - `paper/figures/fourmac_qwen_scale.{pdf,png}`   : 1-4 Mac super-linear Qwen3-30B-A3B & 14B scaling
  - `paper/figures/fourmac_paged_kv.{pdf,png}`     : 6.1K & 26.9K shared-document Paged vs. Contiguous KV
  - `paper/figures/fourmac_deepseek_cohort.{pdf,png}` : DeepSeek-V4.1 4-Mac cohorts & 2.05M-token flash savings

Run from the repository root:
  .venv/bin/python paper/figures/make_fourmac_campaign.py
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import geometric_mean
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from house_style import PALETTE, apply_style, color_yaxis, hatched_bars, new_panel, save_panel, style_legend  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
BUNDLE = PAPER / "logs" / "fourmac-20261219-ce9396d"
OUT = PAPER / "figures"


def _macro(name: str, val) -> str:
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def load_bundle():
    r1 = json.loads((BUNDLE / "round1-2daf7b9-summary.json").read_text())
    r2 = json.loads((BUNDLE / "round2-ce9396d-summary.json").read_text())
    r3 = json.loads((BUNDLE / "round3-ce9396d-cliff-free-summary.json").read_text())
    r4 = json.loads((BUNDLE / "round4-c29fd8c-summary.json").read_text())
    p30 = json.loads((BUNDLE / "policy-lru-cycle-3.0.json").read_text())
    p45 = json.loads((BUNDLE / "policy-lru-cycle-4.5.json").read_text())
    p27 = json.loads((BUNDLE / "paged-m4b-27k-summary.json").read_text())
    return r1, r2, r3, r4, p30, p45, p27


def write_macros(r1, r2, r3, r4, p30, p45, p27) -> dict:
    c1 = {c["group"]: c for c in r1["comparisons"] if "group" in c}
    c2 = {c["group"]: c for c in r2["comparisons"] if "group" in c}
    c3 = {c["group"]: c for c in r3["comparisons"] if "group" in c}
    by1 = {c["id"]: c for c in r1["cases"]}
    by4 = {c["id"]: c for c in r4["cases"]}

    # Qwen weak & strong scaling
    qw1 = c1["qwen-weak"]["baseline_tok_s"]  # 77.31
    qw2 = next(c["tok_s"] for c in r1["comparisons"] if c.get("group") == "qwen-weak" and c.get("arm") == "2-mac")
    qw4 = next(c["tok_s"] for c in r1["comparisons"] if c.get("group") == "qwen-weak" and c.get("arm") == "4-mac")
    q_bal = c1["qwen-stages"]["tok_s"]  # 358.13
    q_flex = c1["qwen-schedule"]["tok_s"]  # 112.81
    q_wave_sched = c1["qwen-schedule"]["baseline_tok_s"]  # 342.36
    qs1 = c1["qwen-strong"]["baseline_tok_s"]
    qs2 = next(c["tok_s"] for c in r1["comparisons"] if c.get("group") == "qwen-strong" and c.get("arm") == "2-mac")
    qs4 = next(c["tok_s"] for c in r1["comparisons"] if c.get("group") == "qwen-strong" and c.get("arm") == "4-mac")
    q14_rate = by1["qwen14-four-mac"]["nodes"]["m4b"]["rank"]["tok_s_second_half"]  # 311.14

    # 24-pair SSD lookahead geomean across 4 Macs
    ssd_pairs = [c for c in r1["comparisons"] if c.get("group") in ("ssd-ordinary-abba", "ssd-ordinary-heldout")]
    assert len(ssd_pairs) == 24 and all(c["exact_ids"] for c in ssd_pairs)
    ssd_geomean = geometric_mean(c["speedup"] for c in ssd_pairs)

    # Paged vs contiguous (Round 1 + Round 4 streamed rebind + 26.9K m4b record)
    p_m4a_r1 = by1["paged-continuous"]["nodes"]["m4a"]["rows"]
    p_m4a_r4 = by4["paged-continuous"]["nodes"]["m4a"]["rows"]

    c6_r1_s = float(np.mean([r["complete_s"] for r in p_m4a_r1 if r["mode"] == "contiguous"]))
    c6_r4_s = float(np.mean([r["complete_s"] for r in p_m4a_r4 if r["mode"] == "contiguous"]))
    p6_s = float(np.mean([r["complete_s"] for r in p_m4a_r1 if r["mode"] == "paged"]))
    c6_r1_tok = float(np.mean([r["decode_tok_s"] for r in p_m4a_r1 if r["mode"] == "contiguous"]))
    c6_r4_tok = float(np.mean([r["decode_tok_s"] for r in p_m4a_r4 if r["mode"] == "contiguous"]))
    p6_tok = float(np.mean([r["decode_tok_s"] for r in p_m4a_r4 if r["mode"] == "paged"]))
    c6_r1_gib = max(r["peak_mlx_gib"] for r in p_m4a_r1 if r["mode"] == "contiguous")
    c6_r4_gib = max(r["peak_mlx_gib"] for r in p_m4a_r4 if r["mode"] == "contiguous")
    p6_gib = max(r["peak_mlx_gib"] for r in p_m4a_r4 if r["mode"] == "paged")

    p27_rows = p27["paged_runs"]
    assert p27["paged_exact_ids_across_all_4_runs"] and p27["contiguous_timed_out"]
    p27_best_s = min(r["complete_s"] for r in p27_rows)
    p27_best_tok = max(r["decode_tok_s"] for r in p27_rows)
    p27_gib = max(r["peak_mlx_bytes"] for r in p27_rows) / 2**30

    # DeepSeek pipeline (R1 -> R3 cliff-free) & 8K KV Mesh & 2M-token Endurance
    ds_fix_w_r1 = c1["deepseek-cohort"]["baseline_tok_s"]
    ds_fix_w_r3 = c3["deepseek-cohort"]["baseline_tok_s"]
    ds_fix_c_r2 = c2["deepseek-cohort"]["tok_s"]
    ds_fix_c_r3 = c3["deepseek-cohort"]["tok_s"]
    ds_live_w_r1 = c1["deepseek-live"]["baseline_tok_s"]
    ds_live_w_r3 = c3["deepseek-live"]["baseline_tok_s"]
    ds_live_c_r3 = c3["deepseek-live"]["tok_s"]

    mw_nodes = by1["million-wave"]["nodes"]
    mc_nodes = by1["million-cohort"]["nodes"]
    mw_nand_tb = sum(n["resources"]["run"]["host_nand_read_gb"] for n in mw_nodes.values()) / 1000.0
    mc_nand_tb = sum(n["resources"]["run"]["host_nand_read_gb"] for n in mc_nodes.values()) / 1000.0
    mw_gb_step = sum(n["rank"]["GB_per_stage"] for n in mw_nodes.values())
    mc_gb_step = sum(n["rank"]["GB_per_stage"] for n in mc_nodes.values())

    # M3 policy A/B
    def pol_stats(doc, cfg):
        runs = [r for r in doc["runs"] if r["config"] == cfg]
        tok_s = sum(len(r["ms"]) for r in runs) / (sum(sum(r["ms"]) for r in runs) / 1000.0)
        hits = sum(r["hits"] + r["prefetch_hits"] for r in runs)
        tot = hits + sum(r["misses"] for r in runs)
        return tok_s, 100.0 * hits / tot

    m3_30_lru_tok, m3_30_lru_hit = pol_stats(p30, "idle-window")
    m3_30_cyc_tok, m3_30_cyc_hit = pol_stats(p30, "idle-window-cycle")
    m3_45_lru_tok, m3_45_lru_hit = pol_stats(p45, "idle-window")
    m3_45_cyc_tok, m3_45_cyc_hit = pol_stats(p45, "idle-window-cycle")

    lines = [
        "% Auto-generated by paper/figures/make_fourmac_campaign.py from paper/logs/fourmac-20261219-ce9396d/\n",
        _macro("FMQwenWeakOne", f"{qw1:.2f}"),
        _macro("FMQwenWeakTwo", f"{qw2:.2f}"),
        _macro("FMQwenWeakFour", f"{qw4:.2f}"),
        _macro("FMQwenWeakFourMult", f"{qw4 / qw1:.2f}"),
        _macro("FMQwenBalancedFour", f"{q_bal:.2f}"),
        _macro("FMQwenBalancedMult", f"{q_bal / qw1:.2f}"),
        _macro("FMQwenFlexGen", f"{q_flex:.2f}"),
        _macro("FMQwenOverFlexX", f"{q_wave_sched / q_flex:.2f}"),
        _macro("FMQwenStrongOne", f"{qs1:.2f}"),
        _macro("FMQwenStrongTwo", f"{qs2:.2f}"),
        _macro("FMQwenStrongFour", f"{qs4:.2f}"),
        _macro("FMQwenStrongMult", f"{qs4 / qs1:.2f}"),
        _macro("FMQwenFourteenFour", f"{q14_rate:.2f}"),
        _macro("FMSSDLookaheadGeomeanX", f"{ssd_geomean:.3f}"),
        _macro("FMNativeOneOurs", f"{c2['native-1']['tok_s']:.2f}"),
        _macro("FMNativeOneMLX", f"{c2['native-1']['baseline_tok_s']:.2f}"),
        _macro("FMNativeThirtyTwoOurs", f"{c2['native-32']['tok_s']:.2f}"),
        _macro("FMNativeThirtyTwoMLX", f"{c2['native-32']['baseline_tok_s']:.2f}"),
        _macro("FMHTTPOneOurs", f"{c1['http-1']['tok_s']:.2f}"),
        _macro("FMHTTPOneLlama", f"{c1['http-1']['baseline_tok_s']:.2f}"),
        _macro("FMHTTPThirtyTwoOurs", f"{c1['http-32']['tok_s']:.2f}"),
        _macro("FMHTTPThirtyTwoLlama", f"{c1['http-32']['baseline_tok_s']:.2f}"),
        _macro("FMPagedSixTokS", f"{p6_tok:.2f}"),
        _macro("FMContigSixRFourTokS", f"{c6_r4_tok:.2f}"),
        _macro("FMContigSixROneGiB", f"{c6_r1_gib:.2f}"),
        _macro("FMContigSixRFourGiB", f"{c6_r4_gib:.2f}"),
        _macro("FMPagedSixGiB", f"{p6_gib:.2f}"),
        _macro("FMPagedTwentySevenBestS", f"{p27_best_s:.2f}"),
        _macro("FMPagedTwentySevenBestTokS", f"{p27_best_tok:.2f}"),
        _macro("FMPagedTwentySevenGiB", f"{p27_gib:.2f}"),
        _macro("FMDSFixedWaveRThree", f"{ds_fix_w_r3:.2f}"),
        _macro("FMDSFixedCohortBest", f"{max(ds_fix_c_r2, ds_fix_c_r3):.2f}"),
        _macro("FMDSLiveWaveRThree", f"{ds_live_w_r3:.2f}"),
        _macro("FMDSLiveCohortRThree", f"{ds_live_c_r3:.2f}"),
        _macro("FMMillionWaveNANDTB", f"{mw_nand_tb:.2f}"),
        _macro("FMMillionCohortNANDTB", f"{mc_nand_tb:.2f}"),
        _macro("FMMillionNANDSavedTB", f"{mw_nand_tb - mc_nand_tb:.1f}"),
        _macro("FMMillionNANDSavedPct", f"{100.0 * (mw_nand_tb - mc_nand_tb) / mw_nand_tb:.1f}"),
        _macro("FMMillionExpertSavedPct", f"{100.0 * (mw_gb_step - mc_gb_step) / mw_gb_step:.1f}"),
        _macro("FMMThreeSmallHitLRU", f"{m3_30_lru_hit:.1f}"),
        _macro("FMMThreeSmallHitCycle", f"{m3_30_cyc_hit:.1f}"),
        _macro("FMMThreeSmallSpdX", f"{m3_30_cyc_tok / m3_30_lru_tok:.2f}"),
        _macro("FMMThreeLargeHitLRU", f"{m3_45_lru_hit:.1f}"),
        _macro("FMMThreeLargeHitCycle", f"{m3_45_cyc_hit:.1f}"),
    ]
    (PAPER / "results_fourmac.tex").write_text("".join(lines))
    return {
        "qw1": qw1, "qw2": qw2, "qw4": qw4, "q_bal": q_bal, "q_flex": q_flex, "q14": q14_rate,
        "c6_r1_s": c6_r1_s, "c6_r4_s": c6_r4_s, "p6_s": p6_s,
        "c6_r1_gib": c6_r1_gib, "c6_r4_gib": c6_r4_gib, "p6_gib": p6_gib,
        "p27_s": p27_best_s, "p27_gib": p27_gib,
        "ds_fix_w": ds_fix_w_r1, "ds_fix_w_r3": ds_fix_w_r3, "ds_fix_c": max(ds_fix_c_r2, ds_fix_c_r3),
        "ds_live_w": ds_live_w_r1, "ds_live_w_r3": ds_live_w_r3, "ds_live_c": ds_live_c_r3,
        "mw_tb": mw_nand_tb, "mc_tb": mc_nand_tb,
    }


def panel_qwen_scale(d: dict) -> None:
    """Panel (a): 1-4 Mac Thunderbolt scaling on Qwen3-30B-A3B and Qwen3-14B."""
    fig, ax = new_panel("third")
    labels = ["1 Mac\n30B", "2 Macs\n30B", "4-Mac\nFlexGen", "4-Mac\n30B", "4-Mac\n14B"]
    vals = [d["qw1"], d["qw2"], d["q_flex"], d["q_bal"], d["q14"]]
    xs = np.arange(len(labels))
    w = 0.56

    colors = [PALETTE["blue_light"], PALETTE["blue_light"], PALETTE["pink_light"], PALETTE["blue"], PALETTE["pink"]]
    for i, (x, v, c) in enumerate(zip(xs, vals, colors, strict=True)):
        if i == 2:
            hatched_bars(ax, [x], [v], w, c)
        else:
            ax.bar([x], [v], w, color=c, edgecolor=PALETTE["hatch_edge"] if c in (PALETTE["blue_light"], PALETTE["pink_light"]) else c, linewidth=0.9)
        tag = f"{v:.0f}"
        ax.annotate(
            tag,
            (x, v),
            xytext=(0, 3.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
        )

    ax.annotate(
        "4.63x (3.03x FlexGen)",
        (xs[3], vals[3]),
        xytext=(-34, 18),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=PALETTE["blue_text"],
        bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.85},
    )
    ax.axvline(3.5, ls="--", lw=1.3, color=PALETTE["sep"])
    ax.set_xlim(-0.55, len(labels) - 0.45)
    ax.set_ylim(0, 445)
    ax.set_yticks([0, 100, 200, 300, 400])
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=11.5)
    ax.set_xlabel("Thunderbolt Pipeline Setting")
    ax.set_ylabel("Throughput (tok/s)")
    save_panel(fig, OUT, "fourmac_qwen_scale")


def panel_paged_kv(d: dict) -> None:
    """Panel (b): 6.1K and 26.9K shared-document Paged vs. Contiguous KV completion time & swap survival."""
    fig, ax = new_panel("third")
    xs = np.array([0.0, 1.32])
    w = 0.35

    # Cap 26.9K contiguous >1800s bar visually at 50s with explicit >1,800s swap-stall label
    contig_display = [d["c6_r4_s"], 50.0]
    paged_vals = [d["p6_s"], d["p27_s"]]

    b_c = hatched_bars(ax, xs - w / 2 - 0.03, contig_display, w, PALETTE["pink_light"], label="Contiguous KV")
    b_p = ax.bar(xs + w / 2 + 0.03, paged_vals, w, color=PALETTE["blue"], edgecolor=PALETTE["blue"], label="Paged KV (Ours)")

    # 6.1K labels
    ax.annotate(
        f"{d['c6_r4_s']:.1f}s\n(20.1G)",
        (b_c[0].get_x() + w / 2, d["c6_r4_s"]),
        xytext=(-4, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["spine"],
    )
    ax.annotate(
        f"{d['p6_s']:.1f}s\n(17.7G)",
        (b_p[0].get_x() + w / 2, d["p6_s"]),
        xytext=(5, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["blue_text"],
    )

    # 26.9K labels: broken-bar cap for >1,800s swap stall vs 28.5s zero-swap
    cx1 = b_c[1].get_x() + w / 2
    ax.plot([cx1 - 0.15, cx1 + 0.15], [47.2, 48.8], color="white", lw=3.2, zorder=5)
    ax.plot([cx1 - 0.15, cx1 + 0.15], [47.2, 48.8], color=PALETTE["pink_dark"], lw=1.4, zorder=6)
    ax.annotate(
        ">1800s Swap\n(31.7G)",
        (cx1, 50.0),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color=PALETTE["pink_text"],
    )
    ax.annotate(
        f"{d['p27_s']:.1f}s (>60x)\n(19.2G, 0 Swap)",
        (b_p[1].get_x() + w / 2, d["p27_s"]),
        xytext=(11, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.3,
        fontweight="bold",
        color=PALETTE["blue_text"],
        bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.85},
    )

    ax.set_xlim(-0.56, 2.08)
    ax.set_ylim(0, 78)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xticks(xs)
    ax.set_xticklabels(["6.1K Doc.\n(4x128 tok)", "26.9K Doc.\n(4x128 tok)"], fontsize=12.0)
    ax.set_xlabel("Shared Prefix on 24 GiB Air")
    ax.set_ylabel("Warm Completion (s)")
    style_legend(ax, loc="upper left", fontsize=11.5)
    save_panel(fig, OUT, "fourmac_paged_kv")


def panel_deepseek_cohort(d: dict) -> None:
    """Panel (c): Dual-axis DeepSeek-V4.1 4-Mac Thunderbolt cohorts & 1.02M-token NAND flash savings."""
    fig, ax = new_panel("third_dual")
    ax2 = ax.twinx()

    xs = np.array([0.0, 1.05, 2.25])
    w = 0.34

    # Left axis (bars 0 & 1): Fixed and Live-Refill 4-Mac Thunderbolt tok/s
    wave_rates = [d["ds_fix_w_r3"], d["ds_live_w_r3"]]
    cohort_rates = [d["ds_fix_c"], d["ds_live_c"]]
    b_w = hatched_bars(ax, xs[:2] - w / 2 - 0.02, wave_rates, w, PALETTE["blue_light"], label="Single Wave")
    b_c = ax.bar(xs[:2] + w / 2 + 0.02, cohort_rates, w, color=PALETTE["blue"], edgecolor=PALETTE["blue"], label="2-Wave Cohort")

    for bar in list(b_w) + list(b_c):
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}",
            (bar.get_x() + w / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.4,
            fontweight="bold",
            color=PALETTE["blue_text"],
        )

    # Right axis (group 2): 1.02M-token Endurance physical NAND reads (TB)
    b_nw = hatched_bars(ax2, [xs[2] - w / 2 - 0.02], [d["mw_tb"]], w, PALETTE["pink_light"])
    b_nc = ax2.bar([xs[2] + w / 2 + 0.02], [d["mc_tb"]], w, color=PALETTE["pink"], edgecolor=PALETTE["pink"])
    for bar in list(b_nw) + list(b_nc):
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}",
            (bar.get_x() + w / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.4,
            fontweight="bold",
            color=PALETTE["pink_text"],
        )
    ax2.annotate(
        "-30 TB",
        (xs[2] + w / 2 + 0.02, d["mc_tb"]),
        xytext=(6, 16),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["pink_text"],
    )

    ax.axvline(1.65, ls="--", lw=1.3, color=PALETTE["sep"])
    ax2.grid(False)
    ax.set_ylim(0, 23.0)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax2.set_ylim(0, 101.2)
    ax2.set_yticks([0, 22, 44, 66, 88])
    color_yaxis(ax, PALETTE["blue_text"])
    color_yaxis(ax2, PALETTE["pink_text"])

    ax.set_xlim(-0.52, 2.90)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Fixed\nBatch", "24 Live\nRefills", "1M-Tok\nNAND"], fontsize=11.5)
    ax.set_xlabel("4-Mac DeepSeek-V4.1")
    ax.set_ylabel("Decode Rate (tok/s)")
    ax2.set_ylabel("Flash Reads (TB)")
    style_legend(ax, loc="upper left", fontsize=10.8)
    save_panel(fig, OUT, "fourmac_deepseek_cohort")


def main() -> None:
    apply_style()
    data = write_macros(*load_bundle())
    panel_qwen_scale(data)
    panel_paged_kv(data)
    panel_deepseek_cohort(data)
    print("Generated paper/results_fourmac.tex and paper/figures/fourmac_{qwen_scale,paged_kv,deepseek_cohort}.{pdf,png}")


if __name__ == "__main__":
    main()
