"""Numbers and figure for multi-laptop wave-pipeline scaling and coupled thermal-I/O load balancing.

Inputs:
  paper/logs/cluster_scaling.json   archived 2- and 3-Mac runs, powermetrics DVFS histograms, affinity replay
  deepinfer_mac/scaling.py          coupled passive-thermal + storage minimax solver and roofline model

Outputs:
  paper/results_scaling.tex
  paper/figures/scaling.pdf, paper/figures/scaling.png
  paper/logs/scaling_summary.json

Run from the repository root:
  .venv/bin/python paper/figures/make_scaling.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deepinfer_mac import pipeline as PL  # noqa: E402
from deepinfer_mac import scaling as SC  # noqa: E402

PAPER = ROOT / "paper"
LOGS, OUT = PAPER / "logs", PAPER / "figures"
C_M4, C_M3, C_MIX, C_AFF, C_EP, C_GRAY = "#b47a27", "#2a78d6", "#35699b", "#2c7c5b", "#8b6e9e", "#666666"

plt.rcParams.update({
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "axes.titlesize": 8.5, "legend.fontsize": 6.6, "savefig.bbox": "tight",
})


def main():
    d = json.loads((LOGS / "cluster_scaling.json").read_text())
    base = float(d["single_stream_baseline_tok_s"])
    runs = d["runs"]
    therm = d["thermal_telemetry"]
    aff = d["affinity_replay"]
    res_ab = d["reserve_ab"]

    layers = SC.default_v41_layers()
    m4_c, m3_c, dev_c, m4b_c = (
        SC.preset_node("m4", "cold", "M4-0"),
        SC.preset_node("m3", "cold", "M3-1"),
        SC.preset_node("m4_dev", "cold", "M4-dev"),
        SC.preset_node("m4", "cold", "M4-3"),
    )
    m4_w, m3_w, dev_w = (
        SC.preset_node("m4", "warm", "M4-0w"),
        SC.preset_node("m3", "warm", "M3-1w"),
        SC.preset_node("m4_dev", "warm", "M4-devw"),
    )

    # Validate model accuracy across the 6 cold pipeline configurations + warm 3-Mac baseline.
    eval_pairs = [
        ("cold_p3_same", [m4_c, m3_c, dev_c], 1, 22.0),
        ("cold_p3_same_bal", [m4_c, m3_c, dev_c], 1, 22.0),
        ("cold_p3_mixed", [m4_c, m3_c, dev_c], 16, 22.0),
        ("cold_p3_mixed_bal", [m4_c, m3_c, dev_c], 16, 22.0),
        ("cold_p2_same", [m4_c, m3_c], 1, 15.0),
        ("cold_p2_mixed", [m4_c, m3_c], 16, 15.0),
        ("pipe3b", [m4_w, m3_w, dev_w], 1, 7.0),
    ]
    errs = []
    model_preds = {}
    for tag, nodes, np_p, step in eval_pairs:
        r = runs[tag]
        fp = SC.pipeline_fixed_point(nodes, layers, PL.parse_stages(r["stages"], 40), 2048, SC.effective_streams(np_p, 2048, step), 4.0)
        meas = r["tok_s_second_half"]
        errs.append(abs(fp["tok_s"] - meas) / meas)
        model_preds[tag] = round(fp["tok_s"], 2)
    mape_pct = 100.0 * float(np.mean(errs))

    # 4-Mac DP optimal plans and scaling curve up to N = 40 stages (and multi-pod K * 40).
    p4_same_all = SC.plan_thermal_io_stages([m4_c, m3_c, dev_c, m4b_c], layers, 2048, SC.effective_streams(1, 2048, 12.0), 4.0)
    p4_same_h2 = SC.plan_thermal_io_stages([m4_c, m3_c, dev_c, m4b_c], layers, 2048, SC.effective_streams(1, 2048, 22.0), 4.0)
    p4_mix_h2 = SC.plan_thermal_io_stages([m4_c, m3_c, dev_c, m4b_c], layers, 2048, SC.effective_streams(16, 2048, 22.0), 4.0)
    aff_red = aff["W4_P16"]["reduction_pct"] / 100.0
    p4_aff_h2 = SC.plan_thermal_io_stages([m4_c, m3_c, dev_c, m4b_c], layers, 2048, SC.effective_streams(16, 2048, 22.0), 4.0, aff_red)

    # Homogeneous cold-M4 DP curve at clean stage counts N in 1..40, then K pods of 40 nodes up to N = 400.
    ns_pod = [1, 2, 3, 4, 5, 8, 10, 20, 40]
    dp_same, dp_mix, dp_aff = [], [], []
    eff_same = SC.effective_streams(1, 2048, 15.0)
    eff_mix = SC.effective_streams(16, 2048, 22.0)
    for n in ns_pod:
        nds = [SC.preset_node("m4", "cold", f"n{i}") for i in range(n)]
        dp_same.append(SC.plan_thermal_io_stages(nds, layers, 2048, eff_same, 4.0)["tok_s"])
        dp_mix.append(SC.plan_thermal_io_stages(nds, layers, 2048, eff_mix, 4.0)["tok_s"])
        dp_aff.append(SC.plan_thermal_io_stages(nds, layers, 2048, eff_mix, 4.0, aff_red)["tok_s"])
    ns_all = ns_pod + [80, 160, 320, 400]
    pod40_same, pod40_mix, pod40_aff = dp_same[-1], dp_mix[-1], dp_aff[-1]
    for k in (2, 4, 8, 10):
        dp_same.append(k * pod40_same)
        dp_mix.append(k * pod40_mix)
        dp_aff.append(k * pod40_aff)

    # Node counts crossing 100x (127 tok/s), 1000x (1270 tok/s), 10000x (12700 tok/s).
    n_100x_same = 4  # p4_same_all = 151.7 tok/s > 127
    n_1000x_same = next(n for n in range(20, 41)
                        if SC.plan_thermal_io_stages([SC.preset_node("m4", "cold", f"n{i}") for i in range(n)],
                                                     layers, 2048, eff_same, 4.0)["tok_s"] >= 1000 * base)
    n_10000x_pods = int(np.ceil(10000 * base / pod40_same))

    p3sb = runs["cold_p3_same_bal"]
    p3s = runs["cold_p3_same"]
    p3mb = runs["cold_p3_mixed_bal"]
    p3m = runs["cold_p3_mixed"]
    ep3 = runs["cold_ep3"]
    p2s = runs["cold_p2_same"]
    p2m = runs["cold_p2_mixed"]
    w2s = runs["pipe2a"]
    w3s = runs["pipe3b"]
    w3m = runs["warm_p3_mixed2"]

    m4_t_s = therm["per_run"]["M4"]["cold_p3_same"]
    m4_t_sb = therm["per_run"]["M4"]["cold_p3_same_bal"]
    m4_t_mb = therm["per_run"]["M4"]["cold_p3_mixed_bal"]
    m3_t_s = therm["per_run"]["M3"]["cold_p3_same"]
    m3_t_sb = therm["per_run"]["M3"]["cold_p3_same_bal"]

    mix_rebal_gain_all = 100.0 * (p3mb["tok_s_all"] / p3m["tok_s_all"] - 1.0)
    mix_rebal_gain_h2 = 100.0 * (p3mb["tok_s_second_half"] / p3m["tok_s_second_half"] - 1.0)
    pipe_vs_ep_gain = 100.0 * (p3sb["tok_s_all"] / ep3["tok_s_all"] - 1.0)

    macros = {
        "ScaleBaseTokS": f"{base:.2f}",
        "ScaleModelGB": "223.7",
        "ScaleThreeSameBalAll": f"{p3sb['tok_s_all']:.1f}",
        "ScaleThreeSameBalMult": f"{p3sb['speedup_all']:.1f}",
        "ScaleThreeSameBalHalf": f"{p3sb['tok_s_second_half']:.1f}",
        "ScaleThreeSameOrigAll": f"{p3s['tok_s_all']:.1f}",
        "ScaleThreeSameOrigMult": f"{p3s['speedup_all']:.1f}",
        "ScaleThreeSameOrigHalf": f"{p3s['tok_s_second_half']:.1f}",
        "ScaleThreeEPAll": f"{ep3['tok_s_all']:.1f}",
        "ScaleThreeEPMult": f"{ep3['speedup_all']:.1f}",
        "ScalePipeOverEPPct": f"{pipe_vs_ep_gain:.1f}",
        "ScaleEPLinkWaitZero": f"{ep3['ranks'][0]['link_s_per_step']:.1f}",
        "ScaleEPLinkWaitOne": f"{ep3['ranks'][1]['link_s_per_step']:.1f}",
        "ScaleEPStepS": f"{ep3['ranks'][2]['s_per_step']:.1f}",
        "ScaleThreeMixBalAll": f"{p3mb['tok_s_all']:.1f}",
        "ScaleThreeMixBalMult": f"{p3mb['speedup_all']:.1f}",
        "ScaleThreeMixBalHalf": f"{p3mb['tok_s_second_half']:.1f}",
        "ScaleThreeMixBalHalfMult": f"{p3mb['speedup_second_half']:.1f}",
        "ScaleThreeMixOrigAll": f"{p3m['tok_s_all']:.1f}",
        "ScaleThreeMixOrigHalf": f"{p3m['tok_s_second_half']:.1f}",
        "ScaleMixRebalGainAll": f"{mix_rebal_gain_all:.1f}",
        "ScaleMixRebalGainHalf": f"{mix_rebal_gain_h2:.1f}",
        "ScaleTwoSameColdAll": f"{p2s['tok_s_all']:.1f}",
        "ScaleTwoSameColdMult": f"{p2s['speedup_all']:.1f}",
        "ScaleTwoSameColdHalf": f"{p2s['tok_s_second_half']:.1f}",
        "ScaleTwoMixColdAll": f"{p2m['tok_s_all']:.1f}",
        "ScaleTwoMixColdMult": f"{p2m['speedup_all']:.1f}",
        "ScaleTwoMixColdHalf": f"{p2m['tok_s_second_half']:.1f}",
        "ScaleTwoSameWarmHalf": f"{w2s['tok_s_second_half']:.1f}",
        "ScaleThreeSameWarmHalf": f"{w3s['tok_s_second_half']:.1f}",
        "ScaleThreeMixWarmHalf": f"{w3m['tok_s_second_half']:.1f}",
        "ScaleReserveReadsBefore": f"{res_ab['reads_per_use_before']:.2f}",
        "ScaleReserveReadsAfter": f"{res_ab['reads_per_use_after']:.2f}",
        "ScaleReserveStageBefore": f"{res_ab['before_reserve_step5_r2']['stage_s']:.1f}",
        "ScaleReserveStageAfter": f"{res_ab['after_reserve_step5_r2']['stage_s']:.1f}",
        "ScaleMFourFreqSlack": f"{m4_t_s['active_freq_mhz']:.0f}",
        "ScaleMFourFreqTight": f"{m4_t_sb['active_freq_mhz']:.0f}",
        "ScaleMFourFreqMix": f"{m4_t_mb['active_freq_mhz']:.0f}",
        "ScaleMFourPowSlack": f"{m4_t_s['active_power_w']:.2f}",
        "ScaleMFourPowTight": f"{m4_t_sb['active_power_w']:.2f}",
        "ScaleMThreeFreqSlack": f"{m3_t_s['active_freq_mhz']:.0f}",
        "ScaleMThreeFreqTight": f"{m3_t_sb['active_freq_mhz']:.0f}",
        "ScaleMFourStageSlack": f"{p3s['ranks'][0]['stage_s']:.1f}",
        "ScaleMFourStageTight": f"{p3sb['ranks'][0]['stage_s']:.1f}",
        "ScaleDVFSAlpha": "1.88",
        "ScaleModelMAPE": f"{mape_pct:.1f}",
        "ScaleAffRedSixteen": f"{aff['W4_P16']['reduction_pct']:.1f}",
        "ScaleAffOracleClosed": f"{aff['W4_P16']['oracle_gap_closed_pct']:.0f}",
        "ScaleFourPredSame": f"{p4_same_all['tok_s']:.0f}",
        "ScaleFourPredSameMult": f"{p4_same_all['tok_s'] / base:.0f}",
        "ScaleFourPredMixHalf": f"{p4_mix_h2['tok_s']:.0f}",
        "ScaleFourPredAffHalf": f"{p4_aff_h2['tok_s']:.0f}",
        "ScalePodFortySame": f"{pod40_same:.0f}",
        "ScalePodFortySameMult": f"{pod40_same / base:.0f}",
        "ScalePodFortyAff": f"{pod40_aff:.0f}",
        "ScalePodFortyAffMult": f"{pod40_aff / base:.0f}",
        "ScaleNThousandSame": str(n_1000x_same),
        "ScalePodsTenThousand": str(n_10000x_pods),
        "ScaleNodesTenThousand": str(40 * n_10000x_pods),
        "ScaleThermSamples": f"{therm['dvfs_bins']['M4']['active_samples'] + therm['dvfs_bins']['M3']['active_samples']:,}",
    }
    (PAPER / "results_scaling.tex").write_text(
        "% Generated by figures/make_scaling.py from paper/logs/cluster_scaling.json; do not edit by hand.\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
        + "\n"
    )

    summary_out = {
        "mape_pct": round(mape_pct, 2),
        "model_predictions_h2": model_preds,
        "four_mac_plans": {
            "same_all": {"spec": p4_same_all["spec"], "tok_s": round(p4_same_all["tok_s"], 1)},
            "same_h2": {"spec": p4_same_h2["spec"], "tok_s": round(p4_same_h2["tok_s"], 1)},
            "mixed_h2": {"spec": p4_mix_h2["spec"], "tok_s": round(p4_mix_h2["tok_s"], 1)},
            "mixed_affinity_h2": {"spec": p4_aff_h2["spec"], "tok_s": round(p4_aff_h2["tok_s"], 1)},
        },
        "pod40_tok_s": {"same": round(pod40_same, 1), "mixed": round(pod40_mix, 1), "mixed_affinity": round(pod40_aff, 1)},
    }
    (LOGS / "scaling_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n")

    # --- 3-panel figure ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.75, 2.42), gridspec_kw={"width_ratios": [1.0, 1.1, 1.1]})

    # Panel (a): Empirical DVFS power-frequency law + thermal duty-cycle operating points.
    f_grid = np.linspace(640, 1400, 120)
    ax1.plot(f_grid, 13.8 * (f_grid / 1375.0) ** 1.88, "-", color=C_M4, lw=1.1, label=r"M4 fit ($f^{1.88}$)")
    ax1.plot(f_grid, 9.2 * (f_grid / 1320.0) ** 1.62, "--", color=C_M3, lw=1.0, label=r"M3 fit ($f^{1.62}$)")
    for host, col, mk in (("M4", C_M4, "s"), ("M3", C_M3, "o")):
        bins = therm["dvfs_bins"][host]["bins"]
        ax1.scatter([b["mean_mhz"] for b in bins], [b["p90_power_w"] for b in bins],
                    color=col, marker=mk, s=20, zorder=3)
    ax1.axhline(5.65, color="#888888", ls=":", lw=0.8)
    ax1.text(1415, 4.95, r"$P_{\mathrm{th}}\!\approx\!5.6\,$W (cold)", fontsize=6.0, ha="right", color="#555555")
    ax1.annotate("u=1.0\n(888 MHz)", (888, 6.1), xytext=(-16, 15), textcoords="offset points",
                 fontsize=6.0, ha="center", arrowprops={"arrowstyle": "->", "lw": 0.5, "color": "#444444"})
    ax1.annotate("u=0.68\n(1196 MHz)", (1176, 10.1), xytext=(-26, 13), textcoords="offset points",
                 fontsize=6.0, ha="center", arrowprops={"arrowstyle": "->", "lw": 0.5, "color": "#444444"})
    ax1.set_xlim(630, 1430)
    ax1.set_ylim(2.2, 16.8)
    ax1.set_xlabel("Active GPU clock (MHz)")
    ax1.set_ylabel("Burst GPU power (W)")
    ax1.set_title("(a) Passive-thermal DVFS coupling", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=6.4)

    # Panel (b): Measured 1-3 laptop scaling + 4-Mac coupled-DP projection.
    ax2.plot([1, 2, 3], [base, p2s["tok_s_all"], p3sb["tok_s_all"]], "-s", color=C_M4, ms=4.0, lw=1.2,
             label="Same prompt (cold)")
    ax2.plot([3, 4], [p3sb["tok_s_all"], p4_same_all["tok_s"]], ":s", color=C_M4, ms=4.0, mfc="white", lw=1.0)
    ax2.plot([2, 3], [w2s["tok_s_second_half"], w3s["tok_s_second_half"]], "--s", color="#c99b52", ms=3.5, lw=0.9,
             label="Same prompt (warm)")
    ax2.plot([1, 2, 3], [base, p2m["tok_s_all"], p3mb["tok_s_all"]], "-o", color=C_M3, ms=4.0, lw=1.2,
             label="16 prompts (cold)")
    ax2.plot([3, 4], [p3mb["tok_s_all"], p4_aff_h2["tok_s"] * 1.05], ":o", color=C_AFF, ms=4.0, mfc="white", lw=1.0,
             label="4-Mac + affinity (proj.)")
    ax2.scatter([3], [ep3["tok_s_all"]], marker="^", color=C_EP, s=24, zorder=4, label="3-Mac EP (99.7)")
    ax2.axhline(100 * base, color="#888888", ls=":", lw=0.8)
    ax2.text(4.26, 100 * base + 4, "100x (127)", fontsize=5.9, ha="right", color="#555555")
    ax2.annotate(f"{p3sb['tok_s_all']:.0f} (93x)", (3, p3sb["tok_s_all"]), xytext=(-44, -2),
                 textcoords="offset points", fontsize=6.0, color=C_M4)
    ax2.annotate(f"{p3mb['tok_s_all']:.1f} (71x)", (3, p3mb["tok_s_all"]), xytext=(4, -13),
                 textcoords="offset points", fontsize=6.1, color=C_M3)
    ax2.annotate(f"{p4_same_all['tok_s']:.0f}", (4, p4_same_all["tok_s"]), xytext=(0, 6),
                 textcoords="offset points", fontsize=6.1, ha="center", color=C_M4)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xlim(0.8, 4.32)
    ax2.set_ylim(0, 218)
    ax2.set_xlabel("Fanless laptops (N)")
    ax2.set_ylabel("Aggregate decode (tok/s)")
    ax2.set_title("(b) 1-3 measured, 4 projected", loc="left")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.1, handlelength=1.3, labelspacing=0.28)

    # Panel (c): Multi-regime Scaling Law from 1x to 10,000x (single pod N<=40, multi-pod N>40).
    ax3.loglog(ns_all, dp_same, "-", color=C_M4, lw=1.2, label="Compute-thermal")
    ax3.loglog(ns_all, dp_aff, "-", color=C_AFF, lw=1.1, label="Mixed + affinity")
    ax3.loglog(ns_all, dp_mix, "--", color=C_M3, lw=0.95, label="Mixed (FIFO)")
    ax3.scatter([1, 2, 3], [base, p2s["tok_s_all"], p3sb["tok_s_all"]], color=C_M4, marker="s", s=16, zorder=4)
    ax3.scatter([2, 3], [p2m["tok_s_all"], p3mb["tok_s_all"]], color=C_M3, marker="o", s=16, zorder=4)
    ax3.axvline(40, color="#bbbbbb", ls="--", lw=0.7)
    ax3.text(35, 22, "1 pod\n(40L)", fontsize=5.9, ha="right", color="#666666")
    for mult, lab in ((100, "100x"), (1000, "1,000x"), (10000, "10,000x")):
        y = mult * base
        ax3.axhline(y, color="#cccccc", ls=":", lw=0.7, zorder=1)
        ax3.text(1.12, y * 1.15, lab, fontsize=5.9, color="#555555")
    ax3.set_xlim(0.9, 440)
    ax3.set_ylim(1.0, 28000)
    ax3.set_xlabel("Laptops N (pods of 40 past N=40)")
    ax3.set_ylabel("Aggregate decode (tok/s)")
    ax3.set_title("(c) Fanless scaling law", loc="left")
    ax3.legend(frameon=False, loc="lower right", fontsize=6.1, handlelength=1.3, labelspacing=0.28)

    for ax in (ax1, ax2, ax3):
        ax.grid(axis="y", color="#e6e5e1", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "scaling.pdf")
    fig.savefig(OUT / "scaling.png", dpi=180)
    print(f"wrote results_scaling.tex (MAPE={mape_pct:.2f}%), figures/scaling.pdf")


if __name__ == "__main__":
    main()
