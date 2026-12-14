"""Generate LaTeX macros (paper/results_ablation.tex) and 4-panel mechanism ablation figure
(paper/figures/ablation.pdf) from:
  - paper/logs/cluster_scaling.json (7-rung controlled 4-Mac waterfall + multi-hop topology A/Bs)
  - paper/logs/tb_topology_ablation.json (1/2/3-hop Thunderbolt bridge0 & collective transport)
  - paper/logs/apple_silicon_lowlevel_ablation_m4.json (mmap vs UBC vs F_NOCACHE + MoE/MLA kernels)
  - paper/logs/keepwarm_vs_slack_m4.json (MiniMesh GPU keep-warm vs fanless thermal-slack DVFS)

Run from repository root:
  .venv/bin/python paper/figures/make_ablation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
LOGS = PAPER / "logs"
OUT = PAPER / "figures"

C_GRAY = "#7f7f7f"
C_BLUE = "#2a78d6"
C_GREEN = "#2c7c5b"
C_GOLD = "#b47a27"
C_RED = "#c04b3c"
C_PURP = "#8b6e9e"

plt.rcParams.update({
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "axes.titlesize": 8.3,
    "legend.fontsize": 6.0,
    "savefig.bbox": "tight",
})


def main():
    cs = json.loads((LOGS / "cluster_scaling.json").read_text())
    runs = cs["runs"]
    tb = json.loads((LOGS / "tb_topology_ablation.json").read_text())
    ll = json.loads((LOGS / "apple_silicon_lowlevel_ablation_m4.json").read_text())
    kw = json.loads((LOGS / "keepwarm_vs_slack_m4.json").read_text())

    rungs = [
        ("fan_p4_abl0_w1_lru_eq_b2560", "R0\nW=1"),
        ("fan_p4_abl1_w4_lru_fifo_eq_b2560", "R1\n+W=4"),
        ("fan_p4_abl2_w4_cycle_res_fifo_eq_b2560", "R2\n+Res."),
        ("fan_p4_abl3_w4_loopcut_hitfirst_fifo_eq_b2560", "R3\n+Anch."),
        ("fan_p4_abl4_w4_affinity_eq_b2560", "R4\n+Aff."),
        ("fan_p4_abl5_w4_active_attn_eq_b2560", "R5\n+ActK"),
        ("fan_p4_abl6_w4_full_v5_yoco_1hop_b2560", "R6\n+YOCO"),
    ]
    r0, r1, r2, r3, r4, r5, r6 = [runs[k] for k, _ in rungs]
    r7_mh = runs["fan_p4_abl7_w4_full_v5_yoco_multihop_b2560"]
    r8_1h = runs["fan_p4_abl8a_w4_same_1hop_b2560"]
    r8_mh = runs["fan_p4_abl8b_w4_same_multihop_b2560"]

    st = ll["unified_memory_storage_ablation"]
    st_noc = st["zero_copy_fnocache_preadv"]
    st_buf = st["buffered_pagecache_preadv"]
    st_mm = st["os_mmap_fault_copy"]
    moe_l10 = ll["batched_moe_kernels"]["L10_mixed_2_3_bit"]
    moe_l39 = ll["batched_moe_kernels"]["L39_4_bit"]
    att = ll["attention_and_kv_ring"]
    att_l4 = att["layers"]["L04_MLA_full"]
    att_l24 = att["layers"]["L24_YOCO_shared_KV"]

    kw_micro = kw["regime1_subms_microburst_governor"]
    kw_sust = kw["regime2_sustained_fanless_stage"]
    sl_s = kw_sust["thermal_slack_rest"]
    km_s = kw_sust["minimesh_gpu_keep_warm"]

    p2p64 = tb["p2p_64mib_activation"]
    bud = tb["derived_step_comm_budget"]

    mh_64p_delta_pct = 100.0 * (r7_mh["tok_s_all"] / r6["tok_s_all"] - 1.0)
    mh_64p_steady_delta_pct = 100.0 * (r7_mh["tok_s_second_half"] / r6["tok_s_second_half"] - 1.0)
    mh_1p_delta_pct = 100.0 * (r8_mh["tok_s_all"] / r8_1h["tok_s_all"] - 1.0)
    mh_1p_steady_delta_pct = 100.0 * (r8_mh["tok_s_second_half"] / r8_1h["tok_s_second_half"] - 1.0)

    macros = {
        "AblTotalRunsCount": str(len(runs)),
        # 7-Rung Waterfall all-step, steady-state, and GB/wave
        "AblRZeroAll": f"{r0['tok_s_all']:.1f}",
        "AblRZeroSteady": f"{r0['tok_s_second_half']:.1f}",
        "AblRZeroGB": f"{r0['cluster_gb_per_wave_step']:.1f}",
        "AblROneAll": f"{r1['tok_s_all']:.1f}",
        "AblROneSteady": f"{r1['tok_s_second_half']:.1f}",
        "AblROneGB": f"{r1['cluster_gb_per_wave_step']:.1f}",
        "AblRTwoAll": f"{r2['tok_s_all']:.1f}",
        "AblRTwoSteady": f"{r2['tok_s_second_half']:.1f}",
        "AblRTwoGB": f"{r2['cluster_gb_per_wave_step']:.1f}",
        "AblRThreeAll": f"{r3['tok_s_all']:.1f}",
        "AblRThreeSteady": f"{r3['tok_s_second_half']:.1f}",
        "AblRThreeGB": f"{r3['cluster_gb_per_wave_step']:.1f}",
        "AblRFourAll": f"{r4['tok_s_all']:.1f}",
        "AblRFourSteady": f"{r4['tok_s_second_half']:.1f}",
        "AblRFourGB": f"{r4['cluster_gb_per_wave_step']:.1f}",
        "AblRFiveAll": f"{r5['tok_s_all']:.1f}",
        "AblRFiveSteady": f"{r5['tok_s_second_half']:.1f}",
        "AblRFiveGB": f"{r5['cluster_gb_per_wave_step']:.1f}",
        "AblRSixAll": f"{r6['tok_s_all']:.1f}",
        "AblRSixSteady": f"{r6['tok_s_second_half']:.1f}",
        "AblRSixGB": f"{r6['cluster_gb_per_wave_step']:.1f}",
        "AblWaterfallTotalSpdAllX": f"{r6['tok_s_all'] / r0['tok_s_all']:.2f}",
        "AblWaterfallTotalSpdSteadyX": f"{r6['tok_s_second_half'] / r0['tok_s_second_half']:.2f}",
        "AblWaterfallWFourGainSteadyPct": f"{100.0 * (r6['tok_s_second_half'] / r1['tok_s_second_half'] - 1.0):.1f}",
        "AblWaterfallSSDSavePct": f"{100.0 * (1.0 - r6['cluster_gb_per_wave_step'] / r1['cluster_gb_per_wave_step']):.1f}",
        # Multi-hop Thunderbolt topology A/B & micro-transport
        "AblMHMixAlignedAll": f"{r6['tok_s_all']:.1f}",
        "AblMHMixAlignedSteady": f"{r6['tok_s_second_half']:.1f}",
        "AblMHMixFoldedAll": f"{r7_mh['tok_s_all']:.1f}",
        "AblMHMixFoldedSteady": f"{r7_mh['tok_s_second_half']:.1f}",
        "AblMHMixDeltaAllPct": f"{mh_64p_delta_pct:+.1f}",
        "AblMHMixDeltaSteadyPct": f"{mh_64p_steady_delta_pct:+.1f}",
        "AblMHSameAlignedAll": f"{r8_1h['tok_s_all']:.1f}",
        "AblMHSameAlignedSteady": f"{r8_1h['tok_s_second_half']:.1f}",
        "AblMHSameFoldedAll": f"{r8_mh['tok_s_all']:.1f}",
        "AblMHSameFoldedSteady": f"{r8_mh['tok_s_second_half']:.1f}",
        "AblMHSameDeltaAllPct": f"{mh_1p_delta_pct:+.1f}",
        "AblMHSameDeltaSteadyPct": f"{mh_1p_steady_delta_pct:+.1f}",
        "AblTBOneHopMs": f"{p2p64['1_hop_r0_to_r1']['mean_ms']:.1f}",
        "AblTBOneHopGBs": f"{p2p64['1_hop_r0_to_r1']['gbps_decimal']:.2f}",
        "AblTBThreeHopMs": f"{p2p64['3_hop_r3_to_r0']['mean_ms']:.1f}",
        "AblTBThreeHopGBs": f"{p2p64['3_hop_r3_to_r0']['gbps_decimal']:.2f}",
        "AblTBWaveAlignedMs": f"{bud['wave_aligned_comm_ms_per_wave']:.1f}",
        "AblTBWaveFoldedMs": f"{bud['wave_folded_comm_ms_per_wave']:.1f}",
        "AblTBEPCommStepS": f"{bud['ep_72_collectives_comm_only_s_per_step']:.2f}",
        "AblTBEPOverWaveX": f"{bud['comm_amplification_ep_over_wave_x']:.1f}",
        # Unified-memory storage & kernel micro-ablations
        "AblIOStreamGB": f"{st_noc['total_bytes_gb']:.1f}",
        "AblIONocGBs": f"{st_noc['effective_gbps']:.2f}",
        "AblIONocPNinetyFiveMs": f"{st_noc['p95_layer_ms']:.0f}",
        "AblIONocFileDeltaGB": f"{st_noc['file_backed_delta_gb']:+.2f}",
        "AblIONocCompDeltaGB": f"{st_noc['compressor_delta_gb']:+.2f}",
        "AblIOBufGBs": f"{st_buf['effective_gbps']:.2f}",
        "AblIOBufPNinetyFiveMs": f"{st_buf['p95_layer_ms']:.0f}",
        "AblIOBufFileDeltaGB": f"{st_buf['file_backed_delta_gb']:+.2f}",
        "AblIOBufCompDeltaGB": f"{st_buf['compressor_delta_gb']:+.2f}",
        "AblIOMmapGBs": f"{st_mm['effective_gbps']:.2f}",
        "AblIOMmapPNinetyFiveMs": f"{st_mm['p95_layer_ms']:.0f}",
        "AblIOMmapFileDeltaGB": f"{st_mm['file_backed_delta_gb']:+.2f}",
        "AblIOMmapCompDeltaGB": f"{st_mm['compressor_delta_gb']:+.2f}",
        "AblIOSpdOverMmapX": f"{st['summary']['fnocache_speedup_over_mmap_x']:.2f}",
        "AblIOSpdOverBufX": f"{st['summary']['fnocache_speedup_over_pagecache_x']:.2f}",
        "AblMoELTenUnfusedMs": f"{moe_l10['timings']['per_expert_unfused']['mean_ms']:.1f}",
        "AblMoELTenUnsortedMs": f"{moe_l10['timings']['gather_qmm_unsorted']['mean_ms']:.1f}",
        "AblMoELTenSortedMs": f"{moe_l10['timings']['gather_qmm_1d_slot_sorted']['mean_ms']:.1f}",
        "AblMoELTenSpdUnfusedX": f"{moe_l10['speedup_sorted_over_unfused_x']:.2f}",
        "AblMoELTenSpdUnsortedX": f"{moe_l10['speedup_sorted_over_unsorted_x']:.2f}",
        "AblMoELThirtyNineSortedMs": f"{moe_l39['timings']['gather_qmm_1d_slot_sorted']['mean_ms']:.1f}",
        "AblMoELThirtyNineSpdUnfusedX": f"{moe_l39['speedup_sorted_over_unfused_x']:.2f}",
        "AblMoELThirtyNineSpdUnsortedX": f"{moe_l39['speedup_sorted_over_unsorted_x']:.2f}",
        "AblKVFPEightRoundtripDiff": f"{att['fp8_algebraic_roundtrip_max_abs_diff']:.1f}",
        "AblKVBFSixteenGiBThreeK": f"{att['stage_4wave_10layer_kv_gib_at_b3328']['bf16']:.2f}",
        "AblKVFPEightGiBThreeK": f"{att['stage_4wave_10layer_kv_gib_at_b3328']['fp8']:.2f}",
        "AblAttnLFourSpdX": f"{att_l4['speedup_active_fp8_over_full_fp8_x']:.2f}",
        "AblAttnLTwentyFourSpdX": f"{att_l24['speedup_active_fp8_over_full_fp8_x']:.2f}",
        # Keep-Warm vs Thermal-Slack DVFS Inversion
        "AblKWMicroIdleMs": f"{kw_micro['idle_sleep_between_microbursts']['mean_ms']:.2f}",
        "AblKWMicroWarmMs": f"{kw_micro['gpu_keep_warm_between_microbursts']['mean_ms']:.2f}",
        "AblKWMicroSpdX": f"{kw_micro['keep_warm_microburst_speedup_x']:.2f}",
        "AblKWSlackSteadyS": f"{sl_s['steady_second_half_mean_active_s']:.3f}",
        "AblKWSlackTFLOPS": f"{sl_s['steady_second_half_tflops']:.2f}",
        "AblKWSlackEndTempC": f"{sl_s['temp_end_c']:.1f}" if sl_s.get("temp_end_c") is not None else "--",
        "AblKWWarmSteadyS": f"{km_s['steady_second_half_mean_active_s']:.3f}",
        "AblKWWarmTFLOPS": f"{km_s['steady_second_half_tflops']:.2f}",
        "AblKWWarmEndTempC": f"{km_s['temp_end_c']:.1f}" if km_s.get("temp_end_c") is not None else "--",
        "AblKWSlowdownSteadyPct": f"{kw_sust['comparison']['keep_warm_steady_slowdown_pct']:+.1f}",
        "AblKWSlowdownLastEightPct": f"{kw_sust['comparison']['keep_warm_last8_slowdown_pct']:+.1f}",
    }

    (PAPER / "results_ablation.tex").write_text(
        "% Generated by figures/make_ablation.py from paper/logs/*ablation*.json; do not edit by hand.\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
        + "\n"
    )

    # --- 4-Panel Publication Figure (paper/figures/ablation.pdf) ---
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(7.1, 4.15))
    plt.subplots_adjust(wspace=0.52, hspace=0.46)

    # Panel (a): 7-Rung Controlled 4-Mac Waterfall (Steady & All-Step tok/s + NVMe GB/wave)
    xs = np.arange(len(rungs))
    lbls = [lbl for _, lbl in rungs]
    all_toks = [runs[k]["tok_s_all"] for k, _ in rungs]
    std_toks = [runs[k]["tok_s_second_half"] for k, _ in rungs]
    ssd_gbs = [runs[k]["cluster_gb_per_wave_step"] for k, _ in rungs]

    w = 0.36
    ax1.bar(xs - w / 2, all_toks, width=w, color="#a8c9ea", edgecolor=C_BLUE, lw=0.65, label="All-step tok/s")
    bars_st = ax1.bar(xs + w / 2, std_toks, width=w, color="#b8dca0", edgecolor=C_GREEN, lw=0.65, label="Steady tok/s")
    for idx_b in (0, 1, 2, 3, 6):
        b = bars_st[idx_b]
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, f"{std_toks[idx_b]:.0f}",
                 ha="center", va="bottom", fontsize=5.5, color=C_GREEN, fontweight="bold")
    ax1.set_xticks(xs, lbls, fontsize=5.6)
    ax1.set_ylabel("Decode throughput (tok/s)")
    ax1.set_ylim(0, max(all_toks) * 1.25)
    ax1.set_title("(a) 4-Mac single-variable waterfall (B=2560)", loc="left")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_linewidth(0.6)
    ax1r.plot(xs, ssd_gbs, "-o", color=C_RED, ms=3.2, lw=1.1, label="NVMe GB/wave")
    ax1r.set_ylabel("Cluster NVMe (GB/wave)", color=C_RED, fontsize=7.2)
    ax1r.tick_params(axis="y", colors=C_RED, labelsize=6.5)
    ax1r.set_ylim(0, max(ssd_gbs) * 1.28)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=5.3, ncol=2)

    # Panel (b): Multi-Hop Thunderbolt Transport vs. Collective Barriers (Proposition 3)
    comm_lbls = [
        "1-Hop\nP2P",
        "3-Hop\nP2P",
        "4-Wave\n1-Hop",
        "4-Wave\nFolded",
        "MoE EP\n(72x)",
        "Dense TP\n(80x)",
    ]
    xc = np.arange(len(comm_lbls))
    comm_ms = [
        p2p64["1_hop_r0_to_r1"]["mean_ms"],
        p2p64["3_hop_r3_to_r0"]["mean_ms"],
        bud["wave_aligned_comm_ms_per_wave"],
        bud["wave_folded_comm_ms_per_wave"],
        bud["ep_72_collectives_comm_only_s_per_step"] * 1e3,
        bud["tp_80_collectives_comm_only_s_per_step"] * 1e3,
    ]
    cols_c = ["#b8dca0", "#d3e6b8", "#a8c9ea", "#f7e08f", "#e8b4d9", "#f2b6ae"]
    edgs_c = [C_GREEN, C_GREEN, C_BLUE, C_GOLD, C_PURP, C_RED]
    bc = ax2.bar(xc, comm_ms, width=0.56, color=cols_c, edgecolor=edgs_c, lw=0.7)
    ax2.set_yscale("log")
    for b, val in zip(bc, comm_ms):
        lbl = f"{val:.0f}ms" if val < 200 else f"{val/1e3:.2f}s"
        ax2.text(b.get_x() + b.get_width() / 2, val * 1.18, lbl,
                 ha="center", va="bottom", fontsize=5.4, fontweight="bold")
    ax2.set_xticks(xc, comm_lbls, fontsize=5.7)
    ax2.set_ylabel("Comm. cost / wave or step (ms)")
    ax2.set_ylim(8, 12500)
    ax2.set_title(f"(b) Wave vs. EP/TP wire stall ({bud['comm_amplification_ep_over_wave_x']:.1f}x lower)", loc="left")
    ax2.text(
        0.03, 0.93,
        f"4-Wave: {bud['wave_aligned_pct_of_22s_stage']:.2f}-{bud['wave_folded_pct_of_22s_stage']:.2f}% of 22s stage",
        transform=ax2.transAxes, ha="left", va="top", fontsize=5.4,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f8f8f6", "edgecolor": "#cccccc", "lw": 0.5},
    )

    # Panel (c): Unified-Memory Out-of-Core Expert Storage Path (mmap vs UBC vs F_NOCACHE)
    io_lbls = ["OS mmap\n(Prima-style)", "OS PageCache\npreadv", "Zero-copy\nF_NOCACHE"]
    xi = np.arange(3)
    io_gbps = [st_mm["effective_gbps"], st_buf["effective_gbps"], st_noc["effective_gbps"]]
    io_bloat = [
        max(0.0, st_mm["file_backed_delta_gb"]) + max(0.0, st_mm["compressor_delta_gb"]),
        max(0.0, st_buf["file_backed_delta_gb"]) + max(0.0, st_buf["compressor_delta_gb"]),
        max(0.0, st_noc["file_backed_delta_gb"]) + max(0.0, st_noc["compressor_delta_gb"]),
    ]
    wi = 0.34
    bi1 = ax3.bar(xi - wi / 2, io_gbps, width=wi, color=["#d9d9d9", "#f7e08f", "#b8dca0"],
                  edgecolor=[C_GRAY, C_GOLD, C_GREEN], lw=0.7, label="Stream GB/s")
    for b in bi1:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{b.get_height():.2f}",
                 ha="center", va="bottom", fontsize=5.7, fontweight="bold")
    ax3.set_xticks(xi, io_lbls, fontsize=6.1)
    ax3.set_ylabel("Effective stream (GB/s)")
    ax3.set_ylim(0, max(io_gbps) * 1.46)
    ax3.set_title("(c) Unified-memory expert streaming (>24 GB)", loc="left")

    ax3r = ax3.twinx()
    ax3r.spines["top"].set_visible(False)
    ax3r.spines["right"].set_linewidth(0.6)
    ax3r.bar(xi + wi / 2, io_bloat, width=wi, color="#f2b6ae", edgecolor=C_RED, lw=0.65, label="UBC+Comp. bloat (GB)")
    ax3r.set_ylabel("OS cache+comp. bloat (GB)", color=C_RED, fontsize=7.0)
    ax3r.tick_params(axis="y", colors=C_RED, labelsize=6.5)
    ax3r.set_ylim(0, max(max(io_bloat) * 1.32, 1.0))
    h3a, l3a = ax3.get_legend_handles_labels()
    h3b, l3b = ax3r.get_legend_handles_labels()
    ax3.legend(h3a + h3b, l3a + l3b, frameon=False, loc="upper left", fontsize=5.4)

    # Panel (d): Fanless DVFS Control-Law Inversion (Thermal-Slack Rest vs MiniMesh GPU Keep-Warm)
    cyc_sl = [r["cycle"] + 1 for r in sl_s["trace"]]
    tf_sl = [r["active_tflops"] for r in sl_s["trace"]]
    cyc_km = [r["cycle"] + 1 for r in km_s["trace"]]
    tf_km = [r["active_tflops"] for r in km_s["trace"]]

    ax4.plot(cyc_sl, tf_sl, "-o", color=C_GREEN, ms=2.4, lw=1.15, label=f"Thermal-slack rest ({sl_s['steady_second_half_tflops']:.2f} TF/s)")
    ax4.plot(cyc_km, tf_km, "-s", color=C_RED, ms=2.4, lw=1.15, label=f"GPU keep-warm spin ({km_s['steady_second_half_tflops']:.2f} TF/s)")
    ax4.set_xlabel("Sustained stage cycle (1.0s active + 1.6s wait)")
    ax4.set_ylabel("Active Metal TFLOP/s")
    ymin = min(min(tf_sl), min(tf_km)) * 0.90
    ymax = max(max(tf_sl), max(tf_km)) * 1.12
    ax4.set_ylim(ymin, ymax)
    ax4.set_title("(d) Fanless DVFS inversion vs. Keep-Warm", loc="left")
    ax4.legend(frameon=False, loc="lower left", fontsize=5.4)
    ax4.text(
        0.98, 0.93,
        f"Sub-ms B=1 burst: keep-warm {kw_micro['keep_warm_microburst_speedup_x']:.2f}x\n"
        f"Sustained fanless stage: {kw_sust['comparison']['keep_warm_steady_slowdown_pct']:+.1f}% slower",
        transform=ax4.transAxes, ha="right", va="top", fontsize=5.3,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8f8f6", "edgecolor": "#cccccc", "lw": 0.5},
    )

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "ablation.pdf")
    fig.savefig(OUT / "ablation.png", dpi=200)
    plt.close(fig)
    print("Generated paper/results_ablation.tex, paper/figures/ablation.pdf, and paper/figures/ablation.png")


if __name__ == "__main__":
    main()
