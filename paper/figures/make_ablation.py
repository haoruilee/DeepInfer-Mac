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

    # --- 4 standalone house-style panels (ablation_a..ablation_d) ---
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from house_style import (
        PALETTE as _P,
        apply_style as _apply,
        color_yaxis as _cy,
        hatched_bars as _hbars,
        new_panel as _panel,
        save_panel as _save,
        style_legend as _leg,
    )

    _apply()

    # Panel (a): 7-Rung Controlled 4-Mac Waterfall (Steady & All-Step tok/s + NVMe GB/wave)
    fig1, ax1 = _panel("half_dual")
    ax1r = ax1.twinx()
    xs = np.arange(len(rungs))
    lbls = [lbl for _, lbl in rungs]
    all_toks = [runs[k]["tok_s_all"] for k, _ in rungs]
    std_toks = [runs[k]["tok_s_second_half"] for k, _ in rungs]
    ssd_gbs = [runs[k]["cluster_gb_per_wave_step"] for k, _ in rungs]

    w = 0.36
    b_all = _hbars(ax1, xs - w / 2, all_toks, w, _P["blue_light"], hatch="///", label="All-Step (tok/s)")
    b_std = ax1.bar(xs + w / 2, std_toks, width=w, color=_P["blue"], edgecolor=_P["blue"], lw=0.6, label="Steady (tok/s)")
    ln_nv = ax1r.plot(
        xs,
        ssd_gbs,
        "-o",
        color=_P["pink"],
        ms=7.8,
        mec="white",
        mew=1.0,
        lw=2.6,
        label="NVMe (GB/wave)",
    )
    import matplotlib.patheffects as _pe
    ax1r.grid(False)
    for idx_b in (0, 1, 2, 5, 6):
        b = b_std[idx_b]
        ax1.annotate(
            f"{std_toks[idx_b]:.0f}",
            (b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(3, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.4,
            fontweight="bold",
            color=_P["blue_dark"],
            path_effects=[_pe.withStroke(linewidth=2.2, foreground="white")],
        )
    ax1.set_xlim(-0.55, 6.62)
    ax1.set_xticks(xs, lbls, fontsize=11.8)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_ylim(0, 200)
    ax1.set_yticks([0, 50, 100, 150, 200])
    _cy(ax1, _P["blue_text"])
    ax1r.set_ylabel("Cluster NVMe (GB/wave)")
    ax1r.set_ylim(0, 320)
    ax1r.set_yticks([0, 80, 160, 240, 320])
    _cy(ax1r, _P["pink_text"])
    _leg(ax1, handles=[b_all, b_std, ln_nv[0]], labels=["All-Step", "Steady", "NVMe GB/w"], loc="upper left", ncol=3, fontsize=10.8)
    _save(fig1, OUT, "ablation_a")

    # Panel (b): Multi-Hop Thunderbolt Transport vs. Collective Barriers (Proposition 3)
    fig2, ax2 = _panel("half")
    comm_lbls = ["1-Hop\nP2P", "3-Hop\nP2P", "4-Wave\n1-Hop", "4-Wave\nFolded", "MoE EP\n72x", "Dense TP\n80x"]
    xc = np.arange(len(comm_lbls))
    comm_ms = [
        p2p64["1_hop_r0_to_r1"]["mean_ms"],
        p2p64["3_hop_r3_to_r0"]["mean_ms"],
        bud["wave_aligned_comm_ms_per_wave"],
        bud["wave_folded_comm_ms_per_wave"],
        bud["ep_72_collectives_comm_only_s_per_step"] * 1e3,
        bud["tp_80_collectives_comm_only_s_per_step"] * 1e3,
    ]
    b_ours = ax2.bar(xc[:4], comm_ms[:4], width=0.52, color=_P["blue"], edgecolor=_P["blue"], lw=0.6, label="Wave Handoff (Ours)")
    b_coll = _hbars(ax2, xc[4:], comm_ms[4:], 0.52, _P["pink_light"], hatch="///", label="Sync. Collectives")
    ax2.set_yscale("log")
    for b, val in zip(list(b_ours) + list(b_coll), comm_ms):
        lbl = f"{val:.0f}ms" if val < 200 else f"{val/1e3:.2f}s"
        ax2.annotate(
            lbl,
            (b.get_x() + b.get_width() / 2, val * 1.18),
            ha="center",
            va="bottom",
            fontsize=11.2,
            fontweight="bold",
        )
    ax2.set_xticks(xc, comm_lbls, fontsize=11.8)
    ax2.set_ylabel("Wire Time per Step (ms, log)")
    ax2.set_ylim(6, 14000)
    _leg(ax2, loc="upper left", fontsize=11.5)
    _save(fig2, OUT, "ablation_b")

    # Panel (c): Unified-Memory Out-of-Core Expert Storage Path (mmap vs UBC vs F_NOCACHE)
    fig3, ax3 = _panel("half_dual")
    ax3r = ax3.twinx()
    io_lbls = ["OS mmap", "PageCache\npreadv", "Zero-Copy\nF_NOCACHE"]
    xi = np.arange(3)
    io_gbps = [st_mm["effective_gbps"], st_buf["effective_gbps"], st_noc["effective_gbps"]]
    io_bloat = [
        max(0.0, st_mm["file_backed_delta_gb"]) + max(0.0, st_mm["compressor_delta_gb"]),
        max(0.0, st_buf["file_backed_delta_gb"]) + max(0.0, st_buf["compressor_delta_gb"]),
        max(0.0, st_noc["file_backed_delta_gb"]) + max(0.0, st_noc["compressor_delta_gb"]),
    ]
    wi = 0.35
    bi1 = ax3.bar(
        xi - wi / 2,
        io_gbps,
        width=wi,
        color=[_P["blue_light"], _P["blue_light"], _P["blue"]],
        edgecolor=[_P["hatch_edge"], _P["hatch_edge"], _P["blue"]],
        lw=0.8,
        label="Stream Rate (GB/s)",
    )
    bi2 = _hbars(ax3r, xi + wi / 2, io_bloat, wi, _P["pink_light"], hatch="///", label="OS Cache Bloat (GB)")
    ax3r.grid(False)
    for b in bi1:
        ax3.annotate(
            f"{b.get_height():.2f}",
            (b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=_P["blue_dark"],
        )
    for b in bi2:
        ax3r.annotate(
            f"{b.get_height():.1f}",
            (b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=_P["pink_dark"],
        )
    ax3.set_xticks(xi, io_lbls, fontsize=12.2)
    ax3.set_ylabel("Effective Stream (GB/s)")
    ax3.set_ylim(0, 4.8)
    ax3.set_yticks([0.0, 1.2, 2.4, 3.6, 4.8])
    _cy(ax3, _P["blue_text"])
    ax3r.set_ylabel("OS Cache Bloat (GB)")
    ax3r.set_ylim(0, 9.6)
    ax3r.set_yticks([0.0, 2.4, 4.8, 7.2, 9.6])
    _cy(ax3r, _P["pink_text"])
    _leg(ax3, handles=[bi1[2], bi2], labels=["Stream Rate (GB/s)", "OS Cache Bloat (GB)"], loc="upper left", fontsize=11.2)
    _save(fig3, OUT, "ablation_c")

    # Panel (d): Fanless DVFS Control-Law Inversion (Thermal-Slack Rest vs MiniMesh GPU Keep-Warm)
    fig4, ax4 = _panel("half")
    cyc_sl = [r["cycle"] + 1 for r in sl_s["trace"]]
    tf_sl = [r["active_tflops"] for r in sl_s["trace"]]
    cyc_km = [r["cycle"] + 1 for r in km_s["trace"]]
    tf_km = [r["active_tflops"] for r in km_s["trace"]]

    ax4.plot(
        cyc_sl,
        tf_sl,
        "-o",
        color=_P["blue"],
        ms=5.8,
        mec="white",
        mew=0.7,
        lw=2.5,
        label=f"Thermal-Slack Rest ({sl_s['steady_second_half_tflops']:.2f} TF/s)",
    )
    ax4.plot(
        cyc_km,
        tf_km,
        "--s",
        color=_P["pink"],
        ms=5.8,
        mec="white",
        mew=0.7,
        lw=2.3,
        label=f"GPU Keep-Warm ({km_s['steady_second_half_tflops']:.2f} TF/s)",
    )
    ax4.set_xlabel("Sustained Stage Cycle")
    ax4.set_ylabel("Active Compute (TFLOP/s)")
    ax4.set_ylim(2.35, 3.15)
    ax4.set_yticks([2.4, 2.6, 2.8, 3.0])
    _leg(ax4, loc="lower left", fontsize=11.4)
    _save(fig4, OUT, "ablation_d")
    print("Generated paper/results_ablation.tex and paper/figures/ablation_{a,b,c,d}.{pdf,png}")


if __name__ == "__main__":
    main()
