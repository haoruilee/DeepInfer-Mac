"""Generate LaTeX macros (paper/results_indexer.tex) and 3-panel figure (paper/figures/indexer.pdf)
from paper/logs/flash_indexer_m4.json and paper/logs/flash_indexer_ablation_m4.json.

Run from the repository root:
  .venv/bin/python paper/figures/make_indexer.py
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

C_BASE = "#7f7f7f"
C_SLC = "#4a72b0"
C_TWO = "#2c7c5b"
C_DOSA = "#b47a27"
C_YOCO = "#c04b3c"

plt.rcParams.update({
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "axes.titlesize": 8.4,
    "legend.fontsize": 6.2,
    "savefig.bbox": "tight",
})


def main():
    bench = json.loads((LOGS / "flash_indexer_m4.json").read_text())
    abl = json.loads((LOGS / "flash_indexer_ablation_m4.json").read_text())
    ext = json.loads((LOGS / "flash_indexer_extreme_1m_2m_m4.json").read_text())["contexts"]
    e2e = json.loads((LOGS / "e2e_long_prefill_m4.json").read_text())["contexts"]
    e2e_k64 = json.loads((LOGS / "e2e_long_prefill_64k_kernel_only_m4.json").read_text())["contexts"]["65536"]
    qniah = json.loads((LOGS / "quality_and_niah_m4.json").read_text())
    assert all(e2e[k]["comparison"]["greedy_all_exact_match"] for k in ("16384", "32768", "131072"))
    assert e2e_k64["comparison"]["greedy_all_exact_match"] and e2e_k64["comparison"]["max_abs_turn_full40_logit_diff"] == 0.0
    assert qniah["niah_long_context"]["total_passed"] == 20 and qniah["quality_suite"]["code_passed"] == 8

    peak_tf = float(bench["peak_bf16_tflops"])
    ctxs = bench["contexts"]
    actxs = abl["contexts"]

    # Verify 0 Top-K mismatches across every single layer and context (16K..2M)
    total_bench_Tests = sum(len(v["layers"]) for v in ctxs.values()) + 8 * 2  # +1M and +2M (8 layers each)
    total_bench_diffs = sum(x["topk_mismatches"] for v in ctxs.values() for x in v["layers"])
    total_abl_diffs = sum(
        d for v in actxs.values() for d in v["topk_mismatches_across_all_8_layers"].values()
    )
    total_ext_diffs = sum(
        d for v in ext.values() for d in v["topk_mismatches_across_all_8_layers"].values()
    )
    assert total_bench_diffs == 0 and total_abl_diffs == 0 and total_ext_diffs == 0, "Non-zero Top-K mismatch detected!"

    c32 = ctxs["32768"]
    c64 = ctxs["65536"]
    c128 = ctxs["131072"]
    c256 = ctxs["262144"]
    c512 = ctxs["524288"]

    l36_64 = next(x for x in c64["layers"] if x["layer"] == 36)
    l36_128 = next(x for x in c128["layers"] if x["layer"] == 36)
    l36_256 = next(x for x in c256["layers"] if x["layer"] == 36)
    l36_512 = next(x for x in c512["layers"] if x["layer"] == 36)

    a256 = actxs["262144"]
    a512 = actxs["524288"]
    e1m = ext["1048576"]
    e2m = ext["2097152"]
    cand_2m_spd = e2m["per_layer_ms"]["0_baseline_mlx"]["36"] / e2m["per_layer_ms"]["3b_production_quantile_dosa"]["36"]

    macros = {
        "IdxPeakTFLOPS": f"{peak_tf:.3f}",
        "IdxTotalConfigs": str(total_bench_Tests),
        # 8-layer full-replay speedups & MFU
        "IdxSpdThirtyTwoK": f"{c32['full_replay_8layer']['speedup']:.2f}",
        "IdxSpdSixtyFourK": f"{c64['full_replay_8layer']['speedup']:.2f}",
        "IdxMFUSixtyFourK": f"{c64['full_replay_8layer']['effective_mfu_pct']:.1f}",
        "IdxSpdOneTwoEightK": f"{c128['full_replay_8layer']['speedup']:.2f}",
        "IdxMFUOneTwoEightK": f"{c128['full_replay_8layer']['effective_mfu_pct']:.1f}",
        "IdxSpdTwoFiveSixK": f"{c256['full_replay_8layer']['speedup']:.2f}",
        "IdxMFUTwoFiveSixK": f"{c256['full_replay_8layer']['effective_mfu_pct']:.1f}",
        "IdxBaseMsFiveOneTwoK": f"{c512['full_replay_8layer']['baseline_ms'] / 1000.0:.2f}",
        "IdxFastMsFiveOneTwoK": f"{c512['full_replay_8layer']['flash_dosa_ms'] / 1000.0:.2f}",
        "IdxSpdFiveOneTwoK": f"{c512['full_replay_8layer']['speedup']:.2f}",
        "IdxTFLOPSFiveOneTwoK": f"{c512['full_replay_8layer']['effective_tflops']:.2f}",
        "IdxMFUFiveOneTwoK": f"{c512['full_replay_8layer']['effective_mfu_pct']:.1f}",
        # Extreme 1M (1,048,576) and 2M (2,097,152) token contexts on 24 GB M4
        "IdxBaseSOneM": f"{e1m['total_8layer_ms']['0_baseline_mlx'] / 1000.0:.2f}",
        "IdxFastSOneM": f"{e1m['total_8layer_ms']['3b_production_quantile_dosa'] / 1000.0:.2f}",
        "IdxSpdOneM": f"{e1m['speedup_over_baseline']['3b_production_quantile_dosa']:.2f}",
        "IdxTFLOPSOneM": f"{e1m['effective_tflops_8layer']['3b_production_quantile_dosa']:.2f}",
        "IdxMFUOneM": f"{e1m['effective_mfu_pct_8layer']['3b_production_quantile_dosa']:.1f}",
        "IdxPeakGiBOneM": f"{e1m['peak_metal_memory_mib']['3b_production_quantile_dosa'] / 1024.0:.2f}",
        "IdxAblTwoLvlSpdOneM": f"{e1m['speedup_over_baseline']['2_two_level_gathered']:.2f}",
        "IdxAblDoSASpdOneM": f"{e1m['speedup_over_baseline']['3_full_dosa_metal']:.2f}",
        "IdxBaseSTwoM": f"{e2m['total_8layer_ms']['0_baseline_mlx'] / 1000.0:.1f}",
        "IdxFastSTwoM": f"{e2m['total_8layer_ms']['3b_production_quantile_dosa'] / 1000.0:.2f}",
        "IdxSpdTwoM": f"{e2m['speedup_over_baseline']['3b_production_quantile_dosa']:.2f}",
        "IdxTFLOPSTwoM": f"{e2m['effective_tflops_8layer']['3b_production_quantile_dosa']:.2f}",
        "IdxMFUTwoM": f"{e2m['effective_mfu_pct_8layer']['3b_production_quantile_dosa']:.1f}",
        "IdxPeakGiBTwoM": f"{e2m['peak_metal_memory_mib']['3b_production_quantile_dosa'] / 1024.0:.2f}",
        "IdxAblTwoLvlSpdTwoM": f"{e2m['speedup_over_baseline']['2_two_level_gathered']:.2f}",
        "IdxAblDoSASpdTwoM": f"{e2m['speedup_over_baseline']['3_full_dosa_metal']:.2f}",
        "IdxDoSAOverTwoLvlEncTwoMX": f"{e2m['dosa_vs_two_level_L02_08_14_ratio']:.2f}",
        "IdxCandSpdTwoM": f"{cand_2m_spd:.0f}",
        "IdxCandMsTwoM": f"{e2m['per_layer_ms']['3b_production_quantile_dosa']['36']:.1f}",
        "IdxMaskMemBaseTwoMMB": f"{e2m['candidate_state_memory_mib']['baseline_dense_bool_mib']:.0f}",
        "IdxMaskMemRedTwoMX": f"{e2m['candidate_state_memory_mib']['memory_reduction_x']:.0f}",
        "IdxYocoSpdTwoM": f"{e2m['yoco_nonfinal_chunk']['speedup_dosa']:.2f}",
        "IdxYocoMFUTwoM": f"{e2m['yoco_nonfinal_chunk']['effective_mfu_pct_dosa']:.1f}",
        # Candidate layer L36 speedups & MFU
        "IdxCandMsFiveOneTwoK": f"{l36_512['flash_dosa_ms']:.1f}",
        "IdxCandBaseMsFiveOneTwoK": f"{l36_512['baseline_ms']:.0f}",
        "IdxCandSpdSixtyFourK": f"{l36_64['speedup']:.2f}",
        "IdxCandSpdOneTwoEightK": f"{l36_128['speedup']:.2f}",
        "IdxCandSpdTwoFiveSixK": f"{l36_256['speedup']:.2f}",
        "IdxCandSpdFiveOneTwoK": f"{l36_512['speedup']:.1f}",
        "IdxCandMFUFiveOneTwoK": f"{l36_512['effective_mfu_pct']:.0f}",
        # YOCO non-final chunk hoisting
        "IdxYocoSpdSixtyFourK": f"{c64['yoco_encoder_chunk']['speedup']:.2f}",
        "IdxYocoSpdTwoFiveSixK": f"{c256['yoco_encoder_chunk']['speedup']:.2f}",
        "IdxYocoSpdFiveOneTwoK": f"{c512['yoco_encoder_chunk']['speedup']:.2f}",
        "IdxYocoMFUFiveOneTwoK": f"{c512['yoco_encoder_chunk']['effective_mfu_pct']:.1f}",
        # 512K component ablation
        "IdxAblSLCSpdFiveOneTwoK": f"{a512['speedup_over_baseline']['1_slc_radix_dense']:.2f}",
        "IdxAblTwoLvlSpdFiveOneTwoK": f"{a512['speedup_over_baseline']['2_two_level_gathered']:.2f}",
        "IdxAblDoSASpdFiveOneTwoK": f"{a512['speedup_over_baseline']['3_full_dosa_metal']:.2f}",
        "IdxMaskMemBaseMB": f"{a512['candidate_state_memory_mb']['baseline_dense_bool_mb']:.0f}",
        "IdxMaskMemFastMB": f"{a512['candidate_state_memory_mb']['compact_block_ids_mb']:.0f}",
        "IdxMaskMemRedX": f"{a512['candidate_state_memory_mb']['memory_reduction_x']:.0f}",
        # Full 748.5B 338 GiB SSD end-to-end prefill & greedy token exactness (16K, 32K, 64K, 128K) + NIAH
        "IdxETESixteenKSavedS": f"{e2e['16384']['comparison']['cold_ttft_saved_s']:.1f}",
        "IdxETESixteenKSSDSavedGB": f"{e2e['16384']['comparison']['cold_ssd_saved_gb']:.1f}",
        "IdxETEThirtyTwoKBaseS": f"{e2e['32768']['baseline_mlx']['cold_prefill_s']:.1f}",
        "IdxETEThirtyTwoKFastS": f"{e2e['32768']['flash_indexer_mlx']['cold_prefill_s']:.1f}",
        "IdxETEThirtyTwoKSavedS": f"{e2e['32768']['comparison']['cold_ttft_saved_s']:.1f}",
        "IdxETEThirtyTwoKSpdPct": f"{100.0 * (e2e['32768']['comparison']['cold_ttft_speedup_x'] - 1.0):.1f}",
        "IdxETEThirtyTwoKSSDSavedGB": f"{e2e['32768']['comparison']['cold_ssd_saved_gb']:.1f}",
        "IdxETESixtyFourKSavedS": f"{e2e['65536']['comparison']['cold_ttft_saved_s']:.1f}",
        "IdxETESixtyFourKSSDSavedGB": f"{e2e['65536']['comparison']['cold_ssd_saved_gb']:.1f}",
        "IdxETESixtyFourKKernOnlySavedS": f"{e2e_k64['comparison']['cold_ttft_saved_s']:.1f}",
        "IdxETEOneTwoEightKBaseS": f"{e2e['131072']['baseline_mlx']['cold_prefill_s']:.1f}",
        "IdxETEOneTwoEightKFastS": f"{e2e['131072']['flash_indexer_mlx']['cold_prefill_s']:.1f}",
        "IdxETEOneTwoEightKSavedS": f"{e2e['131072']['comparison']['cold_ttft_saved_s']:.1f}",
        "IdxETEOneTwoEightKSSDSavedGB": f"{e2e['131072']['comparison']['cold_ssd_saved_gb']:.1f}",
        "IdxNIAHPassed": str(qniah["niah_long_context"]["total_passed"]),
        "IdxNIAHTotal": str(qniah["niah_long_context"]["total_probes"]),
        "IdxCodePassCount": str(qniah["quality_suite"]["code_passed"]),
        "IdxCodeTotalCount": str(qniah["quality_suite"]["code_total"]),
        "IdxMathPassCount": str(qniah["quality_suite"]["math_passed"]),
        "IdxMathTotalCount": str(qniah["quality_suite"]["math_total"]),
        "IdxYocoEqCount": str(qniah["yoco_vs_full40_early_fact_qa"]["agreement"]),
    }

    (PAPER / "results_indexer.tex").write_text(
        "% Generated by figures/make_indexer.py from paper/logs/flash_indexer*_m4.json; do not edit by hand.\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
        + "\n"
    )

    # --- 3 standalone house-style panels (indexer_a..indexer_c) ---
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from house_style import PALETTE as _P, apply_style as _apply, hatched_bars as _hbars, new_panel as _panel, save_panel as _save, style_legend as _leg

    _apply()

    # Panel (a): Effective MFU (%) across 16K..2M vs 100% Apple M4 physical BF16 ceiling
    fig1, ax1 = _panel("third")
    ctx_keys_low = ["16384", "32768", "65536", "131072", "262144", "524288"]
    ctx_lbls = ["16K", "32K", "64K", "128K", "256K", "512K", "1M", "2M"]
    xs = np.arange(len(ctx_lbls))
    base_mfu = [
        (ctxs[k]["full_replay_8layer"]["dense_gflops"] / ctxs[k]["full_replay_8layer"]["baseline_ms"]) / peak_tf * 100.0
        for k in ctx_keys_low
    ] + [
        (ext[k]["nominal_dense_gflops_8layer"] / ext[k]["total_8layer_ms"]["0_baseline_mlx"]) / peak_tf * 100.0
        for k in ("1048576", "2097152")
    ]
    fast_mfu = [ctxs[k]["full_replay_8layer"]["effective_mfu_pct"] for k in ctx_keys_low] + [
        ext[k]["effective_mfu_pct_8layer"]["3b_production_quantile_dosa"] for k in ("1048576", "2097152")
    ]
    yoco_mfu = [ctxs[k]["yoco_encoder_chunk"]["effective_mfu_pct"] for k in ctx_keys_low] + [
        ext[k]["yoco_nonfinal_chunk"]["effective_mfu_pct_dosa"] for k in ("1048576", "2097152")
    ]

    ax1.axhline(100.0, color=_P["spine"], ls="--", lw=1.7)
    ax1.text(3.8, 76.0, "100% M4 Roof", fontsize=10.8, fontweight="bold", color=_P["spine"])
    ax1.plot(xs, fast_mfu, "-s", color=_P["blue"], ms=7.6, mec="white", mew=0.9, lw=2.6, label="FlashIndexer + DoSA")
    ax1.plot(xs, yoco_mfu, "-^", color=_P["pink"], ms=7.4, mec="white", mew=0.9, lw=2.3, label="YOCO Hoisted")
    ax1.plot(xs, base_mfu, "--o", color=_P["base_gray"], ms=7.0, mec="white", mew=0.8, lw=2.1, label="Baseline MLX")
    for idx_pt in (2, 5, 7):
        dx = -7 if idx_pt == 7 else (-6 if idx_pt == 5 else 0)
        ax1.annotate(
            f"{fast_mfu[idx_pt]:.0f}%",
            (xs[idx_pt], fast_mfu[idx_pt]),
            xytext=(dx, 7),
            textcoords="offset points",
            ha="center",
            fontsize=10.8,
            color=_P["blue_dark"],
            fontweight="bold",
        )
    ax1.set_xlim(-0.35, 7.55)
    ax1.set_xticks(xs[::2], ctx_lbls[::2])
    ax1.set_ylim(0, 240)
    ax1.set_yticks([0, 60, 120, 180, 240])
    ax1.set_xlabel("Context Length (tokens)")
    ax1.set_ylabel("Effective MFU (%)")
    _leg(ax1, loc="upper left", fontsize=10.5)
    _save(fig1, OUT, "indexer_a")

    # Panel (b): Component Ablation & 1M-2M DoSA-Metal Crossover (64K..2M)
    fig2, ax2 = _panel("third")
    abl_lbls = ["64K", "128K", "256K", "512K", "1M", "2M"]
    xa = np.arange(len(abl_lbls))
    w = 0.25
    s_slc = [actxs[k]["speedup_over_baseline"]["1_slc_radix_dense"] for k in ("65536", "131072", "262144")] + [
        ext[k]["speedup_over_baseline"]["1_slc_radix_dense"] for k in ("524288", "1048576", "2097152")
    ]
    s_two = [actxs[k]["speedup_over_baseline"]["2_two_level_gathered"] for k in ("65536", "131072", "262144")] + [
        ext[k]["speedup_over_baseline"]["2_two_level_gathered"] for k in ("524288", "1048576", "2097152")
    ]
    s_dosa_forced = [actxs[k]["speedup_over_baseline"]["3_full_dosa_metal"] for k in ("65536", "131072", "262144")] + [
        ext[k]["speedup_over_baseline"]["3_full_dosa_metal"] for k in ("524288", "1048576", "2097152")
    ]
    s_prod = [actxs[k]["speedup_over_baseline"]["2_two_level_gathered"] for k in ("65536", "131072", "262144")] + [
        ext[k]["speedup_over_baseline"]["3b_production_quantile_dosa"] for k in ("524288", "1048576", "2097152")
    ]

    _hbars(ax2, xa - w, s_slc, w, _P["blue_light"], hatch="///", label="+SLC & Radix")
    b_two = ax2.bar(xa, s_two, width=w, color=_P["blue"], edgecolor=_P["blue"], lw=0.6, label="+2-Level Gather")
    ax2.bar(xa + w, s_dosa_forced, width=w, color=_P["pink_light"], edgecolor=_P["pink_dark"], lw=0.7, label="+Forced DoSA")
    ax2.plot(xa[3:], s_prod[3:], "-D", color=_P["pink"], ms=7.6, mec="white", mew=0.9, lw=2.5, label="DoSA-Metal")
    for idx_b in (0, 3, 4, 5):
        val = s_two[idx_b] if idx_b < 4 else s_prod[idx_b]
        col = _P["blue_dark"] if idx_b < 4 else _P["pink_dark"]
        ax2.annotate(
            f"{val:.1f}x",
            (xa[idx_b], val),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.8,
            color=col,
            fontweight="bold",
        )
    ax2.set_xticks(xa, abl_lbls, fontsize=12.0)
    ax2.set_ylim(0, 10.0)
    ax2.set_yticks([0, 2.5, 5.0, 7.5, 10.0])
    ax2.set_xlabel("Context Length (tokens)")
    ax2.set_ylabel("8-Layer Speedup (x)")
    _leg(ax2, loc="upper left", fontsize=10.0)
    _save(fig2, OUT, "indexer_b")

    # Panel (c): Per-layer latency at 2M tokens (log scale)
    fig3, ax3 = _panel("third")
    l_ids = [2, 8, 14, 20, 24, 28, 32, 36]
    l_names = [f"L{lid}" for lid in l_ids]
    xl = np.arange(len(l_ids))
    ms_base = [e2m["per_layer_ms"]["0_baseline_mlx"][str(lid)] for lid in l_ids]
    ms_fast = [e2m["per_layer_ms"]["3b_production_quantile_dosa"][str(lid)] for lid in l_ids]
    _hbars(ax3, xl - 0.19, ms_base, 0.36, _P["blue_light"], hatch="///", label="Baseline (121.9 s)")
    ax3.bar(xl + 0.19, ms_fast, width=0.36, color=_P["blue"], edgecolor=_P["blue"], lw=0.6, label="Ours (15.4 s)")
    ax3.set_yscale("log")
    import matplotlib.patheffects as _pe
    for i in (0, 4, 7):
        spd_i = ms_base[i] / ms_fast[i]
        lbl_i = f"{spd_i:.1f}x" if i == 0 else f"{spd_i:.0f}x"
        ax3.annotate(
            lbl_i,
            (xl[i] + 0.22, ms_fast[i] * 1.28),
            ha="center",
            va="bottom",
            fontsize=10.2,
            color=_P["blue_dark"],
            fontweight="bold",
            path_effects=[_pe.withStroke(linewidth=2.4, foreground="white")],
        )
    ax3.set_xlim(-0.55, 7.65)
    ax3.set_xticks(xl, l_names, fontsize=11.5)
    ax3.set_ylim(25, 280000)
    ax3.set_xlabel("Indexer Layer (2M Tokens)")
    ax3.set_ylabel("Chunk Latency (ms, log)")
    _leg(ax3, loc="upper right", fontsize=10.5)
    _save(fig3, OUT, "indexer_c")
    print(f"wrote results_indexer.tex and figures/indexer_{{a,b,c}}.{{pdf,png}} ({total_bench_Tests} configs, 0 Top-K diffs)")


if __name__ == "__main__":
    main()
