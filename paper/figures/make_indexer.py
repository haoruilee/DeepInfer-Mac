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
    e2e = json.loads((LOGS / "e2e_long_prefill_m4.json").read_text())["contexts"]
    e2e_k64 = json.loads((LOGS / "e2e_long_prefill_64k_kernel_only_m4.json").read_text())["contexts"]["65536"]
    qniah = json.loads((LOGS / "quality_and_niah_m4.json").read_text())
    assert all(e2e[k]["comparison"]["greedy_all_exact_match"] for k in ("16384", "32768", "131072"))
    assert e2e_k64["comparison"]["greedy_all_exact_match"] and e2e_k64["comparison"]["max_abs_turn_full40_logit_diff"] == 0.0
    assert qniah["niah_long_context"]["total_passed"] == 20 and qniah["quality_suite"]["code_passed"] == 8

    peak_tf = float(bench["peak_bf16_tflops"])
    ctxs = bench["contexts"]
    actxs = abl["contexts"]

    # Verify 0 Top-K mismatches across every single layer and context
    total_bench_Tests = sum(len(v["layers"]) for v in ctxs.values())
    total_bench_diffs = sum(x["topk_mismatches"] for v in ctxs.values() for x in v["layers"])
    total_abl_diffs = sum(
        d for v in actxs.values() for d in v["topk_mismatches_across_all_8_layers"].values()
    )
    assert total_bench_diffs == 0 and total_abl_diffs == 0, "Non-zero Top-K mismatch detected!"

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

    # --- 3-panel publication figure (paper/figures/indexer.pdf) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.75, 2.25), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05]})

    # Panel (a): Effective MFU (%) across 16K..512K vs 100% Apple M4 physical BF16 ceiling
    ctx_keys = ["16384", "32768", "65536", "131072", "262144", "524288"]
    ctx_lbls = ["16K", "32K", "64K", "128K", "256K", "512K"]
    xs = np.arange(len(ctx_keys))
    base_mfu = [
        (ctxs[k]["full_replay_8layer"]["dense_gflops"] / ctxs[k]["full_replay_8layer"]["baseline_ms"]) / peak_tf * 100.0
        for k in ctx_keys
    ]
    fast_mfu = [ctxs[k]["full_replay_8layer"]["effective_mfu_pct"] for k in ctx_keys]
    yoco_mfu = [ctxs[k]["yoco_encoder_chunk"]["effective_mfu_pct"] for k in ctx_keys]

    ax1.plot(xs, fast_mfu, "-s", color=C_TWO, ms=3.8, lw=1.25, label="8-layer FlashIndexer")
    ax1.plot(xs, yoco_mfu, "-^", color=C_YOCO, ms=3.6, lw=1.05, label="YOCO hoisted chunk")
    ax1.plot(xs, base_mfu, "--o", color=C_BASE, ms=3.3, lw=0.95, label="Baseline MLX")
    ax1.axhline(100.0, color="#444444", ls=":", lw=0.85)
    ax1.text(2.85, 86.0, "100% M4 roof", fontsize=5.6, color="#333333")
    for idx_pt in (2, 4, 5):
        dy = 5 if idx_pt != 2 else 6
        dx = 0 if idx_pt != 2 else 4
        ax1.annotate(f"{fast_mfu[idx_pt]:.0f}%", (xs[idx_pt], fast_mfu[idx_pt]), xytext=(dx, dy),
                     textcoords="offset points", ha="center", fontsize=5.8, color=C_TWO, fontweight="bold")
    ax1.set_xticks(xs, ctx_lbls, fontsize=6.8)
    ax1.set_ylim(0, 198)
    ax1.set_xlabel("Context length (tokens)")
    ax1.set_ylabel("Effective MFU (%)")
    ax1.set_title("(a) Breaking 100% dense MFU", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=5.5)

    # Panel (b): 4-Stage Component Ablation Speedup across 64K, 128K, 256K, 512K
    abl_keys = ["65536", "131072", "262144", "524288"]
    abl_lbls = ["64K", "128K", "256K", "512K"]
    xa = np.arange(len(abl_keys))
    w = 0.24
    s_slc = [actxs[k]["speedup_over_baseline"]["1_slc_radix_dense"] for k in abl_keys]
    s_two = [actxs[k]["speedup_over_baseline"]["2_two_level_gathered"] for k in abl_keys]
    s_dosa = [actxs[k]["speedup_over_baseline"]["3_full_dosa_metal"] for k in abl_keys]

    ax2.bar(xa - w, s_slc, width=w, color="#a9c4eb", edgecolor=C_SLC, lw=0.7, label="+SLC & 16b Radix")
    b_two = ax2.bar(xa, s_two, width=w, color="#b8dca0", edgecolor=C_TWO, lw=0.7, label="+2-level Gather (ours)")
    ax2.bar(xa + w, s_dosa, width=w, color="#f7e08f", edgecolor=C_DOSA, lw=0.7, label="+Forced 20h DoSA")
    ax2.axhline(1.0, color="#666666", ls="--", lw=0.6)
    for b in b_two:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{b.get_height():.1f}x",
                 ha="center", va="bottom", fontsize=5.7, color=C_TWO, fontweight="bold")
    ax2.set_xticks(xa, abl_lbls, fontsize=6.8)
    ax2.set_ylim(0, 7.4)
    ax2.set_xlabel("Context length (tokens)")
    ax2.set_ylabel("8-layer speedup vs. baseline")
    ax2.set_title("(b) Component ablation (0 diffs)", loc="left")
    ax2.legend(frameon=False, loc="upper left", fontsize=5.5)

    # Panel (c): Per-layer latency at 512K (log scale: 4,389 ms -> 77.5 ms on L24..L36!)
    layers_512 = c512["layers"]
    l_names = [f"L{x['layer']}" for x in layers_512]
    xl = np.arange(len(layers_512))
    ms_base = [x["baseline_ms"] for x in layers_512]
    ms_fast = [x["flash_dosa_ms"] for x in layers_512]
    ax3.bar(xl - 0.18, ms_base, width=0.35, color="#d9d9d9", edgecolor=C_BASE, lw=0.65, label="Baseline (28.5 s)")
    b_f = ax3.bar(xl + 0.18, ms_fast, width=0.35, color="#b8dca0", edgecolor=C_TWO, lw=0.65, label="FlashIndexer (5.16 s)")
    ax3.set_yscale("log")
    for i, x in enumerate(layers_512):
        if x["role"] == "cand-use" and i in (4, 7):
            ax3.text(xl[i] + 0.18, ms_fast[i] * 1.18, f"{x['speedup']:.0f}x", ha="center", va="bottom",
                     fontsize=5.6, color=C_TWO, fontweight="bold")
    ax3.set_xticks(xl, l_names, fontsize=6.4)
    ax3.set_ylim(40, 24000)
    ax3.set_xlabel("Indexer layer (N = 512K)")
    ax3.set_ylabel("Chunk latency (ms, log)")
    ax3.set_title("(c) 512K per-layer speedup", loc="left")
    ax3.legend(frameon=False, loc="upper left", fontsize=5.5)

    for ax in (ax1, ax2, ax3):
        ax.grid(axis="y", color="#e6e5e1", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=0.95)
    fig.savefig(OUT / "indexer.pdf")
    print(f"wrote results_indexer.tex and figures/indexer.pdf ({total_bench_Tests} configs, 0 Top-K diffs)")


if __name__ == "__main__":
    main()
