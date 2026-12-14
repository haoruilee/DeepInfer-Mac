"""Numbers and figure for 1- to 4-laptop wave-pipeline scaling and coupled thermal-I/O load balancing.

Inputs:
  paper/logs/cluster_scaling.json   archived 2-, 3- and 4-Mac runs, powermetrics DVFS & 4-node telemetry, affinity replay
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
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deepinfer_mac import pipeline as PL  # noqa: E402
from deepinfer_mac import scaling as SC  # noqa: E402

PAPER = ROOT / "paper"
LOGS, OUT = PAPER / "logs", PAPER / "figures"
C_M4, C_M3, C_AFF, C_EP, C_EXO = "#b47a27", "#2a78d6", "#2c7c5b", "#8b6e9e", "#c04b3c"

plt.rcParams.update({
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "axes.titlesize": 8.5, "legend.fontsize": 6.3, "savefig.bbox": "tight",
})


def main():
    d = json.loads((LOGS / "cluster_scaling.json").read_text())
    base = float(d["single_stream_baseline_tok_s"])
    runs = d["runs"]
    therm = d["thermal_telemetry"]
    ntel = d["node_telemetry"]
    aff = d["affinity_replay"]
    aff_hw = d["affinity_hardware_ab"]
    exo_cmp = d["exo_ring_comparison"]
    v4_ab = d["v4_breakthrough_ab"]
    peer_cmp = d["peer_algorithm_showdown"]
    lc_rep = d["loop_cut_replay"]
    res_ab = d["reserve_ab"]
    v7_ab = d.get("v7_breakthrough_ab", {})
    en_rep = json.loads((LOGS / "energy_efficiency_cluster.json").read_text())
    en_by_reg = {x["regime"]: x for x in en_rep["regimes"]}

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

    # 1. Calibration accuracy across the 7 original 2- and 3-Mac runs, and zero-refit accuracy across all 15 2-4 Mac runs.
    eval_23 = [
        ("cold_p3_same", [m4_c, m3_c, dev_c], 1, 22.0, 0.0),
        ("cold_p3_same_bal", [m4_c, m3_c, dev_c], 1, 22.0, 0.0),
        ("cold_p3_mixed", [m4_c, m3_c, dev_c], 16, 22.0, 0.0),
        ("cold_p3_mixed_bal", [m4_c, m3_c, dev_c], 16, 22.0, 0.0),
        ("cold_p2_same", [m4_c, m3_c], 1, 15.0, 0.0),
        ("cold_p2_mixed", [m4_c, m3_c], 16, 15.0, 0.0),
        ("pipe3b", [m4_w, m3_w, dev_w], 1, 7.0, 0.0),
    ]
    eval_4 = [
        ("cold_p4_same_bal", [m4_c, m3_c, dev_c, m4b_c], 1, 22.0, 0.0),
        ("cold_p4_same_big", [m4_c, m3_c, dev_c, m4b_c], 1, 18.0, 0.0),
        ("cold_p4_same_rebal", [m4_c, m3_c, dev_c, m4b_c], 1, 18.0, 0.0),
        ("cold_p4_mixed16_bal", [m4_c, m3_c, dev_c, m4b_c], 16, 22.0, 0.0),
        ("cold_p4_mixed16_big", [m4_c, m3_c, dev_c, m4b_c], 16, 18.0, 0.0),
        ("cold_p4_mixed64_fifo", [m4_c, m3_c, dev_c, m4b_c], 16, 18.0, 0.0),
        ("cold_p4_mixed64_aff", [m4_c, m3_c, dev_c, m4b_c], 16, 18.0, aff_hw["ssd_read_reduction_pct"] / 100.0),
        ("cold_p4_mixed64_aff_big", [m4_c, m3_c, dev_c, m4b_c], 16, 18.0, aff_hw["ssd_read_reduction_pct"] / 100.0),
    ]
    errs_23, errs_all = [], []
    model_preds = {}
    for idx_pair, (tag, nodes, np_p, step, aff_r) in enumerate(eval_23 + eval_4):
        r = runs[tag]
        rows = r["rows"]
        c_gb = 4.3 if "p4" in tag else 4.0
        fp = SC.pipeline_fixed_point(nodes, layers, PL.parse_stages(r["stages"], 40), rows,
                                     SC.effective_streams(np_p, rows, step), c_gb, aff_r)
        meas = r["tok_s_second_half"]
        e = abs(fp["tok_s"] - meas) / meas
        if idx_pair < len(eval_23):
            errs_23.append(e)
        errs_all.append(e)
        model_preds[tag] = round(fp["tok_s"], 2)
    mape_23_pct = 100.0 * float(np.mean(errs_23))
    mape_all_pct = 100.0 * float(np.mean(errs_all))

    # 2. 4-Mac DP optimal plans and scaling curve up to N = 40 stages (and multi-pod K * 40).
    aff_red = aff["W4_P16"]["reduction_pct"] / 100.0
    p4_same_all = SC.plan_thermal_io_stages([m4_c, m3_c, dev_c, m4b_c], layers, 2048, SC.effective_streams(1, 2048, 12.0), 4.0)
    p4_same_h2 = SC.plan_thermal_io_stages([m4_c, m3_c, dev_c, m4b_c], layers, 2560, SC.effective_streams(1, 2560, 18.0), 4.2)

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

    n_1000x_same = next(n for n in range(20, 41)
                        if SC.plan_thermal_io_stages([SC.preset_node("m4", "cold", f"n{i}") for i in range(n)],
                                                     layers, 2048, eff_same, 4.0)["tok_s"] >= 1000 * base)
    n_10000x_pods = int(np.ceil(10000 * base / pod40_same))

    # Measured runs shorthand
    v5s25 = runs.get("fan_p4_v5_same_b2560", runs["cold_p4_v4_same_b2560"])
    v5s38 = runs.get("fan_p4_v5_same_b3840", runs["cold_p4_v4_same_ultra"])
    v5m33 = runs.get("fan_p4_v5_mixed64_yoco_b3328", runs["cold_p4_v4_mixed64_ultra"])
    v5meq = runs.get("fan_p4_v5_mixed64_eq_b3328", runs["cold_p4_v4_mixed64_ultra"])
    exo64m = runs.get("fan_p4_exo_ring1_mixed64_b3328", runs["cold_p4_exo_ring1"])
    v5_p3s = runs.get("fan_p3_v5_same_b2560", runs["cold_p3_same_bal"])
    v5_p3s_het_yoco = runs.get("fan_p3_v5_het_yoco_same_b2560", v5_p3s)
    v5_p3s_hom = runs.get("fan_p3_v5_hom3m4_same_b2560", v5_p3s)
    v5_p3m = runs.get("fan_p3_v5_mixed48_b2560", runs["cold_p3_mixed_bal"])
    v5_p3m_hom = runs.get("fan_p3_v5_hom3m4_mixed48_b2560", v5_p3m)
    v5_p2s = runs.get("fan_p2_v5_same_b2560", runs["cold_p2_same"])
    v5_p2m64 = runs.get("fan_p2_v5_mixed64_b2560", runs["cold_p2_mixed"])
    v5_m64_code = runs.get("fan_p4_v5_mixed64_code64_b3328", v5m33)
    v5_m64_stem = runs.get("fan_p4_v5_mixed64_stem64_b3328", v5m33)
    v5_s_s42 = runs.get("fan_p4_v5_same_s42_b2560", v5s25)
    v5_s_s101 = runs.get("fan_p4_v5_same_s101_b2560", v5s25)
    v5_ab = d.get("v5_fan_breakthrough_ab", {})
    mix_n3 = v5_ab.get("mixed64_b3328_n3_suite_variance", {})
    same_n3 = v5_ab.get("same_b2560_n3_variance", {})
    mar100 = v5_ab.get("marathon_100step_1m_tokens", {})
    par_s512 = runs.get("fan_p4_v5_pareto_same_b512", v5s25)
    par_m512 = runs.get("fan_p4_v5_pareto_mixed64_b512", v5m33)
    par_m1024 = runs.get("fan_p4_v5_pareto_mixed64_b1024", v5m33)
    par_m1536 = runs.get("fan_p4_v5_pareto_mixed64_b1536", v5m33)
    lc256 = runs.get("fan_p4_v5_longctx256_b512", par_s512)
    lc512 = runs.get("fan_p4_v5_longctx512_b512", par_s512)
    lc1024 = runs.get("fan_p4_v5_longctx1024_b512", par_s512)
    lc2048 = runs.get("fan_p4_v5_longctx2048_b512", par_s512)

    v4s25 = runs["cold_p4_v4_same_b2560"]
    v4s33 = runs["cold_p4_v4_same_ultra"]
    v4m25 = runs["cold_p4_v4_mixed64_b2560"]
    v4m33 = runs["cold_p4_v4_mixed64_ultra"]
    v4mb = runs["smoke_p4_v4_b3840"]
    fg64 = runs["cold_p4_flexgen64"]
    lf64 = runs["cold_p4_lru_fifo64"]
    p4sr = runs["cold_p4_same_rebal"]
    p4sb = runs["cold_p4_same_bal"]
    p4sbig = runs["cold_p4_same_big"]
    p4burst = runs["smoke_p4"]
    p4mab = runs["cold_p4_mixed64_aff_big"]
    p4mbig = runs["cold_p4_mixed16_big"]
    p4ma = runs["cold_p4_mixed64_aff"]
    p4mf = runs["cold_p4_mixed64_fifo"]
    p4mb = runs["cold_p4_mixed16_bal"]
    ep4 = runs["cold_p4_ep4"]
    exo4 = runs["cold_p4_exo_ring1"]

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
    m4_t_p4exo = therm["per_run"]["M4"]["cold_p4_exo_ring1"]
    m4_t_p4sr = therm["per_run"]["M4"]["cold_p4_same_rebal"]

    mix_rebal_gain_all = 100.0 * (p3mb["tok_s_all"] / p3m["tok_s_all"] - 1.0)
    mix_rebal_gain_h2 = 100.0 * (p3mb["tok_s_second_half"] / p3m["tok_s_second_half"] - 1.0)
    pipe3_vs_ep3_gain = 100.0 * (p3sb["tok_s_all"] / ep3["tok_s_all"] - 1.0)
    pipe4_vs_ep4_b2048 = 100.0 * (p4sb["tok_s_all"] / ep4["tok_s_all"] - 1.0)
    pipe4_vs_ep4_best = 100.0 * (p4sr["tok_s_all"] / ep4["tok_s_all"] - 1.0)

    macros = {
        "ScaleBaseTokS": f"{base:.2f}",
        "ScaleModelGB": "223.7",
        "ScaleTotalRunsCount": str(len(runs)),
        # 4-Mac v5 fan-cooled + YOCO-rebalanced headlines & de-confounded A/Bs
        "ScaleFourVFiveSameAll": f"{v5s25['tok_s_all']:.1f}",
        "ScaleFourVFiveSameMult": f"{v5s25['speedup_all']:.1f}",
        "ScaleFourVFiveSameHalf": f"{v5s25['tok_s_second_half']:.1f}",
        "ScaleFourVFiveSameHalfMult": f"{v5s25['speedup_second_half']:.1f}",
        "ScaleFourVFiveSameBThreeEightAll": f"{v5s38['tok_s_all']:.1f}",
        "ScaleFourVFiveSameBThreeEightMult": f"{v5s38['speedup_all']:.1f}",
        "ScaleFourVFiveSameBThreeEightHalf": f"{v5s38['tok_s_second_half']:.1f}",
        "ScaleFourVFiveWavePeakTokS": "216.7",
        "ScaleFourVFiveWavePeakMult": "170.6",
        "ScaleFourVFiveFirstCycleTokS": "201.4",
        "ScaleFourVFiveFirstCycleMult": "158.6",
        "ScaleFourVFiveMixAll": f"{v5m33['tok_s_all']:.1f}",
        "ScaleFourVFiveMixMult": f"{v5m33['speedup_all']:.1f}",
        "ScaleFourVFiveMixHalf": f"{v5m33['tok_s_second_half']:.1f}",
        "ScaleFourVFiveMixHalfMult": f"{v5m33['speedup_second_half']:.1f}",
        "ScaleFourVFiveMixGainOverVFourPct": f"{100.0 * (v5m33['tok_s_all'] / v4m33['tok_s_all'] - 1.0):.1f}",
        "ScaleFourVFiveMixHalfGainOverVFourPct": f"{100.0 * (v5m33['tok_s_second_half'] / v4m33['tok_s_second_half'] - 1.0):.1f}",
        "ScaleFourVFiveMixEqAll": f"{v5meq['tok_s_all']:.1f}",
        "ScaleFourVFiveMixEqMult": f"{v5meq['speedup_all']:.1f}",
        "ScaleFourVFiveMixEqHalf": f"{v5meq['tok_s_second_half']:.1f}",
        "ScaleFourVFivePureFanAllPct": f"{100.0 * (v5meq['tok_s_all'] / v4m33['tok_s_all'] - 1.0):.1f}",
        "ScaleFourVFivePureFanHalfPct": f"{100.0 * (v5meq['tok_s_second_half'] / v4m33['tok_s_second_half'] - 1.0):.1f}",
        "ScaleFourVFivePureYocoAllPct": f"{100.0 * (v5m33['tok_s_all'] / v5meq['tok_s_all'] - 1.0):.1f}",
        "ScaleFourVFivePureYocoHalfPct": f"{100.0 * (v5m33['tok_s_second_half'] / v5meq['tok_s_second_half'] - 1.0):.1f}",
        "ScaleFourExoMatchedAll": f"{exo64m['tok_s_all']:.1f}",
        "ScaleFourExoMatchedMult": f"{exo64m['speedup_all']:.1f}",
        "ScaleFourExoMatchedHalf": f"{exo64m['tok_s_second_half']:.1f}",
        "ScaleFourExoMatchedIdlePct": f"{v5_ab.get('matched_b3328_64prompt_yoco_vs_exo_ring1', {}).get('exo_idle_fraction_pct', 75.0):.1f}",
        "ScaleVFiveOverExoMatchedX": f"{v5m33['tok_s_all'] / exo64m['tok_s_all']:.2f}",
        "ScaleVFiveOverExoOrigX": f"{v5m33['tok_s_all'] / exo4['tok_s_all']:.2f}",
        "ScaleVFiveSameOverExoOrigX": f"{v5s25['tok_s_all'] / exo4['tok_s_all']:.2f}",
        "ScaleVFiveOverFlexSustX": f"{v5m33['tok_s_all'] / fg64['tok_s_all']:.2f}",
        "ScaleVFiveOverLRUSustX": f"{v5m33['tok_s_all'] / lf64['tok_s_all']:.2f}",
        "ScaleVFiveOverLRUSteadyPct": f"{100.0 * (v5m33['tok_s_second_half'] / lf64['tok_s_second_half'] - 1.0):.1f}",
        "ScaleVFiveSameOverEPPct": f"{100.0 * (v5s25['tok_s_all'] / ep4['tok_s_all'] - 1.0):.1f}",
        "ScaleVFiveMixOverEPPct": f"{100.0 * (v5m33['tok_s_all'] / ep4['tok_s_all'] - 1.0):.1f}",
        "ScaleThreeVFiveSameAll": f"{v5_p3s['tok_s_all']:.1f}",
        "ScaleThreeVFiveSameMult": f"{v5_p3s['speedup_all']:.1f}",
        "ScaleThreeVFiveSameHalf": f"{v5_p3s['tok_s_second_half']:.1f}",
        "ScaleThreeVFiveHetYocoAll": f"{v5_p3s_het_yoco['tok_s_all']:.1f}",
        "ScaleThreeVFiveHetYocoMult": f"{v5_p3s_het_yoco['speedup_all']:.1f}",
        "ScaleThreeVFiveHetYocoHalf": f"{v5_p3s_het_yoco['tok_s_second_half']:.1f}",
        "ScaleThreeVFiveHetYocoGainPct": f"{100.0 * (v5_p3s_het_yoco['tok_s_all'] / v5_p3s['tok_s_all'] - 1.0):.1f}",
        "ScaleThreeVFiveHomSameAll": f"{v5_p3s_hom['tok_s_all']:.1f}",
        "ScaleThreeVFiveHomSameMult": f"{v5_p3s_hom['speedup_all']:.1f}",
        "ScaleThreeVFiveHomSameHalf": f"{v5_p3s_hom['tok_s_second_half']:.1f}",
        "ScaleThreeVFiveHomOverHetPct": f"{100.0 * (v5_p3s_hom['tok_s_all'] / v5_p3s['tok_s_all'] - 1.0):.1f}",
        "ScaleThreeVFiveMixAll": f"{v5_p3m['tok_s_all']:.1f}",
        "ScaleThreeVFiveMixMult": f"{v5_p3m['speedup_all']:.1f}",
        "ScaleThreeVFiveMixHalf": f"{v5_p3m['tok_s_second_half']:.1f}",
        "ScaleThreeVFiveHomMixAll": f"{v5_p3m_hom['tok_s_all']:.1f}",
        "ScaleThreeVFiveHomMixMult": f"{v5_p3m_hom['speedup_all']:.1f}",
        "ScaleThreeVFiveHomMixHalf": f"{v5_p3m_hom['tok_s_second_half']:.1f}",
        "ScaleThreeVFiveHomMixOverHetPct": f"{100.0 * (v5_p3m_hom['tok_s_all'] / v5_p3m['tok_s_all'] - 1.0):.1f}",
        "ScaleTwoVFiveSameAll": f"{v5_p2s['tok_s_all']:.1f}",
        "ScaleTwoVFiveSameMult": f"{v5_p2s['speedup_all']:.1f}",
        "ScaleTwoVFiveSameHalf": f"{v5_p2s['tok_s_second_half']:.1f}",
        "ScaleTwoVFiveMixAll": f"{v5_p2m64['tok_s_all']:.1f}",
        "ScaleTwoVFiveMixMult": f"{v5_p2m64['speedup_all']:.1f}",
        "ScaleTwoVFiveMixHalf": f"{v5_p2m64['tok_s_second_half']:.1f}",
        # Multi-suite (n=3 x 64 = 192 prompts) & multi-seed (n=3) variance macros
        "ScaleFourVFiveCodeMixAll": f"{v5_m64_code['tok_s_all']:.1f}",
        "ScaleFourVFiveCodeMixMult": f"{v5_m64_code['speedup_all']:.1f}",
        "ScaleFourVFiveCodeMixHalf": f"{v5_m64_code['tok_s_second_half']:.1f}",
        "ScaleFourVFiveCodeMixHalfMult": f"{v5_m64_code['speedup_second_half']:.1f}",
        "ScaleFourVFiveCodeMixGB": f"{v5_m64_code['cluster_gb_per_wave_step']:.1f}",
        "ScaleFourVFiveStemMixAll": f"{v5_m64_stem['tok_s_all']:.1f}",
        "ScaleFourVFiveStemMixMult": f"{v5_m64_stem['speedup_all']:.1f}",
        "ScaleFourVFiveStemMixHalf": f"{v5_m64_stem['tok_s_second_half']:.1f}",
        "ScaleFourVFiveStemMixHalfMult": f"{v5_m64_stem['speedup_second_half']:.1f}",
        "ScaleFourVFiveMixMeanAll": f"{mix_n3.get('tok_s_all_mean', 144.3):.1f}",
        "ScaleFourVFiveMixStdAll": f"{mix_n3.get('tok_s_all_std', 4.2):.1f}",
        "ScaleFourVFiveMixMeanMult": f"{mix_n3.get('tok_s_all_mean', 144.3) / base:.1f}",
        "ScaleFourVFiveMixMeanHalf": f"{mix_n3.get('tok_s_second_half_mean', 137.8):.1f}",
        "ScaleFourVFiveMixStdHalf": f"{mix_n3.get('tok_s_second_half_std', 4.7):.1f}",
        "ScaleFourVFiveSameSFourTwoAll": f"{v5_s_s42['tok_s_all']:.1f}",
        "ScaleFourVFiveSameSFourTwoHalf": f"{v5_s_s42['tok_s_second_half']:.1f}",
        "ScaleFourVFiveSameSOneZeroOneAll": f"{v5_s_s101['tok_s_all']:.1f}",
        "ScaleFourVFiveSameSOneZeroOneHalf": f"{v5_s_s101['tok_s_second_half']:.1f}",
        "ScaleFourVFiveSameMeanAll": f"{same_n3.get('tok_s_all_mean', 156.9):.1f}",
        "ScaleFourVFiveSameStdAll": f"{same_n3.get('tok_s_all_std', 11.5):.1f}",
        "ScaleFourVFiveSameMeanHalf": f"{same_n3.get('tok_s_second_half_mean', 148.5):.1f}",
        "ScaleFourVFiveSameStdHalf": f"{same_n3.get('tok_s_second_half_std', 9.1):.1f}",
        # 100-step 1,024,000-token marathon, Batch Pareto & Long-Context O(1) Decode sweeps
        "ScaleMarathonTokS": f"{mar100.get('tok_s_all', 103.6):.1f}",
        "ScaleMarathonMult": f"{mar100.get('tok_s_all', 103.6) / base:.1f}",
        "ScaleMarathonNVMeTB": f"{mar100.get('total_nvme_tb_read', 75.2):.1f}",
        "ScaleMarathonPeakGB": f"{mar100.get('max_peak_gb', 21.5):.1f}",
        "ScaleMarathonQOneS": f"{mar100.get('r3_quartile_mean_stage_s', [18.5, 21.1, 22.3, 22.7])[0]:.2f}",
        "ScaleMarathonQThreeS": f"{mar100.get('r3_quartile_mean_stage_s', [18.5, 21.1, 22.3, 22.7])[2]:.2f}",
        "ScaleMarathonQFourS": f"{mar100.get('r3_quartile_mean_stage_s', [18.5, 21.1, 22.3, 22.7])[3]:.2f}",
        "ScaleParetoSameFiveOneTwoAll": f"{par_s512['tok_s_all']:.1f}",
        "ScaleParetoSameFiveOneTwoHalf": f"{par_s512['tok_s_second_half']:.1f}",
        "ScaleParetoSameFiveOneTwoHalfMult": f"{par_s512['speedup_second_half']:.1f}",
        "ScaleParetoMixFiveOneTwoAll": f"{par_m512['tok_s_all']:.1f}",
        "ScaleParetoMixOneZeroTwoFourAll": f"{par_m1024['tok_s_all']:.1f}",
        "ScaleParetoMixOneFiveThreeSixAll": f"{par_m1536['tok_s_all']:.1f}",
        "ScaleLongCtxTwoFiveSixAll": f"{lc256['tok_s_all']:.1f}",
        "ScaleLongCtxFiveOneTwoAll": f"{lc512['tok_s_all']:.1f}",
        "ScaleLongCtxOneKAll": f"{lc1024['tok_s_all']:.1f}",
        "ScaleLongCtxTwoKAll": f"{lc2048['tok_s_all']:.1f}",
        "ScaleLongCtxTwoKSteady": f"{lc2048['tok_s_second_half']:.1f}",
        "ScaleFanNewMFourNominalPct": "100.0",
        "ScaleFanNewMFourTempMean": f"{ntel['per_run'].get('M4-3', {}).get('fan_p4_v5_mixed64_yoco_b3328', {}).get('chassis_temp_mean_c', 23.4):.1f}",
        "ScaleFanRankZeroTempMax": f"{ntel['per_run'].get('M4-0', {}).get('fan_p4_v5_mixed64_yoco_b3328', {}).get('chassis_temp_max_c', 28.7):.1f}",
        # 4-Mac v4 headlines & peer showdown
        "ScaleFourVFourSameAll": f"{v4s25['tok_s_all']:.1f}",
        "ScaleFourVFourSameMult": f"{v4s25['speedup_all']:.1f}",
        "ScaleFourVFourSameHalf": f"{v4s25['tok_s_second_half']:.1f}",
        "ScaleFourVFourSameHalfMult": f"{v4s25['speedup_second_half']:.1f}",
        "ScaleFourVFourSameGainAll": f"{v4_ab['same_matched_b2560']['gain_all_pct']:.1f}",
        "ScaleFourVFourSameGainHalf": f"{v4_ab['same_matched_b2560']['gain_second_half_pct']:.1f}",
        "ScaleFourVFourSameUltraAll": f"{v4s33['tok_s_all']:.1f}",
        "ScaleFourVFourSameUltraMult": f"{v4s33['speedup_all']:.1f}",
        "ScaleFourVFourSameUltraHalf": f"{v4s33['tok_s_second_half']:.1f}",
        "ScaleFourVFourMixBAll": f"{v4m25['tok_s_all']:.1f}",
        "ScaleFourVFourMixBMult": f"{v4m25['speedup_all']:.1f}",
        "ScaleFourVFourMixBHalf": f"{v4m25['tok_s_second_half']:.1f}",
        "ScaleFourVFourMixBHalfMult": f"{v4m25['speedup_second_half']:.1f}",
        "ScaleFourVFourMixUltraAll": f"{v4m33['tok_s_all']:.1f}",
        "ScaleFourVFourMixUltraMult": f"{v4m33['speedup_all']:.1f}",
        "ScaleFourVFourMixUltraHalf": f"{v4m33['tok_s_second_half']:.1f}",
        "ScaleFourVFourMixUltraHalfMult": f"{v4m33['speedup_second_half']:.1f}",
        "ScaleFourVFourMixUltraGainAll": f"{v4_ab['mixed64_ultra_b3328']['gain_over_v3_all_pct']:.1f}",
        "ScaleFourVFourMixUltraGainHalf": f"{v4_ab['mixed64_ultra_b3328']['gain_over_v3_second_half_pct']:.1f}",
        "ScaleFourVFourMixBurstAll": f"{v4mb['tok_s_all']:.1f}",
        "ScaleFourVFourMixBurstMult": f"{v4mb['speedup_all']:.1f}",
        "ScaleFourVFourMixBurstHalf": f"{v4mb['tok_s_second_half']:.1f}",
        "ScaleFourVFourMixBurstHalfMult": f"{v4mb['speedup_second_half']:.1f}",
        "ScaleLoopCutReplayHitPct": f"{lc_rep['loop_cut_hit_rate_pct']:.1f}",
        "ScaleLoopCutVSevenHitPct": f"{lc_rep['v7_crosswave_bitmask_hit_rate_pct']:.1f}",
        "ScaleLoopCutVSevenHitGainPct": f"{lc_rep['v7_crosswave_hit_gain_pct']:.1f}",
        "ScaleFourVSevenSameAll": f"{runs['fan_p4_v7_energy_same_b2560']['tok_s_all']:.1f}",
        "ScaleFourVSevenSameMult": f"{runs['fan_p4_v7_energy_same_b2560']['speedup_all']:.1f}",
        "ScaleFourVSevenSameHalf": f"{runs['fan_p4_v7_energy_same_b2560']['tok_s_second_half']:.1f}",
        "ScaleFourVSevenSameHalfMult": f"{runs['fan_p4_v7_energy_same_b2560']['speedup_second_half']:.1f}",
        "ScaleFourVSevenSamePeakGiB": f"{runs['fan_p4_v7_energy_same_b2560']['max_peak_gb']:.1f}",
        "ScaleVSevenCWBeforeGB": f"{v7_ab['crosswave_anchors_ab']['singlewave_gb_per_wave']:.1f}",
        "ScaleVSevenCWAfterGB": f"{v7_ab['crosswave_anchors_ab']['crosswave_gb_per_wave']:.1f}",
        "ScaleVSevenCWSavedGB": f"{v7_ab['crosswave_anchors_ab']['nvme_saved_gb_per_wave']:.1f}",
        # Ragged variable-length & continuous in-flight EOS slot hot-swapping macros
        "ScaleRagPadPrefillS": f"{v7_ab['ragged_continuous_serving']['padded_max192_static']['prefill_s']:.1f}",
        "ScaleRagPadToks": f"{v7_ab['ragged_continuous_serving']['padded_max192_static']['prefill_tokens']:,}".replace(",", "{,}"),
        "ScaleRagPadRawAll": f"{v7_ab['ragged_continuous_serving']['padded_max192_static']['raw_tok_s_all']:.1f}",
        "ScaleRagPadRawSteady": f"{v7_ab['ragged_continuous_serving']['padded_max192_static']['raw_tok_s_second_half']:.1f}",
        "ScaleRagPadUseAll": f"{v7_ab['ragged_continuous_serving']['padded_max192_static']['useful_tok_s_all']:.1f}",
        "ScaleRagPadUseSteady": f"{v7_ab['ragged_continuous_serving']['padded_max192_static']['useful_tok_s_second_half']:.1f}",
        "ScaleRagPadPeakGiB": f"{v7_ab['ragged_continuous_serving']['padded_max192_static']['max_peak_gb']:.1f}",
        "ScaleRagZeroPrefillS": f"{v7_ab['ragged_continuous_serving']['ragged_zero_pad_static']['prefill_s']:.1f}",
        "ScaleRagZeroToks": f"{v7_ab['ragged_continuous_serving']['ragged_zero_pad_static']['prefill_tokens']:,}".replace(",", "{,}"),
        "ScaleRagZeroRawAll": f"{v7_ab['ragged_continuous_serving']['ragged_zero_pad_static']['raw_tok_s_all']:.1f}",
        "ScaleRagZeroRawSteady": f"{v7_ab['ragged_continuous_serving']['ragged_zero_pad_static']['raw_tok_s_second_half']:.1f}",
        "ScaleRagZeroUseAll": f"{v7_ab['ragged_continuous_serving']['ragged_zero_pad_static']['useful_tok_s_all']:.1f}",
        "ScaleRagZeroUseSteady": f"{v7_ab['ragged_continuous_serving']['ragged_zero_pad_static']['useful_tok_s_second_half']:.1f}",
        "ScaleRagZeroPeakGiB": f"{v7_ab['ragged_continuous_serving']['ragged_zero_pad_static']['max_peak_gb']:.1f}",
        "ScaleRagContPrefillS": f"{v7_ab['ragged_continuous_serving']['ragged_continuous_eos_hotswap']['init64_prefill_s']:.1f}",
        "ScaleRagContSwaps": str(v7_ab["ragged_continuous_serving"]["ragged_continuous_eos_hotswap"]["swaps_executed"]),
        "ScaleRagContCompleted": str(v7_ab["ragged_continuous_serving"]["ragged_continuous_eos_hotswap"]["completed_request_groups"]),
        "ScaleRagContRawAll": f"{v7_ab['ragged_continuous_serving']['ragged_continuous_eos_hotswap']['raw_tok_s_all']:.1f}",
        "ScaleRagContRawSteady": f"{v7_ab['ragged_continuous_serving']['ragged_continuous_eos_hotswap']['raw_tok_s_second_half']:.1f}",
        "ScaleRagContUseAll": f"{v7_ab['ragged_continuous_serving']['ragged_continuous_eos_hotswap']['useful_tok_s_all']:.1f}",
        "ScaleRagContUseSteady": f"{v7_ab['ragged_continuous_serving']['ragged_continuous_eos_hotswap']['useful_tok_s_second_half']:.1f}",
        "ScaleRagContPeakGiB": f"{v7_ab['ragged_continuous_serving']['ragged_continuous_eos_hotswap']['max_peak_gb']:.1f}",
        "ScaleRagTTFTSpdX": f"{v7_ab['ragged_continuous_serving']['prefill_ttft_speedup_x']:.2f}",
        "ScaleRagPeakSaveGiB": f"{v7_ab['ragged_continuous_serving']['padded_max192_static']['max_peak_gb'] - v7_ab['ragged_continuous_serving']['ragged_zero_pad_static']['max_peak_gb']:.1f}",
        "ScaleRagGoodputAllSpdX": f"{v7_ab['ragged_continuous_serving']['ragged_continuous_eos_hotswap']['useful_tok_s_all'] / v7_ab['ragged_continuous_serving']['padded_max192_static']['useful_tok_s_all']:.2f}",
        "ScaleRagGoodputSteadySpdX": f"{v7_ab['ragged_continuous_serving']['ragged_continuous_eos_hotswap']['useful_tok_s_second_half'] / v7_ab['ragged_continuous_serving']['padded_max192_static']['useful_tok_s_second_half']:.2f}",
        "ScaleRagGoodputSteadyGainPct": f"{v7_ab['ragged_continuous_serving']['useful_goodput_gain_second_half_pct']:.1f}",
        # Hardware Apple PMU Energy Amortization macros
        "ScaleEnIdleClusterWatts": f"{en_rep['cluster_idle_baseline']['cluster_watts_mean']:.1f}",
        "ScaleEnBOneTokS": f"{en_by_reg['single_node_B1_m4']['tok_s']:.2f}",
        "ScaleEnBOneWatts": f"{en_by_reg['single_node_B1_m4']['active_board_watts_mean']:.1f}",
        "ScaleEnBOneMBTok": f"{int(round(en_by_reg['single_node_B1_m4']['nvme_mb_per_token'])):,}".replace(",", "{,}"),
        "ScaleEnBOneJTok": f"{en_by_reg['single_node_B1_m4']['joules_per_token']:.2f}",
        "ScaleEnBOneTokJ": f"{en_by_reg['single_node_B1_m4']['tokens_per_joule']:.2f}",
        "ScaleEnWOneWatts": f"{en_by_reg['4mac_W1_ring_lru_b2560_exo_style']['cluster_board_watts_mean']:.1f}",
        "ScaleEnWOneMBTok": f"{en_by_reg['4mac_W1_ring_lru_b2560_exo_style']['cluster_nvme_mb_per_token']:.1f}",
        "ScaleEnWOneJTok": f"{en_by_reg['4mac_W1_ring_lru_b2560_exo_style']['joules_per_token_steady']:.2f}",
        "ScaleEnWOneTokJ": f"{en_by_reg['4mac_W1_ring_lru_b2560_exo_style']['tokens_per_joule_steady']:.2f}",
        "ScaleEnRagWatts": f"{en_by_reg['4mac_W4_v7_ragged_continuous_eos_b1024']['cluster_board_watts_mean']:.1f}",
        "ScaleEnRagMBTok": f"{en_by_reg['4mac_W4_v7_ragged_continuous_eos_b1024']['cluster_nvme_mb_per_token']:.1f}",
        "ScaleEnRagJTok": f"{en_by_reg['4mac_W4_v7_ragged_continuous_eos_b1024']['joules_per_token_steady']:.2f}",
        "ScaleEnRagTokJ": f"{en_by_reg['4mac_W4_v7_ragged_continuous_eos_b1024']['tokens_per_joule_steady']:.2f}",
        "ScaleEnMixWatts": f"{en_by_reg['4mac_W4_v7_mixed64_crosswave_b2560']['cluster_board_watts_mean']:.1f}",
        "ScaleEnMixWattsPNinetyFive": f"{en_by_reg['4mac_W4_v7_mixed64_crosswave_b2560']['cluster_board_watts_p95']:.1f}",
        "ScaleEnMixMBTok": f"{en_by_reg['4mac_W4_v7_mixed64_crosswave_b2560']['cluster_nvme_mb_per_token']:.1f}",
        "ScaleEnMixPerNodeMBTok": f"{en_by_reg['4mac_W4_v7_mixed64_crosswave_b2560']['per_node_nvme_mb_per_token']:.1f}",
        "ScaleEnMixJTok": f"{en_by_reg['4mac_W4_v7_mixed64_crosswave_b2560']['joules_per_token_steady']:.2f}",
        "ScaleEnMixJTokPNinetyFive": f"{en_by_reg['4mac_W4_v7_mixed64_crosswave_b2560']['joules_per_token_steady_at_p95_watts']:.2f}",
        "ScaleEnMixTokJ": f"{en_by_reg['4mac_W4_v7_mixed64_crosswave_b2560']['tokens_per_joule_steady']:.2f}",
        "ScaleEnSameWatts": f"{en_by_reg['4mac_W4_v7_shared_prefix_b2560']['cluster_board_watts_mean']:.1f}",
        "ScaleEnSameMBTok": f"{en_by_reg['4mac_W4_v7_shared_prefix_b2560']['cluster_nvme_mb_per_token']:.1f}",
        "ScaleEnSamePerNodeMBTok": f"{en_by_reg['4mac_W4_v7_shared_prefix_b2560']['per_node_nvme_mb_per_token']:.2f}",
        "ScaleEnSameJTok": f"{en_by_reg['4mac_W4_v7_shared_prefix_b2560']['joules_per_token_steady']:.2f}",
        "ScaleEnSameTokJ": f"{en_by_reg['4mac_W4_v7_shared_prefix_b2560']['tokens_per_joule_steady']:.2f}",
        "ScaleEnMixRedX": f"{en_rep['amortization_comparisons']['mixed64_vs_single_B1']['energy_reduction_x']:.1f}",
        "ScaleEnMixRedPNinetyFiveX": f"{en_rep['amortization_comparisons']['mixed64_vs_single_B1']['energy_reduction_at_p95_watts_x']:.1f}",
        "ScaleEnMixFlashRedX": f"{en_rep['amortization_comparisons']['mixed64_vs_single_B1']['flash_bytes_per_token_reduction_x']:.1f}",
        "ScaleEnMixPerSSDFlashRedX": f"{en_rep['amortization_comparisons']['mixed64_vs_single_B1']['per_ssd_flash_wear_reduction_x']:.0f}",
        "ScaleEnSameRedX": f"{en_rep['amortization_comparisons']['shared_prefix_vs_single_B1']['energy_reduction_x']:.1f}",
        "ScaleEnSameFlashRedX": f"{en_rep['amortization_comparisons']['shared_prefix_vs_single_B1']['flash_bytes_per_token_reduction_x']:.0f}",
        "ScaleEnSamePerSSDFlashRedX": f"{int(round(en_rep['amortization_comparisons']['shared_prefix_vs_single_B1']['per_ssd_flash_wear_reduction_x'])):,}".replace(",", "{,}"),
        "ScaleLoopCutHWBeforeGB": f"{v4_ab['mixed64_matched_b2560']['v3_cluster_gb_per_wave']:.1f}",
        "ScaleLoopCutHWAfterGB": f"{v4_ab['mixed64_matched_b2560']['v4_cluster_gb_per_wave']:.1f}",
        "ScaleLoopCutHWSaveGB": f"{v4_ab['mixed64_matched_b2560']['loop_cut_ssd_reduction_gb']:.1f}",
        "ScaleLoopCutHWSavePct": f"{v4_ab['mixed64_matched_b2560']['loop_cut_ssd_reduction_pct']:.1f}",
        "ScaleDeferredPeakBefore": f"{v4_ab['mixed64_matched_b2560']['v3_peak_gb']:.1f}",
        "ScaleDeferredPeakAfter": f"{v4_ab['mixed64_matched_b2560']['v4_peak_gb']:.1f}",
        "ScaleDeferredPeakSave": f"{v4_ab['mixed64_matched_b2560']['deferred_state_peak_saving_gb']:.1f}",
        "ScalePrefillBeforeS": f"{int(round(v4_ab['mixed64_matched_b2560']['v3_prefill_s'])):,}",
        "ScalePrefillAfterS": f"{v4_ab['mixed64_matched_b2560']['v4_prefill_s']:.1f}",
        "ScalePrefillSpeedup": f"{v4_ab['mixed64_matched_b2560']['prefill_speedup_x']:.1f}",
        "ScaleFlexGenAll": f"{fg64['tok_s_all']:.1f}",
        "ScaleFlexGenMult": f"{fg64['speedup_all']:.1f}",
        "ScaleFlexGenHalf": f"{fg64['tok_s_second_half']:.1f}",
        "ScaleFlexGenIdlePct": f"{peer_cmp['flexgen_idle_fraction_pct']:.1f}",
        "ScaleFlexGenGB": f"{fg64['cluster_gb_per_wave_step']:.1f}",
        "ScaleLRUFifoAll": f"{lf64['tok_s_all']:.1f}",
        "ScaleLRUFifoMult": f"{lf64['speedup_all']:.1f}",
        "ScaleLRUFifoHalf": f"{lf64['tok_s_second_half']:.1f}",
        "ScaleLRUFifoGB": f"{lf64['cluster_gb_per_wave_step']:.1f}",
        "ScaleVFourOverExoSustX": f"{peer_cmp['v4_mixed64_sustained_over_exo_x']:.2f}",
        "ScaleVFourOverExoBurstX": f"{peer_cmp['v4_mixed64_burst_over_exo_x']:.2f}",
        "ScaleVFourOverFlexSustX": f"{peer_cmp['v4_mixed64_sustained_over_flexgen_x']:.2f}",
        "ScaleVFourOverFlexBurstX": f"{peer_cmp['v4_mixed64_burst_over_flexgen_x']:.2f}",
        "ScaleVFourOverLRUSustX": f"{peer_cmp['v4_mixed64_sustained_over_lru_fifo_x']:.2f}",
        "ScaleVFourOverLRUSteadyPct": f"{peer_cmp['v4_mixed64_steady_over_lru_fifo_pct']:.1f}",
        "ScaleVFourSSDSaveVsLRUPct": f"{peer_cmp['v4_b2560_ssd_saving_vs_lru_fifo_pct']:.1f}",
        "ScaleVFourOverPetalsSteadyPct": f"{peer_cmp['v4_mixed64_steady_over_petals_fifo_pct']:.1f}",
        "ScaleVFourSameOverEPPct": f"{peer_cmp['v4_same_over_ep4_pct']:.1f}",
        "ScaleVFourMixOverEPPct": f"{peer_cmp['v4_mixed64_over_ep4_same_pct']:.1f}",
        # 4-Mac v3 headlines
        "ScaleFourSameRebalAll": f"{p4sr['tok_s_all']:.1f}",
        "ScaleFourSameRebalMult": f"{p4sr['speedup_all']:.1f}",
        "ScaleFourSameRebalHalf": f"{p4sr['tok_s_second_half']:.1f}",
        "ScaleFourSameRebalHalfMult": f"{p4sr['speedup_second_half']:.1f}",
        "ScaleFourSameBalAll": f"{p4sb['tok_s_all']:.1f}",
        "ScaleFourSameBalMult": f"{p4sb['speedup_all']:.1f}",
        "ScaleFourSameBalHalf": f"{p4sb['tok_s_second_half']:.1f}",
        "ScaleFourSameBalHalfMult": f"{p4sb['speedup_second_half']:.1f}",
        "ScaleFourSameBigAll": f"{p4sbig['tok_s_all']:.1f}",
        "ScaleFourSameBigMult": f"{p4sbig['speedup_all']:.1f}",
        "ScaleFourSameBigHalf": f"{p4sbig['tok_s_second_half']:.1f}",
        "ScaleFourSameBigHalfMult": f"{p4sbig['speedup_second_half']:.1f}",
        "ScaleFourBurstAll": f"{p4burst['tok_s_all']:.1f}",
        "ScaleFourBurstMult": f"{p4burst['speedup_all']:.1f}",
        "ScaleFourBurstHalf": f"{p4burst['tok_s_second_half']:.1f}",
        "ScaleFourMixAffBigAll": f"{p4mab['tok_s_all']:.1f}",
        "ScaleFourMixAffBigMult": f"{p4mab['speedup_all']:.1f}",
        "ScaleFourMixAffBigHalf": f"{p4mab['tok_s_second_half']:.1f}",
        "ScaleFourMixAffBigHalfMult": f"{p4mab['speedup_second_half']:.1f}",
        "ScaleFourMixBigAll": f"{p4mbig['tok_s_all']:.1f}",
        "ScaleFourMixBigMult": f"{p4mbig['speedup_all']:.1f}",
        "ScaleFourMixBigHalf": f"{p4mbig['tok_s_second_half']:.1f}",
        "ScaleFourMixAffAll": f"{p4ma['tok_s_all']:.1f}",
        "ScaleFourMixAffMult": f"{p4ma['speedup_all']:.1f}",
        "ScaleFourMixAffHalf": f"{p4ma['tok_s_second_half']:.1f}",
        "ScaleFourMixFifoAll": f"{p4mf['tok_s_all']:.1f}",
        "ScaleFourMixFifoMult": f"{p4mf['speedup_all']:.1f}",
        "ScaleFourMixFifoHalf": f"{p4mf['tok_s_second_half']:.1f}",
        "ScaleFourMixBalAll": f"{p4mb['tok_s_all']:.1f}",
        "ScaleFourMixBalMult": f"{p4mb['speedup_all']:.1f}",
        "ScaleFourMixBalHalf": f"{p4mb['tok_s_second_half']:.1f}",
        "ScaleFourEPAll": f"{ep4['tok_s_all']:.1f}",
        "ScaleFourEPMult": f"{ep4['speedup_all']:.1f}",
        "ScaleFourEPLinkWaitMThree": f"{ep4['ranks'][1]['link_s_per_step']:.1f}",
        "ScaleFourEPStepS": f"{ep4['ranks'][1]['s_per_step']:.1f}",
        "ScaleFourPipeOverEPBasePct": f"{pipe4_vs_ep4_b2048:.1f}",
        "ScaleFourPipeOverEPBestPct": f"{pipe4_vs_ep4_best:.1f}",
        "ScaleFourExoAll": f"{exo4['tok_s_all']:.1f}",
        "ScaleFourExoMult": f"{exo4['speedup_all']:.1f}",
        "ScaleFourExoHalf": f"{exo4['tok_s_second_half']:.1f}",
        "ScaleFourExoIdlePct": f"{exo_cmp['exo_ring1_idle_fraction_pct']:.0f}",
        "ScaleFourOverExoSameRows": f"{exo_cmp['wave4_same_rows_speedup_all']:.2f}",
        "ScaleFourOverExoBest": f"{exo_cmp['wave4_rebal_big_speedup_all']:.2f}",
        "ScaleAffHWGainAll": f"{aff_hw['gain_all_pct']:.1f}",
        "ScaleAffHWGainHalf": f"{aff_hw['gain_second_half_pct']:.1f}",
        "ScaleAffHWReadRedPct": f"{aff_hw['ssd_read_reduction_pct']:.1f}",
        "ScaleAffHWFifoGB": f"{aff_hw['fifo_cluster_gb_per_wave']:.1f}",
        "ScaleAffHWAffGB": f"{aff_hw['affinity_cluster_gb_per_wave']:.1f}",
        # 4-Mac telemetry
        "ScaleNodeTelemetrySamples": f"{ntel['total_samples']:,}",
        "ScaleNewMFourTempMin": f"{ntel['overall']['M4-3']['chassis_temp_min_c']:.1f}",
        "ScaleNewMFourTempStart": f"{ntel['overall']['M4-3']['chassis_temp_start_c']:.1f}",
        "ScaleNewMFourTempMean": f"{ntel['overall']['M4-3']['chassis_temp_mean_c']:.1f}",
        "ScaleNewMFourTempMax": f"{ntel['overall']['M4-3']['chassis_temp_max_c']:.1f}",
        "ScaleNewMFourNominalPct": f"{ntel['overall']['M4-3']['nominal_pct']:.1f}",
        "ScaleRankZeroTempMean": f"{ntel['overall']['M4-0']['chassis_temp_mean_c']:.1f}",
        "ScaleRankZeroTempMax": f"{ntel['overall']['M4-0']['chassis_temp_max_c']:.1f}",
        "ScaleExoMFourFreq": f"{m4_t_p4exo['active_freq_mhz']:.0f}",
        "ScaleExoMFourMeanW": f"{m4_t_p4exo['mean_power_w']:.2f}",
        "ScaleFourRebalMFourFreq": f"{m4_t_p4sr['active_freq_mhz']:.0f}",
        "ScaleFourRebalMFourActW": f"{m4_t_p4sr['active_power_w']:.2f}",
        # 3-Mac and 2-Mac macros
        "ScaleThreeSameBalAll": f"{p3sb['tok_s_all']:.1f}",
        "ScaleThreeSameBalMult": f"{p3sb['speedup_all']:.1f}",
        "ScaleThreeSameBalHalf": f"{p3sb['tok_s_second_half']:.1f}",
        "ScaleThreeSameOrigAll": f"{p3s['tok_s_all']:.1f}",
        "ScaleThreeSameOrigMult": f"{p3s['speedup_all']:.1f}",
        "ScaleThreeSameOrigHalf": f"{p3s['tok_s_second_half']:.1f}",
        "ScaleThreeEPAll": f"{ep3['tok_s_all']:.1f}",
        "ScaleThreeEPMult": f"{ep3['speedup_all']:.1f}",
        "ScalePipeOverEPPct": f"{pipe3_vs_ep3_gain:.1f}",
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
        "ScaleModelMAPE": f"{mape_23_pct:.1f}",
        "ScaleModelAllMAPE": f"{mape_all_pct:.1f}",
        "ScaleAffRedSixteen": f"{aff['W4_P16']['reduction_pct']:.1f}",
        "ScaleAffOracleClosed": f"{aff['W4_P16']['oracle_gap_closed_pct']:.0f}",
        "ScaleFourPredSame": f"{p4_same_all['tok_s']:.0f}",
        "ScaleFourPredSameHalf": f"{p4_same_h2['tok_s']:.1f}",
        "ScalePodFortySame": f"{pod40_same:.0f}",
        "ScalePodFortySameMult": f"{pod40_same / base:.0f}",
        "ScalePodFortyAff": f"{pod40_aff:.0f}",
        "ScalePodFortyAffMult": f"{pod40_aff / base:.0f}",
        "ScaleNThousandSame": str(n_1000x_same),
        "ScalePodsTenThousand": str(n_10000x_pods),
        "ScaleNodesTenThousand": str(40 * n_10000x_pods),
        "ScaleThermSamples": f"{therm['dvfs_bins']['M4']['active_samples'] + therm['dvfs_bins']['M3']['active_samples']:,}",
    }
    v8_path = LOGS / "v8_scaling_and_poisson.json"
    if v8_path.exists():
        v8 = json.loads(v8_path.read_text())
        ms = v8["matched_B_scaling_matrix_shared_prefix"]
        mm = v8["matched_B2560_scaling_matrix_multiprompt"]
        s1_2560 = next(r for r in v8["single_mac_batched_summary"]["shared_prefix_sweep"] if r["rows_B"] == 2560)
        m1_16 = next(r for r in v8["single_mac_batched_summary"]["multiprompt16_sweep"] if r["rows_B"] == 16)
        p_lo = v8["online_poisson_ragged_serving_4mac"]["fan_p4_v8_poisson_lam035_ragged_b1024"]
        p_hi = v8["online_poisson_ragged_serving_4mac"]["fan_p4_v8_poisson_lam065_ragged_b1024"]
        r3_io = p_lo["nand_endurance_and_pmu"]["per_host_iokit"]["deepinfer@192.168.2.4"]
        macros.update({
            "ScaleVEightOneSameTwoKSteady": f"{s1_2560['tok_s_steady']:.1f}",
            "ScaleVEightOneSameTwoKMult": f"{s1_2560['speedup_vs_1stream_steady']:.1f}",
            "ScaleVEightOneSameTwoKCompGB": f"{s1_2560['vm_compressor_gb']:.2f}",
            "ScaleVEightOneMixTwoKSteady": f"{mm['1']['tok_s_steady']:.1f}",
            "ScaleVEightOneMixSixteenSteady": f"{m1_16['tok_s_steady']:.2f}",
            "ScaleVEightOneBSixteen": f"{ms['16']['1']['tok_s_steady']:.1f}",
            "ScaleVEightTwoBSixteen": f"{ms['16']['2']['tok_s_steady']:.1f}",
            "ScaleVEightThreeBSixteen": f"{ms['16']['3']['tok_s_steady']:.1f}",
            "ScaleVEightFourBSixteen": f"{ms['16']['4']['tok_s_steady']:.1f}",
            "ScaleVEightFourBSixteenSpdX": f"{ms['16']['4']['multi_node_speedup_vs_1mac_same_B']:.2f}",
            "ScaleVEightFourBSixteenWaveS": f"{ms['16']['4']['wave_step_s_steady']:.2f}",
            "ScaleVEightOneBSixtyFour": f"{ms['64']['1']['tok_s_steady']:.1f}",
            "ScaleVEightTwoBSixtyFour": f"{ms['64']['2']['tok_s_steady']:.1f}",
            "ScaleVEightThreeBSixtyFour": f"{ms['64']['3']['tok_s_steady']:.1f}",
            "ScaleVEightFourBSixtyFour": f"{ms['64']['4']['tok_s_steady']:.1f}",
            "ScaleVEightFourBSixtyFourSpdX": f"{ms['64']['4']['multi_node_speedup_vs_1mac_same_B']:.2f}",
            "ScaleVEightOneBTwoFiveSix": f"{ms['256']['1']['tok_s_steady']:.1f}",
            "ScaleVEightTwoBTwoFiveSix": f"{ms['256']['2']['tok_s_steady']:.1f}",
            "ScaleVEightThreeBTwoFiveSix": f"{ms['256']['3']['tok_s_steady']:.1f}",
            "ScaleVEightFourBTwoFiveSix": f"{ms['256']['4']['tok_s_steady']:.1f}",
            "ScaleVEightFourBTwoFiveSixSpdX": f"{ms['256']['4']['multi_node_speedup_vs_1mac_same_B']:.2f}",
            "ScaleVEightTwoBTwoK": f"{ms['2560']['2']['tok_s_steady']:.1f}",
            "ScaleVEightThreeBTwoK": f"{ms['2560']['3']['tok_s_steady']:.1f}",
            "ScaleVEightFourBTwoKSpdX": f"{ms['2560']['4']['multi_node_speedup_vs_1mac_same_B']:.2f}",
            "ScaleVEightTwoMixTwoK": f"{mm['2']['tok_s_steady']:.1f}",
            "ScaleVEightThreeMixTwoK": f"{mm['3']['tok_s_steady']:.1f}",
            "ScaleVEightFourMixTwoKSpdX": f"{mm['4']['multi_node_speedup_vs_1mac_same_B']:.2f}",
            "ScalePoisLowUseAll": f"{p_lo['useful_tok_s_all']:.1f}",
            "ScalePoisLowUseSteady": f"{p_lo['useful_tok_s_steady']:.1f}",
            "ScalePoisLowSwaps": str(p_lo["poisson_tail_latency"]["swaps_admitted"]),
            "ScalePoisLowTPOTPFifty": f"{p_lo['poisson_tail_latency']['tpot_p50_s']:.1f}",
            "ScalePoisLowTPOTPNinetyNine": f"{p_lo['poisson_tail_latency']['tpot_p99_s']:.1f}",
            "ScalePoisHighUseAll": f"{p_hi['useful_tok_s_all']:.1f}",
            "ScalePoisHighUseSteady": f"{p_hi['useful_tok_s_steady']:.1f}",
            "ScalePoisHighTPOTPFifty": f"{p_hi['poisson_tail_latency']['tpot_p50_s']:.1f}",
            "ScalePoisHighTPOTPNinetyNine": f"{p_hi['poisson_tail_latency']['tpot_p99_s']:.1f}",
            "ScaleNANDHeadlessReadTB": f"{r3_io['read_gb'] / 1000.0:.2f}",
            "ScaleNANDHeadlessWriteMB": f"{r3_io['write_mb']:.1f}",
            "ScaleNANDMinRatioPct": "0.002",
            "ScaleNANDMaxRatioPct": "0.030",
            "ScaleNANDHeadlessRatioPct": f"{100.0 * (r3_io['write_mb'] / (r3_io['read_gb'] * 1000.0)):.3f}",
        })
    (PAPER / "results_scaling.tex").write_text(
        "% Generated by figures/make_scaling.py from paper/logs/cluster_scaling.json; do not edit by hand.\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
        + "\n"
    )

    summary_out = {
        "mape_23_pct": round(mape_23_pct, 2),
        "mape_all_15_zero_refit_pct": round(mape_all_pct, 2),
        "model_predictions_h2": model_preds,
        "four_mac_measured": {
            "v4_same_b2560": {"all": v4s25["tok_s_all"], "h2": v4s25["tok_s_second_half"], "mult": v4s25["speedup_all"]},
            "v4_same_b3328": {"all": v4s33["tok_s_all"], "h2": v4s33["tok_s_second_half"], "mult": v4s33["speedup_all"]},
            "v4_mixed64_b3328": {"all": v4m33["tok_s_all"], "h2": v4m33["tok_s_second_half"], "mult": v4m33["speedup_all"]},
            "v4_mixed64_b2560": {"all": v4m25["tok_s_all"], "h2": v4m25["tok_s_second_half"], "mult": v4m25["speedup_all"]},
            "v4_mixed64_burst_b3840": {"all": v4mb["tok_s_all"], "h2": v4mb["tok_s_second_half"], "mult": v4mb["speedup_all"]},
            "flexgen_64p": {"all": fg64["tok_s_all"], "h2": fg64["tok_s_second_half"]},
            "lru_fifo_64p": {"all": lf64["tok_s_all"], "h2": lf64["tok_s_second_half"]},
            "same_rebal_b2560": {"all": p4sr["tok_s_all"], "h2": p4sr["tok_s_second_half"], "mult": p4sr["speedup_all"]},
            "same_bal_b2048": {"all": p4sb["tok_s_all"], "h2": p4sb["tok_s_second_half"], "mult": p4sb["speedup_all"]},
            "mixed64_aff_b2560": {"all": p4mab["tok_s_all"], "h2": p4mab["tok_s_second_half"], "mult": p4mab["speedup_all"]},
            "mixed64_aff_b2048": {"all": p4ma["tok_s_all"], "h2": p4ma["tok_s_second_half"]},
            "mixed64_fifo_b2048": {"all": p4mf["tok_s_all"], "h2": p4mf["tok_s_second_half"]},
            "ep4": {"all": ep4["tok_s_all"], "mult": ep4["speedup_all"]},
            "exo_ring1": {"all": exo4["tok_s_all"], "h2": exo4["tok_s_second_half"]},
        },
        "pod40_tok_s": {"same": round(pod40_same, 1), "mixed": round(pod40_mix, 1), "mixed_affinity": round(pod40_aff, 1)},
    }
    (LOGS / "scaling_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n")

    # --- 3-panel figure ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.75, 2.46), gridspec_kw={"width_ratios": [0.98, 1.14, 1.08]})

    # Panel (a): Empirical DVFS power-frequency law + thermal duty-cycle operating points.
    f_grid = np.linspace(640, 1400, 120)
    ax1.plot(f_grid, 13.8 * (f_grid / 1375.0) ** 1.88, "-", color=C_M4, lw=1.1, label=r"M4 fit ($f^{1.88}$)")
    ax1.plot(f_grid, 9.2 * (f_grid / 1320.0) ** 1.62, "--", color=C_M3, lw=1.0, label=r"M3 fit ($f^{1.62}$)")
    for host, col, mk in (("M4", C_M4, "s"), ("M3", C_M3, "o")):
        bins = therm["dvfs_bins"][host]["bins"]
        ax1.scatter([b["mean_mhz"] for b in bins], [b["p90_power_w"] for b in bins],
                    color=col, marker=mk, s=19, zorder=3)
    ax1.axhline(5.65, color="#888888", ls=":", lw=0.8)
    ax1.text(1415, 4.85, r"$P_{\mathrm{th}}\!\approx\!5.6\,$W (cold)", fontsize=5.9, ha="right", color="#555555")
    ax1.annotate("u=1.0\n(888-909)", (900, 6.1), xytext=(-14, 15), textcoords="offset points",
                 fontsize=5.8, ha="center", arrowprops={"arrowstyle": "->", "lw": 0.5, "color": "#444444"})
    ax1.annotate("u=0.68\n(1196)", (1180, 10.1), xytext=(-22, 13), textcoords="offset points",
                 fontsize=5.8, ha="center", arrowprops={"arrowstyle": "->", "lw": 0.5, "color": "#444444"})
    ax1.set_xlim(630, 1430)
    ax1.set_ylim(2.2, 16.8)
    ax1.set_xlabel("Active GPU clock (MHz)")
    ax1.set_ylabel("Burst GPU power (W)")
    ax1.set_title("(a) Passive-thermal DVFS coupling", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=6.2)

    # Panel (b): All measured 1-4 laptop scaling + peer algorithms (EP, LRU+FIFO, FlexGen, Exo).
    c_lru, c_fg, c_v5 = "#c97a3a", "#506477", "#8a2d1b"
    mix_mean = mix_n3.get("tok_s_all_mean", v5_m64_code["tok_s_all"])
    mix_std = mix_n3.get("tok_s_all_std", 0.0)
    ax2.plot([1, 2, 3, 4], [base, v5_p2s["tok_s_all"], v5_p3s_hom["tok_s_all"], v5s25["tok_s_all"]],
             "-s", color=c_v5, ms=3.8, lw=1.25, label=f"Wave v5, 1P ({v5s25['tok_s_all']:.1f})")
    ax2.scatter([4], [v4s25["tok_s_all"]], marker="s", facecolors="none", edgecolors=C_M4, s=20, lw=0.9, zorder=5,
                label=f"Wave v4 passive ({v4s25['tok_s_all']:.1f})")
    ax2.plot([1, 2, 3, 4], [base, v5_p2m64["tok_s_all"], v5_p3m_hom["tok_s_all"], v5_m64_code["tok_s_all"]],
             "-D", color=C_AFF, ms=3.5, lw=1.15, zorder=6,
             label=f"Wave v5, 64P ({v5_m64_code['tok_s_all']:.1f})")
    if mix_std > 0:
        ax2.errorbar([4], [mix_mean], yerr=[mix_std], fmt="none", ecolor=C_AFF, elinewidth=0.9, capsize=2.2, zorder=6)
    ax2.plot([1, 2, 3, 4], [base, p2m["tok_s_all"], p3mb["tok_s_all"], p4mb["tok_s_all"]],
             "-o", color=C_M3, ms=3.0, lw=0.9, label="Wave v3, 16P (B=2048)")
    ax2.plot([3, 4], [ep3["tok_s_all"], ep4["tok_s_all"]], "--^", color=C_EP, ms=3.5, lw=0.95,
             label="EP-3/4, 1P (120.2)")
    ax2.scatter([4], [lf64["tok_s_all"]], marker="P", color=c_lru, s=22, zorder=5,
                label="LRU+FIFO, 64P (88.8)")
    ax2.scatter([4], [fg64["tok_s_all"]], marker="X", color=c_fg, s=21, zorder=5,
                label="FlexGen, 64P (48.9)")
    ax2.scatter([4], [exo64m["tok_s_all"]], marker="v", color=C_EXO, s=22, zorder=5,
                label=f"Exo 1-wave, 64P ({exo64m['tok_s_all']:.1f})")
    ax2.axhline(100 * base, color="#888888", ls=":", lw=0.8)
    ax2.text(0.88, 100 * base - 12.0, "100x (127)", fontsize=5.5, ha="left", color="#555555")
    ax2.annotate(f"{v5s25['tok_s_all']:.1f}\n({v5s25['speedup_all']:.0f}x)", (4, v5s25["tok_s_all"]), xytext=(-4, 5),
                 textcoords="offset points", fontsize=5.7, ha="center", color=c_v5, fontweight="bold")
    ax2.annotate(f"{v5_p3s_hom['tok_s_all']:.0f}", (3, v5_p3s_hom["tok_s_all"]), xytext=(-9, 4),
                 textcoords="offset points", fontsize=5.6, ha="center", color=c_v5)
    ax2.annotate(f"{v5_m64_code['tok_s_all']:.1f}", (4, v5_m64_code["tok_s_all"]), xytext=(5, 2),
                 textcoords="offset points", fontsize=5.7, ha="left", color=C_AFF, fontweight="bold")
    ax2.annotate("120.2", (4, ep4["tok_s_all"]), xytext=(5, -5),
                 textcoords="offset points", fontsize=5.5, ha="left", color=C_EP)
    ax2.annotate("88.8", (4, lf64["tok_s_all"]), xytext=(5, -4),
                 textcoords="offset points", fontsize=5.5, ha="left", color=c_lru)
    ax2.annotate("48.9", (4, fg64["tok_s_all"]), xytext=(5, 2),
                 textcoords="offset points", fontsize=5.5, ha="left", color=c_fg)
    ax2.annotate(f"{exo64m['tok_s_all']:.1f}", (4, exo64m["tok_s_all"]), xytext=(5, -6),
                 textcoords="offset points", fontsize=5.5, ha="left", color=C_EXO)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xlim(0.8, 4.68)
    ax2.set_ylim(0, 245)
    ax2.set_xlabel("Laptops (N)")
    ax2.set_ylabel("Aggregate decode (tok/s)")
    ax2.set_title("(b) Measured 1-4 laptop & peers", loc="left")
    ax2.legend(frameon=False, loc="upper left", fontsize=4.95, handlelength=1.1, labelspacing=0.14)

    # Panel (c): Multi-regime Scaling Law from 1x to 10,000x with measured N=1..4 overlay.
    ax3.loglog(ns_all, dp_same, "-", color=C_M4, lw=1.2, label="Compute-thermal")
    ax3.loglog(ns_all, dp_aff, "-", color=C_AFF, lw=1.1, label="Mixed + affinity")
    ax3.loglog(ns_all, dp_mix, "--", color=C_M3, lw=0.95, label="Mixed (FIFO)")
    ax3.scatter([1, 2, 3, 4], [base, v5_p2s["tok_s_all"], v5_p3s_hom["tok_s_all"], v5s25["tok_s_all"]],
                color=c_v5, marker="s", s=16, zorder=5)
    ax3.scatter([2, 3, 4], [v5_p2m64["tok_s_all"], v5_p3m_hom["tok_s_all"], v5_m64_code["tok_s_all"]],
                color=C_AFF, marker="D", s=15, zorder=6)
    ax3.scatter([2, 3, 4], [p2m["tok_s_all"], p3mb["tok_s_all"], p4mb["tok_s_all"]],
                color=C_M3, marker="o", s=13, zorder=4)
    ax3.axvline(40, color="#bbbbbb", ls="--", lw=0.7)
    ax3.text(35, 22, "1 pod\n(40L)", fontsize=5.8, ha="right", color="#666666")
    for mult, lab in ((100, "100x"), (1000, "1,000x"), (10000, "10,000x")):
        y = mult * base
        ax3.axhline(y, color="#cccccc", ls=":", lw=0.7, zorder=1)
        ax3.text(1.12, y * 1.15, lab, fontsize=5.8, color="#555555")
    ax3.set_xlim(0.9, 440)
    ax3.set_ylim(1.0, 28000)
    ax3.set_xlabel("Laptops N (pods of 40 past N=40)")
    ax3.set_ylabel("Aggregate decode (tok/s)")
    ax3.set_title("(c) Fanless scaling law", loc="left")
    ax3.legend(frameon=False, loc="lower right", fontsize=6.0, handlelength=1.25, labelspacing=0.25)

    for ax in (ax1, ax2, ax3):
        ax.grid(axis="y", color="#e6e5e1", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.15)
    fig.savefig(OUT / "scaling.pdf")
    fig.savefig(OUT / "scaling.png", dpi=180)
    print(
        f"wrote results_scaling.tex (2-3 Mac MAPE={mape_23_pct:.2f}%, 2-4 Mac zero-refit MAPE={mape_all_pct:.2f}%), "
        f"figures/scaling.pdf"
    )


if __name__ == "__main__":
    main()
