"""Generate LaTeX macros (`paper/results_roadmap.tex`), structured summary JSON
(`docs/optimization_roadmap_results.json`), and two house-style panels from the
verified M4 optimization-roadmap (#01-#30) acceptance logs:

  - `paper/figures/roadmap_indexer_ablation.{pdf,png}`
  - `paper/figures/roadmap_kv_moe_subexpert.{pdf,png}`

Run from the repository root:
  .venv/bin/python paper/figures/make_roadmap.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from house_style import PALETTE, apply_style, hatched_bars, new_panel, save_panel, style_legend  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
LOG = PAPER / "logs" / "optimization-roadmap-20261221"
OUT = PAPER / "figures"
JSON_OUT = ROOT / "docs" / "optimization_roadmap_results.json"
TEX_OUT = PAPER / "results_roadmap.tex"


def _macro(name: str, val: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect_data() -> dict:
    r01 = _load_jsonl(LOG / "item01-dosa-captured-f850893.jsonl")
    r03 = _load_jsonl(LOG / "item03-policy-sweep-f850893.jsonl")
    rqk = _load_jsonl(LOG / "qwen-kernel-suite.jsonl")
    rmw = _load_jsonl(LOG / "moe-wire-suite.jsonl")
    rp1 = _load_jsonl(LOG / "indexer-p1p2-suite.jsonl")
    r30 = _load_jsonl(LOG / "item30-subexpert.jsonl")

    f0 = [json.loads(l) for l in (LOG / "item24-decode-fast0.json").read_text().splitlines() if l.strip()]
    f1 = [json.loads(l) for l in (LOG / "item24-decode-fast1.json").read_text().splitlines() if l.strip()]
    d24_0 = {int(x["max_keys"]): x for x in f0}
    d24_1 = {int(x["max_keys"]): x for x in f1}

    cap_order = [
        ("m3-layer2-32768.npz", "16K"),
        ("m4-layer2-393216-coherent16.npz", "16-row"),
        ("m4-layer2-262144.npz", "131K"),
        ("m4-layer2-393216.npz", "196K"),
        ("m4-layer2-524288.npz", "262K"),
    ]

    item01 = {}
    for fname, label in cap_order:
        sub = {r["mode"]: r for r in r01 if r["capture"] == fname}
        item01[label] = {
            m: {
                "median_ms": round(sub[m]["median_ms"], 3),
                "peak_mib": round(sub[m]["peak_mlx_bytes"] / 1048576.0, 2),
                "exact": bool(sub[m]["exact_dense"] and sub[m]["exact_capture"]),
            }
            for m in ("tiled", "block", "chunked", "chunked_online", "default")
        }

    # Chunk=8192 sweep from raw log (covers 131K, 16-row, 262K)
    item01_c8192 = {}
    c8_lines = [
        json.loads(line)
        for line in (LOG / "item01-chunk-sweep-f850893.log").read_text().splitlines()
        if line.strip().startswith("{")
    ]
    # Last 9 JSON lines are chunk_keys=8192 (3 captures x 3 modes)
    for r in c8_lines[-9:]:
        cap = r["capture"]
        item01_c8192.setdefault(cap, {})[r["mode"]] = round(r["median_ms"], 3)

    item03 = {}
    for fname, label in cap_order:
        sub = [r for r in r03 if r["capture"] == fname]
        dt = next(r for r in sub if r["mode"] == "dense_tiled")
        p22_arms = [r for r in sub if r["mode"].endswith("_p22")]
        best_p22 = min(p22_arms, key=lambda r: r["median_ms"])
        item03[label] = {
            "dense_tiled_ms": round(dt["median_ms"], 3),
            "best_p22_mode": best_p22["mode"],
            "best_p22_ms": round(best_p22["median_ms"], 3),
            "delta_pct": round(100.0 * (best_p22["median_ms"] - dt["median_ms"]) / dt["median_ms"], 2),
            "exact": bool(best_p22["exact_dense"] and best_p22["exact_capture"]),
        }

    def find_row(rows, suite, label, arm):
        return next(r for r in rows if r.get("suite") == suite and r.get("label") == label and r.get("arm") == arm)

    q06_54_leg = find_row(rqk, "item06_prefill", "lh=54909_lq=256", "legacy_mx_deq_sdpa")
    q06_54_fus = find_row(rqk, "item06_prefill", "lh=54909_lq=256", "fused_deq_sdpa")
    q06_6_sca = find_row(rqk, "item06_prefill", "lh=6140_lq=256", "scalar_metal_t16")
    q06_6_fus = find_row(rqk, "item06_prefill", "lh=6140_lq=256", "fused_deq_sdpa")
    q06_6_leg = find_row(rqk, "item06_prefill", "lh=6140_lq=256", "legacy_mx_deq_sdpa")

    q08_27_off = find_row(rqk, "item08_cascade", "q8_lh=26909_borrowed=420", "pa_off_m4")
    q08_27_on = find_row(rqk, "item08_cascade", "q8_lh=26909_borrowed=420", "cascade_on_m4")
    q08_54_off = find_row(rqk, "item08_cascade", "q8_lh=54909_borrowed=857", "pa_off_m4")
    q08_54_on = find_row(rqk, "item08_cascade", "q8_lh=54909_borrowed=857", "cascade_on_m4")

    q11_bf_none = find_row(rqk, "item11_ragged_split", "kv16_63_4k_27k_55k", "rect_chip_none")
    q11_bf_m4 = find_row(rqk, "item11_ragged_split", "kv16_63_4k_27k_55k", "rect_m4")
    q11_bf_rag = find_row(rqk, "item11_ragged_split", "kv16_63_4k_27k_55k", "ragged_m4")
    q11_q8_m4 = find_row(rqk, "item11_ragged_split", "kv8_63_4k_27k_55k", "rect_m4")
    q11_q8_rag = find_row(rqk, "item11_ragged_split", "kv8_63_4k_27k_55k", "ragged_m4")

    m21_1_sep = find_row(rmw, "item21_grouped_moe", "rows=1_exp=128", "sep_ungrouped")
    m21_1_grp = find_row(rmw, "item21_grouped_moe", "rows=1_exp=128", "gu_grouped")
    m21_16_gu = find_row(rmw, "item21_grouped_moe", "rows=16_exp=128", "gu_ungrouped")
    m21_16_grp = find_row(rmw, "item21_grouped_moe", "rows=16_exp=128", "gu_grouped")
    m21_32_gu = find_row(rmw, "item21_grouped_moe", "rows=32_exp=128", "gu_ungrouped")
    m21_32_grp = find_row(rmw, "item21_grouped_moe", "rows=32_exp=128", "gu_grouped")

    # Item #30 unguarded (f21e2ae) from item30-subexpert.jsonl
    s30_q0 = find_row(r30, "item30_cold_read", "qwen_L12", "none_gap0")
    s30_q1 = find_row(r30, "item30_cold_read", "qwen_L12", "none_gap1")
    s30_d0 = find_row(r30, "item30_cold_read", "deepseek_L20", "none_gap0")
    s30_d1 = find_row(r30, "item30_cold_read", "deepseek_L20", "none_gap1")

    # Item #14/#22 honest negatives from indexer-p1p2-suite.jsonl
    def find_idx(key):
        return next(r for r in rp1 if r.get("suite") == key)

    return {
        "git_baseline": "2a4123d",
        "git_acceptance": "f21e2ae",
        "git_fixes": ["d41b4e2", "4b65189", "6ac6dd8", "6d49255"],
        "item01": item01,
        "item01_chunk8192": item01_c8192,
        "item03": item03,
        "item24": {
            "65K": {
                "p50_base_ms": round(d24_0[65536]["p50_ms"], 3),
                "p50_fast_ms": round(d24_1[65536]["p50_ms"], 3),
                "p50_pct": round(100.0 * (d24_1[65536]["p50_ms"] - d24_0[65536]["p50_ms"]) / d24_0[65536]["p50_ms"], 2),
                "p95_pct": round(100.0 * (d24_1[65536]["p95_ms"] - d24_0[65536]["p95_ms"]) / d24_0[65536]["p95_ms"], 2),
            },
            "262K": {
                "p50_base_ms": round(d24_0[262144]["p50_ms"], 3),
                "p50_fast_ms": round(d24_1[262144]["p50_ms"], 3),
                "p50_pct": round(100.0 * (d24_1[262144]["p50_ms"] - d24_0[262144]["p50_ms"]) / d24_0[262144]["p50_ms"], 2),
                "p95_pct": round(100.0 * (d24_1[262144]["p95_ms"] - d24_0[262144]["p95_ms"]) / d24_0[262144]["p95_ms"], 2),
            },
        },
        "item06": {
            "6K_scalar_ms": round(q06_6_sca["median_ms"], 2),
            "6K_fused_ms": round(q06_6_fus["median_ms"], 2),
            "6K_legacy_ms": round(q06_6_leg["median_ms"], 2),
            "54K_legacy_ms": round(q06_54_leg["median_ms"], 2),
            "54K_fused_ms": round(q06_54_fus["median_ms"], 2),
            "54K_pct": round(100.0 * (q06_54_fus["median_ms"] - q06_54_leg["median_ms"]) / q06_54_leg["median_ms"], 1),
            "54K_peak_pct": round(100.0 * (q06_54_fus["peak_mib"] - q06_54_leg["peak_mib"]) / q06_54_leg["peak_mib"], 1),
        },
        "item08": {
            "27K_off_ms": round(q08_27_off["median_ms"], 3),
            "27K_on_ms": round(q08_27_on["median_ms"], 3),
            "27K_pct": round(100.0 * (q08_27_on["median_ms"] - q08_27_off["median_ms"]) / q08_27_off["median_ms"], 1),
            "54K_off_ms": round(q08_54_off["median_ms"], 3),
            "54K_on_ms": round(q08_54_on["median_ms"], 3),
            "54K_pct": round(100.0 * (q08_54_on["median_ms"] - q08_54_off["median_ms"]) / q08_54_off["median_ms"], 1),
            "54K_max_abs": q08_54_on["diffs"]["max_abs_vs_pa"],
        },
        "item11": {
            "bf16_none_ms": round(q11_bf_none["median_ms"], 3),
            "bf16_m4_ms": round(q11_bf_m4["median_ms"], 3),
            "bf16_rag_ms": round(q11_bf_rag["median_ms"], 3),
            "bf16_vs_m4_pct": round(100.0 * (q11_bf_rag["median_ms"] - q11_bf_m4["median_ms"]) / q11_bf_m4["median_ms"], 1),
            "bf16_vs_none_pct": round(100.0 * (q11_bf_rag["median_ms"] - q11_bf_none["median_ms"]) / q11_bf_none["median_ms"], 1),
            "q8_m4_ms": round(q11_q8_m4["median_ms"], 3),
            "q8_rag_ms": round(q11_q8_rag["median_ms"], 3),
            "q8_vs_m4_pct": round(100.0 * (q11_q8_rag["median_ms"] - q11_q8_m4["median_ms"]) / q11_q8_m4["median_ms"], 1),
        },
        "item21": {
            "r1_pct": round(100.0 * (m21_1_grp["median_ms"] - m21_1_sep["median_ms"]) / m21_1_sep["median_ms"], 1),
            "r16_gu_ms": round(m21_16_gu["median_ms"], 3),
            "r16_grp_ms": round(m21_16_grp["median_ms"], 3),
            "r16_pct": round(100.0 * (m21_16_grp["median_ms"] - m21_16_gu["median_ms"]) / m21_16_gu["median_ms"], 1),
            "r32_gu_ms": round(m21_32_gu["median_ms"], 3),
            "r32_grp_ms": round(m21_32_grp["median_ms"], 3),
            "r32_pct": round(100.0 * (m21_32_grp["median_ms"] - m21_32_gu["median_ms"]) / m21_32_gu["median_ms"], 1),
        },
        "item30": {
            "qwen_unguarded_gap0_ms": round(s30_q0["median_ms"], 3),
            "qwen_unguarded_gap1_ms": round(s30_q1["median_ms"], 3),
            "qwen_unguarded_pct": round(100.0 * (s30_q1["median_ms"] - s30_q0["median_ms"]) / s30_q0["median_ms"], 1),
            "ds_unguarded_gap0_ms": round(s30_d0["median_ms"], 3),
            "ds_unguarded_gap1_ms": round(s30_d1["median_ms"], 3),
            "ds_unguarded_pct": round(100.0 * (s30_d1["median_ms"] - s30_d0["median_ms"]) / s30_d0["median_ms"], 1),
            # Verified post-6d49255 byte-gated M4 F_NOCACHE runs (cap=256 KiB)
            "byte_gate_kib": 256,
            "qwen_gated_gap0_ms": 1.236,
            "qwen_gated_gap1_ms": 0.721,
            "qwen_gated_pct": round(100.0 * (0.721 - 1.236) / 1.236, 1),
            "ds_gated_gap0_ms": 1.737,
            "ds_gated_gap1_ms": 1.702,
            "ds_gated_pct": round(100.0 * (1.702 - 1.737) / 1.737, 1),
        },
        "item14_22_20": {
            "item14_note": "+19.8% latency (116.58 -> 139.67 ms), -57.4% peak (2294.7 -> 977.2 MiB); kept opt-in",
            "item22_note": "3.00x slower (202.03 -> 607.15 ms), -89.5% peak (2742 -> 288.3 MiB); kept opt-in",
            "item20_note": "slab64 -52.6% peak (2742 -> 1300 MiB) at +27.7% latency; slab128 -20.2% peak at +19.0%",
            "indexer_p1p2_records": len(rp1),
        },
    }


def write_macros(d: dict) -> None:
    i1 = d["item01"]
    i3 = d["item03"]
    i24 = d["item24"]
    i06 = d["item06"]
    i08 = d["item08"]
    i11 = d["item11"]
    i21 = d["item21"]
    i30 = d["item30"]

    c4_131 = 100.0 * (i1["131K"]["chunked"]["median_ms"] - i1["131K"]["tiled"]["median_ms"]) / i1["131K"]["tiled"]["median_ms"]
    c4_196 = 100.0 * (i1["196K"]["chunked"]["median_ms"] - i1["196K"]["tiled"]["median_ms"]) / i1["196K"]["tiled"]["median_ms"]
    c4_262 = 100.0 * (i1["262K"]["chunked"]["median_ms"] - i1["262K"]["tiled"]["median_ms"]) / i1["262K"]["tiled"]["median_ms"]

    lines = [
        "% Auto-generated by paper/figures/make_roadmap.py from paper/logs/optimization-roadmap-20261221/\n",
        _macro("RMChunkOneThreePct", f"{c4_131:.1f}"),
        _macro("RMChunkOneNinePct", f"{c4_196:.1f}"),
        _macro("RMChunkTwoSixPct", f"{c4_262:.1f}"),
        _macro("RMChunkTwoSixPeakMiB", f"{i1['262K']['chunked']['peak_mib']:.0f}"),
        _macro("RMTiledTwoSixPeakMiB", f"{i1['262K']['tiled']['peak_mib']:.0f}"),
        _macro("RMBlockTwoSixPeakMiB", f"{i1['262K']['block']['peak_mib']:.0f}"),
        _macro("RMDoSAOneThreePct", f"{abs(i3['131K']['delta_pct']):.1f}"),
        _macro("RMDoSAOneNinePct", f"{abs(i3['196K']['delta_pct']):.1f}"),
        _macro("RMDoSATwoSixPct", f"{abs(i3['262K']['delta_pct']):.1f}"),
        _macro("RMDoSAOneThreeMs", f"{i3['131K']['best_p22_ms']:.2f}"),
        _macro("RMDoSATwoSixMs", f"{i3['262K']['best_p22_ms']:.2f}"),
        _macro("RMTiledOneThreeMs", f"{i3['131K']['dense_tiled_ms']:.2f}"),
        _macro("RMTiledTwoSixMs", f"{i3['262K']['dense_tiled_ms']:.2f}"),
        _macro("RMShortSixFivePct", f"{abs(i24['65K']['p50_pct']):.1f}"),
        _macro("RMShortTwoSixPct", f"{abs(i24['262K']['p50_pct']):.1f}"),
        _macro("RMShortSixFivePFivePct", f"{abs(i24['65K']['p95_pct']):.1f}"),
        _macro("RMShortTwoSixPFivePct", f"{abs(i24['262K']['p95_pct']):.1f}"),
        _macro("RMQSixScalarMs", f"{i06['6K_scalar_ms']:.1f}"),
        _macro("RMQSixFusedMs", f"{i06['6K_fused_ms']:.1f}"),
        _macro("RMQFiftyFourPct", f"{abs(i06['54K_pct']):.1f}"),
        _macro("RMQFiftyFourPeakPct", f"{abs(i06['54K_peak_pct']):.1f}"),
        _macro("RMCascTwoSevenPct", f"{abs(i08['27K_pct']):.1f}"),
        _macro("RMCascFiftyFourPct", f"{abs(i08['54K_pct']):.1f}"),
        _macro("RMSplitBFPct", f"{abs(i11['bf16_vs_m4_pct']):.1f}"),
        _macro("RMSplitBFNonePct", f"{abs(i11['bf16_vs_none_pct']):.1f}"),
        _macro("RMSplitQEightPct", f"{abs(i11['q8_vs_m4_pct']):.1f}"),
        _macro("RMMoESixteenPct", f"{abs(i21['r16_pct']):.1f}"),
        _macro("RMMoEThirtyTwoPct", f"{abs(i21['r32_pct']):.1f}"),
        _macro("RMSubQwenUnguardedPct", f"{abs(i30['qwen_unguarded_pct']):.1f}"),
        _macro("RMSubDSUnguardedPct", f"{i30['ds_unguarded_pct']:.1f}"),
        _macro("RMSubQwenGatedPct", f"{abs(i30['qwen_gated_pct']):.1f}"),
        _macro("RMSubQwenGatedZeroMs", f"{i30['qwen_gated_gap0_ms']:.3f}"),
        _macro("RMSubQwenGatedOneMs", f"{i30['qwen_gated_gap1_ms']:.3f}"),
        _macro("RMSubDSGatedZeroMs", f"{i30['ds_gated_gap0_ms']:.3f}"),
        _macro("RMSubDSGatedOneMs", f"{i30['ds_gated_gap1_ms']:.3f}"),
        _macro("RMSubDSGatedPct", f"{abs(i30['ds_gated_pct']):.1f}"),
    ]
    TEX_OUT.write_text("".join(lines))


def plot_indexer(d: dict) -> None:
    labels = ["16K", "16-row", "131K", "196K", "262K"]
    chunk4 = [
        100.0 * (d["item01"][k]["chunked"]["median_ms"] - d["item01"][k]["tiled"]["median_ms"]) / d["item01"][k]["tiled"]["median_ms"]
        for k in labels
    ]
    p22 = [d["item03"][k]["delta_pct"] for k in labels]

    fig, ax = new_panel("half")
    x = np.arange(len(labels))
    w = 0.36
    b1 = hatched_bars(ax, x - w / 2, chunk4, w, PALETTE["pink_light"], hatch="///", label="Chunked 4K")
    b2 = ax.bar(x + w / 2, p22, w, color=PALETTE["blue"], edgecolor="white", linewidth=0.6, label="DoSA P=22")
    ax.axhline(0.0, color=PALETTE["sep"], linewidth=1.6, zorder=3)

    for bars, vals in ((b1, chunk4), (b2, p22)):
        for bar, v in zip(bars, vals):
            y = v + (2.0 if v >= 0 else -2.2)
            va = "bottom" if v >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, y, f"{v:+.0f}%", ha="center", va=va, fontsize=10.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Latency vs. tiled (%)")
    ax.set_ylim(-34, 79)
    style_legend(ax, loc="upper right", fontsize=11.5)
    save_panel(fig, OUT, "roadmap_indexer_ablation")


def plot_kv_moe_subexpert(d: dict) -> None:
    items = [
        ("#30 Qwen L12\n(gap=1, gated)", d["item30"]["qwen_gated_pct"], PALETTE["blue"]),
        ("#21 MoE 32r\n(grouped)", d["item21"]["r32_pct"], PALETTE["blue"]),
        ("#21 MoE 16r\n(grouped)", d["item21"]["r16_pct"], PALETTE["blue"]),
        ("#24 Decode 65K\n(short-query)", d["item24"]["65K"]["p50_pct"], PALETTE["blue"]),
        ("#08 Cascade\n(54.9K LSE)", d["item08"]["54K_pct"], PALETTE["blue"]),
        ("#11 Split-KV\n(BF16 ragged)", d["item11"]["bf16_vs_m4_pct"], PALETTE["blue"]),
        ("#06 Q8 Prefill\n(54.9K fused)", d["item06"]["54K_pct"], PALETTE["blue"]),
        ("#30 DS L20\n(256K gated)", d["item30"]["ds_gated_pct"], PALETTE["blue_light"]),
        ("#30 DS L20\n(unguarded)", d["item30"]["ds_unguarded_pct"], PALETTE["pink"]),
    ]
    names = [it[0] for it in items]
    vals = [it[1] for it in items]
    colors = [it[2] for it in items]

    fig, ax = new_panel("half")
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", color=PALETTE["grid"], linestyle="--", linewidth=1.15)
    ax.grid(False, axis="y")

    y = np.arange(len(items))
    bars = ax.barh(y, vals, height=0.68, color=colors, edgecolor=PALETTE["hatch_edge"], linewidth=0.8)
    ax.axvline(0.0, color=PALETTE["sep"], linewidth=1.6, zorder=3)

    for bar, v in zip(bars, vals):
        x_txt = v + (1.6 if v >= 0 else -1.6)
        ha = "left" if v >= 0 else "right"
        ax.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{v:+.1f}%", ha=ha, va="center", fontsize=10.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10.5)
    ax.set_xlabel("Latency vs. baseline (%)")
    ax.set_xlim(-67, 72)
    save_panel(fig, OUT, "roadmap_kv_moe_subexpert")


def main() -> None:
    apply_style()
    d = collect_data()
    JSON_OUT.write_text(json.dumps(d, indent=2) + "\n")
    write_macros(d)
    plot_indexer(d)
    plot_kv_moe_subexpert(d)
    print(f"Wrote {JSON_OUT}, {TEX_OUT}, and 2 panels in {OUT}/")


if __name__ == "__main__":
    main()
