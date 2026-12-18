"""Generate three standalone vector/600-dpi panels for the December 17-18 matched
serving, 512 MiB SSD wave-scaling, and real 524,288-token DeepSeek frontier studies.

Inputs:
  paper/logs/night18/qwen30-resident-32.jsonl
  paper/logs/night18/qwen30-llamacpp-b32.jsonl
  paper/logs/night18/qwen30-borrowed-prefix.jsonl
  paper/logs/night18/qwen30-streamed-128.jsonl
  paper/logs/night18/deepseek-real-long-frontier.jsonl
  paper/logs/dec18-five-optimizations/streamed-lookup-final.jsonl

Outputs:
  paper/figures/regime_serving.{pdf,png}
  paper/figures/regime_streamed.{pdf,png}
  paper/figures/regime_frontier.{pdf,png}

Run from the repository root:
  .venv/bin/python paper/figures/make_regimes.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
NIGHT = PAPER / "logs" / "night18"
FIVE = PAPER / "logs" / "dec18-five-optimizations"
OUT = PAPER / "figures"
GIB = 2**30

PALETTE = {
    "blue": "#649CD8",
    "blue_light": "#BFD8EF",
    "blue_text": "#527FD4",
    "pink": "#FF85A1",
    "pink_light": "#FFDAE2",
    "pink_text": "#F1667E",
    "base_gray": "#A5A5A5",
    "spine": "#595959",
    "grid": "#D3D3D3",
    "hatch_edge": "#464646",
}

_TIMES = "Times New Roman"
PANEL_SIZE = (4.15, 3.55)  # Printed at 0.32\textwidth (1.76 in) -> ~6.8 pt bold Times ticks.


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [_TIMES, "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "font.weight": "bold",
        "font.size": 15.5,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.labelsize": 17.5,
        "xtick.labelsize": 15.0,
        "ytick.labelsize": 15.0,
        "legend.fontsize": 13.0,
        "mathtext.fontset": "custom",
        "mathtext.rm": _TIMES + ":bold",
        "mathtext.it": _TIMES + ":italic:bold",
        "mathtext.bf": _TIMES + ":bold",
        "axes.linewidth": 2.1,
        "axes.edgecolor": PALETTE["spine"],
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 1.15,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.color": PALETTE["spine"],
        "ytick.color": PALETTE["spine"],
        "xtick.labelcolor": "black",
        "ytick.labelcolor": "black",
        "xtick.major.size": 5.5,
        "ytick.major.size": 5.5,
        "xtick.major.width": 1.9,
        "ytick.major.width": 1.9,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "lines.linewidth": 2.6,
        "lines.markersize": 8.5,
        "hatch.linewidth": 1.0,
        "legend.frameon": True,
        "legend.fancybox": True,
        "legend.edgecolor": PALETTE["spine"],
        "legend.framealpha": 0.88,
        "legend.borderpad": 0.36,
        "legend.handlelength": 1.7,
        "figure.facecolor": "white",
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    assert _TIMES in {f.name for f in font_manager.fontManager.ttflist}, "Times New Roman missing"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save_panel(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", format="pdf")
    fig.savefig(OUT / f"{stem}.png", format="png", dpi=600)
    plt.close(fig)


def style_legend(ax, **kwargs):
    leg = ax.legend(prop={"weight": "bold", "size": mpl.rcParams["legend.fontsize"]}, **kwargs)
    leg.get_frame().set_linewidth(1.4)
    return leg


def panel_serving() -> None:
    """Panel (a): Matched single-M4 Qwen3-30B-A3B serving latency across four tasks."""
    http = {r["sample"]: r for r in read_jsonl(NIGHT / "qwen30-llamacpp-b32.jsonl")}
    http_base = http["local-h2h-native-b32-q4_0-256-0"]["completed_s"]
    http_ours = http["local-h2h-qwen-b32-http-1"]["complete_s"]

    res = {r["run"]: r for r in read_jsonl(NIGHT / "qwen30-resident-32.jsonl") if "run" in r}
    res_base = res["qwen-wide-mlx-lm-32"]["seconds"]
    res_ours = res["qwen-product32r-fixed-32"]["seconds"]
    assert round(32 * 127 / (res_ours - res["qwen-product32r-fixed-32"]["first_all_s"]), 2) == 143.86
    assert round(32 * 127 / (res_base - res["qwen-wide-mlx-lm-32"]["first_all_s"]), 2) == 130.07

    lookup_rows = [r for r in read_jsonl(FIVE / "streamed-lookup-final.jsonl") if "arm" in r]
    copy_base = float(np.mean([r["decode_s"] for r in lookup_rows if r["case"] == "copy" and r["arm"] == "plain"]))
    copy_ours = float(np.mean([r["decode_s"] for r in lookup_rows if r["case"] == "copy" and r["arm"] == "lookup"]))
    assert round(copy_base / copy_ours, 2) == 5.24

    docs = read_jsonl(NIGHT / "qwen30-borrowed-prefix.jsonl")
    doc_base = next(r["complete_s"] for r in docs if r.get("mode") == "mlx-single" and r.get("kv_bits") == 8)
    doc_ours = next(r["complete_s"] for r in docs if r.get("arm") == "qwen-borrowed-final-da25")

    labels = ["HTTP\n(32)", "Resident\n(32)", "Copy\n(SSD)", "25.8K\nDoc."]
    baselines = [http_base, res_base, copy_base, doc_base]
    ours = [http_ours, res_ours, copy_ours, doc_ours]

    xs = np.arange(len(labels)) * 1.08
    w = 0.37
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    b1 = ax.bar(
        xs - w / 2 - 0.02,
        baselines,
        w,
        color=PALETTE["blue_light"],
        hatch="///",
        edgecolor=PALETTE["hatch_edge"],
        linewidth=1.0,
        label="Baseline",
    )
    b2 = ax.bar(
        xs + w / 2 + 0.02,
        ours,
        w,
        color=PALETTE["blue"],
        edgecolor=PALETTE["blue"],
        linewidth=0.6,
        label="DeepInfer-Mac",
    )
    for is_ours, bars in ((False, b1), (True, b2)):
        for bar in bars:
            h = bar.get_height()
            dx = 2.0 if (is_ours and h > 25) else 0.0
            ax.annotate(
                f"{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(dx, 3.0),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11.5,
                fontweight="bold",
            )

    ax.set_xlim(xs[0] - 0.62, xs[-1] + 0.62)
    ax.set_ylim(0, 56)
    ax.set_yticks([0, 14, 28, 42, 56])
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=13.0)
    ax.set_xlabel("Matched M4 Workload")
    ax.set_ylabel("Elapsed Time (s)")
    style_legend(ax, loc="upper right")
    save_panel(fig, "regime_serving")


def panel_streamed() -> None:
    """Panel (b): Dual-axis 512 MiB SSD wave width vs. expert reads and burst latency."""
    rows = {r["sample"]: r for r in read_jsonl(NIGHT / "qwen30-streamed-128.jsonl")}
    selected = [rows["short8"], rows["short16"], rows["short64"], rows["qwen-group-main128"]]
    assert all(len(r["results"]) == 128 and sum(v["correct"] for v in r["results"]) == 125 for r in selected)

    widths = ["8", "16", "64", "128"]
    times_s = [r["seconds"] for r in selected]
    reads_gb = [r["bytes"] / 1e9 for r in selected]

    xs = np.arange(len(widths))
    fig, ax = plt.subplots(figsize=(3.82, 3.55))
    ax2 = ax.twinx()

    bar_colors = [PALETTE["blue_light"], PALETTE["blue_light"], PALETTE["blue_light"], PALETTE["blue"]]
    b_reads = ax2.bar(xs, reads_gb, width=0.46, color=bar_colors, label="SSD Reads (GB)")
    line = ax.plot(
        xs,
        times_s,
        "-o",
        color=PALETTE["pink"],
        markerfacecolor=PALETTE["pink"],
        markeredgecolor="white",
        markeredgewidth=1.2,
        label="Burst Time (s)",
    )

    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax2.grid(False)

    # Proportional 4-interval limits so both y-axes align on the dashed horizontal grid.
    ax.set_ylim(0, 200)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax2.set_ylim(0, 500)
    ax2.set_yticks([0, 125, 250, 375, 500])

    offsets = [(2, 7), (15, 5), (10, 6), (0, 7)]
    for (dx, dy), x, t in zip(offsets, xs, times_s):
        ax.annotate(
            f"{t:.1f}s",
            (x, t),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=PALETTE["pink_text"],
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(widths)
    ax.set_xlabel("Streamed Wave Width (rows)")
    ax.set_ylabel("Completion Time (s)", color=PALETTE["pink_text"])
    ax.tick_params(axis="y", labelcolor=PALETTE["pink_text"], color=PALETTE["spine"])
    ax2.set_ylabel("Expert Reads (GB)", color=PALETTE["blue_text"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["blue_text"], color=PALETTE["spine"])

    style_legend(ax, loc="upper right", handles=[line[0], b_reads], labels=["Burst Time (s)", "SSD Reads (GB)"])
    save_panel(fig, "regime_streamed")


def panel_frontier() -> None:
    """Panel (c): Real 338 GiB DeepSeek-V4.1-Flash 524,288-token bounded-replay Metal footprint."""
    records = read_jsonl(NIGHT / "deepseek-real-long-frontier.jsonl")
    chunks = [r for r in records if r["stage"] == "chunk"]
    appends = [r for r in records if r["stage"] == "append"]
    assert len(chunks) == 128 and chunks[-1]["context"] == 524288

    # Group appends by context and verify exactness at 524,288 tokens.
    append_by_ctx: dict[int, float] = {}
    for r in appends:
        ctx = int(r["context"])
        peak = r["peak_mlx_bytes"] / GIB
        append_by_ctx[ctx] = max(append_by_ctx.get(ctx, 0.0), peak)
        if ctx == 524288:
            assert r["max_logit_delta"] == 0 and all(layer["mismatch"] == 0 for layer in r["layers"])
    assert round(max(append_by_ctx.values()), 2) == 16.52

    xs_k = np.array([r["context"] / 1024.0 for r in chunks])
    ys_gib = np.array([r["peak_mlx_bytes"] / GIB for r in chunks])

    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    ax.axhline(24.0, ls="--", lw=1.9, color=PALETTE["spine"], label="24 GiB RAM Limit")

    # Raw chunk curve under trailing 5-chunk rolling mean starting at x[0].
    ax.plot(xs_k, ys_gib, color=PALETTE["blue"], lw=1.0, alpha=0.22)
    w = 5
    cs = np.cumsum(np.insert(ys_gib, 0, 0.0))
    sm = np.concatenate([cs[1:w] / np.arange(1, w), (cs[w:] - cs[:-w]) / w])
    ax.plot(xs_k, sm, color=PALETTE["blue"], lw=2.6, label="4K Replay Chunks")

    app_x = np.array([ctx / 1024.0 for ctx in sorted(append_by_ctx)])
    app_y = np.array([append_by_ctx[ctx] for ctx in sorted(append_by_ctx)])
    ax.plot(
        app_x,
        app_y,
        "s",
        color=PALETTE["pink"],
        markersize=8.5,
        markeredgecolor="white",
        markeredgewidth=1.1,
        label="Exact 256-Tok Append",
    )
    ax.annotate(
        "16.52 GiB (524K)",
        (app_x[-1], app_y[-1]),
        xytext=(-4, 9),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["pink_text"],
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
    )

    ax.set_xlim(0, 545)
    ax.set_xticks([0, 128, 256, 384, 512])
    ax.set_ylim(0, 26.5)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Context Length (K tokens)")
    ax.set_ylabel("Peak Metal Memory (GiB)")
    style_legend(ax, loc="lower right")
    save_panel(fig, "regime_frontier")


def main() -> None:
    apply_style()
    panel_serving()
    panel_streamed()
    panel_frontier()
    print("Generated paper/figures/regime_{serving,streamed,frontier}.{pdf,png}")


if __name__ == "__main__":
    main()
