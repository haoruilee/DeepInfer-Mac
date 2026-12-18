"""Shared matplotlib house style for all paper data plots (distilled from humanize-ml-paper).

Conventions:
  - One standalone vector PDF + 600-dpi PNG per panel; panels are composed in LaTeX.
  - Bold Times New Roman everywhere (pdf.fonttype = 42), scaled to print ~6.8-7.2 pt ticks.
  - Four-sided #595959 box with matching #595959 inward ticks and dashed y-only #D3D3D3 grid.
  - Clean two-hue palette: saturated blue #649CD8 (ours / main), pale blue tint #BFD8EF (baseline / w/o),
    saturated pink #FF85A1 / pale pink #FFDAE2 (second metric family / DoSA / thermal / memory),
    ordered khaki sweep #DCD4BE -> #BAAE8B -> #8C8064, and neutral gray #A5A5A5 / #595959.
  - No titles inside matplotlib axes; LaTeX subcaptions carry panel titles.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = {
    "blue": "#649CD8",
    "blue_dark": "#2F66A9",
    "blue_light": "#BFD8EF",
    "blue_text": "#527FD4",
    "pink": "#FF85A1",
    "pink_dark": "#D94F70",
    "pink_light": "#FFDAE2",
    "pink_text": "#F1667E",
    "teal": "#67AB9F",
    "base_gray": "#A5A5A5",
    "dark_gray": "#595959",
    "light_gray": "#D6D6D6",
    "spine": "#595959",
    "grid": "#D3D3D3",
    "sep": "#696969",
    "hatch_edge": "#464646",
    "sweep": ["#DCD4BE", "#BAAE8B", "#8C8064"],
}

_TIMES = "Times New Roman"

# Source figure sizes calibrated so printed tick labels land at ~6.8-7.2 pt:
#   third  -> printed at ~0.31-0.33\textwidth (~1.75 in) in 3-column rows
#   third_dual -> printed at ~0.35\textwidth (~1.92 in) when right y-axis is present
#   half   -> printed at ~0.48\textwidth (~2.64 in) in 2-column rows or 2x2 grids
#   half_dual -> printed at ~0.48\textwidth (~2.64 in) when right y-axis is present
#   single -> printed at ~0.64\textwidth (~3.52 in) for single centered plots
SIZES = {
    "third": (4.15, 3.55),
    "third_dual": (3.82, 3.55),
    "half": (5.60, 3.95),
    "half_dual": (5.25, 3.95),
    "single": (6.80, 3.75),
}


def apply_style(scale: float = 1.0) -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [_TIMES, "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "font.weight": "bold",
        "font.size": 15.5 * scale,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.labelsize": 17.5 * scale,
        "xtick.labelsize": 15.0 * scale,
        "ytick.labelsize": 15.0 * scale,
        "legend.fontsize": 12.8 * scale,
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
        "lines.markersize": 8.2,
        "hatch.linewidth": 1.0,
        "legend.frameon": True,
        "legend.fancybox": True,
        "legend.edgecolor": PALETTE["spine"],
        "legend.framealpha": 0.90,
        "legend.borderpad": 0.34,
        "legend.handlelength": 1.7,
        "figure.facecolor": "white",
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    assert _TIMES in {f.name for f in font_manager.fontManager.ttflist}, "Times New Roman missing"


def new_panel(kind: str = "third"):
    return plt.subplots(figsize=SIZES[kind])


def save_panel(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf")
    fig.savefig(out_dir / f"{stem}.png", format="png", dpi=600)
    plt.close(fig)


def style_legend(ax, fontsize: float | None = None, **kwargs):
    size = fontsize if fontsize is not None else mpl.rcParams["legend.fontsize"]
    leg = ax.legend(prop={"weight": "bold", "size": size}, **kwargs)
    leg.get_frame().set_linewidth(1.4)
    return leg


def color_yaxis(ax, color: str) -> None:
    ax.yaxis.label.set_color(color)
    ax.tick_params(axis="y", labelcolor=color, color=PALETTE["spine"])


def hatched_bars(ax, x, h, width, color: str, hatch: str = "///", **kwargs):
    r, g, b = mpl.colors.to_rgb(color)
    dark_edge = (0.299 * r + 0.587 * g + 0.114 * b) > 0.72
    edge = PALETTE["hatch_edge"] if dark_edge else "white"
    lw = 1.0 if dark_edge else 0.6
    return ax.bar(x, h, width, color=color, hatch=hatch, edgecolor=edge, linewidth=lw, **kwargs)


def raw_and_smoothed(ax, x, y, color: str, label: str, w: int = 5, lw: float = 2.6):
    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ax.plot(x_arr, y_arr, color=color, lw=1.0, alpha=0.22)
    w = max(1, min(w, len(y_arr)))
    cs = np.cumsum(np.insert(y_arr, 0, 0.0))
    sm = np.concatenate([cs[1:w] / np.arange(1, w), (cs[w:] - cs[:-w]) / w])
    return ax.plot(x_arr, sm, color=color, lw=lw, label=label)
