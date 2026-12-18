"""Regenerate the four-Mac prefix-sharing panels in house style."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PAPER.parent / "experiments" / "analysis"))
from house_style import PALETTE, apply_style, new_panel, save_panel, style_legend  # noqa: E402
from prefix_report import summarize  # noqa: E402

OUT = PAPER / "figures"
root = PAPER / "logs" / "prefix"


def steps(name: str) -> np.ndarray:
    records = []
    for rank in range(4):
        log = (root / name / f"r{rank}.log").read_text()
        records.append(re.findall(r"step [0-9]+: ([0-9.]+)s, ([0-9.]+) GB read", log))
    return np.array(records, dtype=float)


def main() -> None:
    apply_style()
    flat, tree, wide = [summarize(root / name) for name in ("flat_awake", "factored1024", "wide_awake")]
    assert flat["tokens"] == tree["tokens"] == 49152
    assert wide["tokens"] == 2097152
    ratio = flat["seconds"] / tree["seconds"]
    reduction = wide["logical_rows"] / wide["physical_rows"]

    series = [
        ("flat_awake", "Flat Batch", PALETTE["pink"], "--", "s"),
        ("factored1024", "Prefix Tree (Ours)", PALETTE["blue"], "-", "o"),
    ]

    # Panel (a): Elapsed seconds per decode step
    fig, ax = new_panel("half")
    for name, label, color, ls, mark in series:
        y = steps(name)[:, :, 0]
        x = np.arange(1, y.shape[1] + 1)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.16)
        ax.plot(
            x,
            y.mean(0),
            ls,
            marker=mark,
            color=color,
            markersize=7.8,
            markeredgecolor="white",
            markeredgewidth=0.9,
            lw=2.6,
            label=label,
        )
    ax.set_xticks(np.arange(1, 12, 2))
    ax.set_xlabel("Decode Step")
    ax.set_ylabel("Step Latency (s)")
    ax.set_ylim(0, 28)
    ax.set_yticks([0, 7, 14, 21, 28])
    style_legend(ax, loc="lower right")
    save_panel(fig, OUT, "prefix_a")

    # Panel (b): Requested expert payload per decode step (GB)
    fig, ax = new_panel("half")
    for name, label, color, ls, mark in series:
        y = steps(name)[:, :, 1]
        x = np.arange(1, y.shape[1] + 1)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.16)
        ax.plot(
            x,
            y.mean(0),
            ls,
            marker=mark,
            color=color,
            markersize=7.8,
            markeredgecolor="white",
            markeredgewidth=0.9,
            lw=2.6,
            label=label,
        )
    ax.set_xticks(np.arange(1, 12, 2))
    ax.set_xlabel("Decode Step")
    ax.set_ylabel("Expert Reads (GB)")
    ax.set_ylim(0, 64)
    ax.set_yticks([0, 16, 32, 48, 64])
    style_legend(ax, loc="upper left")
    save_panel(fig, OUT, "prefix_b")

    (root / "comparison.json").write_text(json.dumps([flat, tree, wide], indent=2))
    tex = rf"""
\paragraph{{Equal sample budget.}}
Four replicas each draw 1,024 continuations of the same lighthouse story prompt at temperature 0.6 for 12 tokens. Both runs produce 49,152 tokens. With model loading, prefill and file writes included, the prefix tree takes {tree['seconds']:.1f} versus {flat['seconds']:.1f} seconds ({ratio:.2f}$\times$). It executes {tree['physical_rows']:,} transformer rows instead of {flat['physical_rows']:,}, but requests {tree['read_gb']/1000:.2f} versus {flat['read_gb']/1000:.2f} TB of experts. We observe {tree['distinct']} versus {flat['distinct']} distinct strings. The largest MLX allocation peak falls from {flat["peak_gib"]:.2f} to {tree["peak_gib"]:.2f} GiB. These are single runs in tree-then-flat order; Figure~\ref{{fig:prefix}} separates per-step work from the controller timer.

\begin{{figure}}[t]
\centering
\begin{{minipage}}[t]{{0.485\textwidth}}
\centering
\includegraphics[height=1.68in]{{figures/prefix_a.pdf}}\\[-2pt]
{{\footnotesize \textbf{{(a)}} Step latency across four Macs.}}
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{0.485\textwidth}}
\centering
\includegraphics[height=1.68in]{{figures/prefix_b.pdf}}\\[-2pt]
{{\footnotesize \textbf{{(b)}} Requested expert payload per step.}}
\end{{minipage}}
\caption{{Prefix coalescing versus flat batching across four 24\,GB MacBook Airs at 1,024 samples per laptop.
(a) Coalescing identical live prefixes reduces per-step latency while early prefixes remain shared.
(b) Requested expert payload increases as sampled trajectories diverge across the eleven decode steps, bounding the late-step speedup.
Solid and dashed lines show four-laptop means; shaded bands span the minimum and maximum replicas.}}
\label{{fig:prefix}}
\end{{figure}}

\paragraph{{Width limit.}}
With 65,536 samples per replica and an eight-token horizon, the tree executes {wide['physical_rows']:,} rows for {wide['logical_rows']:,} logical decode positions ({reduction:.1f}$\times$ fewer row evaluations). Its largest MLX allocation peak is {wide['peak_gib']:.2f}\,GiB. The 262,144 samples yield {wide['tokens']:,} tokens in {wide['seconds']:.2f} seconds ({wide['tok_s']:,.0f} tokens/s), but only {wide['distinct']} distinct strings; the most common occurs {wide['top_count']:,} times. This is a high-multiplicity sampling workload. Counting distinct strings instead gives {wide['distinct_s']:.2f}/s. Appendix~\ref{{app:prefix}} specifies the timer and workload.
"""
    (PAPER / "results_prefix.tex").write_text(tex)
    print("Generated results_prefix.tex and prefix_{a,b}.{pdf,png}")


if __name__ == "__main__":
    main()
