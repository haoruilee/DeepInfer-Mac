"""Regenerate the prefix comparison from controller timings and individual outputs."""
import json
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER.parent / "experiments" / "analysis"))
from prefix_report import summarize  # noqa: E402

root = PAPER / "logs" / "prefix"
flat, tree, wide = [summarize(root / name) for name in ("flat_awake", "factored1024", "wide_awake")]
assert flat["tokens"] == tree["tokens"] == 49152
assert wide["tokens"] == 2097152
ratio = flat["seconds"] / tree["seconds"]
reduction = wide["logical_rows"] / wide["physical_rows"]


def steps(name):
    records = []
    for rank in range(4):
        log = (root / name / f"r{rank}.log").read_text()
        records.append(re.findall(r"step [0-9]+: ([0-9.]+)s, ([0-9.]+) GB read", log))
    return np.array(records, dtype=float)


plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.05), layout="constrained")
for name, label, color, mark in [("flat_awake", "Flat batch", "#b47020", "s"),
                                  ("factored1024", "Prefix tree", "#2265a7", "o")]:
    data = steps(name)
    for j, ax in enumerate(axes):
        y = data[:, :, j]
        x = np.arange(1, y.shape[1] + 1)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.15)
        ax.plot(x, y.mean(0), marker=mark, color=color, markersize=3, label=label)
        ax.set(xticks=x[::2], xlabel="Decode step", ylim=(0, None))
        ax.grid(axis="y", alpha=.2)
axes[0].set_title("Seconds per step", loc="left", weight="bold")
axes[1].set_title("Expert payload per step (GB)", loc="left", weight="bold")
axes[1].legend(frameon=False, loc="upper left")
fig.savefig(PAPER / "figures/prefix.pdf")
(root / "comparison.json").write_text(json.dumps([flat, tree, wide], indent=2))
tex = rf"""
\paragraph{{Equal sample budget.}}
Four replicas each draw 1,024 continuations of the same lighthouse story prompt at temperature 0.6 for 12 tokens. Both runs produce 49,152 tokens. With model loading, prefill and file writes included, the prefix tree takes {tree['seconds']:.1f} versus {flat['seconds']:.1f} seconds ({ratio:.2f}$\times$). It executes {tree['physical_rows']:,} transformer rows instead of {flat['physical_rows']:,}, but requests {tree['read_gb']/1000:.2f} versus {flat['read_gb']/1000:.2f} TB of experts. We observe {tree['distinct']} versus {flat['distinct']} distinct strings. The largest MLX allocation peak falls from {flat["peak_gib"]:.2f} to {tree["peak_gib"]:.2f} GiB. These are single runs in tree-then-flat order; Figure~\ref{{fig:prefix}} separates per-step work from the controller timer.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{figures/prefix.pdf}}
\caption{{One prompt, 1,024 samples per laptop. Lines show means and bands span the four machines. Prefill produces the first token. The next eleven steps expose how the rising expert payload limits the return from sharing computation.}}
\label{{fig:prefix}}
\end{{figure}}

\paragraph{{Width limit.}}
With 65,536 samples per replica and an eight-token horizon, the tree executes {wide['physical_rows']:,} rows for {wide['logical_rows']:,} logical decode positions ({reduction:.1f}$\times$ fewer row evaluations). Its largest MLX allocation peak is {wide['peak_gib']:.2f}\,GiB. The 262,144 samples yield {wide['tokens']:,} tokens in {wide['seconds']:.2f} seconds ({wide['tok_s']:,.0f} tokens/s), but only {wide['distinct']} distinct strings; the most common occurs {wide['top_count']:,} times. This is a high-multiplicity sampling workload. Counting distinct strings instead gives {wide['distinct_s']:.2f}/s. Appendix~\ref{{app:prefix}} specifies the timer and workload.
"""
(PAPER / "results_prefix.tex").write_text(tex)
