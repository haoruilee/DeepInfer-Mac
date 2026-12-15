"""Figure and table for a leave-one-out ablation (E4) or a policy A/B (E6) from paired.py outputs: one bar
per configuration, its throughput relative to the base on the same Mac or repeat, with the 95% interval.
Bars whose interval contains 1 are drawn hollow and listed as "within noise".

  python experiments/analysis/ablation_plot.py results/e4_single.json [results/e4_pp.json] --out results/fig_e4_ablation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LABELS = {
    "noloopcut": "no loop cut", "lru": "LRU replacement", "noreadahead": "no read-ahead", "nohitfirst": "no hit-first order",
    "noasyncdb": "no async double buffer", "nogatherqmm": "no fused gather-QMM", "noreserve": "no reserve slots",
    "naive": "all of the above off", "nocrosswave": "no cross-wave anchors", "noreplan": "no per-stage slab replan",
    "cycle": "cycle (ours)", "lfu": "decayed LFU", "partition": "per-layer partition",
}


def rows_of(path: Path, metric: str):
    res = json.loads(path.read_text()).get(metric, {})
    for group, cfgs in res.items():
        for cfg, r in cfgs.items():
            if cfg == "base" or "ratio" not in r:
                continue
            yield f"{path.stem}:{group}", cfg, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--metric", default="tok_s")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    panels: dict[str, list] = {}
    for p in args.inputs:
        if p.exists():
            for panel, cfg, r in rows_of(p, args.metric):
                panels.setdefault(panel, []).append((cfg, r))
    if not panels:
        raise SystemExit("nothing to plot")
    table = {}
    for panel, items in panels.items():
        items.sort(key=lambda x: x[1]["ratio"])
        print(f"\n[{panel}] {args.metric} relative to base (95% t interval over pairs)")
        for cfg, r in items:
            ci = f"[{r['lo']:.3f}, {r['hi']:.3f}]" if r.get("lo") is not None else "[one pair]"
            tag = "within noise" if r.get("within_noise") else ("" if r.get("within_noise") is False else "no interval")
            print(f"  {LABELS.get(cfg, cfg):28s} x{r['ratio']:.3f} {ci} {tag}")
        table[panel] = {cfg: r for cfg, r in items}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 0.45 * max(len(v) for v in panels.values()) + 1.4),
                             squeeze=False)
    for ax, (panel, items) in zip(axes[0], panels.items()):
        ys = range(len(items))
        for y, (cfg, r) in zip(ys, items):
            lo = r["lo"] if r.get("lo") is not None else r["ratio"]
            hi = r["hi"] if r.get("hi") is not None else r["ratio"]
            hollow = r.get("within_noise") is not False
            ax.barh(y, r["ratio"] - 1, left=1, color="none" if hollow else "#3b6ea8", edgecolor="#3b6ea8")
            ax.plot([lo, hi], [y, y], color="k", lw=1)
        ax.axvline(1, color="k", lw=0.8)
        ax.set_yticks(list(ys))
        ax.set_yticklabels([LABELS.get(c, c) for c, _ in items])
        ax.set_xlabel(f"{args.metric} / base (same Mac or repeat)")
        ax.set_title(panel, fontsize=9)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=160)
    Path(f"{args.out}.json").write_text(json.dumps(table, indent=1))
    print(f"-> {args.out}.png/.pdf/.json (hollow bars: interval contains 1)")


if __name__ == "__main__":
    main()
