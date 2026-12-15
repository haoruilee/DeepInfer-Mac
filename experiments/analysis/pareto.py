"""E1 figure: cluster throughput against per-row latency (TPOT) for each arm, measured (mean and 95% t
interval over seeds) with the pre-registered model prediction overlaid, plus energy per token.

  python experiments/analysis/pareto.py results/summary_e1.jsonl \
         [--predictions experiments/model/predictions_e1.json] [--cache 4] [--out results/fig_e1_pareto]

Writes OUT.png, OUT.pdf and OUT.json (the plotted numbers).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci import mean_t  # noqa: E402

COLORS = {"single": "#7f7f7f", "dp": "#1f77b4", "pp": "#d62728", "hybrid": "#2ca02c"}
LABELS = {"single": "1 Mac", "dp": "replicate (4 x 1 Mac)", "pp": "pool (4-stage pipeline)", "hybrid": "2 x 2-stage pipelines"}


def measured(rows: list[dict], cache: float) -> dict:
    cells = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok" and r.get("tok_s") and abs(float(r.get("cache_gb") or 0) - cache) < 0.05 and int(r.get("sib") or 1) == 1:
            cells[(r["arm"], int(r["C"]))].append(r)
    out = {}
    for (arm, C), rs in sorted(cells.items()):
        out.setdefault(arm, []).append({
            "C": C, "tok_s": mean_t([r["tok_s"] for r in rs]), "tpot_s": mean_t([r["tpot_s"] for r in rs]),
            "j_tok": mean_t([r.get("j_tok") for r in rs]), "makespan_s": mean_t([r.get("makespan_s") for r in rs]),
            "runs": [r["tag"] for r in rs]})
    return out


def predicted(path: Path, cache: float) -> dict:
    if not path.exists():
        return {}
    pts = json.loads(path.read_text())["points"]
    out = {}
    for p in pts:
        if abs(p["cache_gb"] - cache) < 0.05 and p["sib"] == 1:
            out.setdefault(p["arm"], []).append({"C": p["C"], "tok_s": p["tok_s"], "tpot_s": p["tpot_s"], "feasible": p["feasible"]})
    return {a: sorted(v, key=lambda x: x["C"]) for a, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", type=Path)
    ap.add_argument("--pattern", default="e1_*")
    ap.add_argument("--predictions", type=Path, default=Path(__file__).resolve().parents[1] / "model" / "predictions_e1.json")
    ap.add_argument("--cache", type=float, default=4.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.summary.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if fnmatch.fnmatch(r["tag"], args.pattern)]
    meas, pred = measured(rows, args.cache), predicted(args.predictions, args.cache)
    Cs = sorted({m["C"] for v in meas.values() for m in v})
    pred = {a: [p for p in v if not Cs or min(Cs) / 2 <= p["C"] <= max(Cs) * 2] for a, v in pred.items()}
    out = Path(args.out) if args.out else args.summary.parent / "fig_e1_pareto"

    print(f"{'arm':7s} {'C':>6s} {'tok/s':>14s} {'model':>8s} {'err':>6s} {'TPOT s':>12s} {'J/tok':>8s}")
    for arm, pts in meas.items():
        pm = {p["C"]: p for p in pred.get(arm, [])}
        for m in pts:
            t, h = m["tok_s"]["mean"], m["tok_s"]["half"]
            mp = pm.get(m["C"], {}).get("tok_s")
            err = f"{100 * (mp / t - 1):+5.0f}%" if mp else "-"
            j = m["j_tok"]["mean"]
            print(f"{arm:7s} {m['C']:6d} {t:8.1f}{'' if h is None else f' ±{h:4.1f}':>6s} {mp or float('nan'):8.1f} {err:>6s} "
                  f"{m['tpot_s']['mean']:12.1f} {('%.3f' % j) if j else '-':>8s}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for arm in ("dp", "hybrid", "pp", "single"):
        col = COLORS[arm]
        if arm in pred:
            ax.plot([p["tpot_s"] for p in pred[arm]], [p["tok_s"] for p in pred[arm]], "--", color=col, alpha=0.6, lw=1)
        if arm in meas:
            pts = meas[arm]
            x = [m["tpot_s"]["mean"] for m in pts]
            y = [m["tok_s"]["mean"] for m in pts]
            yerr = [m["tok_s"]["half"] or 0 for m in pts]
            ax.errorbar(x, y, yerr=yerr, fmt="o-", color=col, label=LABELS[arm], capsize=3, ms=4)
            for m, xi, yi in zip(pts, x, y):
                ax.annotate(f"C={m['C']}", (xi, yi), textcoords="offset points", xytext=(4, -10), fontsize=7, color=col)
            js = [(m["C"], m["j_tok"]["mean"]) for m in pts if m["j_tok"]["mean"]]
            if js:
                ax2.plot([c for c, _ in js], [j for _, j in js], "o-", color=col, label=LABELS[arm], ms=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("time per output token of one sequence (s)")
    ax.set_ylabel("cluster decode throughput (tok/s)")
    ax.set_title(f"measured (solid, 95% CI over seeds) vs model (dashed), {args.cache:g} GB cache", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("concurrent sequences C (cluster)")
    ax2.set_ylabel("energy per token (J, whole boards)")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}.png", dpi=160)
    fig.savefig(f"{out}.pdf")
    Path(f"{out}.json").write_text(json.dumps({"measured": meas, "predicted": pred, "cache_gb": args.cache}, indent=1))
    print(f"-> {out}.png, {out}.pdf, {out}.json")


if __name__ == "__main__":
    main()
