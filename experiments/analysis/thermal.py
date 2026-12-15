"""E9: does the passive-thermal DVFS model predict how a fanless Mac slows down over a long run?

  python experiments/analysis/thermal.py results [--pattern 'e9_*'] [--params experiments/model/params.json]

Each e9 run is one Mac decoding C rows from a cold start for about an hour. Per run, the step time is fitted
with T(t) = T_inf + (T_0 - T_inf) exp(-t / tau). The model (experiments/model/working_set.py, parameters
fitted on E0's short runs) makes two predictions with no parameter fitted to E9: the unthrottled step time
(thermal off) for the start of the run, and the steady throttled step time (thermal on, the node's
cold-ambient budget) for the end. Because DVFS slows only row-proportional GPU work, the predicted slowdown
T_steady / T_unthrottled grows with C; the test is whether the measured T_inf / T_0 does too, and by about
as much. tau is reported, not predicted: runs much shorter than 3 tau measure a transient.
Writes results/e9_thermal.json and results/fig_e9_thermal.{png,pdf}.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "model"))
from common import load_runs  # noqa: E402


def fit_decay(t: np.ndarray, y: np.ndarray) -> dict:
    """Least squares T_inf + (T_0 - T_inf) exp(-t / tau) over a tau grid (linear in T_0, T_inf)."""
    best = None
    for tau in np.geomspace(30, 3 * 3600, 240):
        e = np.exp(-t / tau)
        A = np.stack([1 - e, e], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(((A @ coef - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, tau, coef)
    sse, tau, (t_inf, t0) = best
    return {"T0_s": float(t0), "Tinf_s": float(t_inf), "tau_s": float(tau), "rmse_s": float(np.sqrt(sse / len(y)))}


def telemetry_series(results: Path, host: int, t0: float, t1: float) -> dict:
    f = results / "telemetry" / f"h{host}.jsonl"
    if not f.exists():
        return {}
    rows = []
    for line in f.read_text(errors="replace").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if t0 <= r.get("ts", 0) <= t1:
            rows.append(r)
    keys = ("chassis_temp_c", "gpu_util_pct", "sys_load_w", "thermal_state")
    return {k: [(r["ts"] - t0, r[k]) for r in rows if r.get(k) is not None] for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default=str(HERE.parent / "results"))
    ap.add_argument("--pattern", default="e9_*")
    ap.add_argument("--params", default=str(HERE.parent / "model" / "params.json"))
    ap.add_argument("--kinds", default="m4,m3,m4_dev,m4", help="node preset of each Mac, in HOSTS order")
    ap.add_argument("--skip-s", type=float, default=0.0, help="ignore the first seconds of decode (JIT warm-up)")
    args = ap.parse_args()
    res = Path(args.results)
    kinds = args.kinds.split(",")

    import working_set as WS

    src = Path(args.params)
    if src.exists():
        pr = WS.Params.load(src)
    else:
        e = json.loads((WS.HERE / "existing_fit.json").read_text())
        pr = WS.Params.from_dict(e["fits"][e["chosen"]]["params"])
        print(f"(no {src}: using the fit on the paper's logs)")
    pop = WS.load_popularity(None, pr.beta)

    out = []
    for run in load_runs(res, args.pattern):
        for o in run.outputs:
            if "step_s" not in o or not o.get("wall_decode"):
                continue
            host = int(o["_log"].split("/")[0][1:])
            kind = kinds[host] if host < len(kinds) else "m4"
            st = np.asarray(o["step_s"], float)
            t = np.concatenate([[0.0], np.cumsum(st)[:-1]])
            keep = t >= args.skip_s
            fit = fit_decay(t[keep], st[keep])
            C = int(o["rows"])
            pk = replace(pr, node=kind)
            hot = WS.predict(pk, pop, "single", C, int(o.get("siblings", 1)), 1, float(o["cache_gb"]), len(st))
            cold = WS.predict(replace(pk, thermal=False), pop, "single", C, int(o.get("siblings", 1)), 1, float(o["cache_gb"]), len(st))
            r = {"tag": run.tag, "host": host, "kind": kind, "C": C, "steps": len(st), "decode_min": float(t[-1] + st[-1]) / 60,
                 **fit, "tau_min": fit["tau_s"] / 60, "drift_measured": fit["Tinf_s"] / fit["T0_s"],
                 "model_unthrottled_s": cold["tpot_s"], "model_steady_s": hot["tpot_s"],
                 "drift_model": hot["tpot_s"] / cold["tpot_s"],
                 "err_T0": cold["tpot_s"] / fit["T0_s"] - 1, "err_Tinf": hot["tpot_s"] / fit["Tinf_s"] - 1,
                 "covers_3tau": bool(t[-1] >= 3 * fit["tau_s"]),
                 "series": {"t_s": t.round(1).tolist(), "step_s": st.round(3).tolist()},
                 "telemetry": telemetry_series(res, host, o["wall_decode"][0], o["wall_decode"][1])}
            out.append(r)
            print(f"{run.tag:28s} h{host} {kind:6s} C={C:5d}: T0 {fit['T0_s']:6.2f}s (model {cold['tpot_s']:6.2f}, "
                  f"{100 * r['err_T0']:+.0f}%)  Tinf {fit['Tinf_s']:6.2f}s (model {hot['tpot_s']:6.2f}, {100 * r['err_Tinf']:+.0f}%)  "
                  f"drift x{r['drift_measured']:.2f} (model x{r['drift_model']:.2f})  tau {r['tau_min']:.1f} min"
                  + ("" if r["covers_3tau"] else "  [run shorter than 3 tau]"))
    if not out:
        raise SystemExit(f"no runs matching {args.pattern} under {res}")
    by_c: dict = {}
    for r in out:
        by_c.setdefault(r["C"], []).append(r)
    summary = {C: {"drift_measured": float(np.mean([r["drift_measured"] for r in rs])),
                   "drift_model": float(np.mean([r["drift_model"] for r in rs])),
                   "median_abs_err_Tinf": float(np.median([abs(r["err_Tinf"]) for r in rs]))} for C, rs in sorted(by_c.items())}
    Cs = sorted(summary)
    ordering = None
    if len(Cs) >= 2:
        ordering = bool((summary[Cs[-1]]["drift_measured"] > summary[Cs[0]]["drift_measured"])
                        == (summary[Cs[-1]]["drift_model"] > summary[Cs[0]]["drift_model"]))
    med = float(np.median([abs(r["err_Tinf"]) for r in out]))
    print(f"\nby C: {json.dumps(summary, indent=1)}")
    print(f"steady-state step time: median |model error| {100 * med:.0f}% (pass <= 15%)")
    if ordering is not None:
        print(f"slowdown grows with C as the model says: {'yes' if ordering else 'NO'}")
    (res / "e9_thermal.json").write_text(json.dumps({"runs": out, "by_C": summary, "median_abs_err_Tinf": med,
                                                     "ordering_matches": ordering}, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(Cs), figsize=(5 * len(Cs), 3.6), squeeze=False)
    for ax, C in zip(axes[0], Cs):
        for r in by_c[C]:
            t = np.asarray(r["series"]["t_s"]) / 60
            line, = ax.plot(t, r["series"]["step_s"], ".", ms=2, alpha=0.5, label=f"h{r['host']} {r['kind']}")
            tt = np.linspace(0, t[-1], 200) * 60
            ax.plot(tt / 60, r["Tinf_s"] + (r["T0_s"] - r["Tinf_s"]) * np.exp(-tt / r["tau_s"]), "-", color=line.get_color(), lw=1)
            ax.axhline(r["model_unthrottled_s"], color=line.get_color(), ls=":", lw=0.8)
            ax.axhline(r["model_steady_s"], color=line.get_color(), ls="--", lw=0.8)
        ax.set_title(f"C = {C} rows on one Mac (dotted: model unthrottled, dashed: model steady)", fontsize=8)
        ax.set_xlabel("minutes since decode start")
        ax.set_ylabel("step time (s)")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(res / "fig_e9_thermal.png", dpi=160)
    fig.savefig(res / "fig_e9_thermal.pdf")
    print(f"-> {res / 'e9_thermal.json'}, {res / 'fig_e9_thermal.png'}")


if __name__ == "__main__":
    main()
