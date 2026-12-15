"""E2: how much cheaper are S sibling samples of one prompt than S different prompts? (kill criterion K4)

  python experiments/analysis/siblings.py [results] [--predictions experiments/model/predictions_e1.json]

Inputs: results/summary_e2.jsonl (collect.py), results/routing_stats_e2.json (routing.py stats) and the
pre-registered E2 predictions. Per arm and S (C = 256 rows = 256 / S prompts x S samples): measured distinct
experts per layer per wave-step U, SSD MB per token and tok/s against the model; the sibling discount
U(S = 1) / U(S); and the within-prompt vs across-prompt discount from the traces (same number of rows).
K4: the claim "sibling sampling is cheap" stays only if the measured discount at S = 16 is at least 2x
(and is headlined only at 3x or more).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

TAG = re.compile(r"^e2_(?P<arm>dp|pp)_s(?P<S>\d+)_t(?P<T>[0-9p]+)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--predictions", default=str(Path(__file__).resolve().parents[1] / "model" / "predictions_e1.json"))
    args = ap.parse_args()
    res = Path(args.results)
    summ = {r["tag"]: r for r in (json.loads(x) for x in (res / "summary_e2.jsonl").read_text().splitlines() if x.strip())}
    rs = json.loads((res / "routing_stats_e2.json").read_text()) if (res / "routing_stats_e2.json").exists() else {}
    pre = json.loads(Path(args.predictions).read_text()) if Path(args.predictions).exists() else {"e2": []}
    pred = {(p["arm"], p["sib"]): p for p in pre.get("e2", [])}
    U = defaultdict(list)
    disc = defaultdict(list)
    for key, st in rs.items():
        m = TAG.match(key.split("/")[0])
        if m and st.get("U_mean") is not None:
            U[m["arm"], int(m["S"]), m["T"]].append(st["U_mean"])
            if st.get("sibling", {}).get("discount_second_half"):
                disc[m["arm"], int(m["S"]), m["T"]].append(st["sibling"]["discount_second_half"])
    rows = []
    for tag, r in sorted(summ.items()):
        m = TAG.match(tag)
        if not m or r.get("status") != "ok":
            continue
        arm, S, T = m["arm"], int(m["S"]), m["T"]
        p = pred.get((arm, S), {})
        rows.append({"tag": tag, "arm": arm, "S": S, "T": T.replace("p", "."), "tok_s": r.get("tok_s"),
                     "model_tok_s": p.get("tok_s"), "read_mb_tok": r.get("read_mb_tok"), "model_read_mb_tok": p.get("read_mb_tok"),
                     "U": float(np.mean(U[arm, S, T])) if U[arm, S, T] else None, "model_U": p.get("U_per_layer"),
                     "within_vs_across": float(np.mean(disc[arm, S, T])) if disc[arm, S, T] else None})
    print(f"{'run':22s} {'tok/s':>7s} {'model':>7s} {'MB/tok':>7s} {'model':>7s} {'U/layer':>8s} {'model':>7s} {'within/across':>13s}")
    f = lambda v, fmt: (fmt % v) if v is not None else "-"  # noqa: E731
    for r in rows:
        print(f"{r['tag']:22s} {f(r['tok_s'], '%7.1f'):>7s} {f(r['model_tok_s'], '%7.1f'):>7s} {f(r['read_mb_tok'], '%7.1f'):>7s} "
              f"{f(r['model_read_mb_tok'], '%7.1f'):>7s} {f(r['U'], '%8.1f'):>8s} {f(r['model_U'], '%7.1f'):>7s} "
              f"{f(r['within_vs_across'], '%13.2f'):>13s}")
    verdict = {}
    for arm in ("dp", "pp"):
        base = next((r for r in rows if r["arm"] == arm and r["S"] == 1 and r["T"] == "1.0"), None)
        for S in (4, 16, 64):
            r = next((x for x in rows if x["arm"] == arm and x["S"] == S and x["T"] == "1.0"), None)
            if base and r and base.get("U") and r.get("U"):
                verdict[f"{arm}_S{S}"] = {"U_discount": base["U"] / r["U"],
                                          "speedup": (r["tok_s"] / base["tok_s"]) if base.get("tok_s") and r.get("tok_s") else None}
    k4 = verdict.get("dp_S16", {}).get("U_discount")
    print("\nsibling discount U(S=1)/U(S) and speed-up over S=1:")
    for k, v in verdict.items():
        print(f"  {k:8s} U x{v['U_discount']:.2f}  tok/s x{v['speedup']:.2f}" if v["speedup"] else f"  {k:8s} U x{v['U_discount']:.2f}")
    if k4 is None:
        print("K4: no dp S=16 measurement")
    else:
        print(f"K4 (dp, S=16, discount >= 2x): {'pass' if k4 >= 2 else 'FAIL -> drop the sibling-sampling claim'}"
              + ("; >= 3x: may be headlined" if k4 >= 3 else ""))
    (res / "e2_siblings.json").write_text(json.dumps({"rows": rows, "discount": verdict, "k4_pass": None if k4 is None else bool(k4 >= 2)},
                                                     indent=1))
    print(f"-> {res / 'e2_siblings.json'}")


if __name__ == "__main__":
    main()
