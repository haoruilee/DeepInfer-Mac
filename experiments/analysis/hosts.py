"""E0 host check: the same single-Mac job run on every Mac at once -> per-Mac step-time factors for the
model (working_set.py calibrate --host-speed) and cross-host token agreement.

  python experiments/analysis/hosts.py [results] [--pattern 'e0_host_h*'] [--flag 0.10]

factor_i = median tok/s over Macs / tok/s of Mac i (> 1: slower). Macs more than --flag slower than the
median are flagged: a pipeline runs at its slowest stage's pace while data-parallel replicas add up, so a
slow Mac biases the pool-vs-replicate comparison unless the model accounts for it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_runs  # noqa: E402
from same_tokens import agreement, sequences  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--pattern", default="e0_host_h*")
    ap.add_argument("--flag", type=float, default=0.10)
    ap.add_argument("--out", default="", help="default: results/e0_hosts.json")
    args = ap.parse_args()
    res = Path(args.results)
    per: dict[int, dict] = {}
    for run in load_runs(res, args.pattern):
        for o in run.outputs:
            h = int(o["_log"].split("/")[0][1:])
            per[h] = {"tag": run.tag, "host": o.get("host"), "tok_s": o["tok_s_steady"], "read_gb_step": o["read_gb_per_step_steady"],
                      "watts": o.get("board_watts"), "dir": run.dir}
    if not per:
        raise SystemExit(f"no runs matching {args.pattern}")
    n = max(per) + 1
    med = float(np.median([p["tok_s"] for p in per.values()]))
    factors = [round(med / per[h]["tok_s"], 4) if h in per else 1.0 for h in range(n)]
    flagged = [h for h in range(n) if factors[h] > 1 + args.flag]
    agree = {}
    ref = min(per)
    seq_ref = sequences(per[ref]["dir"])
    for h in sorted(per):
        if h != ref:
            agree[f"h{ref}_vs_h{h}"] = agreement(seq_ref, sequences(per[h]["dir"]))
    for h in sorted(per):
        p = per[h]
        print(f"h{h} {p['host']:24s} {p['tok_s']:7.2f} tok/s  {p['read_gb_step']:.2f} GB/step  factor {factors[h]:.3f}"
              + ("  SLOW" if h in flagged else ""))
    for k, v in agree.items():
        print(f"{k}: first token {v['first_token']:.3f}, identical rows {v['identical_rows']:.3f}, prefix {v['mean_prefix_frac']:.3f}")
    if flagged:
        print(f"Macs more than {100 * args.flag:.0f}% slower than the median: {['h%d' % h for h in flagged]}. The model takes "
              "these factors (calibrate --host-speed); report the cluster as heterogeneous, or swap the Mac out.")
    out = {"factors": factors, "median_tok_s": med, "flagged": flagged, "agreement": agree,
           "runs": {h: {k: v for k, v in p.items() if k != "dir"} for h, p in per.items()}}
    dst = Path(args.out) if args.out else res / "e0_hosts.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
