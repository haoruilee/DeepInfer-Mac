"""Paired A/B over repeated runs: each configuration against a baseline run on the same Mac (or in the
same repeat), as the ratio of the two with a Student-t 95% interval over the pairs (E4 ablations, E6
cache policies).

  python experiments/analysis/paired.py results/summary_e4.jsonl --pattern 'e4_*' --base base
  python experiments/analysis/paired.py results/summary_e6.jsonl --pattern 'e6_*' --base lru

Run tags are parsed with --regex into group (compared separately, e.g. cache size and workload), config
and pair (h<i> = Mac i, rep<k> = repeat k). Effects whose interval contains 1 are reported as "within
noise": the paper should not claim them as contributions.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci import mean_t  # noqa: E402

DEFAULT_RE = r"^(?P<group>.+?)_(?P<config>[a-z0-9]+)_(?P<pair>(?:h|rep)\d+)$"


def paired(rows: list[dict], base: str, metric: str, regex: str) -> dict:
    cells: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        m = re.match(regex, r["tag"])
        if m and r.get(metric) is not None:
            cells[m["group"]][m["config"]][m["pair"]].append(float(r[metric]))
    out = {}
    for g, per in sorted(cells.items()):
        if base not in per:
            continue
        b = {p: float(np.mean(v)) for p, v in per[base].items()}
        res = {"base": {"mean": float(np.mean(list(b.values()))), "n": len(b)}}
        for cfg, pv in sorted(per.items()):
            if cfg == base:
                continue
            logs = [np.log(np.mean(v) / b[p]) for p, v in pv.items() if p in b and b[p] > 0 and np.mean(v) > 0]
            t = mean_t(logs)
            if t["mean"] is None:
                continue
            lo = np.exp(t["mean"] - t["half"]) if t["half"] is not None else None
            hi = np.exp(t["mean"] + t["half"]) if t["half"] is not None else None
            res[cfg] = {"ratio": float(np.exp(t["mean"])), "lo": lo, "hi": hi, "pairs": t["n"],
                        "mean": float(np.mean([np.mean(v) for v in pv.values()])),
                        "within_noise": None if lo is None else bool(lo <= 1.0 <= hi)}
        out[g] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", type=Path)
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--base", required=True)
    ap.add_argument("--metrics", default="tok_s,read_mb_tok,hit_rate")
    ap.add_argument("--regex", default=DEFAULT_RE)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.summary.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("status") == "ok" and fnmatch.fnmatch(r["tag"], args.pattern)]
    res = {m: paired(rows, args.base, m, args.regex) for m in args.metrics.split(",")}
    for m, per in res.items():
        print(f"\n== {m}: configuration / {args.base} on the same Mac or repeat (95% t interval over pairs)")
        for g, cfgs in per.items():
            print(f"  [{g}] {args.base}: mean {cfgs['base']['mean']:.3f} over {cfgs['base']['n']}")
            for cfg, r in cfgs.items():
                if cfg == "base" and "ratio" not in r:
                    continue
                ci = f"[{r['lo']:.3f}, {r['hi']:.3f}]" if r["lo"] is not None else "[n/a: one pair]"
                note = "  within noise" if r["within_noise"] else ""
                print(f"    {cfg:12s} x{r['ratio']:.3f} {ci} over {r['pairs']} pairs (mean {r['mean']:.3f}){note}")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
