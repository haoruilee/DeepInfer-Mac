"""Do two runs of the same prompts generate the same tokens? (E0 sharded-prefill check, cross-host determinism)

  python experiments/analysis/same_tokens.py results/e0_sharded_on results/e0_sharded_off \
         [--floor results/e0_sharded_rechunk] [--tol 0.02] [--out results/e0_sharded.json]

Per pair: first-token agreement, rows identical over every decoded step, and the mean common prefix
(tokens until the first difference, as a fraction of the decoded length). Greedy decoding of a batched
bf16 model is bit-reproducible for the same batches but not when the batch composition changes (reduction
order moves, near-tied logits flip). So the floor must be B rerun with its batches regrouped (e.g. another
PIPE_PREFILL_CHUNK), not a plain repeat, which agrees exactly and would fail any change that regroups rows.
A passes when its agreement with B is within the larger of --tol and two standard errors of the floor's.
Without --floor the criterion is first-token agreement >= 1 - tol.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_dumps  # noqa: E402


def sequences(run: Path) -> dict[tuple, np.ndarray]:
    """-> {(record id, sibling index): [steps + 1] token ids} over every dump of the run."""
    out: dict[tuple, np.ndarray] = {}
    for d in load_dumps(run):
        W, S, R = d.tokens.shape
        g = d.meta["group_rows"]
        ids = d.meta.get("record_ids") or []
        for w in range(W):
            seq = np.concatenate([d.first[w][None, :], d.tokens[w]], axis=0)
            for r in range(R):
                p = d.meta["wave_prompt_ids"][w][r // g]
                rid = ids[p] if p < len(ids) and ids[p] is not None else f"w{w}p{p}"
                key = (rid, r % g)
                while key in out:  # the same record decoded twice in one run (wrapped prompt files)
                    key = (key[0], key[1] + g)
                out[key] = seq[:, r]
    return out


def agreement(a: dict, b: dict) -> dict:
    keys = sorted(set(a) & set(b), key=str)
    if not keys:
        raise SystemExit("no common (record, sibling) rows: were these runs given the same prompts?")
    first = np.mean([a[k][0] == b[k][0] for k in keys])
    same, prefix = [], []
    for k in keys:
        n = min(len(a[k]), len(b[k]))
        diff = np.nonzero(a[k][:n] != b[k][:n])[0]
        same.append(diff.size == 0)
        prefix.append((diff[0] if diff.size else n) / n)
    return {"rows": len(keys), "only_a": len(set(a) - set(b)), "only_b": len(set(b) - set(a)),
            "first_token": round(float(first), 4), "identical_rows": round(float(np.mean(same)), 4),
            "mean_prefix_frac": round(float(np.mean(prefix)), 4), "prefix_frac_sd": round(float(np.std(prefix)), 4)}


def within_floor(ab: dict, fl: dict, tol: float) -> dict:
    """Per metric: A-vs-B agreement may fall short of the floor by max(tol, 2 standard errors of the difference)."""
    n = min(ab["rows"], fl["rows"])
    p = fl["first_token"]
    allow = {"first_token": max(tol, 2 * np.sqrt(2 * p * (1 - p) / n)),
             "mean_prefix_frac": max(tol, 2 * np.sqrt((ab["prefix_frac_sd"] ** 2 + fl["prefix_frac_sd"] ** 2) / n))}
    return {k: {"short_by": round(fl[k] - ab[k], 4), "allowed": round(float(a), 4), "ok": bool(ab[k] >= fl[k] - a)}
            for k, a in allow.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--floor", type=Path, default=None, help="B rerun with its batches regrouped (noise floor)")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sa, sb = sequences(args.a), sequences(args.b)
    res = {"a": str(args.a), "b": str(args.b), "a_vs_b": agreement(sa, sb)}
    ab = res["a_vs_b"]
    print(f"{args.a.name} vs {args.b.name}: {ab}")
    if args.floor is not None:
        res["floor"] = agreement(sb, sequences(args.floor))
        fl = res["floor"]
        print(f"{args.b.name} vs {args.floor.name} (noise floor): {fl}")
        res["check"] = within_floor(ab, fl, args.tol)
        print(f"short of the floor by / allowed: {res['check']}")
        ok = all(c["ok"] for c in res["check"].values())
    else:
        ok = ab["first_token"] >= 1 - args.tol
    res["pass"] = bool(ok)
    print("PASS" if ok else "FAIL: the two runs disagree more than regrouping the batches does")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
