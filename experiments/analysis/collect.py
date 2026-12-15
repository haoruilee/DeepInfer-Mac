"""One row per run under results/: the cluster-level numbers every comparison uses.

  python experiments/analysis/collect.py [results] [--pattern 'e1_*']  -> results/summary.{jsonl,csv}

Per run (arm = single | dp | pp | hybrid, from manifest.json):
  tok_s        steady decode throughput of the whole cluster (second half of the run), raw rows
  tok_s_all    the same over the whole decode
  tpot_s       time between two tokens of one row: C / tok_s (Little's law with every row live)
  prefill_s    slowest Mac's prefill (pipelines: prefill + KV exchange)
  makespan_s   slowest Mac's prefill + decode: the job time for these C rows and STEPS tokens
  read_mb_tok  SSD MB read per decoded token, steady
  watts        whole-board power summed over the Macs in the run, from sys_telemetry's PMU fields
               over each Mac's decode window (falls back to batch_single's own PMU reading)
  j_tok        watts / tok_s
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_runs  # noqa: E402

FIELDS = ["tag", "arm", "hosts", "nodes", "C", "sib", "steps", "seed", "temp", "cache_gb", "policy", "stages", "waves", "status", "tok_s", "tok_s_all",
          "tpot_s", "prefill_s", "decode_s", "makespan_s", "read_mb_tok", "hit_rate", "watts", "j_tok", "peak_gib",
          "prompt_file", "env", "errors"]


def _host_of(js: dict) -> int:
    m = re.match(r"h(\d+)/", js["_log"])
    return int(m.group(1)) if m else -1


class Telemetry:
    def __init__(self, results: Path):
        self.by_host: dict[int, list[dict]] = {}
        for f in sorted((results / "telemetry").glob("h*.jsonl")):
            rows = []
            for line in f.read_text(errors="replace").splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            self.by_host[int(f.stem[1:])] = rows

    def watts(self, host: int, t0: float, t1: float) -> float | None:
        rows = [r for r in self.by_host.get(host, []) if t0 <= r.get("ts", 0) <= t1]
        acc = [r for r in rows if r.get("acc_cnt")]
        if len(acc) >= 2 and acc[-1]["acc_cnt"] - acc[0]["acc_cnt"] >= 10:
            return (acc[-1]["acc_load"] - acc[0]["acc_load"]) / (acc[-1]["acc_cnt"] - acc[0]["acc_cnt"]) / 1000.0
        w = [r["sys_load_w"] for r in rows if r.get("sys_load_w")]
        return float(np.mean(w)) if w else None


def summarize(run, tel: Telemetry) -> dict:
    m = run.manifest
    arm = m.get("arm", "?")
    row = {"tag": run.tag, "arm": arm, "status": m.get("status"), "env": m.get("env", ""), "errors": len(run.errors)}
    for k in ("nodes", "C", "sib", "steps"):
        if k in m:
            row[k] = int(m[k])
    if "hosts" in m:
        row["hosts"] = m["hosts"]
    outs = run.outputs
    if not outs:
        return row
    o0 = outs[0]
    row.update(seed=o0.get("seed"), temp=o0.get("temp"), cache_gb=o0.get("cache_gb"), policy=o0.get("policy"),
               prompt_file=o0.get("prompt_file"))
    watts = []
    if arm in ("single", "dp"):
        row["nodes"] = len(outs)
        row["C"] = row.get("C") or sum(o["rows"] for o in outs)
        row["sib"] = row.get("sib") or outs[0].get("siblings")
        row["steps"] = outs[0]["steps"]
        row["tok_s"] = sum(o["tok_s_steady"] for o in outs)
        row["tok_s_all"] = sum(o["tok_s_all"] for o in outs)
        row["prefill_s"] = max(o["prefill_s"] for o in outs)
        row["decode_s"] = max(o["decode_s"] for o in outs)
        row["makespan_s"] = max(o["prefill_s"] + o["decode_s"] for o in outs)
        row["read_mb_tok"] = 1000 * sum(o["read_gb_per_step_steady"] for o in outs) / sum(o["rows"] for o in outs)
        row["hit_rate"] = float(np.mean([o["hit_rate_steady"] for o in outs]))
        row["peak_gib"] = max(o["peak_gib"] for o in outs)
        for o in outs:
            w = tel.watts(_host_of(o), *o["wall_decode"]) if o.get("wall_decode") else None
            watts.append(w if w is not None else o.get("board_watts"))
    elif arm not in ("pp", "hybrid"):
        return row
    else:
        pipes = defaultdict(list)
        for o in outs:
            pipes[o.get("prompt_offset", 0)].append(o)
        tok, tok_all, tpot, pre, dec, mk, mb = 0.0, 0.0, [], [], [], [], 0.0
        rows_total = 0
        for ranks in pipes.values():
            last = next((o for o in ranks if "tok_s_second_half" in o), None)
            if last is None:
                continue
            c_pipe = last["rows"] * last["waves"]
            rows_total += c_pipe
            tok += last["tok_s_second_half"]
            tok_all += last["tok_s_all"]
            tpot.append(c_pipe / last["tok_s_second_half"])
            p = max(o["prefill_s"] for o in ranks)
            d = last["wall_decode"][1] - last["wall_decode"][0] if last.get("wall_decode") else float("nan")
            pre.append(p)
            dec.append(d)
            mk.append(p + d)
            mb += 1000 * sum(o["GB_per_stage"] for o in ranks) / last["rows"]
        row["nodes"] = len(outs)
        row["C"] = row.get("C") or rows_total
        row["steps"] = o0["steps"]
        first_pipe = sorted(next(iter(pipes.values())), key=lambda o: o.get("rank", 0))
        row["stages"] = ",".join(o["layers"] for o in first_pipe if "layers" in o)
        row["waves"] = first_pipe[0].get("waves")
        row.update(tok_s=tok, tok_s_all=tok_all, tpot_s=float(np.mean(tpot)) if tpot else None,
                   prefill_s=max(pre) if pre else None, decode_s=max(dec) if dec else None,
                   makespan_s=max(mk) if mk else None, read_mb_tok=mb / max(1, len(pipes)),
                   peak_gib=max(o["peak_GB"] for o in outs))
        for o in outs:
            if o.get("wall_decode"):
                watts.append(tel.watts(_host_of(o), *o["wall_decode"]))
    if row.get("tok_s"):
        row.setdefault("tpot_s", row["C"] / row["tok_s"])
        if arm in ("single", "dp"):
            row["tpot_s"] = row["C"] / row["tok_s"]
    if watts and all(w is not None for w in watts):
        row["watts"] = float(sum(watts))
        row["j_tok"] = row["watts"] / row["tok_s"] if row.get("tok_s") else None
    for k, v in list(row.items()):
        if isinstance(v, float):
            row[k] = round(v, 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = Path(args.results)
    tel = Telemetry(res)
    rows = [summarize(r, tel) for r in load_runs(res, args.pattern)]
    out = Path(args.out) if args.out else res / "summary"
    with open(f"{out}.jsonl", "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")
    with open(f"{out}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    hdr = f"{'tag':38s} {'arm':7s} {'C':>6s} {'sib':>4s} {'tok/s':>8s} {'TPOT s':>8s} {'make s':>8s} {'MB/tok':>8s} {'J/tok':>7s}"
    print(hdr)
    for r in rows:
        f = lambda k, fmt: (fmt % r[k]) if r.get(k) is not None else "-"  # noqa: E731
        print(f"{r['tag'][:38]:38s} {r['arm']:7s} {f('C', '%6d'):>6s} {f('sib', '%4d'):>4s} {f('tok_s', '%8.2f'):>8s} "
              f"{f('tpot_s', '%8.1f'):>8s} {f('makespan_s', '%8.0f'):>8s} {f('read_mb_tok', '%8.1f'):>8s} {f('j_tok', '%7.3f'):>7s}")
    print(f"-> {out}.jsonl, {out}.csv")


if __name__ == "__main__":
    main()
