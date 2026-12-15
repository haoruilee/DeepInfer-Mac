"""What one E3 pass cost and what it got: wall-clock makespan, tokens, energy and accuracy of the graded
suite on the laptops, next to the API reference (K3).

  python experiments/analysis/quality_cost.py results --variant base   -> results/e3_base.cost.json

Reads the chunk runs results/e3_<variant>_r<round>_h<mac>/ and results/e3_<variant>.score{.json,_rows.jsonl}
(score.py --merge). Makespan is reported twice: wall (first start to last end, cool-downs included) and
busy (per round, the slowest Mac's model load + prefill + decode). Energy is the board power from
sys_telemetry over each Mac's prefill and decode windows; J per useful token divides it by the tokens up
to EOS, the ones a user would read.

K3: the prompt-weighted accuracy difference to the reference is below -3 points -> run e3_quant_upgrade.sh.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import Telemetry, _host_of  # noqa: E402
from common import load_runs  # noqa: E402

K3_POINTS = 0.03


def _ts(s: str | None) -> float | None:
    return datetime.fromisoformat(s).timestamp() if s else None


def _load_s(run, js: dict) -> float:
    log = (run.dir / js["_log"]).read_text(errors="replace")
    m = re.search(r"LLM loaded in ([\d.]+)s", log)
    return float(m.group(1)) if m else 0.0


def cost(results: Path, variant: str) -> dict:
    runs = [r for r in load_runs(results, f"e3_{variant}_r*_h*") if r.outputs]
    if not runs:
        raise SystemExit(f"no finished e3_{variant}_r*_h* runs under {results}")
    tel = Telemetry(results)
    rounds: dict[int, list[float]] = defaultdict(list)
    starts, ends = [], []
    decoded = prompts = 0
    e_pre = e_dec = 0.0
    missing_power = 0
    for run in runs:
        rnd = int(re.search(r"_r(\d+)_h\d+$", run.tag).group(1))
        js = run.outputs[0]
        rounds[rnd].append(_load_s(run, js) + js["prefill_s"] + js["decode_s"])
        starts.append(_ts(run.manifest.get("started")))
        ends.append(_ts(run.manifest.get("ended")))
        decoded += js["rows"] * (js["steps"] + 1)
        prompts += js["prompts"]
        t_dec0, t_dec1 = js["wall_decode"]
        h = _host_of(js)
        w_pre = tel.watts(h, t_dec0 - js["prefill_s"], t_dec0)
        w_dec = tel.watts(h, t_dec0, t_dec1) or js.get("board_watts")
        if w_dec is None:
            missing_power += 1
            continue
        e_pre += (w_pre if w_pre is not None else w_dec) * js["prefill_s"]
        e_dec += w_dec * js["decode_s"]
    starts = [s for s in starts if s]
    ends = [e for e in ends if e]
    wall_s = (max(ends) - min(starts)) if starts and ends else None
    busy_s = sum(max(v) for v in rounds.values())

    out = {"variant": variant, "runs": len(runs), "rounds": len(rounds), "prompts": prompts,
           "decoded_tokens": decoded, "makespan_wall_h": round(wall_s / 3600, 3) if wall_s else None,
           "makespan_busy_h": round(busy_s / 3600, 3),
           "prompts_per_hour": round(prompts / (wall_s / 3600), 1) if wall_s else None,
           "decoded_tok_s": round(decoded / wall_s, 2) if wall_s else None,
           "energy_kwh": round((e_pre + e_dec) / 3.6e6, 4), "j_per_decoded_token": round(e_dec / decoded, 4),
           "runs_without_power": missing_power}

    score_p = results / f"e3_{variant}.score.json"
    rows_p = results / f"e3_{variant}.score_rows.jsonl"
    if rows_p.exists():
        useful = sum(json.loads(x).get("n_tokens", 0) for x in rows_p.read_text().splitlines() if x.strip())
        out["useful_tokens"] = useful
        out["j_per_useful_token"] = round((e_pre + e_dec) / max(1, useful), 4)
    if score_p.exists():
        sc = json.loads(score_p.read_text())
        acc = {ds: {"prompts": v["prompts"], "mean@1": v["mean@1"]["mean"], "ci": [v["mean@1"]["lo"], v["mean@1"]["hi"]],
                    "finish_rate": v["finish_rate"], "mean_tokens": v["mean_tokens"]} for ds, v in sc["by_dataset"].items()}
        out["accuracy"] = acc
        n = sum(v["prompts"] for v in acc.values())
        out["accuracy_micro"] = round(sum(v["mean@1"] * v["prompts"] for v in acc.values()) / max(1, n), 4)
        out["useful_token_fraction"] = sc.get("useful_token_fraction")
        vs = sc.get("vs_ref") or {}
        if vs:
            m = sum(v["prompts"] for v in vs.values())
            diff = sum(v["diff_ours_minus_ref"]["mean_diff"] * v["prompts"] for v in vs.values()) / max(1, m)
            worse = [ds for ds, v in vs.items() if v["diff_ours_minus_ref"]["hi"] is not None
                     and v["diff_ours_minus_ref"]["hi"] < -K3_POINTS]
            out["vs_ref"] = {ds: {"ours": v["ours"], "ref": v["ref"], "diff": v["diff_ours_minus_ref"],
                                  "same_answer_rate": v["same_answer_rate"]} for ds, v in vs.items()}
            out["diff_vs_ref_micro"] = round(diff, 4)
            out["K3"] = {"threshold_points": 100 * K3_POINTS, "diff_points": round(100 * diff, 2),
                         "triggered": diff < -K3_POINTS, "datasets_significantly_worse": worse}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--variant", default="base")
    args = ap.parse_args()
    res = cost(args.results, args.variant)
    out = args.results / f"e3_{args.variant}.cost.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"E3 {args.variant}: {res['prompts']} prompts in {res['rounds']} rounds, wall {res['makespan_wall_h']} h "
          f"(busy {res['makespan_busy_h']} h), {res['energy_kwh']} kWh, {res['j_per_decoded_token']} J/decoded token")
    for ds, v in res.get("accuracy", {}).items():
        ref = res.get("vs_ref", {}).get(ds)
        tail = f"  ref {ref['ref']:.3f}  diff {ref['diff']['mean_diff']:+.3f} [{ref['diff']['lo']:+.3f}, {ref['diff']['hi']:+.3f}]" if ref else ""
        print(f"  {ds:10s} n={v['prompts']:5d} acc {v['mean@1']:.3f} finish {v['finish_rate']:.2f}{tail}")
    if "K3" in res:
        k = res["K3"]
        print(f"K3: {k['diff_points']:+.2f} points vs reference -> "
              f"{'TRIGGERED: run e3_quant_upgrade.sh' if k['triggered'] else 'not triggered'}"
              + (f"; significantly worse: {', '.join(k['datasets_significantly_worse'])}" if k["datasets_significantly_worse"] else ""))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
