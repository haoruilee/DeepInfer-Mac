"""E5 tables. (1) Head to head with the other DeepSeek-V4.1-Flash engines (e5_baselines.sh h2h): every run
on prefixes of one file of distinct prompts, the same output budget, greedy; and the sampling head to head
(h2hs): the same few prompts sampled many times at one temperature. Throughput is end to end
(prefill, queueing and decode) and counts only tokens up to EOS: `deepinfer-mac batch` and servers stop
there; the cluster's batch runs decode a fixed budget, so their token dumps are cut at EOS. Per-request speed,
time to first token, J/token, price and tok/s per 1000 USD (results/e5_engines.json: "mac_price_usd" for
a cluster Mac, "price_usd" per engine), a sanity grade of the first answers, and every run that failed
with the tail of its server log (e.g. an engine that does not load on 24 GB). (2) The model that fits in
RAM against the 748B model on the same four Macs: accuracy, makespan and energy of the whole graded
suite, and on the GSM8K + MATH-500 subset the small model's maj@8 against the big model's greedy answer
and maj@8 at the wall time each took (iso-time).

  python experiments/analysis/baselines.py results          -> results/e5_baselines.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_dumps, load_records, load_run  # noqa: E402
from score import REPO, grade  # noqa: E402


def _json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def sanity_accuracy(gen: Path) -> float | None:
    rows = [json.loads(x) for x in gen.read_text().splitlines() if x.strip()]
    if not rows:
        return None
    recs = load_records(rows[0]["prompt_file"], REPO)
    ok = [grade(recs[r["id"]], r["text"], False)[1] for r in rows if r["id"] in recs]
    ok = [x for x in ok if x is not None]
    return round(sum(ok) / len(ok), 3) if ok else None


def useful_tokens(d: Path, cap: int) -> int | None:
    """Tokens up to and including EOS (at most `cap` per sequence) in a run's token dumps."""
    dumps = load_dumps(d)
    if not dumps:
        return None
    return sum(min(len(ids), cap) for dump in dumps for _, _, _, ids, _ in dump.sequences())


def _log_tail(d: Path, n: int = 5) -> str | None:
    """The end of a failed run's server log, else of its harness log."""
    logs = sorted(d.glob("server.log")) + sorted(d.glob("h*/server.log")) + sorted(d.glob("h*/harness_*.log"))
    if not logs:
        return None
    lines = [x for x in logs[0].read_text(errors="replace").splitlines() if x.strip()]
    return "\n".join(lines[-n:]) or None


def _ours_batched(run, man: dict) -> dict | None:
    """Our engine's batch_single (one or more Macs, arm single/dp) or batch_pipe (arm pp) run, end to end."""
    outs = [o for o in run.outputs if o.get("mode") == "single" or "rank" in o]
    if not outs:
        return None
    steps = outs[0]["steps"]
    if man.get("arm") == "pp":
        last = next((o for o in outs if "tok_s_all" in o), outs[-1])
        window = max(o["wall_decode"][1] for o in outs) - min(o["wall_decode"][0] for o in outs)
        prefill = max(o["prefill_s"] for o in outs)
        rows, macs = last["rows"] * last["waves"], len(last["hosts"])
        req = steps / window
        joules = None
    else:
        prefill = max(o["prefill_s"] for o in outs)
        window = max(o["prefill_s"] + o["decode_s"] for o in outs) - prefill
        rows, macs = sum(o["rows"] for o in outs), len(outs)
        req = float(np.median([steps / o["decode_s"] for o in outs]))
        w = [o.get("board_watts") for o in outs]
        joules = sum(x * (o["prefill_s"] + o["decode_s"]) for x, o in zip(w, outs)) if all(w) else None
    wall = prefill + window
    every = rows * (steps + 1)
    useful = useful_tokens(run.dir, steps + 1)
    tokens = useful if useful is not None else every
    return {"arm": man.get("arm"), "macs": macs, "concurrency": rows, "prompts": rows, "wall_s": round(wall, 2),
            "tokens": tokens, "tokens_counted": "to EOS" if useful is not None else "fixed budget",
            "tok_s": round(tokens / wall, 3), "tok_s_fixed_budget": round(every / wall, 3),
            "request_tok_s": round(req, 3), "ttft_s": round(prefill, 2),
            "j_per_token": round(joules / tokens, 4) if joules else None}


ARMS = {"ours": "single", "ours_batch": "batch"}


def head_to_head(res: Path, prefix: str = "e5_h2h_") -> list[dict]:
    cfg = _json(res / "e5_engines.json") or {}
    specs = {e["name"]: e for e in cfg.get("engines", [])}
    mac_price = cfg.get("mac_price_usd")
    out = []
    for d in sorted(res.glob(prefix + "*")):
        man = _json(d / "manifest.json")
        if not d.is_dir() or man is None:
            continue
        name = re.sub(r"_c\d+$", "", d.name[len(prefix):])
        row = {"run": d.name, "status": man.get("status"), "server_host": man.get("server_host") or man.get("hosts")}
        sums = [s for s in map(_json, sorted(d.glob("h*/gen_*.summary.json"))) if s]
        if sums:
            js = sums[0]
            gen = sorted(d.glob("h*/gen_*.jsonl"))
            spec = specs.get(js.get("engine"), {})
            outside = bool(spec.get("ssh"))
            ours = js.get("backend") in ARMS
            row.update({"system": "ours" if ours else js.get("engine"), "arm": ARMS.get(js.get("backend"), "server"),
                        "macs": 1, "concurrency": js.get("concurrency", 1), "prompts": js.get("sequences"),
                        "samples": js.get("samples", 1), "temperature": js.get("temperature"),
                        "wall_s": js.get("wall_s"), "tokens": js.get("gen_tokens"), "tokens_counted": js.get("token_count"),
                        "tok_s": js.get("tok_s"), "request_tok_s": js.get("decode_tok_s_median"),
                        "ttft_s": js.get("ttft_median_s"), "j_per_token": js.get("j_per_token"),
                        "not_started": js.get("not_started"), "note": js.get("note"),
                        "price_usd": spec.get("price_usd", None if outside else mac_price),
                        "accuracy_first": sanity_accuracy(gen[0]) if gen else None})
        elif (b := _ours_batched(load_run(d), man)) is not None:
            row.update({"system": "ours", **b, "price_usd": mac_price * b["macs"] if mac_price else None})
        else:
            row.update({"system": name, "error": man.get("error") or "no output", "log": _log_tail(d)})
            out.append(row)
            continue
        if row.get("price_usd") and row.get("tok_s") is not None:
            row["tok_s_per_kusd"] = round(row["tok_s"] / row["price_usd"] * 1000, 3)
        out.append(row)
    return sorted(out, key=lambda r: (r["system"] != "ours", r.get("macs") or 0, str(r["system"]), r.get("concurrency") or 0))


def _print_h2h(rows: list[dict], title: str):
    print(f"== head to head: {title}; tok/s end to end, to EOS")
    print(f"{'system':12s} {'arm':6s} {'Macs':>4s} {'in flight':>9s} {'tok/s':>8s} {'req tok/s':>9s} {'TTFT s':>7s} "
          f"{'J/tok':>6s} {'USD':>6s} {'tok/s/kUSD':>10s} {'acc':>5s}  where")
    for r in rows:
        if "error" in r:
            print(f"{str(r['system'])[:12]:12s} FAILED ({r['error']})")
            if r.get("log"):
                print("    " + r["log"].replace("\n", "\n    "))
            continue
        f = lambda k, fmt: (fmt % r[k]) if r.get(k) is not None else "-"  # noqa: E731
        print(f"{str(r['system'])[:12]:12s} {str(r['arm'])[:6]:6s} {r['macs']:4d} {r['concurrency']:9d} "
              f"{f('tok_s', '%8.2f'):>8s} {f('request_tok_s', '%9.2f'):>9s} {f('ttft_s', '%7.1f'):>7s} "
              f"{f('j_per_token', '%6.2f'):>6s} {f('price_usd', '%6.0f'):>6s} {f('tok_s_per_kusd', '%10.2f'):>10s} "
              f"{f('accuracy_first', '%5.2f'):>5s}  {r.get('server_host') or ''}"
              + ("" if r.get("status") == "ok" else f"  [{r.get('status')}]"))


def harness_pass(res: Path, tag: str) -> dict | None:
    sums = [_json(p) for p in sorted((res / tag).glob("h*/gen_*.summary.json"))]
    sums = [s for s in sums if s]
    if not sums:
        return None
    wall = max(s["wall_s"] for s in sums)
    joules = sum(s["watts"] * s["wall_s"] for s in sums if s.get("watts"))
    return {"macs": len(sums), "sequences": sum(s["sequences"] for s in sums), "wall_h": round(wall / 3600, 3),
            "gen_tokens": sum(s["gen_tokens"] for s in sums), "energy_kwh": round(joules / 3.6e6, 4) if joules else None}


def micro(score: dict | None, key: str = "mean@1") -> float | None:
    if not score:
        return None
    by = score["by_dataset"]
    n = sum(v["prompts"] for v in by.values() if key in v)
    return round(sum(v[key]["mean"] * v["prompts"] for v in by.values() if key in v) / n, 4) if n else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    args = ap.parse_args()
    res = args.results
    out: dict = {"head_to_head": head_to_head(res), "head_to_head_sampling": head_to_head(res, "e5_h2hs_")}
    if out["head_to_head"]:
        _print_h2h(out["head_to_head"], "distinct prompts, same new-token budget, greedy, thinking off")
    if s := out["head_to_head_sampling"]:
        first = next((r for r in s if "error" not in r), {})
        _print_h2h(s, f"{first.get('samples')} samples per prompt at T = {first.get('temperature')}, same new-token "
                      "budget, thinking off")

    big = _json(res / "e3_base.cost.json")
    small = harness_pass(res, "e5_small")
    small_score = _json(res / "e5_small.score.json")
    if big and small:
        cmp = {"big": {"model": "DeepSeek-V4.1-Flash (out-of-core)", "accuracy": big.get("accuracy_micro"),
                       "wall_h": big["makespan_wall_h"], "energy_kwh": big["energy_kwh"], "prompts": big["prompts"]},
               "small": {"model": "small in-RAM model (e5_small)", "accuracy": micro(small_score), **small}}
        cmp["wall_ratio_big_over_small"] = round(big["makespan_wall_h"] / max(small["wall_h"], 1e-9), 2)
        if small_score:
            cmp["small"]["by_dataset"] = {ds: v["mean@1"]["mean"] for ds, v in small_score["by_dataset"].items()}
        cmp["big"]["by_dataset"] = {ds: v["mean@1"] for ds, v in (big.get("accuracy") or {}).items()}
        out["suite"] = cmp
        print("\n== whole graded suite on the same 4 Macs, greedy")
        for k in ("big", "small"):
            v = cmp[k]
            print(f"  {v['model']:36s} accuracy {v['accuracy']}  wall {v['wall_h']} h  energy {v['energy_kwh']} kWh")
        print(f"  the big model takes {cmp['wall_ratio_big_over_small']}x the small model's wall time")

    majk_big = _json(res / "e3_majk.summary.json")
    majk_small = _json(res / "e5_small_majk.score.json")
    if majk_small:
        p = harness_pass(res, "e5_small_majk")
        rows = {}
        for ds, v in majk_small["by_dataset"].items():
            b = (majk_big or {}).get(ds, {})
            rows[ds] = {"small_maj@8": v.get("maj@8", {}).get("mean"), "small_mean@1": v["mean@1"]["mean"],
                        "big_greedy": b.get("greedy_same_prompts"), "big_maj@8": (b.get("maj@8") or {}).get("mean")}
        out["iso_time"] = {"small_majk_wall_h": p["wall_h"] if p else None, "by_dataset": rows}
        print("\n== GSM8K + MATH-500 subset: does sampling the small model 8x beat the big model's greedy answer?")
        for ds, r in rows.items():
            print(f"  {ds:8s} small maj@8 {r['small_maj@8']}  big greedy {r['big_greedy']}  big maj@8 {r['big_maj@8']}")
        if p:
            print(f"  small maj@8 pass took {p['wall_h']} h on {p['macs']} Macs")
    dst = res / "e5_baselines.json"
    dst.write_text(json.dumps(out, indent=2))
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
