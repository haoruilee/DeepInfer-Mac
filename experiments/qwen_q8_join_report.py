"""Summarize JSONL from qwen_q8_join_ab.py --factorial using the standard library."""

import json
import sys
from collections import defaultdict
from statistics import median


def check(condition, message):
    if not condition:
        raise ValueError(message)


def report(records):
    groups = defaultdict(list)
    seeds = set()
    for r in records:
        key = (r["history"], r["chunk"], r["slabs"], r["slab_tokens"])
        length, chunk, count, cap = key
        check(0 < count <= 16 and count == (length - 1) // cap + 1 and chunk > 1, "shape")
        check((key, r["seed"]) not in seeds, "duplicate run")
        seeds.add((key, r["seed"]))
        cost, trials = r["join_cost"], r["trials"]
        check(cost["factory_miss"], "use a fresh process for each slab count")
        check(cost["first_ns"] == cost["factory_ns"] + cost["first_eval_ns"], "first call")
        check(cost["median_hot_ns"] == median(cost["hot_ns"]) and min(cost["hot_ns"]) > 0, "hot")
        reps = len(cost["hot_ns"])
        check(reps % 4 == 0 and len(trials) == 4 * reps, "incomplete cycle")
        for i in range(reps):
            order = ("ABDC", "BCAD", "CDBA", "DACB")[(i + r["seed"]) % 4]
            for arm, t in zip(order, trials[4*i:4*i+4]):
                check((i, order, arm) == (t["rep"], t["order"], t["arm"]), "order")
                check(t["ns"] > 0 and t["peak_delta_bytes"] >= 0 and not t["bit_mismatches"], "trial")
        groups[key].append(r)
    check(groups, "empty file")
    print("History + chunk | Slabs | First join ms | Hot join ms | A / B / C / D ms | Peak MiB | D < B")
    print("---|---:|---:|---:|---|---|---:")
    for (length, chunk, count, _), rows in sorted(groups.items()):
        first = median(r["join_cost"]["first_ns"] for r in rows)
        hot = median(t for r in rows for t in r["join_cost"]["hot_ns"])
        times, peaks = {}, []
        for arm in "ABCD":
            cells = [t for r in rows for t in r["trials"] if t["arm"] == arm]
            times[arm] = [t["ns"] for t in cells]
            peaks.append(max(t["peak_delta_bytes"] for t in cells))
        wins = sum(d < b for d, b in zip(times["D"], times["B"]))
        ms = " / ".join(f"{median(v)/1e6:.3f}" for v in times.values())
        peak = " / ".join(f"{x/2**20:.3f}" for x in peaks)
        print(f"{length} + {chunk} | {count} | {first/1e6:.3f} | {hot/1e6:.3f} | "
              f"{ms} | {peak} | {wins}/{len(times['D'])}")


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as source:
        report(json.loads(line) for line in source)
