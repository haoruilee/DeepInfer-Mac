"""Validate the run matrix and print shape-weighted results using the standard library."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    return [json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text().splitlines()]


def report(name, pairs, counts):
    expected = {(r, n) for n in (131200, 196736, 262272) for r in counts}
    if 16 in counts:
        expected.add((16, 196693))
    data = read(name)
    for part in ("select", "indexer"):
        rows = [x for x in data if x["part"] == part]
        assert len(rows) == len(expected) and {(x["rows"], x["keys"]) for x in rows} == expected
        deltas, increases, wins = [], [], 0
        for x in rows:
            assert x["device"] == "Apple M5 Pro" and x["pairs"] == pairs and x["exact"]
            a, b = (x["trials_us"][k] for k in ("stock", "split"))
            assert len(a) == len(b) == pairs and min(a + b) > 0
            # Use the driver's medians, calculated before per-trial rounding.
            ma, mb = (x["median_us"][k] for k in ("stock", "split"))
            assert max(abs(ma - median(a)), abs(mb - median(b))) < .06
            delta = 100 * (1 - mb / ma)
            deltas.append(delta)
            wins += sum(s < t for t, s in zip(a, b))
            mem = x["peak_extra_bytes"]
            increases.append(mem["split"] - mem["stock"])
            if x["rows"] == 8 and part == "indexer":
                print(f"  {x['keys']} keys, 8 rows: {ma} -> {mb} us ({delta:+.2f}%)")
        print(name, part, f"median reduction {median(deltas):.2f}%,",
              f"faster {sum(v > 0 for v in deltas)}/{len(rows)} shapes,",
              f"{wins}/{pairs * len(rows)} pairs, peak delta B [{min(increases)}, {max(increases)}]")


if __name__ == "__main__":
    for run in ("forward", "descending"):
        report(run, 20, (1, 2, 4, 8, 9, 16))
    for i in (1, 2, 3):
        report(f"rows8-{i}", 50, (8,))
    traces = read("dispatch")
    for part in ("select", "indexer", "visibility", "fp4"):
        cases = [r for r in traces if r["part"] == part]
        print(part, "packed", sum(r["packed"] for r in cases), "of", len(cases),
              "BF16", sum(r["equal_bf16"] for r in cases), "IDs", sum(r["equal_ids"] for r in cases))
    cutoff = {(r["rows"], r["width"], r["slot"], r["scorer"]): r for r in traces if r["part"] == "fp4"}
    assert len(cutoff) == 25
    for x in read("fp4"):
        for scorer, result in x["results"].items():
            r = cutoff[x["rows"], x["keys"], x["slot"], scorer]
            assert r["last_id"] == result["last_id"] and r["at_slot"] == result["score"]
