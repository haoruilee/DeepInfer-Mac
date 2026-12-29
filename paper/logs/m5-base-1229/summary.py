"""Recompute equal-shape medians, pair wins and peak deltas from the JSONL beside this file."""
import json
from pathlib import Path
from statistics import median


def read(name):
    return [json.loads(line) for line in Path(__file__).with_name(name + ".jsonl").read_text().splitlines()]


def report(name, part):
    rows = [row for row in read(name) if row["part"] == part]
    full = name in ("forward", "reverse")
    assert len(rows) == (19 if full else 1)
    wins = pairs = 0
    pct, peaks, shapes = [], [], []
    for row in rows:
        assert row["exact"] and row["device"] == "Apple M5"
        a, b = (row["trials_us"][mode] for mode in ("stock", "split"))
        assert len(a) == len(b) == row["pairs"] == (40 if full else 80)
        wins += sum(y < x for x, y in zip(a, b))
        pairs += len(a)
        pct.append(100 * (1 - median(b) / median(a)))
        peak = row["peak_extra_bytes"]
        peaks.append(peak["split"] - peak["stock"])
        shapes.append((row["capture"], row["rows"], row["keys"]))
    assert len(set(shapes)) == len(rows)
    print(name, part, f"{median(pct):+.2f}%", f"{sum(v > 0 for v in pct)}/{len(rows)}",
          f"{wins}/{pairs}", min(peaks), max(peaks))
    for shape, gain, row in zip(shapes, pct, rows):
        if gain <= 0 or shape[1:] in ((4, 262272), (1, 131200)):
            print(" ", shape[1:], row["median_us"], f"{gain:+.2f}%")
    return shapes


if __name__ == "__main__":
    for part in ("select", "indexer"):
        forward = report("forward", part)
        reverse = report("reverse", part)
        assert forward == reverse[::-1]
        for prefix in ("focus", "first"):
            for i in range(1, 4):
                report(f"{prefix}{i}", part)
    for part in ("select", "indexer", "visibility", "fp4"):
        group = [row for row in read("dispatch") if row["part"] == part]
        print(part, len(group), *(sum(row[k] for row in group) for k in ("packed", "equal_bf16", "equal_ids")))
    coverage = read("coverage")
    assert len(coverage) == len({(r["capture"], r["batch"]) for r in coverage}) == 48
    print("coverage", *(sum(r[k] for r in coverage) for k in ("batches", "equal_bf16", "equal_ids")))
