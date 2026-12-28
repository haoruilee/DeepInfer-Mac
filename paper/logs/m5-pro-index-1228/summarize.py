"""Audit the archived runs and recompute comparisons without MLX."""
import json
from collections import Counter
from pathlib import Path
from statistics import median


def read(name):
    return [json.loads(line) for line in Path(__file__).with_name(name + ".jsonl").read_text().splitlines()]


def compare(data, part, before, after):
    delta = []
    wins = pairs = 0
    for rec in data:
        t = rec["trials_us"]
        if rec["part"] == part and before in t and after in t:
            delta.append(100 * (1 - median(t[after]) / median(t[before])))
            wins += sum(a < b for a, b in zip(t[after], t[before], strict=True))
            pairs += len(t[after])
    print(f"{part:7} {before:6} -> {after:10} {median(delta):6.2f}%  "
          f"{sum(d > 0 for d in delta)}/{len(delta)} shapes, {wins}/{pairs} pairs")


def main():
    previous, last_controls = [], []
    n_ids = 0
    for name in ("forward", "reverse"):
        records = read(name)
        controls = [d for d in records if d["part"] == "cancellation"]
        data = [d for d in records if d["part"] != "cancellation"]
        shapes = [(d["capture"], d["rows"]) for d in data if d["part"] == "indexer"]
        assert len(data) == 38 and len(shapes) == len(set(shapes)) == 19
        assert shapes == [(d["capture"], d["rows"]) for d in data if d["part"] == "select"]
        if previous:
            assert shapes == previous[::-1] and controls == last_controls
        previous, last_controls = shapes, controls
        for rec in data:
            trials = rec["trials_us"]
            assert rec["keys"] == rec["visible_max"] and rec["pairs"] == 20
            assert set(trials) == set(rec["mismatches_vs_stock_and_capture"])
            for mode, samples in trials.items():
                assert len(samples) == 20 and min(samples) > 0
                assert rec["median_us"][mode] == round(median(samples), 2)
                assert rec["mismatches_vs_stock_and_capture"][mode] == [0, 0]
                n_ids += rec["rows"] * 512 * len(samples)
        print(name)
        compare(data, "select", "stock", "packed")
        for before, after in (("stock", "packed"), ("stock", "short"), ("stock", "both"),
                              ("stock", "mpp"), ("stock", "mpp_packed"), ("mpp", "mpp_packed")):
            compare(data, "indexer", before, after)
        example, = (d for d in data if d["part"] == "indexer" and d["rows"] == 8 and d["keys"] == 262272)
        print("8 x 262272, us:", example["median_us"], "extra B:", example["peak_extra_bytes"])
    assert len(controls) == 153
    print("timed ID positions:", n_ids)
    bad = Counter()
    for case in controls:
        for mode, metrics in case["results"].items():
            assert metrics["packed_vs_same_scores"] == 0
            if metrics["vs_stock"]:
                bad[mode, case["rows"], case["dim"]] += 1
    print("controls differing from stock by (scorer, rows, dim):", dict(bad))
    full = read("all-rows")
    assert len({(r["capture"], r["rows"]) for r in full}) == len(full) == 12
    assert all(d["queries"] == 256 for d in full)
    assert all(not any(m.values()) for d in full for m in d["mismatches"].values())
    print("scores per scorer:", sum(d["scores"] for d in full),
          "ID positions per mode:", sum(d["queries"] * 512 for d in full))


if __name__ == "__main__":
    main()
