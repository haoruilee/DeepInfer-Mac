"""Audit the saved replays and print per-shape timing summaries. Standard library only."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    return [json.loads(line) for line in (ROOT / (name + ".jsonl")).read_text().splitlines()]


def report(run):
    data = read(f"run-{run}")
    assert all(r["exact"] for r in data)
    for part in ("indexer", "select"):
        rows = [r for r in data if r["part"] == part]
        shapes = {(r["rows"], r["keys"]) for r in rows}
        assert len(shapes) == len(rows) == (19, 34, 73, 73)[run - 1]
        if run >= 3:
            assert shapes == {(n, k) for n in range(9, 33) for k in (131200, 196736, 262272)} | {(16, 196693)}
        gains = []
        faster = pairs = 0
        for r in rows:
            raw, m = r["trials_us"], r["median_us"]
            for mode in ("stock", "split"):
                assert len(raw[mode]) == r["pairs"]
                assert round(median(raw[mode]), 2) == m[mode]
            faster += sum(a > b for a, b in zip(raw["stock"], raw["split"]))
            pairs += r["pairs"]
            gains.append(100 * (1 - m["split"] / m["stock"]))
            if gains[-1] <= 0:
                print(f"  {part} {r['rows']} x {r['keys']}: {gains[-1]:+.2f}% reduction")
        print(f"{run} {part:7}  {sum(x > 0 for x in gains)}/{len(rows)} lower medians, "
              f"median reduction {median(gains):.2f}%, {faster}/{pairs} pairs faster")


if __name__ == "__main__":
    for n in range(1, 5):
        report(n)
    checks = read("dispatch")
    print("Traces / packed calls / BF16 values / IDs:", len(checks),
          *(sum(r[k] for r in checks) for k in ("packed", "equal_bf16", "equal_ids")))
    for width in (131200, 196736, 262272):
        sweep = [r for r in read("sweep") if r["keys"] == width]
        print(width, "selector latency reduction vs 8 partitions (%)",
              {p: round(median(100 * (1 - r["med"][p] / r["med"]["8"]) for r in sweep), 2)
               for p in sweep[0]["med"] if p != "0"})
