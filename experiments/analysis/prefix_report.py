"""Reduce completed prefix_cluster runs, charging the slowest replica's wall time."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import sys


def summarize(path):
    stats = [json.loads(file.read_text()) for file in sorted(path.glob("r[0-9]*.json")) if not file.name.endswith(".summary.json")]
    result = json.loads((path / "result.json").read_text())
    counts = Counter()
    tokens = 0
    for r in stats:
        ids = set()
        raw = path / f"r{r['rank']}.jsonl"
        with (raw.open() if raw.exists() else gzip.open(str(raw) + ".gz", "rt")) as f:
            for line in f:
                row = json.loads(line)
                ids.add(row["sample"])
                counts[row["text"]] += 1
                tokens += row["n_tokens"]
        assert ids == set(range(r["samples"]))
    assert tokens == result["tokens"] and sum(counts.values()) == sum(r["samples"] for r in stats)
    seconds = max(r["elapsed_s"] for r in stats)
    assert seconds == result["seconds"]
    logical = sum(r["steps"] * r["mean_live_rows"] for r in stats)
    physical = sum(sum(r["prefix_rows"]) for r in stats) if result["coalesce"] else logical
    return dict(run=path.name, replicas=len(stats), samples=sum(counts.values()), tokens=tokens,
                seconds=round(seconds, 3), tok_s=round(tokens / seconds, 2), distinct=len(counts),
                distinct_s=round(len(counts) / seconds, 3), top_count=max(counts.values()),
                logical_rows=round(logical), physical_rows=round(physical),
                read_gb=round(sum(r["read_gb"] for r in stats), 2),
                peak_gib=max(r["peak_gib"] for r in stats))


if __name__ == "__main__":
    writer = None
    for path in sys.argv[1:]:
        row = summarize(Path(path))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
