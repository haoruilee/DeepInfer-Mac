"""Compare complete flat/tree pairs; charge all seconds, including startup, on both sides."""
import csv
import re
import sys
from pathlib import Path
from statistics import median


def report(directory):
    with (directory / "summary.csv").open() as f:
        runs = {row["run"]: row for row in csv.DictReader(f)}
    lines = ["# Four-replica sampling sweep", "",
             "512 samples per replica, 24-token limit. Ratios above 1 favor prefix sharing. "
             "Distinct strings are counted across all four outputs of each run.", "",
             "| Prompt | Seed | Flat tok/s | Tree tok/s | Speedup | Distinct strings/s ratio | Row reduction factor | Tree/flat expert bytes |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    paired = {}
    for name, tree in runs.items():
        match = re.fullmatch(r"(\w+)_tree_(\d+)", name)
        if not match:
            continue
        task, seed = match.groups()
        flat = runs.get(f"{task}_flat_{seed}")
        if not flat:
            continue
        speedup = float(tree["tok_s"]) / float(flat["tok_s"])
        distinct = float(tree["distinct_s"]) / float(flat["distinct_s"])
        reduction = float(flat["physical_rows"]) / float(tree["physical_rows"])
        traffic = float(tree["read_gb"]) / float(flat["read_gb"])
        paired.setdefault(task, []).append(speedup)
        lines.append(f"| {task} | {seed} | {flat['tok_s']} | {tree['tok_s']} | {speedup:.2f} | "
                     f"{distinct:.2f} | {reduction:.2f} | {traffic:.2f} |")
    lines += ["", "## Paired throughput ratios", ""]
    for task, ratios in paired.items():
        lines.append(f"- {task}: median {median(ratios):.2f}×, range {min(ratios):.2f}–{max(ratios):.2f}× "
                     f"({len(ratios)} pairs).")
    lines += ["", "## Width and depth", "", "| Run | Tokens | Wall s | tok/s | Distinct strings | Peak GiB |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, r in runs.items():
        if not re.search('_(tree|flat)_', name):
            lines.append(f"| {name} | {r['tokens']} | {r['seconds']} | {r['tok_s']} | {r['distinct']} | {r['peak_gib']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder / "report.md").write_text(report(folder))
