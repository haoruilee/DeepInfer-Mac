"""Build the online order-lookup table from per-request HTTP measurements."""
from pathlib import Path
import json
from statistics import median

PAPER = Path(__file__).resolve().parents[1]
RUNS = PAPER / "logs" / "online"


def load(name):
    run = json.loads((RUNS / f"{name}.json").read_text())
    answers = run["requests"]
    assert [r["id"] for r in answers] == list(range(len(answers)))
    assert run["correct"] == sum(r["answer"] == r["expected"] for r in answers)
    assert run["expert_bytes"] == run["after"]["store_bytes"] - run["before"]["store_bytes"]
    return run


def main():
    groups = {"Serial": [], "Fixed window": [], "I/O window": []}
    for rank in range(4):
        serial, fixed = [load(f"{phase}{rank}") for phase in ("a", "b")]
        if rank % 2:
            serial, fixed = fixed, serial
        optimized = load(f"opt{rank}")
        assert [run["before"]["max_rows"] for run in (serial, fixed, optimized)] == [1, 4, 4]
        for group, run in zip(groups.values(), (serial, fixed, optimized)):
            assert len(run["requests"]) == 12
            assert [r["expected"] for r in run["requests"]] == [r["expected"] for r in serial["requests"]]
            group.append(run)
    lines = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Independent order lookups, four clients per laptop. Correct counts pool the four machines. Other columns are medians across machines of run time, median time to first visible text, 95th percentile response time and total expert payload per run. Times in seconds.}",
             r"\label{tab:online}", r"\begin{tabular}{lrrrrr}\toprule",
             r"Admission & Correct & Wall & First text & P95 & GB \\ \midrule"]
    for label, runs in groups.items():
        total = sum(r["correct"] for r in runs)
        values = [median(r[k] for r in runs) for k in ("seconds", "median_first_text_s", "p95_total_s", "expert_bytes")]
        values[-1] /= 1e9
        lines.append(f"{label} & {total}/48 & " + " & ".join(f"{v:,.1f}" for v in values) + r" \\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    (PAPER / "results_online.tex").write_text("\n".join(lines) + "\n")
    for name, runs in list(groups.items())[1:]:
        print(name, "paired correct/h ratios", [round(r["correct_per_hour"] / s["correct_per_hour"], 3)
                                               for s, r in zip(groups["Serial"], runs)])


if __name__ == "__main__":
    main()
