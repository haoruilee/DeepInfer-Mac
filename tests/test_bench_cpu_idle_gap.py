"""`scripts/bench_cpu_idle_gap.py` runs without a model and reports one row per sleep length."""

import json
import platform
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_cpu_idle_gap.py"
apple_silicon = pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64", reason="reads Apple silicon thread counters")


def run(*args):
    out = subprocess.run([sys.executable, str(SCRIPT), "--seconds", "0.1", "--settle", "0.05", "--json", *args],
                         capture_output=True, text=True, timeout=60, check=True).stdout
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


@apple_silicon
def test_one_row_per_sleep_length():
    rows = run("--gap-us", "0", "200")
    setup, measured = rows[0], [r for r in rows if r["kind"] == "row"]
    assert setup["kind"] == "setup" and setup["helper"] == "none"
    assert [r["gap_us"] for r in measured] == [0, 200]
    assert measured[0]["idle_us"] < 5 and measured[1]["idle_us"] >= 200  # asked sleeps are a lower bound
    assert all(r["bursts"] > 10 and r["burst_us"] > 0 for r in measured)


@apple_silicon
def test_helper_thread_ticks_and_child_helper_exits():
    rows = run("--gap-us", "500", "--tick", "50")
    assert "sleeps of 50 us in a thread" in rows[0]["helper"]
    assert rows[-1]["ticks"] > 100
    rows = run("--gap-us", "500", "--tick", "50", "--tick-process")
    assert "child process" in rows[0]["helper"]
    left = subprocess.run(["pgrep", "-f", "bench_cpu_idle_gap.py --tick-child"], capture_output=True, text=True).stdout.split()
    assert not left
