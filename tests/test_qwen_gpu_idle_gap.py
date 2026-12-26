"""`GpuIdleGap`: opt-in pacing that leaves one contiguous GPU-idle gap before a step."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("mlx.core")
from qwen_slab_engine import GpuIdleGap  # noqa: E402


class FakeTime:
    def __init__(self):
        self.now, self.sleeps = 100.0, []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


def make(gap_ms, every_s=0.0):
    t = FakeTime()
    return GpuIdleGap(gap_ms, every_s, clock=t.clock, sleep=t.sleep), t


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("PIPE_GPU_IDLE_GAP_MS", raising=False)
    monkeypatch.delenv("PIPE_GPU_IDLE_GAP_EVERY_S", raising=False)
    t = FakeTime()
    gap = GpuIdleGap(clock=t.clock, sleep=t.sleep)
    assert gap.gap_s == 0.0
    assert gap.before_step(0.0) == 0.0 and t.sleeps == []


@pytest.mark.parametrize("raw, want", [("200", 0.2), ("0", 0.0), ("-50", 0.0), ("", 0.0), ("abc", 0.0)])
def test_env_parsing(monkeypatch, raw, want):
    monkeypatch.setenv("PIPE_GPU_IDLE_GAP_MS", raw)
    assert GpuIdleGap().gap_s == pytest.approx(want)


def test_every_step_sleeps_only_the_missing_part():
    gap, t = make(200)
    assert gap.before_step(0.0) == pytest.approx(0.2)       # busy stage: the whole gap
    assert gap.before_step(0.05) == pytest.approx(0.15)     # the pipeline already idled 50 ms
    assert gap.before_step(0.2) == 0.0                      # a long enough wait costs nothing
    assert gap.before_step(1.0) == 0.0
    assert t.sleeps == [0.2, 0.15]
    assert gap.slept_s == pytest.approx(0.35)


def test_period_skips_steps_until_due():
    gap, t = make(200, every_s=3.0)
    slept = []
    for _ in range(6):                  # six busy 1.1 s steps
        slept.append(gap.before_step(0.0))
        t.now += 1.1
    # due at the first step, then once 3.0 s have passed since that gap ended
    assert [round(x, 3) for x in slept] == [0.2, 0.0, 0.0, 0.2, 0.0, 0.0]


def test_natural_wait_counts_only_when_a_gap_is_due():
    gap, t = make(200, every_s=20.0)
    assert gap.before_step(0.0) == pytest.approx(0.2)     # first step
    t.now += 19.0
    assert gap.before_step(0.5) == 0.0   # inside the period: this wait does not restart it
    t.now += 1.5
    assert gap.before_step(0.05) == pytest.approx(0.15)   # due at 20.5 s: top up the 50 ms wait
    t.now += 20.5
    assert gap.before_step(0.3) == 0.0   # due, and the pipeline's own wait is long enough
    t.now += 19.0
    assert gap.before_step(0.0) == 0.0   # 19 s after that wait: not due
    t.now += 1.5
    assert gap.before_step(0.0) == pytest.approx(0.2)
    assert t.sleeps == [0.2, 0.15, 0.2]
