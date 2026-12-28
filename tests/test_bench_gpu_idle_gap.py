"""Pure parts of the GPU idle-gap probe and of the non-root SoC trace (no GPU, no macOS libraries)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_gpu_idle_gap as B  # noqa: E402
import soc_trace as S  # noqa: E402

M4_GPU_HZ = [0, 338, 618, 796, 928, 952, 1056, 1053, 1170, 1152, 1278, 1204, 1338, 1326, 1470, 1578]
M4_GPU_HZ = [f * 1_000_000 for f in M4_GPU_HZ]


@pytest.mark.parametrize("text, want", [
    ("dense", (0.0, 0.0)), ("io8", (0.008, 0.0)), ("io8+gap200", (0.008, 0.2)),
    ("dense+gap150", (0.0, 0.15)), ("io2.5+gap100", (0.0025, 0.1)),
])
def test_parse_pattern(text, want):
    assert B.parse_pattern(text) == pytest.approx(want)


@pytest.mark.parametrize("text", ["", "io", "gap200", "io8+gap", "dense+io8"])
def test_parse_pattern_rejects(text):
    with pytest.raises(ValueError):
        B.parse_pattern(text)


class FakeTime:
    def __init__(self):
        self.now, self.sleeps = 1000.0, []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(round(s, 6))
        self.now += s


def test_run_pattern_paces_units_pauses_and_gaps():
    t = FakeTime()

    def unit():
        t.now += 0.020

    rows = B.run_pattern(unit, pause_s=0.005, gap_s=0.2, every_s=3.0, seconds=10.0,
                         clock=t.clock, sleep=t.sleep, timer=t.clock)
    assert len(rows) >= 9
    assert all(r["unit_ms"] == pytest.approx(20.0) for r in rows)
    assert t.sleeps.count(0.2) == 3                       # one gap per 3 s inside 10 s
    assert 0.70 < rows[0]["duty"] < 0.81                  # 20 ms of work per 25 ms, less the gap seconds


def test_window_weights_by_units():
    rows = [{"t": 11.0, "since_s": 1.0, "units": 10, "unit_ms": 10.0, "duty": 0.5},
            {"t": 12.0, "since_s": 2.0, "units": 30, "unit_ms": 20.0, "duty": 0.7},
            {"t": 13.0, "since_s": 3.0, "units": 10, "unit_ms": 40.0, "duty": 0.9}]
    w = B.window(rows, 2.0, 3.0)
    assert w["unit_ms"] == pytest.approx(25.0)
    assert w["duty"] == pytest.approx(0.8)
    assert (w["t0"], w["t1"]) == (11.0, 13.0)
    assert B.window(rows, 5.0, 6.0) == {}


def test_gpu_on_time_mhz():
    mhz, top, on = S.gpu_on_time_mhz({"OFF": 0.25, "P15": 0.60, "P2": 0.15}, M4_GPU_HZ)
    assert mhz == pytest.approx((1578 * 0.60 + 618 * 0.15) / 0.75)
    assert top == pytest.approx(0.8)
    assert on == pytest.approx(0.75)
    assert S.gpu_on_time_mhz({"OFF": 1.0}, M4_GPU_HZ) == (0.0, 0.0, 0.0)


def test_summarize_selects_window_and_weights_by_dt():
    samples = [
        {"t": 10.0, "dt": 1.0, "W_GPU": 8.0, "GPUPH": {"res": {"OFF": 0.5, "P15": 0.5}}, "temp_c": {"die": 50.0}, "pressure": 0},
        {"t": 11.0, "dt": 1.0, "W_GPU": 2.0, "GPUPH": {"res": {"P2": 1.0}}},
        {"t": 30.0, "dt": 1.0, "W_GPU": 99.0, "GPUPH": {"res": {"P15": 1.0}}},
    ]
    out = S.summarize(samples, M4_GPU_HZ, 9.5, 11.5)
    assert out["gpu_w"] == pytest.approx(5.0)
    assert out["gpu_on"] == pytest.approx(0.75)
    assert out["gpu_mhz"] == pytest.approx((1578 * 0.25 + 618 * 0.5) / 0.75, abs=0.1)
    assert out["gpu_top_state_pct"] == pytest.approx(100 * 0.25 / 0.75, abs=0.1)
    assert out["temp_max_c"] == 50.0 and out["pressure_max"] == 0
    assert S.summarize(samples, M4_GPU_HZ, 100.0, 200.0) == {}
