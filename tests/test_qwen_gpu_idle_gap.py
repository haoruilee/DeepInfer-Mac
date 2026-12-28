"""`GpuIdleGap`: opt-in pacing whose sleep is part of the step time, the wall time and the planner's samples."""
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
pytest.importorskip("mlx.core")
from qwen_slab_engine import GpuIdleGap  # noqa: E402
from test_qwen_online import tokenized_slab  # noqa: E402,F401 (fixture)


class FakeTime:
    def __init__(self):
        self.now, self.sleeps = 100.0, []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


def make(**kw):
    t = FakeTime()
    return GpuIdleGap(clock=t.clock, sleep=t.sleep, **kw), t


def test_off_by_default_and_not_due_at_every_step(monkeypatch):
    monkeypatch.delenv("PIPE_GPU_IDLE_GAP_MS", raising=False)
    monkeypatch.delenv("PIPE_GPU_IDLE_GAP_EVERY_S", raising=False)
    gap, t = make()
    t.now += 60.0
    assert gap.before_step() == 0.0 and t.sleeps == []

    monkeypatch.setenv("PIPE_GPU_IDLE_GAP_MS", "200")
    gap, t = make()
    assert gap.every_s == 10.0
    slept = []
    for _ in range(7):                  # 3.7 s steps, as with 256 rows on one M4
        slept.append(round(gap.before_step(), 3))
        t.now += 3.7
    assert slept == [0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.2]

    for name, bad in (("PIPE_GPU_IDLE_GAP_EVERY_S", "0"), ("PIPE_GPU_IDLE_GAP_EVERY_S", "-1"),
                      ("PIPE_GPU_IDLE_GAP_EVERY_S", "nan"), ("PIPE_GPU_IDLE_GAP_MS", "-5")):
        with monkeypatch.context() as m:
            m.setenv(name, bad)
            with pytest.raises(ValueError, match=name):
                GpuIdleGap()


def test_an_idle_the_pipeline_imposed_counts_when_a_gap_is_due():
    gap, t = make(gap_ms=200, every_s=3)
    t.now += 1.0
    assert gap.before_step(0.5) == 0.0                      # not due: this wait does not restart the period
    t.now += 2.0
    assert gap.before_step(0.05) == pytest.approx(0.15)     # due: only the missing part
    t.now += 3.0
    assert gap.before_step(0.3) == 0.0                      # due, and already idle for long enough
    t.now += 2.9
    assert gap.before_step(0.0) == 0.0                      # that wait started a new period
    assert t.sleeps == [0.15]


@pytest.mark.parametrize("schedule", ["wave", "flexgen"])
def test_the_sleep_is_in_stage_time_wall_time_and_planner_samples(tokenized_slab, tmp_path, schedule):  # noqa: F811
    from deepinfer_mac import scaling as SC
    from experiments.four_mac.report import compare_pipeline, pipeline_tokens

    def run(name, gap_ms):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        procs, dirs = [], [tmp_path / f"{name}{r}" for r in range(2)]
        for r, d in enumerate(dirs):
            d.mkdir()
            env = dict(os.environ, PIPE_TEMP="0", MESH_DIRECT="", PIPE_TOKEN_DUMP=str(d / "tokens_qwen"),
                       PIPE_GPU_IDLE_GAP_MS=str(gap_ms if r == 0 else 0), PIPE_GPU_IDLE_GAP_EVERY_S="0.001")
            with (d / "raw.log").open("w") as log:
                procs.append(subprocess.Popen(
                    [sys.executable, "scripts/qwen_slab_engine.py", "pipe", str(tokenized_slab), str(r),
                     "127.0.0.1,127.0.0.1", "0-2,3-6", "4", "2", "6", "--prompts", "2", "--distinct-waves", "1",
                     "--schedule", schedule, "--port", str(port), "--cache-gb", ".01", "--prompt-len", "8",
                     "--out", str(d / "rank.json")], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT))
        try:
            for p, d in zip(procs, dirs, strict=True):
                assert p.wait(timeout=90) == 0, (d / "raw.log").read_text()
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
        return dirs, [json.loads((d / "rank.json").read_text()) for d in dirs]

    (d_off, off), (d_on, on) = run("off", 0), run("on", 400)
    assert compare_pipeline(pipeline_tokens(d_off), pipeline_tokens(d_on))["exact_ids"] is True
    assert off[0]["gpu_idle_gap_s"] == 0.0 and on[1]["gpu_idle_gap_s"] == 0.0
    gap = on[0]["gpu_idle_gap_s"]
    assert gap > 0.1
    assert on[0]["stage_s"] >= gap                          # what the planner reads
    assert on[1]["itl_p99_s"] >= gap > off[1]["itl_p99_s"]  # what a reader of the last rank sees
    sample, _ = SC.extract_second_half_samples([dict(r, layers=r["stage_layers"]) for r in on])
    assert sum(sample.layer_compute_s) + sum(sample.layer_wait_s) == pytest.approx(on[0]["stage_s"], abs=1e-3)
