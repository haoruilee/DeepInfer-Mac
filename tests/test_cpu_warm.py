"""The keep-warm helper is active only while its caller is blocked inside `KeepWarm.array`."""

import time

import numpy as np
import pytest

from deepinfer_mac.cpu_warm import KeepWarm, from_env


class Slow:
    """Stands in for a lazy MLX array: converting it blocks with the GIL released."""

    def __init__(self, seconds):
        self.seconds = seconds

    def __array__(self, dtype=None, copy=None):
        time.sleep(self.seconds)
        return np.arange(3)


@pytest.fixture
def expert_file(tmp_path):
    path = tmp_path / "L00.bin"
    path.write_bytes(bytes(1 << 20))
    return path


def cpu_seconds(action):
    start = time.process_time()
    result = action()
    return time.process_time() - start, result


def test_no_thread_until_first_use(expert_file):
    warm = KeepWarm(expert_file)
    assert not warm.alive()
    warm.close()


def test_reads_only_while_the_caller_waits(expert_file):
    warm = KeepWarm(expert_file)
    try:
        out = warm.array(Slow(0.2))
        assert out.tolist() == [0, 1, 2]
        time.sleep(0.05)  # the read in flight when the caller returned may still finish
        first = warm.reads
        assert first > 10  # the helper read while the caller slept
        time.sleep(0.2)
        assert warm.reads == first  # parked between calls
        warm.array(Slow(0.2))
        assert warm.reads > first + 10  # wakes again
    finally:
        warm.close()
    assert not warm.alive()


def test_spins_only_while_the_caller_waits():
    warm = KeepWarm()
    try:
        used, out = cpu_seconds(lambda: warm.array(Slow(0.3)))
        assert out.tolist() == [0, 1, 2]
        assert used > 0.15  # one core busy while the caller slept
        used, _ = cpu_seconds(lambda: time.sleep(0.2))
        assert used < 0.05  # parked between calls
        assert warm.reads == 0
    finally:
        warm.close()
    assert not warm.alive()


def test_ticks_only_while_the_caller_waits():
    warm = KeepWarm(tick=True)
    try:
        used, out = cpu_seconds(lambda: warm.array(Slow(0.3)))
        assert out.tolist() == [0, 1, 2]
        first = warm.ticks
        assert first > 100  # woke again and again while the caller slept
        assert used < 0.15  # and did no work in between
        time.sleep(0.2)
        assert warm.ticks <= first + 1  # parked between calls
        assert warm.reads == 0
    finally:
        warm.close()
    assert not warm.alive()


def test_parks_when_the_conversion_raises(expert_file):
    class Broken:
        def __array__(self, dtype=None, copy=None):
            raise RuntimeError("metal")

    warm = KeepWarm(expert_file)
    try:
        with pytest.raises(RuntimeError):
            warm.array(Broken())
        time.sleep(0.05)
        seen = warm.reads
        time.sleep(0.2)
        assert warm.reads == seen
    finally:
        warm.close()


def test_array_after_close_is_plain_numpy(expert_file):
    warm = KeepWarm(expert_file)
    warm.array(Slow(0.01))
    warm.close()  # joins the helper, so no read is in flight after this
    seen = warm.reads
    assert warm.array(Slow(0.1)).tolist() == [0, 1, 2]
    assert warm.reads == seen
    assert not warm.alive()


def test_from_env_is_opt_in(monkeypatch, expert_file):
    monkeypatch.delenv("DEEPINFER_KEEP_WARM", raising=False)
    assert from_env(expert_file) is None
    monkeypatch.setenv("DEEPINFER_KEEP_WARM", "0")
    assert from_env(expert_file) is None
    monkeypatch.setenv("DEEPINFER_KEEP_WARM", "1")
    warm = from_env(expert_file)
    assert isinstance(warm, KeepWarm) and warm.read_from == expert_file
    warm.close()
    monkeypatch.setenv("DEEPINFER_KEEP_WARM", "spin")
    warm = from_env(expert_file)
    assert isinstance(warm, KeepWarm) and warm.read_from is None
    warm.close()
    monkeypatch.setenv("DEEPINFER_KEEP_WARM", "tick")
    warm = from_env(expert_file)
    assert isinstance(warm, KeepWarm) and warm.tick and warm.read_from is None
    warm.close()
