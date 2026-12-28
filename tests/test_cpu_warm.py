"""The keep-warm helper is active only while its caller is blocked inside `KeepWarm.array`."""

import threading
import time

import numpy as np
import pytest

from deepinfer_mac.cpu_warm import KeepWarm, from_env
from experiments.keep_warm_variants import ReadWarm, SpinWarm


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


def test_no_thread_until_first_use():
    warm = KeepWarm()
    assert not warm.alive()
    warm.close()


def test_ticks_only_while_the_caller_waits():
    warm = KeepWarm()
    try:
        used, out = cpu_seconds(lambda: warm.array(Slow(0.3)))
        assert out.tolist() == [0, 1, 2]
        first = warm.ticks
        assert first > 100  # woke again and again while the caller slept
        assert used < 0.15  # and did no work in between
        time.sleep(0.2)
        assert warm.ticks <= first + 1  # parked between calls
        warm.array(Slow(0.2))
        assert warm.ticks > first + 100  # wakes again
    finally:
        warm.close()
    assert not warm.alive()


def test_parks_when_the_conversion_raises():
    class Broken:
        def __array__(self, dtype=None, copy=None):
            raise RuntimeError("metal")

    warm = KeepWarm()
    try:
        with pytest.raises(RuntimeError):
            warm.array(Broken())
        time.sleep(0.05)
        seen = warm.ticks
        time.sleep(0.2)
        assert warm.ticks == seen
    finally:
        warm.close()


def test_array_after_close_is_plain_numpy():
    warm = KeepWarm()
    warm.array(Slow(0.01))
    warm.close()  # joins the helper, so nothing is in flight after this
    seen = warm.ticks
    assert warm.array(Slow(0.1)).tolist() == [0, 1, 2]
    assert warm.ticks == seen
    assert not warm.alive()


def test_close_during_conversion_does_not_lose_shutdown_wakeup(monkeypatch):
    warm = KeepWarm()
    waking = threading.Event()
    converting = threading.Event()
    finish = threading.Event()

    def wake():
        waking.set()
        assert finish.wait(2)

    class Blocked:
        def __array__(self, dtype=None, copy=None):
            assert converting.wait(2)
            return np.arange(3)

    monkeypatch.setattr(warm, "_wake", wake)
    caller = threading.Thread(target=warm.array, args=(Blocked(),))
    caller.start()
    assert waking.wait(2)
    join = warm._thread.join

    def join_after_conversion():
        # close has signalled shutdown. Force array's finally to run before
        # the helper finishes its current tick and checks the park condition.
        converting.set()
        caller.join(2)
        finish.set()
        join(1)

    monkeypatch.setattr(warm._thread, "join", join_after_conversion)
    warm.close()
    assert not caller.is_alive()
    assert not warm.alive()


def test_the_option_starts_the_sleeping_helper_and_nothing_else(monkeypatch):
    monkeypatch.delenv("DEEPINFER_KEEP_WARM", raising=False)
    assert from_env() is None
    for off in ("0", "", "false", "read", "spin"):  # the diagnostic variants cannot be selected here
        monkeypatch.setenv("DEEPINFER_KEEP_WARM", off)
        assert from_env() is None
    for on in ("1", "true", "tick"):
        monkeypatch.setenv("DEEPINFER_KEEP_WARM", on)
        warm = from_env()
        assert type(warm) is KeepWarm
        warm.close()


def test_diagnostic_reader_reads_only_while_the_caller_waits(expert_file):
    warm = ReadWarm(expert_file)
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
    assert not warm.alive() and warm.ticks == 0


def test_diagnostic_spinner_spins_only_while_the_caller_waits():
    warm = SpinWarm()
    try:
        used, out = cpu_seconds(lambda: warm.array(Slow(0.3)))
        assert out.tolist() == [0, 1, 2]
        assert used > 0.15  # one core busy while the caller slept
        used, _ = cpu_seconds(lambda: time.sleep(0.2))
        assert used < 0.05  # parked between calls
    finally:
        warm.close()
    assert not warm.alive() and warm.ticks == 0


def test_diagnostic_variants_replace_the_helper_of_a_model_built_afterwards(monkeypatch, expert_file):
    """`install` wraps the model constructor; the engine itself never builds a reader or a spinner."""
    import sys
    import types

    from experiments import keep_warm_variants

    class Layer:
        keep_warm = None

    class Model:
        def __init__(self, helper):
            self.root, self.layers, self.keep_warm = expert_file.parent.parent, {0: Layer(), 1: Layer()}, helper

    (expert_file.parent.parent / "experts").mkdir(exist_ok=True)
    (expert_file.parent.parent / "experts" / "L01.bin").write_bytes(bytes(1 << 16))
    monkeypatch.setitem(sys.modules, "qwen_slab_engine", types.SimpleNamespace(QwenSlabModel=Model))
    keep_warm_variants.install("read")
    shipped = KeepWarm()
    model = Model(shipped)
    assert isinstance(model.keep_warm, ReadWarm) and model.keep_warm.read_from.name == "L01.bin"
    assert all(layer.keep_warm is model.keep_warm for layer in model.layers.values())
    assert shipped._closed  # the helper the option built is shut down, not left beside the variant
    model.keep_warm.close()
