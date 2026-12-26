"""Exercise mixed-length Q8 resize with no downloaded weights."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from scripts import qwen_slab_engine as qwen
from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint


FLAG = "DEEPINFER_Q8_RAGGED_RESIZE"


@pytest.mark.parametrize("cap", [16, 64, 4096])
def test_q8_resize_copies_live_words_and_zeros_tails(monkeypatch, cap):
    monkeypatch.setenv(FLAG, "1")
    a = SimpleNamespace(n_kv_heads=3, head_dim=128)
    state = qwen.RollingKVState(a, 2, 4, kv_bits=8)
    state.capacity, state.max_cap = 8, 32
    # Include a repeated length, nonmonotone sources, an empty prefix and
    # an unassigned destination. Unused old words are intentionally nonzero.
    moves = [(3, 7, 15), (0, 5, 16), (2, 1, 15), (4, 3, 0)]
    shape = (8, a.n_kv_heads, 32, state.width)
    data = mx.arange(1, int(np.prod(shape)) + 1, dtype=mx.uint32).reshape(shape)
    expected = {}
    for j, cache in enumerate((state.k_cache, state.v_cache)):
        for i in (2, 3):
            cache[i] = data + (i + 10 * j) * 100000
            ref = mx.zeros((5, a.n_kv_heads, cap, state.width), mx.uint32)
            for dst, src, n in moves:
                ref[dst, :, :n] = cache[i][src, :, :n]
            expected[j, i] = ref
    state.retained_copy_bytes = 17
    state._resize(5, cap, iter(moves))
    assert (state.capacity, state.max_cap) == (5, cap)
    for j, cache in enumerate((state.k_cache, state.v_cache)):
        for i in (2, 3):
            assert mx.array_equal(cache[i], expected[j, i]).item()
    assert state.retained_copy_bytes == 17 + 4 * (16 + 15 + 15) * 3 * state.width * 4


@pytest.mark.parametrize("flag,bits,lengths", [("0", 8, [8, 6]), ("1", 8, [8, 8]), ("1", 16, [8, 6])])
def test_resize_fallback(monkeypatch, flag, bits, lengths):
    monkeypatch.setenv(FLAG, flag)
    monkeypatch.setattr(qwen.Q8, "resize_ragged", lambda *args: pytest.fail("unexpected Metal resize"))
    state = qwen.RollingKVState(SimpleNamespace(n_kv_heads=1, head_dim=128), 0, 1, kv_bits=bits)
    state.capacity, state.max_cap = 2, 8
    state.k_cache[0] = state.v_cache[0] = mx.ones((2, 1, 8, state.width), state.dtype)
    state._resize(2, 16, [(i, i, n) for i, n in enumerate(lengths)])
    assert mx.sum(state.v_cache[0]).item() == sum(lengths) * state.width


def test_rebind_resizes_and_fills_arrivals(monkeypatch):
    a = SimpleNamespace(n_kv_heads=2, head_dim=128)

    def seq(n):
        def values():
            return {i: mx.random.normal((1, 2, n, 128)).astype(mx.bfloat16) for i in range(2)}
        return qwen.SeqKV(n, values(), values())

    mx.random.seed(71)
    initial = [seq(n) for n in (30, 9, 7)]
    fresh = seq(97)

    def bind(flag):
        monkeypatch.setenv(FLAG, flag)
        w = qwen.RollingKVState(a, 0, 2, kv_bits=8)
        w.rebind(initial, [30, 9, 7])
        # Both old rows move relative to the input order. Slot one is dropped.
        order = w.rebind([2, fresh, 0], [7, 97, 30])
        assert order == [2, 0, 1] and w.positions.tolist() == [30, 7, 97]
        assert w.max_cap > 97 and w.slots == [0, 1, 2]
        return w

    before, after = bind("0"), bind("1")
    assert before.retained_copy_bytes == after.retained_copy_bytes > 0
    for i in range(2):
        assert mx.array_equal(before.k_cache[i], after.k_cache[i]).item()
        assert mx.array_equal(before.v_cache[i], after.v_cache[i]).item()


def test_moe_decode_after_ragged_growth(monkeypatch, tmp_path):
    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.01, cold_start=False)
    try:
        slots = model.resident_slot_table()
        lengths = [31, 18, 29, 9, 18, 25]
        tokens = [8 + row for row, n in enumerate(lengths) for _ in range(n)]
        _, kvs, _ = qwen.prefill_stage_batch(model, model.embed(tokens), lengths, resident_slots=slots)
        live = [0, 1, 3, 5]

        def decode(flag):
            monkeypatch.setenv(FLAG, flag)
            w = qwen.RollingKVState(model.a, model.lo, model.hi, kv_bits=8)
            w.rebind(kvs, lengths)
            w.rebind(live, [lengths[i] for i in live])
            assert w.slots == live and w.max_cap == 64
            ids = [12, 13, 14, 15]
            outputs = []
            for _ in range(40):
                h = qwen.step_stage_wave(model, w, model.embed(ids), resident_slots=slots)
                scores = model.head(mx.fast.rms_norm(h, model.norm, model.a.rms_norm_eps))
                ids = mx.argmax(scores, axis=-1).tolist()
                outputs.append(np.asarray(scores.astype(mx.float32)).copy())
            assert w.max_cap > 64 and w.retained_copy_bytes > 0
            return np.stack(outputs)

        baseline = decode("0")
        calls = []
        resize = qwen.Q8.resize_ragged

        def counted(*args):
            calls.append(1)
            return resize(*args)

        monkeypatch.setattr(qwen.Q8, "resize_ragged", counted)
        actual = decode("1")
        assert len(calls) == 2 * (model.hi - model.lo)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual.view(np.uint32), baseline.view(np.uint32))
        np.testing.assert_array_equal(actual.argmax(-1), baseline.argmax(-1))
    finally:
        model.close()
