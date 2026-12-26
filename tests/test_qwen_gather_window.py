"""Streamed MoE groups: give sorted gather_qmm the group's slots rather than the whole slab (`_gather_window`)."""
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_slab_engine as q  # noqa: E402
from convert_qwen_slabs import convert_checkpoint  # noqa: E402
from test_cross_model_generality import _make_synthetic_qwen_checkpoint  # noqa: E402


def slab(slots, rows=64, dim=128, seed=0):
    rng = np.random.default_rng(seed)
    packed = mx.array(rng.integers(0, 2**32, size=(slots, rows, dim * 4 // 32), dtype=np.uint32))
    scales = mx.array((rng.standard_normal((slots, rows, dim // 64)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    biases = mx.array((rng.standard_normal((slots, rows, dim // 64)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    return packed, scales, biases, 4


def qmm(x, p, slots):
    out = mx.gather_qmm(x, *p[:3], rhs_indices=mx.array(slots), transpose=True, group_size=64, bits=p[3], sorted_indices=True)
    return np.array(out.astype(mx.float32))


def test_small_slab_and_small_groups_are_left_alone():
    p = (slab(32), None, slab(32, seed=1))
    slots = np.repeat(np.arange(8, 24, dtype=np.uint32), 16)         # 256 pairs, 32 slots: 256 // 32 >= 4 already
    out, s = q._gather_window(p, slots)
    assert out is p and s is slots
    few = np.arange(3, 15, dtype=np.uint32)                           # under 16 pairs: MLX never batches these
    out, s = q._gather_window((slab(200), None, slab(200, seed=1)), few)
    assert s is few


def test_contiguous_group_becomes_a_view_of_its_span():
    p = (slab(200), None, slab(200, seed=1))
    slots = np.repeat(np.arange(90, 106, dtype=np.uint32), 16)       # 256 pairs over 16 adjacent slots of 200
    out, s = q._gather_window(p, slots)
    assert out[1] is None and out[0][3] == 4
    assert out[0][0].shape[0] == 16 and out[2][0].shape[0] == 16
    assert s.dtype == np.uint32 and s.tolist() == (slots - 90).tolist()
    x = mx.array(np.random.default_rng(2).standard_normal((256, 1, 128)).astype(np.float32)).astype(mx.bfloat16)
    compact = tuple(a[90:106] for a in p[0][:3]) + (4,)
    mx.eval(*compact[:3])
    assert np.array_equal(qmm(x, out[0], s), qmm(x, compact, slots - 90))


def test_scattered_group_has_its_slots_gathered():
    p = (slab(200), None, slab(200, seed=1))
    distinct = np.array([3, 17, 20, 44, 51, 60, 77, 91, 102, 118, 131, 140, 155, 163, 178, 199], dtype=np.uint32)
    slots = np.repeat(distinct, 16)                                   # span 197: 256 // 197 < 4
    out, s = q._gather_window(p, slots)
    assert out[0][0].shape[0] == 16 and s.tolist() == np.repeat(np.arange(16), 16).tolist()
    x = mx.array(np.random.default_rng(3).standard_normal((256, 1, 128)).astype(np.float32)).astype(mx.bfloat16)
    got, ref = qmm(x, out[0], s), qmm(x, p[0], slots)
    # The batched kernel and the per-pair kernel accumulate in a different order, so bfloat16 results differ
    # in the last places of the largest partial sums; they are not bit-identical.
    assert np.abs(got - ref).max() <= 0.02 * np.abs(ref).max()
    assert not np.array_equal(got, ref)
    assert got.shape == ref.shape == (256, 1, 64)


def test_group_too_sparse_to_batch_is_left_alone():
    p = (slab(200), None, slab(200, seed=1))
    slots = np.sort(np.random.default_rng(4).choice(200, size=40, replace=False)).astype(np.uint32)   # 40 pairs, 40 slots
    out, s = q._gather_window(p, slots)
    assert out is p and s is slots


def _waves(tmp_path, monkeypatch, flag):
    monkeypatch.setenv("DEEPINFER_QWEN_GATHER_WINDOW", flag)
    root = tmp_path / f"slab{flag or 'off'}"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path / (flag or "off"), is_moe=True), root)
    windowed = []
    real = q._gather_window

    def spy(projections, pair_slots, **kw):
        out = real(projections, pair_slots, **kw)
        windowed.append(out[0] is not projections)
        return out

    monkeypatch.setattr(q, "_gather_window", spy)
    model = q.QwenSlabModel(root, cache_gb=0.01)
    rng = np.random.default_rng(42)
    try:
        out = []
        for lengths in ([30] * 8, [4] * 17, [3, 5, 7]):
            prompts = [rng.integers(3, 256, n).tolist() for n in lengths]
            streamed = [(ids, np.array(lg)) for ids, lg in q.slab_greedy_batch_steps(model, prompts, 4)]
            resident = [(ids, np.array(lg)) for ids, lg in q.slab_greedy_batch_steps(model, prompts, 4, resident=True)]
            out.append((streamed, resident))
        return out, windowed
    finally:
        model.close()


def test_streamed_wave_follows_the_resident_kernel_with_the_window_on(tmp_path, monkeypatch):
    on, windowed = _waves(tmp_path, monkeypatch, "1")
    assert any(windowed)                                             # wide waves were given a window
    for streamed, resident in on:
        for (ids, logits), (ref_ids, ref_logits) in zip(streamed, resident):
            assert ids == ref_ids
            np.testing.assert_allclose(logits, ref_logits, atol=1e-4, rtol=0)


def test_window_is_off_by_default(tmp_path, monkeypatch):
    off, windowed = _waves(tmp_path, monkeypatch, "")
    assert not windowed
    for streamed, resident in off:
        for (ids, logits), (ref_ids, ref_logits) in zip(streamed, resident):
            assert ids == ref_ids
            np.testing.assert_allclose(logits, ref_logits, atol=1e-4, rtol=0)


def test_dispatch_counter_classifies_launches_and_leaves_results_alone(monkeypatch):
    import gather_dispatch_count as c

    adjacent = np.repeat(np.arange(90, 106), 16)                      # 256 pairs, 16 adjacent slots
    scattered = np.repeat(np.arange(4, 196, 12), 16)                  # 256 pairs, 16 slots spread over 181
    assert c.classify(256, 64, adjacent) == "batched"                 # 256 // 64 >= 4
    assert c.classify(256, 65, adjacent) == "span"
    assert c.classify(256, 200, scattered) == "distinct"
    assert c.classify(48, 200, np.repeat(np.arange(16), 3)) == "none"  # 3 rows per expert
    assert c.classify(12, 2, np.arange(12) // 6) == "none"            # under 16 pairs

    for k in c.stat:
        monkeypatch.setitem(c.stat, k, 0)
    p = slab(200)
    x = mx.array(np.random.default_rng(2).standard_normal((256, 1, 128)).astype(np.float32)).astype(mx.bfloat16)
    kw = dict(transpose=True, group_size=64, bits=4, sorted_indices=True)
    for idx in (adjacent, scattered):
        rhs = mx.array(idx.astype(np.uint32))
        np.testing.assert_array_equal(np.array(c._wrapped(x, *p[:3], rhs_indices=rhs, **kw).astype(mx.float32)),
                                      np.array(mx.gather_qmm(x, *p[:3], rhs_indices=rhs, **kw).astype(mx.float32)))
    assert (c.stat["launches"], c.stat["pairs"], c.stat["batched_pairs"], c.stat["span_pairs"], c.stat["distinct_pairs"]) == (2, 512, 0, 256, 256)
