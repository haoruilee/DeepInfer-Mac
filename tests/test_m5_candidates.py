"""Apple M5 / M5 Pro dual-output and compact gather regression tests."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import _m5_candidates as m5
from deepinfer_mac.model import flash_indexer_mlx as ix

_M5_CANDIDATE_DEVICES = ("Apple M5", "Apple M5 Pro")


def test_opt_in_and_shape(monkeypatch):
    q = mx.zeros((128, 32, 128), mx.bfloat16)
    w = mx.ones((128, 32), mx.bfloat16)
    k = mx.zeros((131072, 128), mx.bfloat16)
    vis = mx.full((128,), len(k), mx.int32)
    device = {"device_name": "Apple M5", "max_recommended_working_set_size": 1 << 36}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    monkeypatch.setenv("DEEPINFER_L20_BLOCK_FIRST", "0")
    monkeypatch.setenv("DEEPINFER_L20_DUAL_CHUNKED", "0")
    monkeypatch.delenv("DEEPINFER_M5_CANDIDATES", raising=False)
    assert not ix._m5_candidate_shape(q, w, k, vis)
    monkeypatch.setenv("DEEPINFER_M5_CANDIDATES", "1")
    assert ix._m5_candidate_shape(q, w, k, vis)
    assert not ix._m5_candidate_shape(q, w, k[:-1], vis)
    assert not ix._m5_candidate_shape(q[:16], w[:16], k, vis[:16])
    assert not ix._m5_candidate_shape(q, w.astype(mx.float32), k, vis)
    device["device_name"] = "Apple M5 Pro"
    assert ix._m5_candidate_shape(q, w, k, vis)
    device["device_name"] = "Apple M5 Max"
    assert not ix._m5_candidate_shape(q, w, k, vis)
    device["device_name"] = "Apple M4"
    assert not ix._m5_candidate_shape(q, w, k, vis)
    device["device_name"] = "Apple M5"
    monkeypatch.setattr(m5, "checked_inputs", lambda q, k: (True, q, k))
    monkeypatch.setattr(ix, "_m5_l20_certified", lambda *a: ("fast", "blocks"))
    monkeypatch.setattr(ix, "_dense_slc_scores", lambda *a, **kw: None)
    monkeypatch.setattr(ix, "_dense_block_scores", lambda *a: None)
    monkeypatch.setattr(ix, "select_candidate_block_ids", lambda *a: None)
    monkeypatch.setattr(ix, "radix_topk_sorted", lambda *a, **kw: None)

    def run(keys=k):
        return ix._dense_slab(q, w, vis, keys, 512, True, 2048, 8, False, None)

    assert run() == ("fast", "blocks")
    assert run(k[:32768]) == (None, None)
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "block")
    assert run() == (None, None)
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    device["max_recommended_working_set_size"] = 1
    assert run() == (None, None)


def test_exact_inputs_rejects_unrestricted_bf16():
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    q = mx.ones((1, 32, 128), mx.bfloat16)
    k = mx.zeros((4, 128), mx.bfloat16)
    assert m5._host_status(q, k) == 0
    for invalid in [2.0**-12, 2.0**40, float("inf"), float("nan")]:
        x = np.ones((4, 128), np.float32)
        x[-1, -1] = invalid
        bad = mx.array(x).astype(mx.bfloat16)
        assert m5._host_status(q, bad) == 4
        assert not m5.checked_inputs(q, bad)[0]


@pytest.mark.parametrize("ties", [True, False])
def test_forced_last_block_and_ordered_ids(monkeypatch, ties):
    if not ix._on_m5_gpu() or mx.device_info()["device_name"] not in _M5_CANDIDATE_DEVICES:
        pytest.skip("Apple M5 or M5 Pro required")
    n = 131072 + 32  # 32-key tail on the final 64-key MPP tile
    rng = np.random.default_rng(725)
    lengths = [0, 1, 7, 8, 9, 511, 512, 513, 16384, 16385, n - 33, n - 32, n - 1]
    vis = mx.array(lengths + [n] * (129 - len(lengths)), mx.int32)
    q = rng.integers(-4, 5, size=(len(vis), 32, 128)).astype(np.float32)
    w = rng.standard_normal((len(vis), 32), dtype=np.float32)
    k = rng.integers(-6, 7, size=(n, 128)).astype(np.float32) / 8
    if ties:
        k[:] = 0
    else:
        # The best 512 tokens occupy distinct high-ID blocks. The forced
        # last block takes an extra slot. Slicing 513 position-sorted IDs fails.
        q[-1] = w[-1] = 1
        k[-8192:-4096:8] = 1
        k[-8:] = -1
    q, w, k = (mx.array(x).astype(mx.bfloat16) for x in (q, w, k))
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    monkeypatch.setenv("DEEPINFER_L20_BLOCK_FIRST", "0")
    monkeypatch.setenv("DEEPINFER_L20_DUAL_CHUNKED", "0")
    monkeypatch.setenv("DEEPINFER_M5_CANDIDATES", "0")
    scores = ix._dense_block_scores(q, w, k, vis)
    tokens = ix.radix_topk_sorted(scores, vis, 512)
    blocks = ix.select_candidate_block_ids(scores, vis, 2048)
    expected = ix._gathered_scores(q, w, k, blocks, vis)
    mx.eval(tokens, blocks, expected)
    monkeypatch.setenv("DEEPINFER_M5_CANDIDATES", "1")
    profile = {}
    got = ix._dense_slab(q, w, vis, k, 512, True, 2048, 8, False, None, profile)
    assert profile["dense_mode"] == ["m5_l20"]
    actual = ix._gathered_scores(q, w, k, got[1], vis)
    np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(tokens))
    np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(blocks))
    np.testing.assert_array_equal(np.asarray(actual.view(mx.uint16)), np.asarray(expected.view(mx.uint16)))
    winners = np.arange(512) if ties else np.arange(n - 8192, n - 4096, 8)
    np.testing.assert_array_equal(np.asarray(got[0][-1]), winners)


@pytest.mark.parametrize("case,code", [
    ("rejected_q", 1), ("rejected_k", 4), ("offset_q", 2), ("offset_k", 8),
    ("both_offsets", 10), ("short_tail", None), ("one_key_tail", None), ("rows127", None),
])
def test_real_fallback(monkeypatch, case, code):
    """Compare both L20 outputs and the gathered score bits with the ordinary path."""
    if not ix._on_m5_gpu() or mx.device_info()["device_name"] not in _M5_CANDIDATE_DEVICES:
        pytest.skip("Apple M5 or M5 Pro required")
    for name in ("M5_CANDIDATES", "L20_BLOCK_FIRST", "L20_DUAL_CHUNKED", "M5_DENSE"):
        monkeypatch.setenv("DEEPINFER_" + name, "0")
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    rows = 127 if case == "rows127" else 128
    n = 131072 + {"short_tail": 8, "one_key_tail": 1}.get(case, 0)
    rng = np.random.default_rng(230)
    q = mx.array(rng.integers(-1, 2, (rows, 32, 128), dtype=np.int8)).astype(mx.bfloat16)
    k = mx.array(rng.integers(-1, 2, (n, 128), dtype=np.int8)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((rows, 32), dtype=np.float32)).astype(mx.bfloat16)
    vis = mx.arange(n - rows + 1, n + 1, dtype=mx.int32)
    if case == "rejected_q":
        q[-1, -1, -1] = 2.0**-12
    if case == "rejected_k":
        k[-1, -1] = 2.0**-12
    mx.eval(q, w, k, vis)

    def run(queries, keys):
        profile = {}
        ids, blocks = ix._dense_slab(queries, w, vis, keys, 512, True, 2048, 8, False, None, profile)
        assert profile["dense_mode"] == ["tiled"]
        scores = ix._gathered_scores(queries, w, keys, blocks, vis)
        mx.eval(ids, blocks, scores)
        return ids, blocks, scores.view(mx.uint16)

    reference = run(q, k)

    def offset(x):
        buf = mx.concatenate([mx.zeros((1,), mx.bfloat16), x.reshape(-1)])
        mx.eval(buf)
        result = buf[1:].reshape(x.shape)
        assert np.asarray(result.view(mx.uint16)).ctypes.data % 16 == 2
        return result

    if case in ("offset_q", "both_offsets"):
        q = offset(q)
    if case in ("offset_k", "both_offsets"):
        k = offset(k)
    monkeypatch.setenv("DEEPINFER_M5_CANDIDATES", "1")
    if code is not None:
        assert ix._m5_candidate_shape(q, w, k, vis)
        assert m5._host_status(q, k) == code
        ok, clean_q, clean_k = m5.checked_inputs(q, k)
        assert not ok
        for original, clean, flag in ((q, clean_q, 2), (k, clean_k, 8)):
            assert (original is clean) == (not (code & flag))
            assert np.asarray(clean.view(mx.uint16)).ctypes.data % 16 == 0
    else:
        assert not ix._m5_candidate_shape(q, w, k, vis)
        monkeypatch.setattr(m5, "checked_inputs", lambda *args: pytest.fail("ineligible shape"))
    monkeypatch.setattr(m5, "maxima", lambda *args: pytest.fail("unexpected MPP maxima"))
    monkeypatch.setattr(m5, "gather", lambda *args: pytest.fail("unexpected MPP gather"))
    for got, expected in zip(run(q, k), reference):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def test_gather_aliased_scratch_parity():
    """Verify the 8 KiB aliased MPP gather matches the reference scorer bit-for-bit."""
    if not ix._on_m5_gpu() or mx.device_info()["device_name"] not in _M5_CANDIDATE_DEVICES:
        pytest.skip("Apple M5 or M5 Pro required")
    rng = np.random.default_rng(1228)
    rows, n, nb = 16, 4096, 512
    limit = n // 8
    q = mx.array(rng.integers(-4, 5, (rows, 32, 128), dtype=np.int8)).astype(mx.bfloat16)
    k = mx.array(rng.integers(-4, 5, (n, 128), dtype=np.int8)).astype(mx.bfloat16) / mx.array(8.0, mx.bfloat16)
    w = mx.array(rng.standard_normal((rows, 32), dtype=np.float32)).astype(mx.bfloat16)
    blocks_np = rng.integers(0, limit, (rows, nb), dtype=np.int32)
    # Exercise out-of-range and negative sentinel block IDs alongside valid blocks.
    blocks_np[0, -4:] = [-1, limit, limit + 5, 0]
    blocks_np[1, :4] = [-1, -1, -1, -1]
    blocks = mx.array(blocks_np, mx.int32)
    vis = mx.array([0, 1, 7, 8, 9, 15, 16, 31, 32, 511, 512, n - 9, n - 5, n - 1, n, n], mx.int32)
    mx.eval(q, k, w, blocks, vis)

    assert m5._host_status(q, k) == 0
    got = m5.gather(q, w, k, blocks, vis)
    ref = ix._score_blocks_kernel(aligned=True, wide=False)(
        inputs=[q, w, k, blocks, vis],
        grid=(((nb + 31) // 32) * 128, rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, nb * 8)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(got, ref)
    np.testing.assert_array_equal(np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16)))
