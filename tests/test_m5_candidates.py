"""Base M5 dual-output and compact gather regression tests."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import _m5_candidates as m5
from deepinfer_mac.model import flash_indexer_mlx as ix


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
    assert not ix._m5_candidate_shape(q, w, k, vis)
    device["device_name"] = "Apple M5"
    monkeypatch.setattr(ix, "_m5_l20", lambda *a: ("fast", "blocks"))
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
    assert m5.exact_inputs(q, k)
    for invalid in [2.0**-12, 2.0**40, float("inf"), float("nan")]:
        x = np.ones((4, 128), np.float32)
        x[-1, -1] = invalid
        bad = mx.array(x).astype(mx.bfloat16)
        assert not m5.exact_inputs(q, bad)
        assert ix._m5_l20(q, None, None, bad) is None


@pytest.mark.parametrize("ties", [True, False])
def test_forced_last_block_and_ordered_ids(monkeypatch, ties):
    if not ix._on_m5_gpu() or mx.device_info()["device_name"] != "Apple M5":
        pytest.skip("base M5 required")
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
