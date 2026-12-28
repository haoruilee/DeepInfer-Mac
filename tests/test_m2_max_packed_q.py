"""M2 and M2 Max query packing for the shared 32-key indexer tile."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.mark.parametrize("rows,n", [(16, 16384), (20, 16416), (256, 32768)])
def test_packed_query_bits_and_order(rows, n):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    rng = np.random.default_rng(rows + n)

    def bf(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    # Non-contiguous queries, signed weights, duplicate keys, partially visible tiles and padding.
    q = bf((32, rows + 1, 128)).transpose(1, 0, 2)[1:]
    w = bf((rows + 1, 32))[1:]
    half = bf((n // 2, 128))
    keys = mx.concatenate([half, half])
    visible = mx.array([0, 1, 31, 32, 511, 512, 513, n - 1] + [n] * (rows - 8), mx.int32)

    expected = ix._dense_block_scores(q, w, keys, visible)
    actual = ix._m2_max_dense_scores(q, w, keys, visible)
    np.testing.assert_array_equal(np.asarray(actual.view(mx.uint16)), np.asarray(expected.view(mx.uint16)))
    np.testing.assert_array_equal(np.asarray(ix.radix_topk_sorted(actual, visible, 512)),
                                  np.asarray(ix.radix_topk_sorted(expected, visible, 512)))


@pytest.mark.parametrize("n", [16385, 16415, 32767, 32853])
def test_packed_query_keeps_the_original_unaligned_tail(n):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    rng = np.random.default_rng(n)

    def bf(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q, w = bf((16, 32, 128)), bf((16, 32))
    keys = bf((n, 128))
    visible = mx.array([0, 1, 511, 512, 16383, 16384, 16385, n - 1] + [n] * 8, mx.int32)
    ref = ix._dense_slc_scores(q, w, keys)
    got = ix._m2_max_dense_scores(q, w, keys, visible)
    valid = np.arange(n) < np.asarray(visible)[:, None]
    np.testing.assert_array_equal(np.asarray(got.view(mx.uint16))[valid], np.asarray(ref.view(mx.uint16))[valid])
    np.testing.assert_array_equal(np.asarray(ix.radix_topk_sorted(got, visible, 512)),
                                  np.asarray(ix.radix_topk_sorted(ref, visible, 512)))


@pytest.mark.parametrize("n", [16385, 16512, 131073])
def test_packed_query_remainder_at_topk_boundary(n):
    # #31 cancellation at our minimum batch size, including the one-key tail in review_index_1228_zh.
    if not mx.metal.is_available() or mx.device_info().get("device_name") not in ("Apple M2", "Apple M2 Max"):
        pytest.skip("M2 or M2 Max only")
    rows = 16
    q, w, keys = (np.zeros(shape, np.float32) for shape in ((rows, 32, 128), (rows, 32), (n, 128)))
    q[:, 0] = w[:, 0] = keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    keys[-1, [0, 64, 65]] = [1, -1, 2**-26]
    q, w, keys = (mx.array(a, dtype=mx.bfloat16) for a in (q, w, keys))
    visible = mx.full((rows,), n, mx.int32)
    ref = ix._dense_slc_scores(q, w, keys)
    got = ix._m2_max_dense_scores(q, w, keys, visible)
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()
    assert mx.array_equal(ix.radix_topk_sorted(got, visible, 512), ix.radix_topk_sorted(ref, visible, 512)).item()


@pytest.mark.parametrize("chip,mode,other", [
    ("Apple M2 Max", "m2_max_packed_q", "m2_packed_q"),
    ("Apple M2", "m2_packed_q", "m2_max_packed_q"),
])
def test_packed_query_is_opt_in_and_respects_other_paths(monkeypatch, chip, mode, other):
    for key in ("DEEPINFER_M2_PACKED_Q", "DEEPINFER_M2_MAX_PACKED_Q", "DEEPINFER_M4_MAX_DENSE", "DEEPINFER_INDEXER_QUEUE",
                "DEEPINFER_DENSE_MODE", "DEEPINFER_BLOCK_PRESCREEN", "DEEPINFER_M5_DENSE",
                "DEEPINFER_M5_EXACT_TILES", "DEEPINFER_M6_MPP", "DEEPINFER_L20_BLOCK_FIRST"):
        monkeypatch.delenv(key, raising=False)
    info = {"device_name": chip, "max_recommended_working_set_size": 32 << 30}
    monkeypatch.setattr(mx, "device_info", lambda: info)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    for name in ("_m2_max_dense_scores", "_dense_slc_scores", "_dense_block_scores", "_queued_dense_scores",
                 "select_candidate_block_ids", "radix_topk_sorted", "block_prescreen_topk_from_scores"):
        monkeypatch.setattr(ix, name, lambda *args, **kwargs: None)

    def dispatch(rows=256, n=131200, topk=512, source=False, uses=False, dtype=mx.bfloat16):
        profile = {}
        q = SimpleNamespace(shape=(rows, 32, 128), dtype=dtype)
        w = SimpleNamespace(shape=(rows, 32), dtype=dtype)
        k = SimpleNamespace(shape=(n, 128), dtype=dtype)
        ix._dense_slab(q, w, None, k, topk, source, 2048, 8, uses, None, profile=profile)
        return profile["dense_mode"][0]

    assert dispatch() == "tiled"
    monkeypatch.setenv("DEEPINFER_" + other.upper(), "1")
    assert dispatch() == "tiled"
    monkeypatch.delenv("DEEPINFER_" + other.upper())
    monkeypatch.setenv("DEEPINFER_" + mode.upper(), "1")
    assert dispatch(rows=20) == (mode if chip == "Apple M2 Max" else "tiled")
    assert dispatch(rows=16, n=16384) == dispatch(n=262272) == mode
    assert dispatch(rows=12) == dispatch(rows=255) == dispatch(rows=260) == "tiled"
    assert dispatch(rows=16, n=196693) == mode
    assert dispatch(n=16352) == dispatch(n=262304) == "tiled"
    assert dispatch(source=True) == dispatch(uses=True) == "tiled"
    assert dispatch(topk=256) == dispatch(dtype=mx.float16) == "tiled"
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert dispatch() == "tiled"
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", "1")
    assert dispatch() == "tiled"
    monkeypatch.delenv("DEEPINFER_BLOCK_PRESCREEN")
    info["device_name"] = "Apple M2 Pro"
    assert dispatch() == "tiled"
    info["device_name"] = chip
    info["max_recommended_working_set_size"] = 1
    assert dispatch() == "block"
    info["max_recommended_working_set_size"] = 32 << 30
    monkeypatch.setenv("DEEPINFER_INDEXER_QUEUE", "1")
    assert dispatch() == "queued"
    monkeypatch.delenv("DEEPINFER_INDEXER_QUEUE")
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "tiled")
    assert dispatch() == "tiled"
