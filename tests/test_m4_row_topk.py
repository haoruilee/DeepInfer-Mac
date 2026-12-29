"""Bounded row queue for ordinary and dual-output dense index selection."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.mark.parametrize("rows,n,waits", [
    (9, 131072, 0), (12, 131199, 0), (15, 131201, 0),
    (16, 16384, 0), (17, 16385, 0), (18, 16415, 0), (256, 16512, 0),
    (256, 32800, 6), (255, 32917, 6),
])
@pytest.mark.parametrize("source", [False, True])
def test_row_queue_parity(rows, n, waits, source):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    rng = np.random.default_rng(n)

    def bf(*shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q = bf(rows + 1, 32, 128)[1:]
    # Equal scores across the entire row, signed weights and repeated keys.
    w = mx.where((mx.arange(rows) % 5 == 0)[:, None], 0, bf(rows, 32))
    half = bf((n + 1) // 2 + 1, 128)[1:]
    keys = mx.concatenate([half, half])[:n]
    lengths = [0, 1, 7, 8, 31, 32, 511, 512, 513, n // 2 + 1, n - 1, n]
    vis = mx.array(np.resize(lengths, rows), mx.int32)

    scores = ix._dense_slc_scores(q, w, keys)
    expected = ix.radix_topk_sorted(scores, vis, 512)
    prof = {}
    tokens, blocks = ix._m4_row_topk(q, w, vis, keys, source, profile=prof)
    np.testing.assert_array_equal(np.asarray(tokens), np.asarray(expected))
    if source:
        candidate_ids = ix.select_candidate_block_ids(scores, vis, 2048, 8)
        np.testing.assert_array_equal(np.asarray(blocks), np.asarray(candidate_ids))
    else:
        assert blocks is None
    assert prof.get("host_syncs", 0) == waits


@pytest.mark.parametrize("rows,n", [(9, 131073), (12, 131073), (16, 16385), (16, 131073), (65, 131073)])
def test_row_queue_tiled_tail_rounding(rows, n):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")

    # In the one-key MLX slab, cancellation can round the final score to
    # zero. Scoring that key as part of a 32-key tile can put it above ID 511.
    q = mx.zeros((rows, 32, 128), mx.bfloat16)
    w = mx.zeros((rows, 32), mx.bfloat16)
    keys = mx.zeros((n, 128), mx.bfloat16)
    q[:, 0, :] = 1
    w[:, 0] = 1
    keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    keys[-1, 0] = 1
    keys[-1, 64] = -1
    keys[-1, 65] = 2**-26
    vis = mx.full((rows,), n, mx.int32)

    scores = ix._dense_slc_scores(q, w, keys)
    expected = ix.radix_topk_sorted(scores, vis, 512)
    expected_blocks = ix.select_candidate_block_ids(scores, vis, 2048, 8)
    tokens, blocks = ix._m4_row_topk(q, w, vis, keys, True)
    np.testing.assert_array_equal(np.asarray(tokens), np.asarray(expected))
    np.testing.assert_array_equal(np.asarray(blocks), np.asarray(expected_blocks))


def test_row_queue_dispatch(monkeypatch):
    for key in ("M4_ROW_TOPK", "INDEXER_QUEUE", "BLOCK_PRESCREEN", "DENSE_MODE",
                "L20_BLOCK_FIRST", "L20_DUAL_CHUNKED", "M5_EXACT_TILES", "M5_DENSE"):
        monkeypatch.delenv("DEEPINFER_" + key, raising=False)

    device = {"device_name": "Apple M4", "max_recommended_working_set_size": 16 << 30}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    for name in ("_dense_slc_scores", "_dense_block_scores", "_queued_dense_scores",
                 "radix_topk_sorted", "select_candidate_block_ids", "block_prescreen_topk_from_scores"):
        monkeypatch.setattr(ix, name, lambda *a, **kw: None)
    monkeypatch.setattr(ix, "_m4_row_topk", lambda *a, **kw: (None, None))
    monkeypatch.setattr(ix, "_l20_block_first", lambda *a, **kw: (None, None))

    def route(rows=256, n=131200, source=False, uses=False, blocks=2048, size=8, k=512, dtype=mx.bfloat16):
        q = SimpleNamespace(shape=(rows, 32, 128), dtype=dtype)
        w = SimpleNamespace(shape=(rows, 32), dtype=dtype)
        keys = SimpleNamespace(shape=(n, 128), dtype=dtype)
        prof = {}
        ix._dense_slab(q, w, None, keys, k, source, blocks, size, uses, None, profile=prof)
        return prof["dense_mode"][0]

    assert route() == "tiled"
    monkeypatch.setenv("DEEPINFER_M4_ROW_TOPK", "1")
    assert route() == route(source=True) == route(rows=16) == "m4_row_topk"
    for n in (16384, 16512, 196693, 196736, 262271, 262272):
        assert route(n=n) == "m4_row_topk"
    for n in (16383, 262273):
        assert route(n=n) == "tiled"
    assert route(rows=17, n=16385) == route(rows=255) == "m4_row_topk"
    for rows in range(9, 16):
        assert route(rows, 131071) == route(rows, 262273) == "tiled"
        assert route(rows, 131072) == route(rows, 262272, source=True) == "m4_row_topk"
    assert route(uses=True) == route(rows=8) == route(k=511) == route(dtype=mx.float16) == "tiled"
    assert route(source=True, blocks=512) == route(source=True, size=16) == "tiled"
    device["device_name"] = "Apple M4 Pro"
    assert route() == "tiled"
    device["device_name"] = "Apple M4"
    with monkeypatch.context() as patch:
        patch.setitem(device, "max_recommended_working_set_size", 1)
        assert route() == "block"
    for mode in ("block", "tiled"):
        with monkeypatch.context() as patch:
            patch.setenv("DEEPINFER_DENSE_MODE", mode)
            assert route() == mode
    with monkeypatch.context() as patch:
        patch.setenv("DEEPINFER_INDEXER_QUEUE", "1")
        assert route() == "queued"
    with monkeypatch.context() as patch:
        patch.setenv("DEEPINFER_L20_BLOCK_FIRST", "1")
        assert route(source=True) == "l20_block_first"
    monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", "1")
    assert route() == "tiled"
