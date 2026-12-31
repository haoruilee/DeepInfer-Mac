"""Base M1 streaming path: guards, FP parity, exact streaming and boundary ties."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import _m1_stream as stream
from deepinfer_mac.model import flash_indexer_mlx as ix


def test_m1_stream_dispatch(monkeypatch):
    for name in ("M1_STREAM_TOPK", "DENSE_MODE", "INDEXER_QUEUE", "BLOCK_PRESCREEN",
                 "L20_BLOCK_FIRST", "L20_DUAL_CHUNKED", "M4_ROW_TOPK", "M5_EXACT_TILES", "M5_DENSE"):
        monkeypatch.delenv("DEEPINFER_" + name, raising=False)
    device = {"device_name": "Apple M1", "max_recommended_working_set_size": 8 << 30}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    marker = object()
    monkeypatch.setattr(stream, "run", lambda *a, **kw: marker)
    for name in ("_dense_slc_scores", "_dense_block_scores", "radix_topk_sorted",
                 "_queued_dense_scores", "_dense_chunked_topk", "select_candidate_block_ids",
                 "block_prescreen_topk_from_scores", "_masked_scores"):
        monkeypatch.setattr(ix, name, lambda *a, **kw: None)

    def active(r=256, n=131200, k=512, source=False, uses=False, dt=mx.bfloat16, mask=None, v=256):
        q = SimpleNamespace(shape=(r, 32, 128), dtype=dt)
        w = SimpleNamespace(shape=(r, 32), dtype=dt)
        keys = SimpleNamespace(shape=(n, 128), dtype=dt)
        vis = SimpleNamespace(shape=(v,), dtype=mx.int32)
        return ix._dense_slab(q, w, vis, keys, k, source, 2048, 8, uses, mask)[0] is marker

    assert not active()
    monkeypatch.setenv("DEEPINFER_M1_STREAM_TOPK", "1")
    for n in (65536, 65537, 66048, 66049, 81919, 131200, 196736, 262272):
        assert active(n=n)
    for n in (16512, 65535, 262273):
        assert not active(n=n)
    assert not active(r=16) and not active(k=256) and not active(dt=mx.float16)
    assert not active(source=True) and not active(uses=True) and not active(mask=object())
    assert not active(v=255)
    for mode in ("chunked", "chunked_online", "block_chunked", "tiled", "block"):
        monkeypatch.setenv("DEEPINFER_DENSE_MODE", mode)
        assert not active()
    monkeypatch.delenv("DEEPINFER_DENSE_MODE")
    for key in ("INDEXER_QUEUE", "BLOCK_PRESCREEN"):
        monkeypatch.setenv("DEEPINFER_" + key, "1")
        assert not active()
        monkeypatch.delenv("DEEPINFER_" + key)
    device["max_recommended_working_set_size"] = 64 << 20
    assert not active()
    device["max_recommended_working_set_size"] = 8 << 30
    device["device_name"] = "Apple M1 Pro"
    assert not active()
    device["device_name"] = "Apple M1"
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not active()


metal = pytest.mark.skipif(not mx.metal.is_available() or mx.default_device() != mx.gpu,
                           reason="Metal GPU required")


@metal
@pytest.mark.parametrize("layout", ["contiguous", "two_bytes", "strided", "transposed"])
def test_m1_stream_raw_bits_and_ids(layout):
    rng = np.random.default_rng(19)
    width = ix.SLC_KEY_TILE
    # Use the same unpartitioned radix path as the 256-row dispatcher.
    r, n = 16, 2 * width + 128

    def bf(*shape):
        if layout == "transposed":
            x = rng.standard_normal((shape[-1], *shape[:-1]), dtype=np.float32)
            return mx.array(x).astype(mx.bfloat16).transpose(*range(1, len(shape)), 0)
        size = int(np.prod(shape))
        stride = 2 if layout == "strided" else 1
        start = int(layout == "two_bytes")
        x = mx.array(rng.standard_normal(size * stride + start, dtype=np.float32)).astype(mx.bfloat16)
        mx.eval(x)
        return x[start::stride].reshape(shape)

    q, w, k = bf(r, 32, 128), bf(r, 32), bf(n, 128)
    v = mx.array([-(2**31), -1, 0, 1, 7, 511, 512, 513, width - 1, width, width + 1,
                  2 * width, n - 1, n, n + 1, 2**31 - 1], mx.int32)
    if layout == "strided":
        v = v.astype(mx.uint32)
    scores = ix._dense_slc_scores(q, w, k)
    ref = ix.radix_topk_sorted(scores, v, 512)
    packed = stream._pack(q, keys=False)
    for i in (0, width):
        got = stream._panel(packed, w.astype(mx.float32), k[i:i + width], None)
        np.testing.assert_array_equal(np.asarray(got.view(mx.uint16)),
                                      np.asarray(scores[:, i:i + width].view(mx.uint16)))
    profile = {}
    ids = stream.run(q, w, v, k, profile=profile)
    np.testing.assert_array_equal(np.asarray(ids), np.asarray(ref))
    assert profile["dense_mode"] == ["m1_stream"] and profile["host_syncs"] == 5


@metal
def test_m1_stream_carries_bf16_bits():
    words = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0xFF80, 0x7F80, 0x7FC1, 0xFF7F], np.uint16)
    before = np.resize(words, (4, 512))
    q = stream._pack(mx.zeros((4, 32, 128), mx.bfloat16), keys=False)
    k = mx.zeros((ix.SLC_KEY_TILE, 128), mx.bfloat16)
    got = stream._panel(q, mx.ones((4, 32)), k, mx.array(before).view(mx.bfloat16))
    np.testing.assert_array_equal(np.asarray(got[:, :512].view(mx.uint16)), before)


@metal
@pytest.mark.parametrize("tail", [0, 1, 32, 512, 8192, 16383])
def test_m1_stream_ties_visibility_and_cancellation(tail):
    width = ix.SLC_KEY_TILE
    n = 3 * width + tail
    q = mx.zeros((8, 32, 128), mx.bfloat16)
    q[:, 0] = 1
    w = mx.zeros((8, 32), mx.bfloat16)
    w[:7, 0] = 1
    keys = mx.zeros((n, 128), mx.bfloat16)
    # The best 511 span all three panels. The next score ties across a
    # boundary. The final dot is sensitive to the GEMM shape (see test_m4_row_topk.py).
    keys[1:171, 0] = 2
    keys[width:width + 170, 0] = 2
    keys[2 * width:2 * width + 171, 0] = 2
    keys[width - 1, 0] = keys[width + 171, 0] = 2**-27
    keys[-1, 0] = 1
    keys[-1, 64] = -1
    keys[-1, 65] = 2**-26
    vis = mx.array([0, 7, width, width + 1, 2 * width + 171, n - 1, n, n], mx.int32)
    ids = stream.run(q, w, vis, keys)
    ref = ix.radix_topk_sorted(ix._dense_slc_scores(q, w, keys), vis, 512)
    np.testing.assert_array_equal(np.asarray(ids), np.asarray(ref))
    assert width - 1 in np.asarray(ids)[5] and width + 171 not in np.asarray(ids)[5]
    np.testing.assert_array_equal(np.asarray(ids)[7], np.arange(512))


@metal
def test_m1_stream_exceptional_scores_and_head_order():
    width = ix.SLC_KEY_TILE
    n = 2 * width
    q = mx.zeros((16, 32, 128), mx.bfloat16)
    q[:, 0, 0] = q[:, 7, 0] = q[:, 16, 0] = 1
    q[:, 1, 1] = 1
    w = mx.zeros((16, 32), mx.bfloat16)
    w[:, 0] = 1
    w[:, 1] = -1
    w[1, 0] = float("inf")
    w[2, 0] = -float("inf")
    w[3, 0] = float("nan")
    w[4, 0], w[4, 1] = float("inf"), -float("inf")
    w[5, 0], w[5, 7], w[5, 16] = 2**24, 1, -(2**24)
    w[6, 0] = 2.0**100
    keys = mx.zeros((n, 128), mx.bfloat16)
    keys[:, 1] = 1
    keys[:511, 0], keys[:511, 1] = 1, 0
    keys[511, 0], keys[511, 1] = float("nan"), 0
    keys[width, 1] = 0
    keys[width + 1, 0] = 2.0**70
    keys[width + 2, 0] = float("inf")
    vis = mx.full((16,), n, mx.int32)
    scores = ix._dense_slc_scores(q, w, keys)
    ref = ix.radix_topk_sorted(scores, vis, 512)
    got = stream.run(q, w, vis, keys)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    packed = stream._pack(q, keys=False)
    first = stream._panel(packed, w.astype(mx.float32), keys[:width], None)
    np.testing.assert_array_equal(np.asarray(first[5].view(mx.uint16)),
                                  np.asarray(scores[5, :width].view(mx.uint16)))
