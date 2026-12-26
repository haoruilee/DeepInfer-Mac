"""M4 Max and M2 Pro long-prefill tile scoring and conservative dispatcher coverage."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.mark.parametrize("n", [32, 544, 16384, 32832])
def test_m4_max_dense_bits_and_visibility(n):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    rng = np.random.default_rng(n)

    def bf(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    # Nonzero offsets, identical keys, mixed-sign weights and completely masked rows.
    q, w = bf((9, 32, 128))[1:], bf((9, 32))[1:]
    half = bf((n // 2 + 1, 128))[1:]
    keys = mx.concatenate([half, half])
    vis = mx.array([0, 1, 7, 31, 32, n // 2 + 1, n - 1, n], mx.int32)
    ref = ix._dense_block_scores(q, w, keys, vis)
    got = ix._m4_max_dense_scores(q, w, keys, vis)
    np.testing.assert_array_equal(np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16)))
    assert mx.array_equal(ix.radix_topk_sorted(got, vis, 512), ix.radix_topk_sorted(ref, vis, 512)).item()


@pytest.mark.parametrize("n", [32, 544, 131200])
def test_m2_pro_fragment_loads(n):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    rng = np.random.default_rng(n)

    def bf(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    # Strided inputs, BF16 values outside the FP16 range, ties across tiles and masked rows.
    q = (bf((8, 32, 256)) * 131072)[:, :, 1::2]
    w = bf((8, 64))[:, ::2]
    half = bf((n // 2, 256)) / 131072
    keys = mx.concatenate([half, half])[:, ::2]
    assert q.dtype == w.dtype == keys.dtype == mx.bfloat16
    vis = mx.array([0, 1, 7, 31, 32, n // 2 + 1, n - 1, n], mx.int32)
    ref = ix._dense_block_scores(q, w, keys, vis)
    got = ix._dense32_scores(q, w, keys, vis, register_loads=True)
    np.testing.assert_array_equal(np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16)))
    assert mx.array_equal(ix.radix_topk_sorted(got, vis, 512), ix.radix_topk_sorted(ref, vis, 512)).item()


@pytest.mark.parametrize("chip,flag,expected,minimum", [
    ("Apple M4 Max", "DEEPINFER_M4_MAX_DENSE", "m4_max_dense32", 32768),
    ("Apple M2 Pro", "DEEPINFER_M2_PRO_DENSE", "m2_pro_dense32", 16384),
])
def test_dense32_dispatch(monkeypatch, chip, flag, expected, minimum):
    for key in ("DEEPINFER_M4_MAX_DENSE", "DEEPINFER_M2_PRO_DENSE", "DEEPINFER_INDEXER_QUEUE", "DEEPINFER_BLOCK_PRESCREEN",
                "DEEPINFER_DENSE_MODE", "DEEPINFER_M5_DENSE", "DEEPINFER_M5_EXACT_TILES",
                "DEEPINFER_M6_MPP", "DEEPINFER_M1_PRO_PAIRS", "DEEPINFER_L20_BLOCK_FIRST"):
        monkeypatch.delenv(key, raising=False)

    meta = {"device_name": chip, "max_recommended_working_set_size": 32 << 30}
    monkeypatch.setattr(mx, "device_info", lambda: meta)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    def check_loads(*args, register_loads):
        assert register_loads == (chip == "Apple M2 Pro")

    monkeypatch.setattr(ix, "_dense32_scores", check_loads)
    for name in ("_dense_slc_scores", "_dense_block_scores", "_queued_dense_scores"):
        monkeypatch.setattr(ix, name, lambda *args, **kwargs: None)
    for name in ("radix_topk_sorted", "select_candidate_block_ids", "block_prescreen_topk_from_scores"):
        monkeypatch.setattr(ix, name, lambda *args, **kwargs: None)

    def dispatch(rows=256, n=131072, source=False, uses=False, topk=512, dtype=mx.bfloat16):
        q = SimpleNamespace(shape=(rows, 32, 128), dtype=dtype)
        w = SimpleNamespace(shape=(rows, 32), dtype=dtype)
        keys = SimpleNamespace(shape=(n, 128), dtype=dtype)
        profile = {}
        ix._dense_slab(q, w, None, keys, topk, source, 2048, 8, uses, None, profile=profile)
        return profile["dense_mode"][0]

    assert dispatch() == "tiled"
    monkeypatch.setenv(flag, "1")
    for n in (minimum, 131200, 196736, 262272):
        assert dispatch(n=n) == expected
    for n in (minimum - 32, minimum + 1, 131199, 262304):
        assert dispatch(n=n) == "tiled"
    assert dispatch(rows=16) == dispatch(rows=255) == "tiled"
    assert dispatch(uses=True) == dispatch(source=True) == "tiled"
    assert dispatch(topk=256) == dispatch(dtype=mx.float16) == "tiled"
    for other in ("Apple M4", "Apple M2", "Apple M2 Max", "Apple M4 Max", "Apple M2 Pro"):
        if other != chip:
            meta["device_name"] = other
            assert dispatch() == "tiled"
    meta["device_name"] = chip
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert dispatch() == "tiled"
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    meta["max_recommended_working_set_size"] = 1
    assert dispatch() == "block"
    meta["max_recommended_working_set_size"] = 32 << 30
    monkeypatch.setenv("DEEPINFER_INDEXER_QUEUE", "1")
    assert dispatch() == "queued"
    monkeypatch.delenv("DEEPINFER_INDEXER_QUEUE")
    monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", "1")
    assert dispatch() == "tiled"
    monkeypatch.delenv("DEEPINFER_BLOCK_PRESCREEN")
    for mode in ("block", "tiled"):
        monkeypatch.setenv("DEEPINFER_DENSE_MODE", mode)
        assert dispatch() == mode
