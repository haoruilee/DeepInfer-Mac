"""M1 Pro dense prefill: operands change layout, not values or score ordering."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix
from deepinfer_mac.model.ops import fp4_act_quant


def test_fragment_dispatch(monkeypatch):
    for key in ("M1_PRO_FRAGMENTS", "M1_PRO_PAIRS", "INDEXER_QUEUE", "DENSE_MODE", "BLOCK_PRESCREEN",
                "M5_DENSE", "M5_EXACT_TILES", "M6_MPP", "L20_BLOCK_FIRST", "M4_ROW_TOPK"):
        monkeypatch.delenv("DEEPINFER_" + key, raising=False)
    device = {"device_name": "Apple M1 Pro", "max_recommended_working_set_size": 16 << 30}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    for name in ("_dense_slc_scores", "_m1_pro_fragment_scores", "_queued_dense_scores", "_dense_block_scores",
                 "radix_topk_sorted", "select_candidate_block_ids", "block_prescreen_topk_from_scores"):
        monkeypatch.setattr(ix, name, lambda *a, **kw: None)

    def mode(rows=256, n=131200, topk=512, source=False, uses=False, dtype=mx.bfloat16):
        profile = {}
        q = SimpleNamespace(shape=(rows, 32, 128), dtype=dtype)
        w = SimpleNamespace(shape=(rows, 32), dtype=dtype)
        keys = SimpleNamespace(shape=(n, 128), dtype=dtype)
        ix._dense_slab(q, w, None, keys, topk, source, 2048, 8, uses, None, profile)
        return profile["dense_mode"][0]

    assert mode() == "tiled"
    monkeypatch.setenv("DEEPINFER_M1_PRO_FRAGMENTS", "1")
    assert mode(n=16384) == mode(n=262272) == "m1_pro_fragments"
    assert mode(n=16383) == mode(n=262273) == "tiled"
    assert mode(rows=16) == mode(rows=255) == mode(rows=257) == "tiled"
    assert mode(topk=511) == mode(dtype=mx.float16) == "tiled"
    assert mode(source=True) == mode(uses=True) == "tiled"
    for key, value, expected in (("M1_PRO_PAIRS", "1", "m1_pro_pairs"), ("INDEXER_QUEUE", "1", "queued"),
                                 ("DENSE_MODE", "tiled", "tiled"), ("BLOCK_PRESCREEN", "1", "tiled")):
        monkeypatch.setenv("DEEPINFER_" + key, value)
        assert mode() == expected
        monkeypatch.delenv("DEEPINFER_" + key)
    device["max_recommended_working_set_size"] = 1
    assert mode() == "block"
    device["max_recommended_working_set_size"] = 16 << 30
    device["device_name"] = "Apple M1 Max"
    assert mode() == "tiled"
    device["device_name"] = "Apple M1 Pro"
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert mode() == "tiled"


def compare(q, w, keys, vis):
    ref = ix._dense_slc_scores(q, w, keys)
    got = ix._m1_pro_fragment_scores(q, w, keys)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()
    assert mx.array_equal(ix.radix_topk_sorted(ref, vis, 512), ix.radix_topk_sorted(got, vis, 512)).item()


def test_fragment_score_bits_and_tied_ids():
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    # Non-contiguous queries, odd BF16 offset, repeated keys, short and empty visible prefixes.
    rng = np.random.default_rng(33)

    def bf(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q = bf((32, 256, 128)).transpose(1, 0, 2)
    w = bf((256, 32))
    half = bf((8192, 128))
    keys = mx.concatenate([mx.zeros((1,), mx.bfloat16), half.flatten(), half.flatten()])[1:].reshape(16384, 128)
    vis = mx.array([0, 1, 31, 511, 512, 513, 16383, 16384] * 32, mx.int32)
    # Any Metal runner can compare the two load paths in the same 32-key scorer.
    expected = ix._dense32_scores(q, w, keys, mx.full((256,), len(keys), mx.int32))
    got = ix._m1_pro_fragment_scores(q, w, keys)
    assert mx.array_equal(expected.view(mx.uint16), got.view(mx.uint16)).item()
    assert mx.array_equal(ix.radix_topk_sorted(expected, vis, 512), ix.radix_topk_sorted(got, vis, 512)).item()
    if mx.device_info().get("device_name") == "Apple M1 Pro":
        compare(q, w, keys, vis)


@pytest.mark.parametrize("n,slot", [(16385, 16384), (16512, 16383), (16512, 16511), (32767, 32766)])
def test_fragment_fp4_cutoff(n, slot):
    if not mx.metal.is_available() or mx.device_info().get("device_name") != "Apple M1 Pro":
        pytest.skip("Check local MLX rounding on M1 Pro")
    # As in fp4_index_cutoff.py, the last winner depends on retaining a small term after cancellation.
    q = mx.zeros((256, 32, 128), mx.bfloat16)
    w = mx.zeros((256, 32), mx.bfloat16)
    keys = mx.zeros((n, 128), mx.bfloat16)
    q[:, :, 0] = q[:, :, 32] = q[:, :, 64] = 1
    w[:, 0] = keys[:511, 0] = keys[:, 96] = 1
    keys[511, 0] = 2**-27
    keys[slot, 0], keys[slot, 32], keys[slot, 64] = 1, -1, 2**-26
    assert mx.array_equal(q, fp4_act_quant(q)).item()
    assert mx.array_equal(keys, fp4_act_quant(keys)).item()
    compare(q, w, keys, mx.full((256,), n, mx.int32))
