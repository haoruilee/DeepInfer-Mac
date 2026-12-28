"""M2 Max short dense scoring and independent Top-512 split selection."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.fixture
def metal(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    for flag in ("DENSE_MODE", "M2_MAX_SHORT_DENSE", "M2_MAX_RADIX_SPLIT", "M2_MAX_PACKED_Q",
                 "M4_SHORT_DENSE", "M4_RADIX_SPLIT", "RADIX_SCAN4", "RADIX_BANDS"):
        monkeypatch.delenv("DEEPINFER_" + flag, raising=False)


@pytest.mark.parametrize("rows,n", [(1, 65537), (1, 131073), (1, 131199), (2, 131073), (2, 131200)])
def test_last_winner_uses_the_stock_remainder(metal, rows, n):
    # For one long row the stock scorer uses blocks, even for the last key.
    # Switching that key to a tiny einsum can change the 512th ID (#31 cancellation).
    q, w, k = (np.zeros(shape, np.float32) for shape in ((rows, 32, 128), (rows, 32), (n, 128)))
    q[:, 0] = w[:, 0] = k[:511, 0] = 1
    k[511, 0] = 2**-27
    k[-1, [0, 64, 65]] = [1, -1, 2**-26]
    q, w, k = (mx.array(a, mx.bfloat16) for a in (q, w, k))
    vis = mx.full((rows,), n, mx.int32)
    ref = ix._dense_slc_scores(q, w, k)
    got = ix._m2_max_short_dense_scores(q, w, k)
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()
    assert mx.array_equal(ix._packed_radix_topk(got, vis, 512), ix.radix_topk_sorted(ref, vis, 512)).item()


@pytest.mark.parametrize("rows,n", [(1, 65536), (1, 65567), (3, 65537), (5, 81919), (8, 262272)])
def test_short_dense_all_switches(metal, monkeypatch, rows, n):
    # Exercise dispatch on other Metal test hosts too.
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M2 Max"})
    rng = np.random.default_rng(n)

    def bf(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q = bf((32, rows + 1, 128)).transpose(1, 0, 2)[1:]
    w = bf((rows + 1, 32))[1:]
    keys = bf((n + 8, 128))[1:]
    vis = mx.array([n, 0, 511, n - 1, 65535, 1, 512, 513][:rows], mx.int32)
    ref = ix._dense_slc_scores(q, w, keys[:n])
    got = ix._m2_max_short_dense_scores(q, w, keys[:n])
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()
    expected = ix.radix_topk_sorted(ref, vis, 512)
    for dense, split in (("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")):
        monkeypatch.setenv("DEEPINFER_M2_MAX_SHORT_DENSE", dense)
        monkeypatch.setenv("DEEPINFER_M2_MAX_RADIX_SPLIT", split)
        profile = {}
        actual = ix._short_query_exact_topk(q, w, vis, keys, 512, profile=profile)
        assert profile["dense_mode"] == ["short_m2_max_packed_q" if dense == "1" else "short_query_fast"]
        assert mx.array_equal(actual, expected).item()


def test_m2_short_gates(metal, monkeypatch):
    chip = {"device_name": "Apple M2 Max"}
    monkeypatch.setattr(mx, "device_info", lambda: chip)
    keys = mx.zeros((262273, 128), mx.bfloat16)
    q, w = mx.zeros((2, 32, 128), mx.bfloat16), mx.zeros((2, 32), mx.bfloat16)

    def check(n=65536, k=512, mask=None):
        profile = {}
        ix._short_query_exact_topk(q, w, mx.array([n, 511]), keys, k, mask, profile)
        return profile["dense_mode"][0]

    monkeypatch.setenv("DEEPINFER_M2_MAX_PACKED_Q", "1")
    monkeypatch.setenv("DEEPINFER_M4_SHORT_DENSE", "1")
    assert check() == "short_query_fast"
    monkeypatch.setenv("DEEPINFER_M2_MAX_SHORT_DENSE", "1")
    assert check() == "short_m2_max_packed_q"
    assert check(65535) == check(262273) == check(k=64) == "short_query_fast"
    assert check(mask=mx.ones((2, 65536), mx.bool_)) == "short_query_fast"
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "tiled")
    assert check() == "short_query_fast"
    monkeypatch.delenv("DEEPINFER_DENSE_MODE")
    chip["device_name"] = "Apple M4"
    assert check() == "short_m4_dense32"
    chip["device_name"] = "Apple M2 Pro"
    assert check() == "short_query_fast"


def test_m2_split_gates_and_ties(metal, monkeypatch):
    chip = {"device_name": "Apple M2 Max"}
    monkeypatch.setattr(mx, "device_info", lambda: chip)
    calls = []
    packed = ix._packed_radix_topk

    def record(scores, vis, k):
        calls.append(scores.shape)
        return packed(scores, vis, k)

    def run(rows, n, k=512):
        scores = mx.zeros((rows, n), mx.bfloat16)
        vis = mx.full((rows,), n, mx.int32)
        ids = ix.radix_topk_sorted(scores, vis, k, k + 1)
        assert mx.array_equal(ids[0], mx.array(list(range(k)) + [-1])).item()

    monkeypatch.setattr(ix, "_packed_radix_topk", record)
    monkeypatch.setenv("DEEPINFER_M4_RADIX_SPLIT", "1")
    run(1, 32768)
    monkeypatch.setenv("DEEPINFER_M2_MAX_RADIX_SPLIT", "1")
    run(1, 32768)
    run(9, 131073)
    run(32, 262272)
    run(33, 131072)
    run(9, 131071)
    run(8, 32767)
    run(1, 32768, 64)
    for flag in ("DEEPINFER_RADIX_SCAN4", "DEEPINFER_RADIX_BANDS"):
        monkeypatch.setenv(flag, "1")
        run(16, 131072)
        monkeypatch.delenv(flag)
    chip["device_name"] = "Apple M2 Pro"
    run(9, 131072)
    assert calls == [(1, 32768), (9, 131073), (32, 262272)]
