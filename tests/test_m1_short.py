"""Single-row dense32 on Metal. Compare to the one-row stock block path."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix
from deepinfer_mac.model.ops import fp4_act_quant


@pytest.fixture(autouse=True)
def metal(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    for flag in ("DENSE_MODE", "M1_SHORT_DENSE", "M2_MAX_SHORT_DENSE", "M4_SHORT_DENSE",
                 "BLOCK_WIDE_REDUCE", "RADIX_SCAN4", "RADIX_BANDS"):
        monkeypatch.delenv("DEEPINFER_" + flag, raising=False)


def compare(q, w, keys, aligned=None):
    visible = mx.array([len(keys)], mx.int32)
    ref = ix._dense_slc_scores(q, w, keys)
    if aligned is not None:
        stock = ix._dense_slc_scores(*aligned)
        assert mx.array_equal(ref.view(mx.uint16), stock.view(mx.uint16)).item()
        ref = stock
    got = ix._m1_short_dense_scores(q, w, keys)
    assert got.shape == ref.shape == (1, len(keys))
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()
    ids = ix.radix_topk_sorted(got, visible, 512)
    assert mx.array_equal(ids, ix.radix_topk_sorted(ref, visible, 512)).item()
    return ids


@pytest.mark.parametrize("q_offset,k_offset", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_m1_all_tail_sizes_and_bf16_offsets(q_offset, k_offset):
    rng = np.random.default_rng(21)
    n = 65536

    def views(shape, offset):
        words = rng.standard_normal(int(np.prod(shape)), dtype=np.float32)
        aligned = mx.array(words, mx.bfloat16).reshape(shape)
        buf = mx.array(np.pad(words, (offset, 0), constant_values=123), mx.bfloat16)
        mx.eval(buf, aligned)
        sliced = buf[offset:].reshape(shape)
        assert mx.array_equal(sliced.view(mx.uint16), aligned.view(mx.uint16)).item()
        return sliced, aligned

    q, qa = views((1, 32, 128), q_offset)
    w, wa = views((1, 32), 1)
    keys, ka = views((n + 31, 128), k_offset)
    for tail in range(32):
        compare(q, w, keys[:n + tail], aligned=(qa, wa, ka[:n + tail]))


@pytest.mark.parametrize("n,slot", [(65537, 65536), (131200, 131071), (131200, 131199)])
def test_m1_fp4_cutoff(n, slot):
    # #61: reassociating the dot product can swap the last winner at rank 512.
    q = mx.zeros((1, 32, 128), mx.bfloat16)
    w = mx.zeros((1, 32), mx.bfloat16)
    keys = mx.zeros((n, 128), mx.bfloat16)
    for col in (0, 32, 64):
        q[:, :, col] = 1
    w[:, 0] = 1
    keys[:, 96] = 1
    keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    keys[slot, 0], keys[slot, 32], keys[slot, 64] = 1, -1, 2**-26
    q4, k4 = fp4_act_quant(q), fp4_act_quant(keys)
    assert mx.array_equal(q, q4).item() and mx.array_equal(keys, k4).item()
    compare(q4, w, k4)


def test_m1_noncontiguous_inputs():
    rng = np.random.default_rng(41)

    def views(shape):
        buf = rng.standard_normal((*shape, 2), dtype=np.float32)
        strided = mx.array(buf, mx.bfloat16)[..., 0]
        aligned = mx.array(buf[..., 0].copy(), mx.bfloat16)
        return strided, aligned

    q, qa = views((1, 32, 128))
    w, wa = views((1, 32))
    keys, ka = views((65553, 128))
    compare(q, w, keys, aligned=(qa, wa, ka))


def test_m1_ties_and_subnormals(monkeypatch):
    q = mx.ones((32, 2, 128), mx.bfloat16).transpose(1, 0, 2)[:1]
    w = mx.ones((1, 64), mx.bfloat16)[:, ::2]
    bits = mx.array([0x0000, 0x8000, 0x0001, 0x8001], mx.uint16)
    keys = mx.broadcast_to(bits.view(mx.bfloat16), (65567, 32, 4)).reshape(65567, 128)
    for value in ("0", "1"):
        monkeypatch.setenv("DEEPINFER_BLOCK_WIDE_REDUCE", value)
        ids = compare(q, w, keys)
        assert mx.array_equal(ids, mx.arange(512, dtype=mx.int32)[None, :]).item()


def test_m1_gates_and_visibility(monkeypatch):
    calls = []
    score = ix._m1_short_dense_scores

    def record(q, w, keys):
        calls.append(len(keys))
        return score(q, w, keys)

    monkeypatch.setattr(ix, "_m1_short_dense_scores", record)

    def check(n, rows=1, topk=512, masked=False, dtype=mx.bfloat16, allocated=262273):
        keys = mx.zeros((allocated, 128), dtype)
        if n < len(keys):
            keys[n] = 1  # would win if the allocated length leaked through
        vis = mx.full((rows,), n, mx.int32)
        q, w = mx.ones((rows, 32, 128), dtype), mx.ones((rows, 32), dtype)
        mask = mx.ones((rows, n), mx.bool_) if masked else None
        profile = {}
        ids = ix._short_query_exact_topk(q, w, vis, keys, topk, mask, profile)
        assert mx.array_equal(ids[0], mx.arange(topk, dtype=mx.int32)).item()
        return profile["dense_mode"][0]

    stock = "short_query_fast"
    assert check(65537) == stock
    monkeypatch.setenv("DEEPINFER_M1_SHORT_DENSE", "1")
    m1 = "short_m1_dense32" if mx.device_info()["device_name"] == "Apple M1" else stock
    assert check(65536) == check(65537) == check(262272) == m1
    assert check(300000, allocated=131199) == m1
    assert check(65535) == check(262273) == check(65536, rows=2) == stock
    assert check(65536, topk=64) == check(65536, masked=True) == stock
    assert check(65536, dtype=mx.float32) == stock
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "tiled")
    assert check(65537) == stock
    assert calls == ([65536, 65537, 262272, 131199] if m1 != stock else [])
