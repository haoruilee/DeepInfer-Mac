"""Parity and conservative dispatch for the base-M5 candidate consumer."""

from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import _m5_candidates as m5
from deepinfer_mac.model import flash_indexer_mlx as ix


FLAG = "DEEPINFER_M5_CANDIDATE_TOPK"


def _enable(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.delenv("DEEPINFER_RADIX_SCAN4", raising=False)
    monkeypatch.delenv("DEEPINFER_RADIX_BANDS", raising=False)
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M5"})


def _require_metal():
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")


def test_fixed_width_rank_and_remap():
    _require_metal()
    rng = np.random.default_rng(197)
    rows = 17
    blocks = np.stack([np.sort(rng.choice(32784, 2048, replace=False)) for _ in range(rows)]).astype(np.int32)
    bits = rng.integers(65536, size=(rows, 16384), dtype=np.uint16)
    bits[0] = 0xFF80  # all invalid
    bits[1] = 0x8000
    bits[1, ::2] = 0  # signed zeros tie
    bits[2] = 0x7F80
    bits[3] = 0x7FC0
    bits[4] = 1
    bits[4, -510:] = 2  # two winners from a long subnormal tie
    bits[5, 511:] = 0xFF80
    bits[6] = 0xBF80
    bits[6, ::33] = 0xBF00  # cutoff tie across the 1024-key span boundary
    bits[7] = 0x3F80
    bits[7, -511:] = 0x4000
    bits[8] = 0xFF80
    bits[8, ::64] = 0x3F80  # sparse winners interspersed with padding

    # Match the public operation order: rank, sort selected positions, then
    # convert selected padding to -1. A compact-valid-first oracle is different.
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    values[np.isnan(values)] = -np.inf
    ids = np.sort(np.argsort(-values, axis=1, kind="stable")[:, :512], axis=1)
    expected = np.take_along_axis(blocks, ids // 8, axis=1) * 8 + ids % 8
    expected[np.take_along_axis(values, ids, axis=1) == -np.inf] = -1
    scores = mx.array(bits).view(mx.bfloat16)
    actual = ix._m5_candidate_topk_kernel()(
        inputs=[scores, mx.array(blocks)], grid=(rows * 512, 1, 1), threadgroup=(512, 1, 1),
        output_shapes=[(rows, 512)], output_dtypes=[mx.int32])[0]
    np.testing.assert_array_equal(np.asarray(actual), expected)


@pytest.mark.parametrize("rows", [16, 63, 127])
def test_consumer_matches_score_bits_and_ids(monkeypatch, rows):
    _require_metal()
    rng = np.random.default_rng(123)
    n = 32768

    def bf(*shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q, w, k = bf(rows, 32, 128), bf(rows, 32), bf(n, 128)
    w[-1] = 0
    blocks = np.stack([np.sort(rng.choice(n // 8, 2048, replace=False)) for _ in range(rows)])
    blocks[5, 3:] = -1
    blocks[6] = -1
    visible = np.full(rows, n, dtype=np.int32)
    visible[:5] = [0, 1, 7, 8, 9]
    visible[7:14] = np.arange(n - 7, n)
    args = q, w, k, mx.array(blocks, mx.int32), mx.array(visible)
    _enable(monkeypatch)
    monkeypatch.delenv(FLAG)
    ref_scores = ix._gathered_scores(*args)
    ref_ids = ix.score_candidate_blocks_topk(*args, 512)
    mx.eval(ref_scores, ref_ids)

    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(ix, "_candidate_positions", lambda: pytest.fail("unfused remap"))
    monkeypatch.setattr(ix, "_score_blocks_kernel", lambda **kw: pytest.fail("scorer fallback"))
    actual = ix.score_candidate_blocks_topk(*args, 512)
    scores = ix._gathered_scores(*args, m5_four=True)
    np.testing.assert_array_equal(np.asarray(scores.view(mx.uint16)), np.asarray(ref_scores.view(mx.uint16)))
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(ref_ids))


def test_opt_in_and_fallbacks(monkeypatch):
    _require_metal()
    _enable(monkeypatch)

    def selected(rows=16, n=32768, nb=2048, topk=512, dtype=mx.bfloat16, index=mx.int32):
        return ix._use_m5_candidate_topk(
            mx.zeros((rows, 32, 128), dtype), mx.zeros((rows, 32), dtype),
            mx.zeros((n, 128), dtype), mx.zeros((rows, nb), index), mx.zeros((rows,), mx.int32), topk)

    assert selected() and selected(rows=127, n=262272) and selected(n=20488)
    for change in (dict(rows=15), dict(rows=128), dict(n=20480), dict(n=32767), dict(n=262280),
                   dict(nb=2047), dict(topk=511), dict(dtype=mx.float16), dict(index=mx.int64)):
        assert not selected(**change)
    for name in ("DEEPINFER_RADIX_SCAN4", "DEEPINFER_RADIX_BANDS"):
        monkeypatch.setenv(name, "1")
        assert not selected()
        monkeypatch.delenv(name)
    monkeypatch.delenv(FLAG)
    assert not selected()
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M5 Pro"})
    assert not selected()


def _check_ordered_ids(rows, n):
    """Make the last physical key win over tied keys in nonconsecutive blocks."""
    q = mx.ones((rows, 32, 128), mx.bfloat16)
    w = mx.ones((rows, 32), mx.bfloat16)
    k = mx.zeros((n, 128), mx.bfloat16)
    k[-1] = 1
    visible = mx.full((rows,), n, mx.int32)
    visible[1] = n - 1  # Hide the winner without changing the physical extent.
    blocks = np.tile(np.arange(1, 4096, 2, dtype=np.int32), (rows, 1))
    last = (n - 1) // 8
    blocks[:, -1] = last
    blocks[2, 63] = last
    blocks[2, 64:] = -1  # 63 complete blocks, the last block, then padding.

    # Derive global IDs directly. The high-scoring last key displaces the
    # 512th tied key, but appears last in the position-ordered output.
    first = (blocks[0, :64, None] * 8 + np.arange(8, dtype=np.int32)).ravel()
    expected = np.tile(first, (rows, 1))
    expected[:, -1] = n - 1
    expected[1] = first
    expected[2, 504:] = -1
    tail = np.arange(last * 8, n, dtype=np.int32)
    expected[2, 504:504 + len(tail)] = tail

    got = ix.score_candidate_blocks_topk(q, w, k, mx.array(blocks), visible, 512)
    assert got.dtype == mx.int32
    np.testing.assert_array_equal(np.asarray(got), expected)


@pytest.mark.parametrize("rows", [127, 128])
def test_m5_candidate_row_boundary(monkeypatch, rows):
    _require_metal()
    native_m5 = mx.device_info()["device_name"] == "Apple M5"
    _enable(monkeypatch)
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    # Exercise #38 on a real base M5 only. Other Metal devices still check
    # the 127-row fused path and the 128-row generic fallback.
    monkeypatch.setenv("DEEPINFER_M5_CANDIDATES", "1" if native_m5 else "0")
    with (
        patch.object(ix, "_m5_candidate_topk_kernel", wraps=ix._m5_candidate_topk_kernel) as fused,
        patch.object(m5, "gather", wraps=m5.gather) as mpp,
    ):
        _check_ordered_ids(rows, 32768)
    assert fused.called == (rows == 127)
    assert mpp.called == (rows == 128 and native_m5)


@pytest.mark.parametrize("tail", range(1, 8))
@pytest.mark.parametrize("device,rows", [("Apple M5", 127), ("Apple M4", 8)])
def test_partial_candidate_block(monkeypatch, device, rows, tail):
    _require_metal()
    _enable(monkeypatch)
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": device})
    monkeypatch.setenv("DEEPINFER_M4_GATHER", "1")
    monkeypatch.setenv("DEEPINFER_M5_CANDIDATES", "1")
    monkeypatch.setattr(ix, "_m5_candidate_topk_kernel", lambda: pytest.fail("fused partial block"))
    with patch.object(ix, "_gather_four_blocks_kernel", wraps=ix._gather_four_blocks_kernel) as four:
        _check_ordered_ids(rows, 32768 + tail)
    assert four.called == (device == "Apple M4")  # Keep #44's short gather.
