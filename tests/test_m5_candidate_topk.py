"""Parity and conservative dispatch for the base-M5 candidate consumer."""

import mlx.core as mx
import numpy as np
import pytest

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
