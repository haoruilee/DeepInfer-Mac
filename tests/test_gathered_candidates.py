"""Parity of the M4 Pro four-block gather (PR #27) with the general 8-key scorer."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


def test_four_block_gather_matches_score_bits_and_ordered_ids(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal is required for the gathered scorers")
    rng = np.random.default_rng(1204)
    rows, n = 16, 32768

    def bf16(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q, w, keys = bf16((rows, 32, 128)), bf16((rows, 32)), bf16((n, 128))
    w[-1] = 0  # Every candidate ties, including across SIMD groups.
    ids = np.empty((rows, 2048), dtype=np.int32)
    for row in ids:
        row[1:-1] = np.sort(rng.choice(n // 8 - 2, 2046, replace=False) + 1)
        row[0], row[-1] = 0, n // 8 - 1
    ids[4, 3:] = -1
    ids[5] = -1
    visible = mx.array([0, 1, 7, 8, n, n, 4095, 4096, *range(n - 7, n + 1)])
    args = q, w, keys, mx.array(ids), visible
    monkeypatch.delenv("DEEPINFER_M4_PRO_GATHER", raising=False)
    scores = ix._gathered_scores(*args)
    expected = ix.score_candidate_blocks_topk(*args, 512)
    mx.eval(scores, expected)

    monkeypatch.setenv("DEEPINFER_M4_PRO_GATHER", "1")
    # Exercise the actual Metal kernel even when running on a non-M4-Pro chip.
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Pro"})
    monkeypatch.setattr(ix, "_score_blocks_kernel", lambda **kw: pytest.fail("unexpected fallback"))
    actual = ix._gathered_scores(*args)
    got = ix.score_candidate_blocks_topk(*args, 512)
    np.testing.assert_array_equal(np.array(actual.view(mx.uint16)), np.array(scores.view(mx.uint16)))
    np.testing.assert_array_equal(np.array(got), np.array(expected))
    np.testing.assert_array_equal(np.array(got[-1]), (ids[-1, :64, None] * 8 + np.arange(8)).ravel())


def test_four_block_gather_keeps_default_and_fallbacks(monkeypatch):
    monkeypatch.setattr(ix, "_gather_four_blocks_kernel", lambda: pytest.fail("unexpected gather"))
    q = mx.zeros((16, 32, 128), mx.bfloat16)
    w = mx.zeros((16, 32), mx.bfloat16)
    k = mx.zeros((16392, 128), mx.bfloat16)
    blocks = mx.broadcast_to(mx.arange(2048)[None, :], (16, 2048))
    visible = mx.full((16,), 16384, mx.int32)
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Pro"})
    monkeypatch.delenv("DEEPINFER_M4_PRO_GATHER", raising=False)
    assert ix._gathered_scores(q, w, k, blocks, visible).shape == (16, 16384)
    monkeypatch.setenv("DEEPINFER_M4_PRO_GATHER", "1")
    assert ix._gathered_scores(q, w, k, blocks[:, :-1], visible).shape == (16, 16376)
    assert ix._gathered_scores(q, w, k[:-1], blocks, visible).shape == (16, 16384)
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Max"})
    assert ix._gathered_scores(q, w, k, blocks, visible).shape == (16, 16384)
