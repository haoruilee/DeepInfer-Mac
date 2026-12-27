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


@pytest.mark.parametrize("tail", range(8))
def test_m4_short_gather_preserves_last_block_and_order(monkeypatch, tail):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal is required for the gathered scorers")
    rng = np.random.default_rng(1220 + tail)
    rows, n = tail + 1, 24576 + tail

    def bf16(*shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q, w, keys = bf16(rows, 32, 128), bf16(rows, 32), bf16(n, 128)
    blocks = np.broadcast_to(np.arange(2048, dtype=np.int32), (rows, 2048)).copy()
    # The last physical block can occupy any one of four slots, followed by padding.
    slot = tail % 4
    blocks[0, slot] = (n - 1) // 8
    blocks[0, slot + 1:] = -1
    visible = np.full(rows, n, dtype=np.int32)
    if rows > 1:
        blocks[1:, -1] = (n - 1) // 8
        visible[1:] -= np.arange(rows - 1)
        w[-1] = 0  # All visible scores tie.
    args = q, w, keys, mx.array(blocks), mx.array(visible)
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4"})
    monkeypatch.delenv("DEEPINFER_M4_GATHER", raising=False)
    scores = ix._gathered_scores(*args)
    expected = ix.score_candidate_blocks_topk(*args, 512)
    mx.eval(scores, expected)

    monkeypatch.setenv("DEEPINFER_M4_GATHER", "1")
    monkeypatch.setattr(ix, "_score_blocks_kernel", lambda **kw: pytest.fail("unexpected fallback"))
    actual = ix._gathered_scores(*args)
    got = ix.score_candidate_blocks_topk(*args, 512)
    np.testing.assert_array_equal(np.asarray(actual.view(mx.uint16)), np.asarray(scores.view(mx.uint16)))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
    live = np.r_[0:slot * 8, n - (tail or 8):n]
    np.testing.assert_array_equal(np.asarray(got[0]), np.pad(live, (0, 512 - len(live)), constant_values=-1))
    if rows > 1:
        np.testing.assert_array_equal(np.asarray(got[-1]), np.arange(512))


def test_m4_short_gather_keeps_other_devices_and_shapes_on_default(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected four-block gather")

    monkeypatch.setattr(ix, "_gather_four_blocks_kernel", unexpected)
    monkeypatch.delenv("DEEPINFER_M4_PRO_GATHER", raising=False)
    q = mx.zeros((9, 32, 128), mx.bfloat16)
    w = mx.zeros((9, 32), mx.bfloat16)
    keys = mx.zeros((20481, 128), mx.bfloat16)
    blocks = mx.broadcast_to(mx.arange(2048)[None, :], (9, 2048))
    visible = mx.full((9,), 20480, mx.int32)

    def run(rows=8, k=keys, b=blocks):
        ix._gathered_scores(q[:rows], w[:rows], k, b[:rows], visible[:rows])

    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4"})
    monkeypatch.delenv("DEEPINFER_M4_GATHER", raising=False)
    run()
    monkeypatch.setenv("DEEPINFER_M4_GATHER", "1")
    run(rows=9)
    run(k=keys[:-1])
    run(b=blocks[:, :-1])
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Pro"})
    run()
