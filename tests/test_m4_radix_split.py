"""Exact split selection, including positions tied across slice boundaries."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.fixture
def m4(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    for name in ("RADIX_BANDS", "RADIX_SCAN4", "M4_RADIX_SPLIT"):
        monkeypatch.delenv("DEEPINFER_" + name, raising=False)
    # Exercise the dispatch even when running this test on another Metal Mac.
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4"})


@pytest.mark.parametrize("rows, size", [(9, 131072), (16, 196609), (32, 262272)])
def test_split_matches_ordered_ids(m4, monkeypatch, rows, size):
    data = np.random.default_rng(912).standard_normal((rows, size), dtype=np.float32)
    width = (size + 7) // 8
    data[0] = 0
    data[0, ::2] = -0.0
    data[1] = -np.inf
    data[1, 5::1001] = 3.5  # sparse valid scores mixed with invalid positions
    data[2] = np.nan
    data[3, :width] = 30  # all winners concentrated in the first slice
    data[4, width - 257:width + 257] = 30
    data[4, -1] = np.inf
    data[5, 500:] = np.inf  # invisible values must not win
    data[8, -1] = np.inf  # the last slice is partly visible
    visible = [size, size, size, size, size, 500, 0, 512, size - 1] + [size] * (rows - 9)
    scores = mx.array(data).astype(mx.bfloat16)
    limits = mx.array(visible, mx.int32)
    ref = ix.radix_topk_sorted(scores, limits, 512, 517)
    monkeypatch.setenv("DEEPINFER_M4_RADIX_SPLIT", "1")
    got = ix.radix_topk_sorted(scores, limits, 512, 517)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    np.testing.assert_array_equal(np.asarray(got[0, :512]), np.arange(512))
    assert np.all(np.asarray(got[:, 512:]) == -1)
    assert not np.any(np.asarray(got[8]) == size - 1)
    np.testing.assert_array_equal(np.asarray(got[4, :512]), np.r_[width - 257:width + 254, size - 1])


@pytest.mark.parametrize("rows,split", [(1, False), (8, False), (1, True), (8, True), (9, True)])
@pytest.mark.parametrize("lo,hi", [(1, 2), (0x8002, 0x8001)])
def test_merge_keeps_bf16_subnormals(m4, monkeypatch, rows, split, lo, hi):
    # The last 510 keys outrank every earlier one, even though both BF16
    # values would round to zero in a floating-point mask on some GPUs.
    size = 131073
    bits = np.full((rows, size), lo, dtype=np.uint16)
    bits[:, -510:] = hi
    scores = mx.array(bits).view(mx.bfloat16)
    visible = mx.full((rows,), size, mx.int32)
    if split:
        monkeypatch.setenv("DEEPINFER_M4_RADIX_SPLIT", "1")
    ids = ix.radix_topk_sorted(scores, visible, 512)
    expected = np.r_[0, 1, size - 510:size]
    np.testing.assert_array_equal(np.asarray(ids), np.tile(expected, (rows, 1)))


def test_split_dispatch(m4, monkeypatch):
    calls = []

    def record(kernel):
        def inner(**kwargs):
            calls.append((kernel, kwargs["inputs"][0].shape, kwargs["grid"][0] // 128))
            return kernel(**kwargs)
        return inner

    make = ix._radix_topk_kernel
    scan4 = ix._radix_topk_scan4_kernel()
    normal, bands = make(False), make(True)
    split, merge = make(True, "pack"), make(True, "merge")
    monkeypatch.setattr(ix, "_radix_topk_kernel", lambda *args: record(make(*args)))
    monkeypatch.setattr(ix, "_radix_topk_scan4_kernel", lambda: record(scan4))

    def run(rows=9, size=131072, k=512):
        calls.clear()
        ix.radix_topk_sorted(mx.zeros((rows, size), mx.bfloat16), mx.full((rows,), size, mx.int32), k)
        return calls.copy()

    assert run() == [(normal, (9, 131072), 9)]
    monkeypatch.setenv("DEEPINFER_M4_RADIX_SPLIT", "1")
    assert run() == [(split, (9, 131072), 72), (merge, (9, 4096), 9)]
    assert run(size=131073) == [(split, (9, 131073), 72), (merge, (9, 4096), 9)]
    assert run(rows=8) == [(split, (8, 131072), 128), (merge, (8, 8192), 8)]
    assert run(rows=1, size=32768) == [(split, (1, 32768), 4), (merge, (1, 2048), 1)]
    assert run(rows=1, size=32767) == [(normal, (1, 32767), 1)]
    for args in [(9, 131071, 512), (9, 262273, 512), (33, 131072, 512), (9, 131072, 511)]:
        assert run(*args) == [(normal, args[:2], args[0])]
    monkeypatch.setenv("DEEPINFER_RADIX_BANDS", "1")
    assert run(rows=16) == [(bands, (16, 131072), 16)]
    monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "1")
    assert run() == [(scan4, (9, 131072), 9)]
    monkeypatch.delenv("DEEPINFER_RADIX_SCAN4")
    monkeypatch.delenv("DEEPINFER_RADIX_BANDS")
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Pro"})
    assert run() == [(normal, (9, 131072), 9)]


def test_m4_pro_long_rows(m4, monkeypatch):
    # The M4 Pro's short-query switch must not silently opt in larger batches.
    for name in ("DEEPINFER_M4_PRO_SHORT_RADIX", "DEEPINFER_M4_PRO_RADIX_SPLIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Pro"})
    packed = ix._packed_radix_topk
    calls = []

    def record(scores, vis, k):
        calls.append(scores.shape)
        return packed(scores, vis, k)

    def run(rows, size, k=512):
        # A visible tie crosses a partition. A larger key just after the
        # visibility limit must not displace the first tied winner.
        scores = mx.zeros((rows, size), mx.bfloat16)
        edge = (size + 7) // 8
        scores[:, :511] = 2
        scores[:, edge - 1:edge + 1] = 1
        scores[:, -1] = 10
        vis = mx.full((rows,), size - 1, mx.int32)
        vis[0] = 511
        ids = ix.radix_topk_sorted(scores, vis, k)
        assert ids[0].tolist() == list(range(511)) + [-1] * (k - 511)
        assert ids[-1].tolist() == list(range(511)) + [edge - 1] * (k - 511)

    monkeypatch.setattr(ix, "_packed_radix_topk", record)
    run(9, 131072)
    monkeypatch.setenv("DEEPINFER_M4_PRO_SHORT_RADIX", "1")
    run(9, 131072)
    run(8, 131072)
    assert calls == [(8, 131072)]
    calls.clear()
    monkeypatch.delenv("DEEPINFER_M4_PRO_SHORT_RADIX")
    monkeypatch.setenv("DEEPINFER_M4_PRO_RADIX_SPLIT", "1")
    for rows, size in [(8, 131072), (9, 131071), (9, 131072), (17, 196737),
                       (32, 262272), (32, 262273), (33, 131072)]:
        run(rows, size)
    run(9, 131072, 511)
    for name in ("DEEPINFER_RADIX_BANDS", "DEEPINFER_RADIX_SCAN4"):
        monkeypatch.setenv(name, "1")
        run(16, 131072)
        monkeypatch.delenv(name)
    for chip in ("Apple M4", "Apple M4 Max", "Apple M5 Pro"):
        monkeypatch.setattr(mx, "device_info", lambda: {"device_name": chip})
        run(9, 131072)
    assert calls == [(9, 131072), (17, 196737), (32, 262272)]


def test_winner_scores_preserve_all_bf16_encodings():
    # A mask, including the one before a shard exchange, is a bit copy.
    bits = mx.arange(65536, dtype=mx.int32)[None, :].astype(mx.uint16)
    ids = mx.arange(65535, -2, -1, dtype=mx.int32)[None, :]
    got = ix._winner_scores(bits.view(mx.bfloat16), ids).view(mx.uint16)
    np.testing.assert_array_equal(np.asarray(got[0]), np.r_[65535:-1:-1, 0xff80])


def test_paged_overflow_preserves_subnormal_token_and_block_ranks():
    # HOT keys have subnormal scores. Refine a distinct zero-scoring key on
    # another page; the last block is forced independently of the token rank.
    q = mx.zeros((1, 32, 128), mx.bfloat16)
    w = mx.ones((1, 32), mx.bfloat16)
    keys = mx.ones((8192, 128), mx.bfloat16)
    keep = mx.zeros((1, 256), mx.uint32)
    keep[0, 128] = 1
    hot = mx.array([0, 8, 16, 24, 32])
    scores = mx.array([[1, 2, 2, 0x8001, 0x8002]], mx.uint16).view(mx.bfloat16)
    ids, blocks, pages = ix._paged_refine_overflow_rows(
        q, w, mx.array([8192]), keys, keep, mx.array([[0, 1]]), scores, hot,
        topk=2, is_candidate_source=True, cand_topk_blocks=3, page_budget=64,
    )
    assert pages == 1
    assert ids.tolist() == [[8, 16]]
    assert blocks.tolist() == [[1, 2, 1023]]


def test_packed_radix_short_strides_and_hidden_tails(m4, monkeypatch):
    # #28's strided short batches. Include +/-0, NaNs, infinities, very
    # sparse survivors and an unaligned tail. Last visible ID exceeds 16 bits.
    size = 262271
    bits = np.full((size, 8), 0x8000, np.uint16)
    bits[::2] = 0
    bits[::31, 0] = 0x7fc1
    bits[-1, :2] = 0x7f80
    bits[:, 2] = 0xff80
    bits[[12, size - 1], 2] = [1, 2]
    scores = mx.array(bits).T.view(mx.bfloat16)
    visible = mx.array([size, size - 1, size, 511, 0, -1, 512, size + 1], mx.int32)
    ref = ix.radix_topk_sorted(scores, visible, 512, 519)
    monkeypatch.setenv("DEEPINFER_M4_RADIX_SPLIT", "1")
    got = ix.radix_topk_sorted(scores, visible, 512, 519)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    assert got[0, 511].item() == size - 1
    assert got[1, 511].item() == 511
    assert got[2, 511].item() == size - 1
    assert np.all(np.asarray(got[:, 512:]) == -1)
