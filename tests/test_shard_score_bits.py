"""Key-sharded Top-K must send the scores that chose its local IDs."""
from pathlib import Path
import runpy

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix

replay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "experiments" / "shard_score_replay.py"))
layer = replay["layer"]


class Peer:
    """Replay a peer's real packet without a listening socket."""

    peers = (1,)

    def __init__(self, other=None):
        self.other = other

    def exchange(self, payload):
        self.packet = payload[1]
        return {} if self.other is None else {1: self.other}


@pytest.mark.parametrize("rows,cut,mode", [
    (2, 16384, "auto"), (8, 65536, "auto"), (9, 16384, "auto"), (16, 32768, "auto"),
    (16, 16384, "m4_row_topk"), (9, 32768, "chunked"), (9, 32768, "chunked_online"),
])
@pytest.mark.parametrize("ends", [(2**-26, -1), (-1, 2**-26)])
def test_shard_fp4_cutoff(rows, cut, mode, ends, monkeypatch):
    if mode == "m4_row_topk":
        monkeypatch.setenv("DEEPINFER_M4_ROW_TOPK", "1")
    else:
        monkeypatch.setenv("DEEPINFER_DENSE_MODE", mode)
    # Adapt experiments/fp4_index_cutoff.py. The last tile has one key.
    # Both dot-product orders are plausible; compare with this device's
    # *local* ranking scores rather than hard-coding a chip-specific value.
    q, w, keys, vis = replay["cutoff"](rows, cut, (1, *ends))
    parts = [ix._dense_slc_scores(q, w, ks) for ks in (keys[:cut], keys[cut:])]
    expected = ix.radix_topk_sorted(mx.concatenate(parts, axis=1), vis, 512)
    right = Peer()
    ix.distributed_index_topk(layer(), q, w, vis, keys[cut:], cut, right)
    left = Peer(right.packet)
    got = ix.distributed_index_topk(layer(), q, w, vis, keys[:cut], 0, left)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))

    for peer, score in zip((left, right), parts):
        _, ids, bits, _, width = peer.packet
        assert ids.dtype == (np.uint16 if width <= 65535 else np.int32)
        assert bits.shape == ids.shape == (rows, 512)
        src = np.asarray(score.view(mx.uint16))
        np.testing.assert_array_equal(bits, np.take_along_axis(src, ids.astype(np.int32) - 1, axis=1))


@pytest.mark.parametrize("mode", ["m4_row_topk", "m6_mpp_dense", "chunked", "chunked_online", "block_chunked"])
def test_opt_in_dense_winner_bits(mode, monkeypatch):
    # Check dispatch and row order. Stub the M6-only scorer, not the gather.
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")
    if mode.startswith("m"):
        device = dict(mx.device_info(), device_name="Apple " + mode[:2].upper())
        monkeypatch.setattr(mx, "device_info", lambda: device)
        if mode == "m4_row_topk":
            monkeypatch.setenv("DEEPINFER_M4_ROW_TOPK", "1")
        else:
            monkeypatch.setenv("DEEPINFER_M6_MPP", "1")
            monkeypatch.setattr(ix, "_mpp_dense_scores", lambda q, w, k: w[:, :1] * k[None, :, 0])
    else:
        monkeypatch.setenv("DEEPINFER_DENSE_MODE", mode)

    # 65 x 131073 splits into three groups and a one-key tail on M4.
    rows, n = (65, 131073) if mode == "m4_row_topk" else (16, 32769)
    q = mx.zeros((rows, 32, 128), mx.bfloat16)
    w = mx.zeros((rows, 32), mx.bfloat16)
    keys = mx.zeros((n, 128), mx.bfloat16)
    q[:, 0, 0] = 1
    w[:, 0] = mx.arange(1, rows + 1).astype(mx.bfloat16)
    keys[:, 0] = (mx.arange(n) % 7).astype(mx.bfloat16)
    vis = mx.array(np.resize([0, 1, 511, 512, 4098, n - 1, n], rows), mx.int32)
    kept, prof = [], {}
    ids, _ = ix._dense_slab(q, w, vis, keys, 512, False, 2048, 8, False, None,
                            profile=prof, shard_scores=kept)
    expected = {"chunked": "chunked_flat", "block_chunked": "chunked_flat"}
    assert prof["dense_mode"] == [expected.get(mode, mode)]
    assert len(kept) == 1
    if mode == "m4_row_topk":
        assert prof["host_syncs"] == 1
    truth = ix._winner_scores(w[:, :1] * keys[None, :, 0], ids)
    np.testing.assert_array_equal(np.asarray(kept[0].view(mx.uint16)), np.asarray(truth.view(mx.uint16)))


@pytest.mark.parametrize("rows,width", [(4, 3), (4, 32), (9, 23), (257, 25)])
def test_shard_scores_with_partial_visibility(rows, width):
    k = 16
    vis = mx.array(np.linspace(0, width, rows, dtype=np.int32))
    q = mx.ones((rows, 32, 128), mx.bfloat16)
    w = mx.ones((rows, 32), mx.bfloat16)
    keys = mx.ones((width, 128), mx.bfloat16)
    peer = Peer()
    got = ix.distributed_index_topk(layer(k), q, w, vis, keys, 0, peer)
    pos = np.arange(k)
    truth = np.where(pos < np.asarray(vis)[:, None], pos, -1)
    np.testing.assert_array_equal(np.asarray(got), truth)
    _, ids, bits, _, _ = peer.packet
    assert ids.shape == bits.shape == (rows, min(width, k))
    np.testing.assert_array_equal(ids, truth[:, :width] + 1)
    np.testing.assert_array_equal(bits, np.where(ids, 0x4580, 0xff80))  # 32 * 128, or -inf


def test_mixed_slab_fallback(monkeypatch):
    # A zero-visible slab has no score matrix. Its padding must not displace
    # the dense slab's gathered scores, even with two different slab heights.
    monkeypatch.setattr(ix, "SLAB_QUERIES", 8)
    peer = Peer()
    q = mx.ones((11, 32, 128), mx.bfloat16)
    w = mx.ones((11, 32), mx.bfloat16)
    keys = mx.ones((30, 128), mx.bfloat16)
    vis = mx.array([0] * 8 + [7, 19, 30])
    got = ix.distributed_index_topk(layer(8), q, w, vis, keys, 0, peer)
    np.testing.assert_array_equal(np.asarray(got), np.where(np.arange(8) < np.asarray(vis)[:, None],
                                                           np.arange(8), -1))
    _, ids, bits, _, _ = peer.packet
    np.testing.assert_array_equal(bits, np.where(ids, 0x4580, 0xff80))


@pytest.mark.parametrize("cut", [65535, 65536])
@pytest.mark.parametrize("rows", [4, 9, 16])
def test_one_key_shard_enters_at_the_last_row(cut, rows):
    # The peer keeps its only key without needing a local top-K. It still
    # competes at the global cutoff, immediately across the ID-width boundary.
    q, w, keys, _ = replay["cutoff"](rows, cut, (1, 2**-26, -1))
    left, right = keys[:cut], keys[-1:]
    vis = mx.array(np.linspace(cut - 3, cut + 1, rows, dtype=np.int32))
    a = ix._dense_slc_scores(q, w, left)
    b = ix._dense_slc_scores(q, w, right)
    expected = ix.radix_topk_sorted(mx.concatenate([a, b], axis=1), vis, 512)

    tail = Peer()
    ix.distributed_index_topk(layer(), q, w, vis, right, cut, tail)
    head = Peer(tail.packet)
    got = ix.distributed_index_topk(layer(), q, w, vis, left, 0, head)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
    assert head.packet[1].dtype == (np.uint16 if cut == 65535 else np.int32)
    _, ids, bits, _, _ = tail.packet
    assert ids.shape == bits.shape == (rows, 1)
    np.testing.assert_array_equal(ids[:, 0], np.asarray(vis) > cut)
    np.testing.assert_array_equal(bits[:-1], 0xff80)
    assert bits[-1, 0] == np.asarray(b.view(mx.uint16))[-1, 0]
