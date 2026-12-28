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


@pytest.mark.parametrize("rows,cut", [(2, 16384), (8, 65536), (9, 16384), (16, 32768)])
@pytest.mark.parametrize("ends", [(2**-26, -1), (-1, 2**-26)])
def test_shard_fp4_cutoff(rows, cut, ends):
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
