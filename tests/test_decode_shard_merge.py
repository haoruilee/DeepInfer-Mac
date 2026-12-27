"""Bitwise parity of the optional one-row host merge against Metal."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


def packet(start, bits, dtype=np.uint16):
    ids = np.arange(1, len(bits) + 1, dtype=dtype)[None, :]
    return [start, ids, np.asarray(bits, np.uint16)[None, :], 0., len(bits)]


def compare(shards):
    original = [(s[1].copy(), s[2].copy()) for s in shards]
    ids, scores = [], []
    for offset, local, bits, _, _ in shards:
        if local.size:
            x = mx.array(local).astype(mx.int32)
            ids.append(mx.where(x == 0, -1, x + offset - 1))
            scores.append(mx.array(bits))
    got = ix._merge_decode_shards(shards, 512)
    assert got.shape == (1, 512) and got.dtype == mx.int32
    if ids:
        all_ids = mx.concatenate(ids, axis=1)
        bf16 = mx.concatenate(scores, axis=1).view(mx.bfloat16)
        pos = ix.radix_topk_sorted(bf16, mx.array([bf16.shape[1]]), 512)
        expected = mx.where(pos < 0, -1, mx.take_along_axis(all_ids, mx.maximum(pos, 0), axis=1))
    else:
        expected = mx.full((1, 512), -1, mx.int32)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected), strict=True)
    for before, after in zip(original, shards):
        for a, b in zip(before, after[1:3]):
            np.testing.assert_array_equal(a, b, strict=True)


def test_bf16_rank_table_and_all_encodings():
    # Mirror the scalar definition of bf16_to_monotone_key.
    def key(b):
        if (b & 0x7fff) > 0x7f80:
            b = 0xff80
        if b == 0x8000:
            b = 0
        return b ^ 0xffff if b >= 0x8000 else b | 0x8000

    table = ix._decode_bf16_order()
    assert not table.flags.writeable and table.dtype == np.uint16
    np.testing.assert_array_equal(table, [65535 - key(i) for i in range(65536)])
    for row in np.random.default_rng(97).permutation(65536).reshape(-1, 1024):
        compare([packet(0, row[:512]), packet(100000, row[512:], np.int32)])


@pytest.mark.parametrize("widths", [(0, 0), (0, 8), (255, 256), (256, 256), (257, 256),
                                    (512, 0, 493, 32), (512,) * 8])
def test_partial_shards_padding_and_ties(widths):
    for bits in ([0x8000, 0], [0x7fc0, 0xff80, 0xffff],
                 [0x8080, 0x8001, 0, 1, 0x007f, 0x0080, 0x7f80, 0xff80]):
        shards = [packet(i * 100000, np.resize(bits, width), np.uint16 if i % 2 else np.int32)
                  for i, width in enumerate(widths)]
        compare(shards)
        for s in shards:
            s[1][:, -3:] = 0
            s[2][:, -3:] = 0xff80
            s[1].flags.writeable = s[2].flags.writeable = False
        compare(shards)


def test_mixed_widths_and_reverse_arrival(monkeypatch):
    calls = []
    impl = ix._merge_decode_shards

    def record(shards, k):
        calls.append(([s[0] for s in shards], k))
        return impl(shards, k)

    monkeypatch.setattr(ix, "_merge_decode_shards", record)

    class Peers:
        peers = [1, 2]

        def exchange(self, payload):
            assert set(payload) == set(self.peers)
            far = packet(100000, np.zeros(512), np.int32)
            far[1] += 65536
            far[4] = 66048
            far[2][0, 0] = 0x7f80
            return {1: far, 2: packet(0, np.full(512, 0x8000))}

    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128),
                           uses_candidates=False, is_candidate_source=False)
    args = (attn, mx.zeros((1, 32, 128)), mx.zeros((1, 32)), mx.array([0]),
            mx.zeros((0, 128)), 9999, Peers())
    monkeypatch.delenv("DEEPINFER_HOST_INDEX_MERGE", raising=False)
    ref = ix.distributed_index_topk(*args)
    assert not calls
    monkeypatch.setenv("DEEPINFER_HOST_INDEX_MERGE", "1")
    got = ix.distributed_index_topk(*args)
    assert calls == [([0, 9999, 100000], 512)]
    assert got.tolist() == ref.tolist() == [list(range(511)) + [165536]]


@pytest.mark.parametrize("rows,k,world,flag", [(1, 512, 2, "0"), (1, 512, 4, "true"),
                                              (1, 256, 2, "1"), (2, 512, 2, "1"),
                                              (1, 512, 1, "1"), (1, 512, 5, "1")])
def test_fallback(monkeypatch, rows, k, world, flag):
    monkeypatch.setenv("DEEPINFER_HOST_INDEX_MERGE", flag)
    monkeypatch.setattr(ix, "_merge_decode_shards", lambda *_: pytest.fail("unexpected host merge"))
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=k, index_n_heads=32, index_head_dim=128),
                           uses_candidates=False, is_candidate_source=False)
    mesh = SimpleNamespace(peers=range(1, world), exchange=lambda packets: packets)
    out = ix.distributed_index_topk(attn, mx.zeros((rows, 32, 128)), mx.zeros((rows, 32)),
                                    mx.zeros((rows,), mx.int32), mx.zeros((0, 128)), 0, mesh)
    assert out.tolist() == [[-1] * k for _ in range(rows)]
