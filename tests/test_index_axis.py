"""Regression test for the runtime dispatch used by --index-axis."""
from types import SimpleNamespace

import mlx.core as mx
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix
from deepinfer_mac.model.model import Attention, Shared


@pytest.mark.parametrize("mode, rows, keys, expected", [
    (None, 15, 513, "key"),
    (None, 16, 65537, "query"),
    ("key", 16, 513, "key"),
    ("query", 1, 513, "key"),
    ("query", 2, 65537, "query"),
    ("query", 15, 513, "query"),
    ("auto", 1, 513, "key"),
    ("auto", 2, 513, "query"),
    ("auto", 2, 65537, "key"),
    ("auto", 16, 65537, "key"),
])
def test_index_axis_dispatch(monkeypatch, mode, rows, keys, expected):
    # Exercise Attention, not just the standalone cost estimator. Stop at
    # the two collectives so this test does not need sockets or a checkpoint.
    if mode is None:
        monkeypatch.delenv("DEEPINFER_INDEX_SHARD_AXIS", raising=False)
    else:
        monkeypatch.setenv("DEEPINFER_INDEX_SHARD_AXIS", mode)
    monkeypatch.setattr(ix, "distributed_index_topk", lambda *args: "key")
    monkeypatch.setattr(ix, "distributed_query_topk", lambda *args: "query")
    cfg = SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128, rope_head_dim=32)
    attn = SimpleNamespace(
        a=cfg, ratio=2, owns_index_k=False, index_mesh=SimpleNamespace(rank=0, world=2),
        i_wq_b=lambda qr: qr, i_weights_proj=lambda x: x,
        rope=SimpleNamespace(cos_sin=lambda pos: (mx.ones((rows, 16)), mx.zeros((rows, 16)))),
    )
    state = Shared()
    state.index_k = SimpleNamespace(view=lambda n: mx.broadcast_to(mx.zeros((1, 128)), (n, 128)))
    end = 2 * keys
    positions = mx.arange(end - rows, end)
    got = Attention._indexer(attn, mx.ones((rows, 32)), mx.ones((rows, 32, 128)),
                             None, 0, positions, state, None, end)
    assert got == expected
    assert state.collective
