"""Check dense scoring and dispatch without allocating a gigabyte for unit tests."""
import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.fixture(autouse=True)
def dense_defaults(monkeypatch):
    for key in (
        "DENSE_MODE", "DENSE_CHUNK_KEYS", "BLOCK_PRESCREEN", "M5_DENSE",
        "M5_EXACT_TILES", "L20_DUAL_CHUNKED", "INDEXER_QUEUE",
    ):
        monkeypatch.delenv("DEEPINFER_" + key, raising=False)


@pytest.mark.parametrize("rows,keys", [(16, 259), (17, 1031), (65, 32769), (79, 16385), (97, 131073)])
def test_queued_scores_match_full_rows_bit_for_bit(rows, keys):
    rng = np.random.default_rng(7)
    q, w, k = [mx.array(rng.normal(size=shape).astype(np.float32)).astype(mx.bfloat16)
               for shape in ((rows, 32, 128), (rows, 32), (keys, 128))]
    direct = ix._dense_slc_scores(q, w, k)
    queued = ix._queued_dense_scores(q, w, k)
    mx.eval(direct, queued)
    assert queued.shape == direct.shape and queued.dtype == direct.dtype
    assert mx.array_equal(queued.view(mx.uint16), direct.view(mx.uint16)).item()


def test_queued_selection_preserves_ties_and_visible_prefix():
    q = mx.ones((67, 32, 128), mx.bfloat16)
    w = mx.ones((67, 32), mx.bfloat16)
    k = mx.ones((771, 128), mx.bfloat16)
    vis = mx.arange(len(q), dtype=mx.int32) * 11
    scores = ix._queued_dense_scores(q, w, k)
    selected = ix.radix_topk_sorted(scores, vis, 512)
    ids = np.arange(512)[None, :]
    np.testing.assert_array_equal(np.asarray(selected), np.where(ids < np.asarray(vis)[:, None], ids, -1))


def test_short_slab_stays_on_the_standard_path(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("unexpected queued scoring for a small slab")

    monkeypatch.setenv("DEEPINFER_INDEXER_QUEUE", "1")
    monkeypatch.setattr(ix, "_queued_dense_scores", reject)
    q = mx.zeros((32, 32, 128), mx.bfloat16)
    w = mx.ones((32, 32), mx.bfloat16)
    k = mx.zeros((33, 128), mx.bfloat16)
    vis = mx.full((32,), 33, mx.int32)
    idx, cb = ix._dense_slab(q, w, vis, k, 4, False, 8, 8, False, None)
    assert cb is None
    np.testing.assert_array_equal(np.asarray(idx), np.tile(np.arange(4), (32, 1)))


@pytest.mark.parametrize(
    "flag,source,consumer,pressure,override,expected",
    [
        (None, False, False, False, {}, "standard"),
        ("0", False, False, False, {}, "standard"),
        ("1", True, False, False, {}, "standard"),
        ("1", False, True, False, {}, "standard"),
        ("1", False, False, True, {}, "block"),
        ("1", False, False, False, {}, "queued"),
        ("1", False, False, False, {"DENSE_MODE": "tiled"}, "standard"),
        ("1", False, False, False, {"DENSE_MODE": "block"}, "block"),
        ("1", False, False, False, {"DENSE_MODE": "chunked"}, "chunked"),
        ("1", False, False, False, {"DENSE_MODE": "chunked_online"}, "chunked"),
        ("1", False, False, False, {"DENSE_MODE": "block_chunked"}, "chunked"),
        ("1", False, False, False, {"BLOCK_PRESCREEN": "1"}, "standard"),
        ("1", False, False, False, {"BLOCK_PRESCREEN": "recompute"}, "recompute"),
        ("1", False, False, False, {"M5_DENSE": "1"}, "standard"),
        ("1", False, False, False, {"M5_EXACT_TILES": "1"}, "standard"),
        ("1", True, False, False, {"L20_DUAL_CHUNKED": "force"}, "dual"),
    ],
)
def test_dispatch_large_dense_slab(monkeypatch, flag, source, consumer, pressure, override, expected):
    # Fail out before scoring to test precedence without materializing head scores.
    class RouteSelected(Exception):
        pass

    def route(name):
        def selected(*args, **kwargs):
            raise RouteSelected(name)
        return selected

    if flag is not None:
        monkeypatch.setenv("DEEPINFER_INDEXER_QUEUE", flag)
    for key, value in override.items():
        monkeypatch.setenv("DEEPINFER_" + key, value)
    monkeypatch.setattr(ix, "_on_m5_gpu", lambda: False)
    monkeypatch.setattr(ix, "_dense_chunked_topk", route("chunked"))
    monkeypatch.setattr(ix, "_dense_l20_dual_chunked", route("dual"))
    monkeypatch.setattr(ix, "block_prescreen_recompute_topk", route("recompute"))
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx, "device_info", lambda: {"max_recommended_working_set_size": 1 if pressure else 1 << 34})
    monkeypatch.setattr(ix, "_dense_slc_scores", route("standard"))
    monkeypatch.setattr(ix, "_dense_block_scores", route("block"))
    monkeypatch.setattr(ix, "_queued_dense_scores", route("queued"))
    q = mx.zeros((256, 32, 128), mx.bfloat16)
    w = mx.ones((256, 32), mx.bfloat16)
    k = mx.zeros((131200, 128), mx.bfloat16)
    vis = mx.full((256,), len(k), mx.int32)
    with pytest.raises(RouteSelected, match=expected):
        ix._dense_slab(q, w, vis, k, 512, source, 2048, 8, consumer, None)


def test_queue_profile_and_visibility(monkeypatch):
    # Shape-only stand-ins keep this routing check independent of GPU memory.
    from types import SimpleNamespace

    def tensor(*shape):
        return SimpleNamespace(shape=shape, dtype=mx.bfloat16)

    q, w, k = tensor(256, 32, 128), tensor(256, 32), tensor(131072, 128)
    vis, scores, result = object(), object(), object()

    def select(s, visible, topk, pad_to):
        assert s is scores and visible is vis
        assert topk == pad_to == 512
        return result

    monkeypatch.setenv("DEEPINFER_INDEXER_QUEUE", "1")
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx, "device_info", lambda: {"max_recommended_working_set_size": 1 << 34})
    monkeypatch.setattr(ix, "_queued_dense_scores", lambda *args: scores)
    monkeypatch.setattr(ix, "radix_topk_sorted", select)
    profile = {}
    idx, cb = ix._dense_slab(q, w, vis, k, 512, False, 2048, 8, False, None, profile=profile)
    assert idx is result and cb is None
    assert profile["dense_mode"] == ["queued"]
