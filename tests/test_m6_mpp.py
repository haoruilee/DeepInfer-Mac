"""Base M6 prefill dispatch. Exercise all fallback gates without requiring M6 hardware."""

import mlx.core as mx
import pytest

from deepinfer_mac.model import _m5_exact_tiles as tiles, flash_indexer_mlx as ix


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("M5_DENSE", "M5_EXACT_TILES", "M6_MPP", "BLOCK_PRESCREEN", "DENSE_MODE", "L20_DUAL_CHUNKED"):
        monkeypatch.delenv("DEEPINFER_" + key, raising=False)


@pytest.mark.parametrize("rows,keys,expected", [
    (16, 262272, False), (32, 262272, False), (64, 131200, False),
    (64, 196607, False), (64, 196608, True), (127, 131072, False),
    (128, 131071, False), (128, 131072, True), (256, 262272, True),
])
def test_tiles_crossover(rows, keys, expected):
    assert ix._m6_use_tiles(rows, keys) is expected


@pytest.mark.parametrize("changes", [
    {"flag": None}, {"flag": "0"}, {"device": "Apple M5"}, {"device": "Apple M6 Pro"},
    {"cpu": True}, {"metal": False}, {"rows": 15}, {"keys": 16383}, {"keys": 262273},
    {"topk": 511}, {"heads": 16}, {"dtype": mx.float16}, {"uses_candidates": True},
    {"is_candidate_source": True}, {"mode": "block"}, {"screen": "1"}, {"pressure": True},
])
def test_only_opt_in_dense_prefill(monkeypatch, changes):
    class Fallback(Exception):
        pass

    def fallback(*args, **kwargs):
        raise Fallback

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected MPP dispatch")

    args = dict(flag="1", device="Apple M6", rows=128, keys=131072, heads=32, dtype=mx.bfloat16)
    args.update(changes)
    if args["flag"] is not None:
        monkeypatch.setenv("DEEPINFER_M6_MPP", args["flag"])
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", args.get("mode", "auto"))
    monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", args.get("screen", "0"))
    limit = 0 if args.get("pressure") else 1 << 40
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": args["device"], "max_recommended_working_set_size": limit})
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu if args.get("cpu") else mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: args.get("metal", True))
    monkeypatch.setattr(ix, "_dense_slc_scores", fallback)
    monkeypatch.setattr(ix, "_dense_block_scores", fallback)
    monkeypatch.setattr(ix, "_mpp_dense_scores", unexpected)
    monkeypatch.setattr(tiles, "run", unexpected)
    r, h = args["rows"], args["heads"]
    q = mx.zeros((r, h, 128), args["dtype"])
    k = mx.zeros((args["keys"], 128), mx.bfloat16)
    with pytest.raises(Fallback):
        ix._dense_slab(q, mx.zeros((r, h), mx.bfloat16), mx.zeros((r,), mx.int32), k,
                       args.get("topk", 512), args.get("is_candidate_source", False), 2048, 8,
                       args.get("uses_candidates", False), None)


@pytest.mark.skipif(not mx.metal.is_available() or mx.default_device() != mx.gpu
                    or mx.device_info().get("device_name") != "Apple M6", reason="base M6 hardware parity")
@pytest.mark.parametrize("rows,keys,kind,mode", [
    (17, 16385, "random", "m6_mpp_dense"),
    (65, 196609, "random", "m6_mpp_tiles"),
    (128, 131073, "ties", "m6_mpp_tiles"),
])
def test_m6_exact_ids(monkeypatch, rows, keys, kind, mode):
    def data(shape, seed):
        if kind == "ties":
            return mx.ones(shape, mx.bfloat16)
        return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)

    q, w, k = data((rows, 32, 128), 3), data((rows, 32), 4), data((keys, 128), 5)
    vis = mx.array([0, 1, 511, 512, 513, keys - 1] + [keys] * (rows - 6), mx.int32)
    ref = ix._dense_slc_scores(q, w, k)
    if kind == "random" and rows < 64:
        assert mx.array_equal(ref.view(mx.uint16), ix._mpp_dense_scores(q, w, k).view(mx.uint16)).item()
    expected = ix.radix_topk_sorted(ref, vis, 512)
    mx.eval(expected)
    monkeypatch.setenv("DEEPINFER_M6_MPP", "1")
    profile = {}
    got, blocks = ix._dense_slab(q, w, vis, k, 512, False, 2048, 8, False, None, profile)
    assert blocks is None and profile["dense_mode"] == [mode]
    assert mx.array_equal(got, expected).item()
