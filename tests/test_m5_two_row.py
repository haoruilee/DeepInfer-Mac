"""Two-row split-K scoring is gated by the local MLX matmul dispatch."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix
from deepinfer_mac.model.ops import fp4_act_quant


FLAG = "DEEPINFER_M5_TWO_ROW"


@pytest.fixture
def clean(monkeypatch):
    for name in ("M5_TWO_ROW", "M4_SHORT_DENSE", "M2_MAX_SHORT_DENSE", "DENSE_MODE"):
        monkeypatch.delenv("DEEPINFER_" + name, raising=False)


def test_two_row_gate(clean, monkeypatch):
    # Test dispatch only. No MPP kernel runs on a simulated device.
    info = {"device_name": "Apple M5"}
    monkeypatch.setattr(mx, "device_info", lambda: info)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx.metal, "is_nax_available", lambda: True, raising=False)
    monkeypatch.setattr(mx, "__version__", "0.33.0")
    monkeypatch.setattr(ix, "_m5_two_row_layout", lambda *args: True)
    monkeypatch.setattr(ix, "_dense_slc_scores", lambda q, w, k: ("stock", len(k)))
    monkeypatch.setattr(ix, "_m5_two_row_scores", lambda q, w, k: ("split", len(k)))
    monkeypatch.setattr(ix, "radix_topk_sorted", lambda s, *args, **kw: s)
    monkeypatch.setattr(ix, "_masked_scores", lambda s, mask: s)

    def run(rows=2, width=131072, topk=512, masked=False, dtype=mx.bfloat16, heads=32):
        q = mx.zeros((rows, heads, 128), dtype)
        w = mx.zeros(q.shape[:2], dtype)
        k = mx.zeros((262273, 128), dtype)
        mask = mx.zeros((rows, len(k)), mx.bool_) if masked else None
        v = mx.full((rows,), width, mx.int32)
        return ix._short_query_exact_topk(q, w, v, k, topk, mask)

    assert run()[0] == "stock"
    monkeypatch.setenv(FLAG, "1")
    for width in (131072, 131073, 262272):
        assert run(width=width) == ("split", width)
    for change in (dict(rows=1), dict(rows=3), dict(width=131071), dict(width=262273),
                   dict(topk=511), dict(masked=True), dict(dtype=mx.float16), dict(heads=16)):
        assert run(**change)[0] == "stock"
    for chip in ("Apple M5 Pro", "Apple M5 Max", "Apple M4", "Apple M6"):
        info["device_name"] = chip
        assert run()[0] == "stock"
    info["device_name"] = "Apple M5"
    with monkeypatch.context() as off:
        off.setenv("DEEPINFER_DENSE_MODE", "slc")
        assert run()[0] == "stock"
    for obj, name, value in ((mx, "__version__", "0.33.1"), (mx, "default_device", lambda: mx.cpu),
                             (mx.metal, "is_nax_available", lambda: False),
                             (mx.metal, "is_available", lambda: False)):
        with monkeypatch.context() as off:
            off.setattr(obj, name, value)
            assert run()[0] == "stock"

    # The lockfile version has no Python is_nax_available().
    monkeypatch.setattr(mx, "__version__", "0.32.4")
    monkeypatch.delattr(mx.metal, "is_nax_available")
    assert run()[0] == "stock"
    info["architecture"] = "applegpu_g16g"
    assert run()[0] == "stock"
    info["architecture"] = "applegpu_g17g"
    assert run()[0] == "split"


@pytest.fixture
def base_m5(clean, monkeypatch):
    if (not ix._on_m5_gpu() or mx.device_info()["device_name"] != "Apple M5"
            or not ix._m5_split_k_backend()
            or (mx.__version__ == "0.32.4" and not ix._m5_split_k_order().item())):
        pytest.skip("requires base M5 with thin NAX GEMM on MLX 0.32.4 or 0.33.0")
    monkeypatch.setenv(FLAG, "1")


def compare(q, w, k, vis, *, split=True):
    ref = ix._dense_slc_scores(q, w, k)
    if split:
        scores = ix._m5_two_row_scores(q, w, k)
        np.testing.assert_array_equal(np.asarray(ref.view(mx.uint16)), np.asarray(scores.view(mx.uint16)))
    expected = ix.radix_topk_sorted(ref, vis, 512)
    profile = {}
    actual = ix._short_query_exact_topk(q, w, vis, k, 512, profile=profile)
    assert profile["dense_mode"] == ["short_m5_two_row" if split else "short_query_fast"]
    assert profile.get("host_syncs", 0) == int(len(k) >= 131072)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    return actual


@pytest.mark.parametrize("width,slot,b,c,quant", [
    (65664, 65663, 64, 65, False),    # #31, below the gate
    (65664, 65663, 64, 66, False),    # #47, below the gate
    (131200, 131199, 64, 65, False),  # same 128-key tail with split-K enabled
    (131200, 131199, 64, 66, False),
    (131200, 131071, 64, 65, False),  # inside a fused slab
    (131200, 131071, 64, 66, False),
    (131200, 131071, 64, 96, True),   # survives FP4 and exposes the K=128 cutoff flip
    (131200, 131071, 32, 64, True),
    (131073, 131072, 64, 96, True),   # one-key tail can reverse the full-slab answer
    (131073, 131072, 32, 64, True),
])
def test_cutoff(base_m5, width, slot, b, c, quant):
    q = mx.zeros((2, 32, 128), mx.bfloat16)
    q[:, 0, :] = 1
    w = mx.zeros((2, 32), mx.bfloat16)
    w[:, 0] = 1
    k = mx.zeros((width, 128), mx.bfloat16)
    k[:511, 0] = 1
    k[511, 0] = 2**-27
    k[slot, 0] = 1
    k[slot, b] = -1
    k[slot, c] = 2**-26
    if quant:
        q4, k4 = fp4_act_quant(q), fp4_act_quant(k)
        for a, a4 in ((q, q4), (k, k4)):
            assert mx.array_equal(a.view(mx.uint16), a4.view(mx.uint16)).item()
        q, k = q4, k4
    ids = compare(q, w, k, mx.array([slot, width], mx.int32), split=width >= 131072)
    assert ids[0, -1].item() == 511
    assert ids[1, -1].item() in (511, slot)


def test_locked_mlx_checks_reduction_once(base_m5, monkeypatch):
    # A K=128 reduction keeps both epsilons. Its cutoff can differ from split-K.
    monkeypatch.setattr(mx, "__version__", "0.32.4")
    calls = []

    def wrong_order(q, w, k):
        calls.append((q.shape, w.shape, k.shape))
        return mx.full((2, k.shape[0]), 2.0 ** -26, mx.bfloat16)

    monkeypatch.setattr(ix, "_dense_slc_scores", wrong_order)
    q = mx.ones((2, 32, 128), mx.bfloat16)
    w = mx.ones((2, 32), mx.bfloat16)
    k = mx.ones((ix.SLC_KEY_TILE, 128), mx.bfloat16)
    ix._m5_split_k_order.cache_clear()
    try:
        assert not ix._m5_two_row_layout(q, w, k)
        assert not ix._m5_two_row_layout(q, w, k)
        assert calls == [(q.shape, w.shape, k.shape)]
    finally:
        ix._m5_split_k_order.cache_clear()


def test_irregular_views(base_m5):
    width = 131072
    q = mx.ones((2, 32, 128), mx.bfloat16)
    w = mx.ones((2, 32), mx.bfloat16)
    k = mx.ones((width, 128), mx.bfloat16)
    vis = mx.array([0, width], mx.int32)
    for args in ((q[:, :, ::-1], w, k), (q, w[:, ::-1], k),
                 (q, w, mx.ones((128, width), mx.bfloat16).T),
                 (mx.ones((q.size + 1,), mx.bfloat16)[1:].reshape(q.shape), w, k),
                 (q, w, mx.ones((k.size + 1,), mx.bfloat16)[1:].reshape(k.shape))):
        assert not ix._m5_two_row_layout(*args)
        ids = compare(*args, vis, split=False)
        assert ids[0].tolist() == [-1] * 512
        assert ids[1].tolist() == list(range(512))


@pytest.mark.parametrize("width", [131072, 147455, 262272])
def test_dense_scores(base_m5, width):
    rng = np.random.default_rng(width)
    q, w, k = (mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)
               for shape in ((2, 32, 128), (2, 32), (width, 128)))
    ids = compare(q, w, k, mx.array([5, width], mx.int32))
    assert ids[0].tolist() == list(range(5)) + [-1] * 507
