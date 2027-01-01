"""Base M3 uses the existing packed selector, never a different scorer."""
import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.fixture
def m3(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    for flag in ("M3_RADIX_SPLIT", "RADIX_BANDS", "RADIX_SCAN4"):
        monkeypatch.delenv("DEEPINFER_" + flag, raising=False)
    # Unit-test the routing on any Metal CI runner. Replays use the real chip.
    info = {"device_name": "Apple M3"}
    monkeypatch.setattr(mx, "device_info", lambda: info)
    return info


def test_base_m3_dispatch(m3, monkeypatch):
    calls = []
    original = ix._packed_radix_topk

    def observe(scores, visible, k):
        calls.append(scores.shape)
        return original(scores, visible, k)

    def select(rows=9, keys=131072, k=512):
        scores = mx.zeros((rows, keys), mx.bfloat16)
        ids = ix.radix_topk_sorted(scores, mx.full((rows,), keys, mx.int32), k)
        assert ids[0].tolist() == list(range(k))

    monkeypatch.setattr(ix, "_packed_radix_topk", observe)
    select()
    monkeypatch.setenv("DEEPINFER_M3_RADIX_SPLIT", "1")
    select()
    select(8, 131072)
    select(16, 262272)
    select(9, 131071)
    select(17, 131072)
    select(9, 262273)
    select(k=511)
    for flag in ("DEEPINFER_RADIX_SCAN4", "DEEPINFER_RADIX_BANDS"):
        monkeypatch.setenv(flag, "1")
        select()
        monkeypatch.delenv(flag)
    for name in ("Apple M3 Pro", "Apple M3 Max", "Apple M3 Ultra", "Apple M4"):
        m3["device_name"] = name
        select()
    assert calls == [(9, 131072), (16, 262272)]
    m3["device_name"] = "Apple M3"
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not ix._packed_radix_enabled(9, 131072)


@pytest.mark.parametrize("rows", [9, 16])
def test_m3_last_winner_across_slices(m3, monkeypatch, rows):
    # A tie spans a slice boundary. The final visible key outranks the
    # other contenders by one BF16 subnormal unit. Hide a trailing +inf.
    n = 131073
    seam = (n + 7) // 8
    bits = np.zeros((rows, n), dtype=np.uint16)
    bits[:, seam - 256:seam + 256] = 1
    bits[:, -2:] = [2, 0x7f80]
    x = mx.array(bits.T.copy()).view(mx.bfloat16).T
    vis = mx.array([n - 1, 0, 510] + [n] * (rows - 3), mx.int32)
    reference = ix.radix_topk_sorted(x, vis, 512, pad_to=514)
    monkeypatch.setenv("DEEPINFER_M3_RADIX_SPLIT", "1")
    ids = np.asarray(ix.radix_topk_sorted(x, vis, 512, pad_to=514))
    np.testing.assert_array_equal(ids, np.asarray(reference))
    np.testing.assert_array_equal(ids[0], np.r_[seam - 256:seam + 255, n - 2, -1, -1])
    assert (ids[1] == -1).all()
    np.testing.assert_array_equal(ids[2], np.r_[0:510, -1, -1, -1, -1])
    np.testing.assert_array_equal(ids[-1], np.r_[seam - 256:seam + 254, n - 2, n - 1, -1, -1])
