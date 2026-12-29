"""Base M5: only opt in on the effective width, with stock scores and padding."""
import mlx.core as mx
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.fixture
def m5(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    for flag in ("M5_RADIX_SPLIT", "M5_PRO_RADIX_SPLIT", "M4_RADIX_SPLIT",
                 "M4_PRO_SHORT_RADIX", "M2_MAX_RADIX_SPLIT", "RADIX_SCAN4", "RADIX_BANDS"):
        monkeypatch.delenv("DEEPINFER_" + flag, raising=False)
    info = {"device_name": "Apple M5"}
    monkeypatch.setattr(mx, "device_info", lambda: info)
    return info


def test_base_m5_opt_in(m5, monkeypatch):
    assert not ix._packed_radix_enabled(1, 131072)
    monkeypatch.setenv("DEEPINFER_M5_PRO_RADIX_SPLIT", "1")
    assert not ix._packed_radix_enabled(1, 131072)
    monkeypatch.delenv("DEEPINFER_M5_PRO_RADIX_SPLIT")
    monkeypatch.setenv("DEEPINFER_M5_RADIX_SPLIT", "1")
    assert ix._packed_radix_enabled(16, 262272)
    assert not ix._packed_radix_enabled(17, 131072)
    for chip in ("Apple M5 Pro", "Apple M5 Max", "Apple M4", "Apple M2 Max"):
        m5["device_name"] = chip
        assert not ix._packed_radix_enabled(1, 131072)
    m5["device_name"] = "Apple M5"
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not ix._packed_radix_enabled(1, 131072)


def test_base_m5_trimmed_dispatch(m5, monkeypatch):
    # The short query path must gate on max(visible), not the allocation.
    q, w, keys = (mx.zeros(shape, mx.bfloat16) for shape in ((2, 32, 128), (2, 32), (262273, 128)))
    calls = []
    packed = ix._packed_radix_topk

    def record(scores, vis, k):
        calls.append(scores.shape)
        return packed(scores, vis, k)

    def run(limit, k=512):
        profile = {}
        ids = ix._short_query_exact_topk(q, w, mx.array([511, limit], mx.int32), keys, k, profile=profile)
        assert profile["dense_mode"] == ["short_query_fast"]
        assert ids[0].tolist() == list(range(511)) + [-1] * (k - 511)
        assert ids[1].tolist() == list(range(k))

    monkeypatch.setattr(ix, "_packed_radix_topk", record)
    run(131072)
    monkeypatch.setenv("DEEPINFER_M5_RADIX_SPLIT", "1")
    for limit in (131071, 131072, 131073, 262272, 262273):
        run(limit)
    run(131072, 511)
    for flag in ("DEEPINFER_RADIX_BANDS", "DEEPINFER_RADIX_SCAN4"):
        monkeypatch.setenv(flag, "1")
        run(131072)
        monkeypatch.delenv(flag)
    assert calls == [(2, 131072), (2, 131073), (2, 262272)]
