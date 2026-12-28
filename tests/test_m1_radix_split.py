"""Base M1 may opt in to the packed selector. Its other family members may not."""

import mlx.core as mx
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.fixture
def m1(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    for flag in ("M1_RADIX_SPLIT", "M4_RADIX_SPLIT", "RADIX_SCAN4", "RADIX_BANDS"):
        monkeypatch.delenv("DEEPINFER_" + flag, raising=False)
    # Exercise the dispatch on other Metal test hosts too.
    info = {"device_name": "Apple M1"}
    monkeypatch.setattr(mx, "device_info", lambda: info)
    return info


def test_m1_dispatch_and_ties(m1, monkeypatch):
    calls = []
    packed = ix._packed_radix_topk

    def record(scores, vis, k):
        calls.append(scores.shape)
        return packed(scores, vis, k)

    def run(rows, n, k=512):
        # All scores tie, so the earliest positions must win.
        ids = ix.radix_topk_sorted(mx.zeros((rows, n), mx.bfloat16), mx.full((rows,), n, mx.int32), k, k + 1)
        assert ids[-1].tolist() == list(range(k)) + [-1]

    monkeypatch.setattr(ix, "_packed_radix_topk", record)
    monkeypatch.setenv("DEEPINFER_M4_RADIX_SPLIT", "1")
    run(1, 131072)
    monkeypatch.setenv("DEEPINFER_M1_RADIX_SPLIT", "1")
    run(1, 32768)
    run(9, 131073)
    run(32, 262272)
    run(8, 32767)
    run(9, 131071)
    run(33, 131072)
    run(8, 262273)
    run(9, 131072, k=511)
    for flag in ("DEEPINFER_RADIX_SCAN4", "DEEPINFER_RADIX_BANDS"):
        monkeypatch.setenv(flag, "1")
        run(16, 131072)
        monkeypatch.delenv(flag)
    monkeypatch.delenv("DEEPINFER_M4_RADIX_SPLIT")
    for chip in ("Apple M1 Pro", "Apple M1 Max", "Apple M1 Ultra", "Apple M2", "Apple M4"):
        m1["device_name"] = chip
        run(9, 131072)
    assert calls == [(1, 32768), (9, 131073), (32, 262272)]
    m1["device_name"] = "Apple M1"
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not ix._packed_radix_enabled(9, 131072)
