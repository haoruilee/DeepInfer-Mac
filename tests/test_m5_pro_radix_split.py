"""M5 Pro may opt in to the packed selector without changing its dot products."""

import mlx.core as mx
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


@pytest.fixture
def m5_pro(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    for flag in ("M4_RADIX_SPLIT", "M4_PRO_SHORT_RADIX", "M2_MAX_RADIX_SPLIT", "M5_PRO_RADIX_SPLIT",
                 "RADIX_BANDS", "RADIX_SCAN4", "M5_DENSE"):
        monkeypatch.delenv("DEEPINFER_" + flag, raising=False)
    info = {"device_name": "Apple M5 Pro"}
    monkeypatch.setattr(mx, "device_info", lambda: info)
    return info


def test_m5_pro_dispatch(m5_pro, monkeypatch):
    calls = []
    packed = ix._packed_radix_topk

    def record(scores, vis, k):
        calls.append(scores.shape)
        return packed(scores, vis, k)

    def run(rows, n, k=512):
        ids = ix.radix_topk_sorted(mx.zeros((rows, n), mx.bfloat16), mx.full((rows,), n, mx.int32), k)
        assert ids[0].tolist() == list(range(k))

    monkeypatch.setattr(ix, "_packed_radix_topk", record)
    run(1, 131072)
    run(32, 131072)
    monkeypatch.setenv("DEEPINFER_M5_PRO_RADIX_SPLIT", "1")
    run(1, 131072)
    run(16, 262272)
    run(1, 131071)
    run(17, 131072)
    run(32, 262272)
    run(33, 131072)
    run(32, 131071)
    run(16, 262273)
    run(9, 131072, k=511)
    for flag in ("DEEPINFER_RADIX_SCAN4", "DEEPINFER_RADIX_BANDS"):
        monkeypatch.setenv(flag, "1")
        run(16, 131072)
        run(32, 131072)
        monkeypatch.delenv(flag)
    for chip in ("Apple M5", "Apple M5 Max", "Apple M4", "Apple M2 Max"):
        m5_pro["device_name"] = chip
        run(9, 131072)
        run(17, 131072)
    assert calls == [(1, 131072), (16, 262272), (17, 131072), (32, 262272)]
    m5_pro["device_name"] = "Apple M5 Pro"
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not ix._packed_radix_enabled(9, 131072)


def test_m5_pro_wide_batch_ties_and_partial_slice(m5_pro, monkeypatch):
    # A tie for the last spot crosses two slices. Only the last row can
    # see the stronger score at the end of the short eighth slice.
    rows, n = 32, 131073
    width = (n + 7) // 8
    scores = mx.zeros((rows, n), mx.bfloat16)
    scores[:, :511] = 2
    scores[:, width - 1:width + 1] = 1
    scores[:, -1] = 3
    vis = mx.array([0, 511] + [n - 1] * (rows - 3) + [n], mx.int32)
    expected = ix.radix_topk_sorted(scores, vis, 512, pad_to=513)
    monkeypatch.setenv("DEEPINFER_M5_PRO_RADIX_SPLIT", "1")
    got = ix.radix_topk_sorted(scores, vis, 512, pad_to=513)
    assert mx.array_equal(got, expected).item()
    assert got[:, 511].tolist() == [-1, -1] + [width - 1] * (rows - 3) + [n - 1]
    assert got[:, 512].tolist() == [-1] * rows


def test_m5_pro_keeps_local_scorer_at_cutoff(m5_pro, monkeypatch):
    # PR #59: changing the scorer can move even a key in the last FULL
    # slab across the cutoff. The stock winner depends on the actual GPU.
    n = 131200
    q, w, keys = (mx.zeros(shape, mx.bfloat16) for shape in ((2, 32, 128), (2, 32), (n, 128)))
    q[:, 0] = w[:, 0] = keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    keys[131071, 0] = 1
    keys[131071, 64] = -1
    keys[131071, 66] = 2**-26
    vis = mx.array([n, 511], mx.int32)
    expected = ix.radix_topk_sorted(ix._dense_slc_scores(q, w, keys), vis, 512)
    monkeypatch.setenv("DEEPINFER_M5_PRO_RADIX_SPLIT", "1")
    profile = {}
    got = ix._short_query_exact_topk(q, w, vis, keys, 512, profile=profile)
    assert profile["dense_mode"] == ["short_query_fast"]
    assert mx.array_equal(got, expected).item()
    assert got[1, -1].item() == -1
