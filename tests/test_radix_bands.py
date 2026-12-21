"""Opt-in prefill selection must preserve the exact sorted ID stream."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as ix


def _expected(bits, visible, k, pad):
    # Decode BF16 on the host. Sort by value first (earliest ties win),
    # then by position, then turn selected padding/NaNs/-inf into -1.
    scores = (bits.astype(np.uint32) << 16).view(np.float32)
    scores[np.isnan(scores)] = -np.inf
    result = np.full((len(scores), pad), -1, np.int32)
    for row, (values, limit) in enumerate(zip(scores, visible)):
        values[max(0, limit):] = -np.inf
        ids = np.sort(np.argsort(-values, kind="stable")[:k])
        result[row, :k] = np.where(np.isneginf(values[ids]), -1, ids)
    return result


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.delenv("DEEPINFER_RADIX_SCAN4", raising=False)
    calls = []
    kernel = ix._radix_topk_kernel

    def record(banded=False):
        calls.append(banded)
        return kernel(banded)

    monkeypatch.setattr(ix, "_radix_topk_kernel", record)
    return calls


@pytest.mark.parametrize("width,k", [
    (16383, 63), (16384, 1), (16385, 63), (32769, 512),
    (262272, 512), (262273, 63), (524288, 512), (524289, 63), (16385, 513),
])
def test_banded_radix_sorted_ids(monkeypatch, calls, width, k):
    rng = np.random.default_rng(width)
    bits = rng.integers(0, 65536, (16, width), dtype=np.uint16)
    visible = np.array([-1, 0, 1, k - 1, k, k + 1, width // 2 + 1, width - 1]
                       + [width] * 7 + [width + 1], np.int32)

    # Lots of ties in every band, including >65535 ties in a band.
    bits[8].fill(0x3f80)
    bits[9] = np.resize(np.array([0x8000, 0, 0xff80, 0x7fc0], np.uint16), width)
    bits[10].fill(0xff80)
    bits[10, 1::257] = 0x7f80
    bits[11, ::2] = 0x7f80
    # Later strict winners after tie budget exhaustion, also in tiles
    # beyond the per-group peak cache and in a partial last tile.
    bits[12].fill(0x3f80)
    bits[12, width // 4::max(1, width // 31)] = 0x4000
    bits[12, -1] = 0x4040
    bits[13].fill(0x7fff)

    scores = mx.array(bits).view(mx.bfloat16)
    limits = mx.array(visible)
    expected = _expected(bits, visible, k, k + 7)
    for switch in ("0", "1"):
        monkeypatch.setenv("DEEPINFER_RADIX_BANDS", switch)
        got = ix.radix_topk_sorted(scores, limits, k, pad_to=k + 7)
        np.testing.assert_array_equal(np.array(got), expected)
    assert calls == [False, 16384 <= width <= 524288 and k <= 512]



def test_radix_bands_eligibility(monkeypatch, calls):
    scores = mx.zeros((16, 16384), dtype=mx.bfloat16)
    limits = mx.full((16,), 16384, dtype=mx.int32)
    monkeypatch.delenv("DEEPINFER_RADIX_BANDS", raising=False)
    mx.eval(ix.radix_topk_sorted(scores, limits, 3))
    monkeypatch.setenv("DEEPINFER_RADIX_BANDS", "1")
    mx.eval(ix.radix_topk_sorted(scores[:15], limits[:15], 3))
    mx.eval(ix.radix_topk_sorted(scores, limits, 3))
    assert calls == [False, False, True]


def test_explicit_scan4_wins(monkeypatch, calls):
    scores = mx.ones((16, 16385), mx.bfloat16)
    limits = mx.full((16,), 16385, mx.int32)
    monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "1")
    monkeypatch.setenv("DEEPINFER_RADIX_BANDS", "1")
    got = ix.radix_topk_sorted(scores, limits, 512)
    np.testing.assert_array_equal(np.array(got), np.tile(np.arange(512), (16, 1)))
    assert calls == []
