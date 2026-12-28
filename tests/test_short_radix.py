"""Exactness and routing for the opt-in two-pass decode selector."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as flash
from deepinfer_mac.model.model import topk_positions


@pytest.fixture
def pro(monkeypatch):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    for flag in ("M4_RADIX_SPLIT", "M4_PRO_SHORT_RADIX", "M5_PRO_RADIX_SPLIT",
                 "M2_MAX_RADIX_SPLIT", "RADIX_SCAN4", "RADIX_BANDS"):
        monkeypatch.delenv("DEEPINFER_" + flag, raising=False)
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Pro"})


@pytest.mark.parametrize("rows,width", [(1, 32768), (4, 131073), (6, 196693), (8, 262272)])
def test_short_radix_positions(pro, monkeypatch, rows, width):
    monkeypatch.setenv("DEEPINFER_M4_PRO_SHORT_RADIX", "1")

    # Strided input. Ties span partitions and the last two scores must survive.
    rng = np.random.default_rng(417)
    raw = rng.integers(-2, 3, (rows, width)).astype(np.float32)
    raw[:, ::31] = np.nan
    raw[:, -2:] = np.inf
    if rows > 1:
        raw[1, ::2], raw[1, 1::2] = -0.0, 0.0
        raw[2, :] = -np.inf
        raw[2, [12, width - 1]] = [1.0, 2.0]
    x = mx.array(raw.T.copy()).astype(mx.bfloat16).T
    visible = mx.array([width, width - 1, width, 511, 0, -1, 512, width + 1][:rows], mx.int32)

    masked = mx.where(mx.arange(width)[None, :] < visible[:, None], x.astype(mx.float32), -mx.inf)
    ref = mx.sort(topk_positions(masked, 512).astype(mx.int32), axis=1)
    ref = mx.where(mx.take_along_axis(masked, ref, axis=1) > -mx.inf, ref, -1)
    result = flash.radix_topk_sorted(x, visible, 512, pad_to=519)
    assert result.shape == (rows, 519) and result.dtype == mx.int32
    np.testing.assert_array_equal(np.asarray(result[:, :512]), np.asarray(ref))
    assert mx.all(result[:, 512:] == -1).item()


@pytest.mark.parametrize("width", [32769, 131073, 262271])
def test_negative_subnormals_before_invisible_tail(pro, monkeypatch, width):
    monkeypatch.setenv("DEEPINFER_M4_PRO_SHORT_RADIX", "1")
    limits = [width - 1, width - 9, width // 2 + 3, 513]
    bits = np.full((len(limits), width), 0x8002, dtype=np.uint16)
    for row, n in enumerate(limits):
        bits[row, n - 510:n] = 0x8001  # closer to zero
        bits[row, n:] = 0x7f80       # invisible +inf must lose
    positions = flash.radix_topk_sorted(mx.array(bits).view(mx.bfloat16), mx.array(limits), 512)
    expected = np.stack([np.r_[0, 1, n - 510:n] for n in limits])
    np.testing.assert_array_equal(np.asarray(positions), expected)


def test_short_radix_dispatch(pro, monkeypatch):
    calls = []
    select = flash._packed_radix_topk

    def record(*args):
        calls.append(args[0].shape)
        return select(*args)

    monkeypatch.setattr(flash, "_packed_radix_topk", record)

    def run(rows=1, width=32768, k=512):
        scores = mx.zeros((rows, width), mx.bfloat16)
        visible = mx.full((rows,), width, mx.int32)
        mx.eval(flash.radix_topk_sorted(scores, visible, k))

    run()
    monkeypatch.setenv("DEEPINFER_M4_RADIX_SPLIT", "1")
    run()
    monkeypatch.delenv("DEEPINFER_M4_RADIX_SPLIT")
    monkeypatch.setenv("DEEPINFER_M4_PRO_SHORT_RADIX", "1")
    run(width=32767)
    run(width=262273)
    run(rows=9, width=131072)
    run(k=511)
    for flag in ("DEEPINFER_RADIX_SCAN4", "DEEPINFER_RADIX_BANDS"):
        monkeypatch.setenv(flag, "1")
        run()
        monkeypatch.delenv(flag)
    assert calls == []

    run()
    run(rows=8, width=262272)
    for chip in ("Apple M4", "Apple M4 Max", "Apple M2 Max", "Apple M5 Pro"):
        monkeypatch.setattr(mx, "device_info", lambda: {"device_name": chip})
        run()
    assert calls == [(1, 32768), (8, 262272)]
