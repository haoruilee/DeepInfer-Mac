"""Exactness and routing for the opt-in two-pass decode selector."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as flash
from deepinfer_mac.model.model import topk_positions


@pytest.mark.parametrize("rows,width", [(1, 32768), (4, 131073), (6, 196693), (8, 262272)])
def test_short_radix_positions(monkeypatch, rows, width):
    monkeypatch.setenv("DEEPINFER_M4_PRO_SHORT_RADIX", "1")
    monkeypatch.delenv("DEEPINFER_RADIX_SCAN4", raising=False)
    monkeypatch.setattr(flash, "_on_m4_pro_gpu", lambda: True)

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


def test_short_radix_dispatch(monkeypatch):
    calls = []
    select = flash._short_radix_topk

    def record(*args):
        calls.append(args[0].shape)
        return select(*args)

    monkeypatch.setattr(flash, "_short_radix_topk", record)
    monkeypatch.setattr(flash, "_on_m4_pro_gpu", lambda: True)
    monkeypatch.delenv("DEEPINFER_M4_PRO_SHORT_RADIX", raising=False)
    monkeypatch.delenv("DEEPINFER_RADIX_SCAN4", raising=False)

    def run(rows=1, width=32768, k=512):
        scores = mx.zeros((rows, width), mx.bfloat16)
        visible = mx.full((rows,), width, mx.int32)
        mx.eval(flash.radix_topk_sorted(scores, visible, k))

    run()
    monkeypatch.setenv("DEEPINFER_M4_PRO_SHORT_RADIX", "1")
    run(width=32767)
    run(width=262273)
    run(rows=9)
    run(k=511)
    monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "1")
    run()
    assert calls == []

    monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "0")
    run()
    monkeypatch.setattr(flash, "_on_m4_pro_gpu", lambda: False)
    run()
    assert calls == [(1, 32768)]
