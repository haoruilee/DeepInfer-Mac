from itertools import accumulate
from types import SimpleNamespace

import mlx.core as mx
import pytest

from deepinfer_mac.model import model
from deepinfer_mac.model.model import Block, _hc_mixes_c


def _fixture(rows):
    x = mx.random.normal((rows, 4, 64), key=mx.random.key(21)).astype(mx.bfloat16)
    fn = mx.random.normal((24, 256), key=mx.random.key(7)) * 0.02
    scale = mx.array([0.2, 0.2, 0.3])
    base = mx.random.normal((24,), key=mx.random.key(1)) * 0.1
    block = SimpleNamespace(a=SimpleNamespace(norm_eps=1e-6),
                            hc={"attn_fn": fn, "attn_scale": scale, "attn_base": base})
    return block, x, (fn, scale, base, mx.array(1e-6))


def test_tiled_hc_mix_preserves_row_order_and_partial_tile():
    block, x, args = _fixture(8195)
    expected = _hc_mixes_c(x, *args)
    actual = Block.hc_mixes(block, x, "attn")
    for tiled, reference in zip(actual, expected, strict=True):
        assert tiled.shape == reference.shape
        assert mx.allclose(tiled, reference, rtol=1e-6, atol=1e-7).item()


@pytest.mark.parametrize("rows", [16, 64])
def test_m5_decode_matches_independent_rows(monkeypatch, rows):
    monkeypatch.setattr(model, "_m5_hc_projection", lambda: True)
    block, x, args = _fixture(rows)
    singles = [_hc_mixes_c(row[None], *args) for row in x]
    got = Block.hc_mixes(block, x, "attn", decode=True)
    for actual, parts in zip(got, zip(*singles, strict=True), strict=True):
        assert mx.allclose(actual, mx.concatenate(parts), rtol=1e-6, atol=1e-7).item()


def test_m5_hc_preserves_mixed_prompt_lengths(monkeypatch):
    monkeypatch.setattr(model, "_m5_hc_projection", lambda: True)
    lengths = (5, 32, 33, 40, 60, 2)
    block, x, _ = _fixture(sum(lengths))
    # 33 and 40 fit in one split-K group. The next 60 would cross K/3.
    assert model._hc_prompt_groups(lengths, 256) == (
        (37, "gemv"), (73, "gemm"), (60, "gemm"), (2, "gemv"),
    )
    prompts = mx.split(x, list(accumulate(lengths[:-1])))
    independent = [Block.hc_mixes(block, part, "attn") for part in prompts]
    got = Block.hc_mixes(block, x, "attn", prompt_lengths=lengths)
    for actual, parts in zip(got, zip(*independent, strict=True), strict=True):
        assert mx.allclose(actual, mx.concatenate(parts), rtol=1e-6, atol=1e-7).item()


def test_m5_hc_rebalances_a_short_final_tile(monkeypatch):
    monkeypatch.setattr(model, "_m5_hc_projection", lambda: True)
    block, x, args = _fixture(8193)
    expected = _hc_mixes_c(x, *args)
    actual = Block.hc_mixes(block, x, "attn")
    for tiled, reference in zip(actual, expected, strict=True):
        assert tiled.shape == reference.shape
        assert mx.allclose(tiled, reference, rtol=1e-6, atol=1e-7).item()


def test_other_devices_keep_original_projection(monkeypatch):
    monkeypatch.setattr(model, "_m5_hc_projection", lambda: False)
    block, x, args = _fixture(64)
    expected = _hc_mixes_c(x, *args)
    actual = Block.hc_mixes(block, x, "attn", prompt_lengths=(32, 32))
    for got, reference in zip(actual, expected, strict=True):
        assert mx.array_equal(got, reference).item()
