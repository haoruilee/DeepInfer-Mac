from types import SimpleNamespace

import mlx.core as mx

from deepinfer_mac.model.model import Block, _hc_mixes_c


def test_tiled_hc_mix_preserves_row_order_and_partial_tile():
    x = mx.random.normal((8195, 4, 64), key=mx.random.key(21)).astype(mx.bfloat16)
    fn = mx.random.normal((24, 256), key=mx.random.key(7)) * 0.02
    scale = mx.array([0.2, 0.2, 0.3])
    base = mx.random.normal((24,), key=mx.random.key(1)) * 0.1
    block = SimpleNamespace(a=SimpleNamespace(norm_eps=1e-6),
                            hc={"attn_fn": fn, "attn_scale": scale, "attn_base": base})

    expected = _hc_mixes_c(x, fn, scale, base, mx.array(1e-6))
    actual = Block.hc_mixes(block, x, "attn")
    for tiled, reference in zip(actual, expected, strict=True):
        assert tiled.shape == reference.shape
        assert mx.allclose(tiled, reference, rtol=1e-6, atol=1e-7).item()
