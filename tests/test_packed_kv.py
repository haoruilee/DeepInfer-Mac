import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import packed_kv
from deepinfer_mac.model.model import CompressorState, PackedKV, Shared
from deepinfer_mac.model.ops import fp4_act_quant


@pytest.mark.parametrize("dim", [16, 128, 512])
def test_packed_compressed_values_and_sparse_gather_are_bit_exact(dim):
    rng = np.random.default_rng(18)
    raw = rng.standard_normal((75, dim)).astype(np.float32)
    raw *= 2.0 ** np.linspace(-12, 8, 75, dtype=np.float32)[:, None]
    raw[0, :16] = [6, -6, .25, -.25, .75, -.75, 1.25, -1.25, 1.75, -1.75,
                   2.5, -2.5, 3.5, -3.5, 5, -5]
    x = mx.array(raw).astype(mx.bfloat16)
    expected = fp4_act_quant(x, block=16, e4m3_scale=True)
    data = packed_kv.pack(x)
    assert data.nbytes == x.nbytes * 9 // 32

    store = PackedKV(dim)
    store.append(data[:31])
    store.append(data[59:])
    store.truncate(31)
    store.append(data[31:])
    np.testing.assert_array_equal(np.asarray(store.view().view(mx.uint16)),
                                  np.asarray(expected.view(mx.uint16)))

    shared = Shared()
    shared.comp = CompressorState(2, store, None)
    ci = mx.array([[13, 42, -1], [74, 0, 74]])
    wi = mx.array([[2, -1], [3, 0]])
    tile, valid = shared.attention_tile(expected, wi, ci)
    np.testing.assert_array_equal(valid.tolist(), [[1, 0, 1, 1, 0], [1, 1, 1, 1, 1]])
    indices = mx.concatenate([wi, ci], axis=1)
    ref = mx.where(valid[..., None], expected[mx.maximum(indices, 0)], 0)
    np.testing.assert_array_equal(np.asarray(tile.view(mx.uint16)), np.asarray(ref.view(mx.uint16)))
