import mlx.core as mx
import pytest

from deepinfer_mac.model import ops
from deepinfer_mac.model.model import Block


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_mhc_post_metal_preserves_ordered_products(dtype):
    rows, dim = 523, 640
    hidden = mx.random.normal((rows, dim), key=mx.random.key(17)).astype(dtype)
    residual = mx.random.normal((rows, 4, dim), key=mx.random.key(13)).astype(dtype)
    post = 2 * mx.sigmoid(mx.random.normal((rows, 4), key=mx.random.key(2)))
    comb = mx.softmax(mx.random.normal((rows, 4, 4), key=mx.random.key(16)), axis=-1)
    actual = ops.hc_post_metal(hidden, residual, post, comb)
    expected = Block.hc_post(hidden, residual, post, comb)
    assert mx.array_equal(actual, expected).item()
