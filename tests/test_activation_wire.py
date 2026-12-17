import numpy as np

from deepinfer_mac.activation_wire import pack_activation, unpack_activation


def test_activation_wire_roundtrips_escaped_exponents_in_each_block():
    shape = (16, 4, 5120)
    rng = np.random.default_rng(29)
    e = rng.integers(120, 126, shape, dtype=np.uint16)
    m = rng.integers(0, 128, shape, dtype=np.uint16)
    sign = rng.integers(0, 2, shape, dtype=np.uint16)
    values = (sign << 15) | (e << 7) | m
    values.flat[::257] = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC1]
    packed = pack_activation(values)
    assert len(packed) > 1
    assert sum(block.nbytes for block in packed) < 0.70 * values.nbytes
    np.testing.assert_array_equal(unpack_activation(shape, packed), values)


def test_activation_wire_keeps_small_or_incompressible_arrays_raw():
    assert pack_activation(np.zeros(4, dtype=np.uint16)) is None
    assert pack_activation(np.arange(1 << 16, dtype=np.uint16)) is None
