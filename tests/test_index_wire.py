"""Lossless sorted query-ID wire packets at both global ID widths."""
import numpy as np
import pytest

from deepinfer_mac.index_wire import pack_query_ids, unpack_query_ids


@pytest.mark.parametrize("dtype,escape", [(np.uint16, 255), (np.int32, 65535)])
def test_gap_packets_preserve_escapes_and_padding(dtype, escape):
    ids = np.array([[1, 1 + escape, 2 + escape, 3 + 2 * escape, 0, 0, 0, 0],
                    [1, 2, 3, 4, 5, 6, 7, 8]], dtype=dtype)
    packet = pack_query_ids(ids)
    assert len(packet) == 2
    assert packet[1].tolist() == [escape, escape + 1]
    restored = unpack_query_ids(packet)
    assert restored.dtype == dtype
    np.testing.assert_array_equal(restored, ids)


def test_dense_escapes_keep_raw_ids():
    ids = np.array([[300, 600, 900, 1200]], dtype=np.uint16)
    packet = pack_query_ids(ids)
    assert len(packet) == 1
    assert unpack_query_ids(packet) is ids
