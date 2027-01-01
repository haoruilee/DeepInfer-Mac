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


@pytest.mark.parametrize("dtype,cutoff", [(np.uint16, 255), (np.int32, 65535)])
@pytest.mark.parametrize("rows", [7, 8, 17])
def test_query_packet_cross_row_boundaries_and_sparse_escapes(dtype, cutoff, rows):
    gaps = np.ones((rows, 512), dtype=dtype)
    gaps[::2, 0] = cutoff
    gaps[1, 1] = cutoff + 1
    gaps[-1, 40:] = 0
    ids = np.cumsum(gaps, axis=1, dtype=dtype)
    ids[-1, 40:] = 0
    ids.flags.writeable = False
    for x, expected in ((ids, gaps), (np.asfortranarray(ids), gaps), (ids[::-1], gaps[::-1])):
        narrow, extra = pack_query_ids(x)
        np.testing.assert_array_equal(narrow, np.minimum(expected, cutoff))
        np.testing.assert_array_equal(extra, expected[expected >= cutoff])
        np.testing.assert_array_equal(unpack_query_ids([narrow, extra]), x)


@pytest.mark.parametrize("dtype", [np.uint16, np.int32])
def test_query_packet_no_escapes_has_typed_empty_payload(dtype):
    ids = np.tile(np.arange(1, 513, dtype=dtype), (8, 1))
    narrow, extra = pack_query_ids(ids)
    assert extra.shape == (0,) and extra.dtype == dtype
    assert narrow.dtype.itemsize * 2 == ids.dtype.itemsize
    assert np.all(narrow == 1)
    np.testing.assert_array_equal(unpack_query_ids([narrow, extra]), ids)


def test_large_gap_packet_switches_to_raw_at_equal_cost():
    # One escape per pair costs as much as sending the original uint16 IDs.
    gaps = np.tile(np.array([255, 1], dtype=np.uint16), (16, 128))
    ids = gaps.cumsum(axis=1, dtype=np.uint16)
    packet = pack_query_ids(ids)
    assert len(packet) == 1 and packet[0] is ids
    ids[:, -1] = 0
    ids[:, -2] = 0
    packet = pack_query_ids(ids)
    assert len(packet) == 2
    np.testing.assert_array_equal(unpack_query_ids(packet), ids)
