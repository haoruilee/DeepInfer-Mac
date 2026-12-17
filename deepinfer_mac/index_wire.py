"""Delta packets for sorted, one-based Top-K IDs with zero padding."""
import numpy as np


def pack_query_ids(ids):
    """Use an unsigned half-width gap and a same-width escape value."""
    kind = np.uint8 if ids.dtype == np.uint16 else np.uint16
    cutoff = np.iinfo(kind).max
    gaps = np.empty_like(ids)
    gaps[:, 0] = ids[:, 0]
    np.subtract(ids[:, 1:], ids[:, :-1], out=gaps[:, 1:])
    gaps[ids == 0] = 0
    escapes = gaps >= cutoff
    if ids.size * np.dtype(kind).itemsize + np.count_nonzero(escapes) * ids.itemsize >= ids.nbytes:
        return [ids]
    extended = gaps[escapes]
    gaps[escapes] = cutoff
    return [gaps.astype(kind), extended]


def unpack_query_ids(packet):
    """Recover one-based global key positions, including zero padding."""
    if len(packet) == 1:
        return packet[0]
    narrow, extended = packet
    gaps = narrow.astype(extended.dtype)
    gaps[narrow == np.iinfo(narrow.dtype).max] = extended
    ids = np.cumsum(gaps, axis=1, dtype=extended.dtype)
    ids[narrow == 0] = 0
    return ids
