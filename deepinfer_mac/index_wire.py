"""Delta packets for sorted, one-based Top-K IDs with zero padding."""
import numpy as np


def pack_query_ids(ids):
    """Use an unsigned half-width gap and a same-width escape value."""
    kind = np.uint8 if ids.dtype == np.uint16 else np.uint16
    cutoff = np.iinfo(kind).max
    gaps = np.empty_like(ids)
    # For full-sized query shards, stream a single contiguous subtraction.
    # Overwrite every cross-row difference with the absolute first ID.
    large = ids.flags.c_contiguous and ids.size >= 4096  # eight Top-512 rows
    if large:
        flat = ids.reshape(-1)
        np.subtract(flat[1:], flat[:-1], out=gaps.reshape(-1)[1:])
        gaps[:, 0] = ids[:, 0]
        if ids.min() == 0:
            gaps[ids == 0] = 0
        if gaps.max() < cutoff:
            return [gaps.astype(kind), np.empty(0, dtype=ids.dtype)]
    else:
        gaps[:, 0] = ids[:, 0]
        np.subtract(ids[:, 1:], ids[:, :-1], out=gaps[:, 1:])
        gaps[ids == 0] = 0
    escapes = gaps >= cutoff
    count = np.count_nonzero(escapes)
    if ids.size * np.dtype(kind).itemsize + count * ids.itemsize >= ids.nbytes:
        return [ids]
    # Reuse sparse positions for gather and scatter. Limit index storage to
    # half a byte per ID on 64-bit hosts; keep dense and strided paths simple.
    if large and count * 16 <= ids.size:
        pos = np.flatnonzero(escapes)
        flat = gaps.reshape(-1)
        extended = flat[pos]
        flat[pos] = cutoff
    else:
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
