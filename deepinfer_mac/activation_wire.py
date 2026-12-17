"""Lossless BF16 stage transfers for bandwidth-limited pipeline links."""
import numpy as np


_CHUNK = 1 << 18
_MIN_VALUES = 1 << 15
_ESCAPE = 7


def _pack_chunk(values):
    n = len(values)
    exp = (values >> 7).astype(np.uint8)
    hist = np.bincount(exp[::32], minlength=256)
    base = int(np.argmax(np.convolve(hist, np.ones(_ESCAPE, dtype=np.int32), mode="valid")))
    deltas = exp - base
    escaped = deltas >= _ESCAPE
    exceptions = exp[escaped]
    deltas[escaped] = _ESCAPE
    d = deltas.reshape(-1, 8)
    out = np.empty(1 + n + d.shape[0] * 3 + exceptions.size, dtype=np.uint8)
    out[0] = base
    out[1:1+n] = (values & 127) | ((values >> 8) & 128)
    bits = out[1+n:1+n+d.shape[0]*3].reshape(-1, 3)
    bits[:, 0] = d[:, 0] | d[:, 1] << 3 | d[:, 2] << 6
    bits[:, 1] = d[:, 2] >> 2 | d[:, 3] << 1 | d[:, 4] << 4 | d[:, 5] << 7
    bits[:, 2] = d[:, 5] >> 1 | d[:, 6] << 2 | d[:, 7] << 5
    out[1+n+d.shape[0]*3:] = exceptions
    return out


def pack_activation(values):
    """Store sign/mantissa in one byte and exponent in 3 bits, with exact escapes."""
    if values.dtype != np.uint16 or values.size < _MIN_VALUES or values.size % 8:
        return None
    flat = values.reshape(-1)
    blocks = [_pack_chunk(flat[i:i+_CHUNK]) for i in range(0, flat.size, _CHUNK)]
    return blocks if sum(b.nbytes for b in blocks) < values.nbytes else None


def unpack_activation(shape, blocks):
    """Restore the original uint16 bit patterns without floating-point conversion."""
    out = np.empty(shape, dtype=np.uint16)
    flat = out.reshape(-1)
    for i, block in enumerate(blocks):
        dest = flat[i*_CHUNK:(i+1)*_CHUNK]
        n = dest.size
        end = 1 + n + n // 8 * 3
        mantissa = block[1:1+n].astype(np.uint16)
        a, b, c = block[1+n:end].reshape(-1, 3).T
        d = np.empty((n // 8, 8), dtype=np.uint8)
        d[:, 0] = a & 7
        d[:, 1] = a >> 3 & 7
        d[:, 2] = a >> 6 | (b & 1) << 2
        d[:, 3] = b >> 1 & 7
        d[:, 4] = b >> 4 & 7
        d[:, 5] = b >> 7 | (c & 3) << 1
        d[:, 6] = c >> 2 & 7
        d[:, 7] = c >> 5
        exponents = d.reshape(-1)
        escaped = exponents == _ESCAPE
        exponents += block[0]
        exponents[escaped] = block[end:]
        dest[:] = (mantissa & 127) | (mantissa & 128) << 8 | exponents.astype(np.uint16) << 7
    return out
