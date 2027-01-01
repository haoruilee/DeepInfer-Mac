"""Seeded bit-for-bit packet comparisons against a trusted stock index_wire.py."""
import runpy
import sys

import numpy as np


def main():
    stock = runpy.run_path(sys.argv[1])
    candidate = runpy.run_path('deepinfer_mac/index_wire.py')
    rng = np.random.default_rng(2663)
    counts = [0, 0, 0]
    for trial in range(2100):
        dtype, cutoff = [(np.uint16, 255), (np.int32, 65535)][trial % 2]
        rows = int(rng.choice([1, 2, 7, 8, 9, 16, 32, 64, 128]))
        cols = int(rng.choice([1, 2, 8, 30, 64, 256, 511, 512, 513]))
        gaps = rng.integers(1, 8, size=(rows, cols))
        jumps = rng.random(gaps.shape) < rng.choice([0., .01, .06, .0625, .10, .3, .6, 1.])
        gaps[jumps] = rng.integers(cutoff - 1, cutoff + 3, size=jumps.sum())
        ids = gaps.cumsum(axis=1)
        ids[ids > np.iinfo(dtype).max] = 0
        if trial % 5 == 0:
            ids[np.arange(cols) >= rng.integers(0, cols + 1, size=(rows, 1))] = 0
        ids = ids.astype(dtype)
        if trial % 10 == 7:
            ids = np.asfortranarray(ids)
        if trial % 9 == 3:
            ids = ids[::-1, :]
        if trial % 11 == 3:
            ids = ids[:, ::2]
        ids.flags.writeable = False
        a = stock["pack_query_ids"](ids)
        b = candidate["pack_query_ids"](ids)
        assert len(a) == len(b), trial
        for x, y in zip(a, b):
            assert (x.dtype, x.shape, x.tobytes()) == (y.dtype, y.shape, y.tobytes()), trial
        for codec, packet in ((stock, b), (candidate, a)):
            np.testing.assert_array_equal(codec["unpack_query_ids"](packet), ids, strict=True)
        counts[0 if len(a) == 1 else 1 if not a[1].size else 2] += 1
    print("Raw, narrow, escapes:", counts)


if __name__ == '__main__':
    main()
