"""Four-process TCP loopback: PYTHONPATH=. python experiments/mesh_exchange.py PORT."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
from time import perf_counter

import numpy as np

from deepinfer_mac.batch import Mesh


def run(rank, port):
    mesh = Mesh(rank, ["127.0.0.1"] * 4, port)
    results = []
    for size in (2048, 32768):
        def frame(sender):
            return [np.full(size, sender, np.uint16), np.arange(size, dtype=np.uint16),
                    np.arange(32, dtype=np.int32), np.empty(0, dtype=np.uint16)]

        payload = {peer: frame(rank) for peer in mesh.peers}
        for _ in range(8):
            mesh.exchange(payload)
        start = perf_counter()
        for _ in range(200):
            replies = mesh.exchange(payload)
        results.append((perf_counter() - start) * 1000 / 200)
        for peer, arrays in replies.items():
            expected = frame(peer)
            assert len(arrays) == len(expected)
            for a, b in zip(arrays, expected):
                np.testing.assert_array_equal(a, b)
    for sock in mesh.socks.values():
        sock.close()
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        times = list(pool.map(run, range(4), [int(sys.argv[1])] * 4))
    for size, ms in zip((8320, 131200), np.max(times, axis=0)):
        print(f"{size} bytes/peer, {ms:.4f} ms/exchange (slowest rank)")
