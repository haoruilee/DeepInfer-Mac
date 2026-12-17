"""Measure the mesh wire on loopback or between two physical ranks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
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


def pair(rank, hosts, port):
    mesh = Mesh(rank, hosts, port)
    peer = 1 - rank
    try:
        for size, repeats in ((4096, 32), (256 << 10, 20), (2 << 20, 12), (8 << 20, 8)):
            payload = {peer: [np.full(size, rank + 1, dtype=np.uint8)]}
            for _ in range(2):
                mesh.exchange(payload)
            start = perf_counter()
            for _ in range(repeats):
                reply = mesh.exchange(payload)[peer][0]
            elapsed = perf_counter() - start
            assert reply.size == size and np.all(reply == peer + 1)
            print(json.dumps(dict(rank=rank, bytes_each_way=size, repeat=repeats, elapsed_s=elapsed,
                                  ms_per_exchange=1000 * elapsed / repeats,
                                  send_MB_s=size * repeats / (elapsed * 1e6))), flush=True)
    finally:
        for sock in mesh.socks.values():
            sock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("port", type=int)
    p.add_argument("--rank", type=int, choices=(0, 1), help="use a two-host physical link")
    p.add_argument("--hosts", help="the two addresses, in rank order")
    a = p.parse_args()
    if a.rank is not None or a.hosts is not None:
        hosts = a.hosts.split(",") if a.hosts else []
        if a.rank is None or len(hosts) != 2:
            p.error("physical runs require --rank and two comma-separated --hosts")
        pair(a.rank, hosts, a.port)
        return
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        times = list(pool.map(run, range(4), [a.port] * 4))
    for size, ms in zip((8320, 131200), np.max(times, axis=0)):
        print(f"{size} bytes/peer, {ms:.4f} ms/exchange (slowest rank)")


if __name__ == "__main__":
    main()
