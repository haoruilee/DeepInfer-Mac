"""Single-Mac, multi-process replay of distributed_index_topk at one row.

Run python experiments/unpack_frontier_captures.py DATA first. Each rank uses
one local MLX process and the real Mesh exchange over socket pairs. Key ranges
stay fixed so the comparator never gets less work after a slow step.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import socket
import statistics
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.batch import Mesh
from deepinfer_mac.model.flash_indexer_mlx import distributed_index_topk


CAPTURES = ("m3-layer2-32768.npz", "m4-layer2-262144.npz",
            "m4-layer2-393216.npz", "m4-layer2-524288.npz")
ENV = "DEEPINFER_HOST_INDEX_MERGE"


def replay(mesh, file, args, barrier):
    with np.load(file, allow_pickle=False) as data:
        truth = data["topk"]
        rows = np.linspace(0, len(truth) - 1, args.rows, dtype=int)
        arrays = data["keys"]
        n = len(arrays)
        lo, hi = n * mesh.rank // mesh.world, n * (mesh.rank + 1) // mesh.world
        keys = mx.array(arrays[lo:hi]).view(mx.bfloat16)
        q, w = (mx.array(data[k][rows]).view(mx.bfloat16) for k in ("q", "w"))
        visible = mx.array(data["visible"][rows], mx.int32)
    del arrays
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128),
                           uses_candidates=False, is_candidate_source=False)
    inputs = [(q[i:i+1], w[i:i+1], visible[i:i+1]) for i in range(len(rows))]
    mx.eval(keys, inputs)
    samples = {"0": [], "1": []}
    byte_count = min(512, hi-lo) * (4 if hi-lo <= 65535 else 6) * len(mesh.peers)
    for rep in range(-1, args.reps):
        for i, row in enumerate(rows):
            for mode in ("01" if (rep + i) % 2 == 0 else "10"):
                os.environ[ENV] = mode
                before = mesh.sent
                barrier.wait(timeout=45)
                start = time.perf_counter_ns()
                ids = distributed_index_topk(attn, *inputs[i], keys, lo, mesh)
                mx.eval(ids)
                elapsed = time.perf_counter_ns() - start
                assert mesh.sent - before == byte_count
                np.testing.assert_array_equal(np.asarray(ids), truth[row:row+1], strict=True)
                if rep >= 0:
                    samples[mode].append(elapsed)
    return {"rank": mesh.rank, "span": [lo, hi], "bytes": byte_count, "ns": samples}


def worker(rank, sockets, args, barrier, results):
    with ExitStack() as stack:
        for sock in sockets.values():
            stack.enter_context(sock)
            sock.settimeout(30)
        mesh = Mesh.__new__(Mesh)
        mesh.rank, mesh.world = rank, args.world
        mesh.socks, mesh.peers = sockets, sorted(sockets)
        mesh.sent, mesh.recv_s = 0, 0.
        mesh._io = stack.enter_context(ThreadPoolExecutor(max_workers=2*len(sockets)))
        mx.set_cache_limit(128 << 20)
        try:
            for name in args.capture or CAPTURES:
                results.put((name, replay(mesh, args.data / name, args, barrier)))
        except BaseException:
            barrier.abort()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--world", type=int, choices=[2, 3, 4], default=2)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--capture", action="append", choices=CAPTURES)
    args = parser.parse_args()
    if not 1 <= args.rows <= 256 or args.reps < 2 or args.reps % 2:
        parser.error("choose 1–256 rows and a positive even number of repeats")
    if args.capture and len(args.capture) != len(set(args.capture)):
        parser.error("pass each capture once")
    files = args.capture or CAPTURES
    if not all((args.data / name).is_file() for name in files):
        parser.error("run experiments/unpack_frontier_captures.py DATA first")
    ctx = mp.get_context("spawn")
    barrier, queue = ctx.Barrier(args.world), ctx.Queue()
    peers = [{} for _ in range(args.world)]
    with ExitStack() as stack:
        for i, j in itertools.combinations(range(args.world), 2):
            a, b = socket.socketpair()
            peers[i][j], peers[j][i] = stack.enter_context(a), stack.enter_context(b)
        jobs = [ctx.Process(target=worker, args=(r, s, args, barrier, queue))
                for r, s in enumerate(peers)]
        for job in jobs:
            job.start()
    try:
        collected = {name: [] for name in files}
        for _ in range(len(files)*args.world):
            while True:
                try:
                    name, record = queue.get(timeout=2)
                    break
                except Empty:
                    if any(job.exitcode not in (None, 0) for job in jobs):
                        raise RuntimeError("a rank failed; see the worker traceback") from None
                    if all(job.exitcode is not None for job in jobs):
                        raise RuntimeError("missing capture results") from None
            collected[name].append(record)
            records = collected[name]
            if len(records) < args.world:
                continue
            records.sort(key=lambda r: r["rank"])
            assert [r["rank"] for r in records] == list(range(args.world))
            us = {}
            for flag, label in (("0", "mlx"), ("1", "host")):
                slowest = [max(vals) for vals in zip(*(r["ns"][flag] for r in records), strict=True)]
                assert len(slowest) == args.rows * args.reps
                us[label] = statistics.median(slowest)/1000
            print(json.dumps(dict(capture=name, mlx=mx.__version__, numpy=np.__version__,
                                  world=args.world, reps=args.reps, rows=args.rows, warmup=1,
                                  mismatches=0, median_us=us, ranks=records)), flush=True)
        for job in jobs:
            job.join(timeout=15)
            assert job.exitcode == 0
    finally:
        for job in jobs:
            if job.is_alive():
                job.terminate()
                job.join()


if __name__ == "__main__":
    main()
