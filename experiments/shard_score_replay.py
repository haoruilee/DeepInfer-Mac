"""Replay multi-row key sharding on one Mac with the real Mesh transport.

PYTHONPATH=. python experiments/shard_score_replay.py --captures
Both processes share one GPU. This checks IDs and payload sizes, not cluster speed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.batch import Mesh
from deepinfer_mac.model import flash_indexer_mlx as ix
from deepinfer_mac.model.ops import fp4_act_quant


def layer(k=512):
    a = SimpleNamespace(index_n_heads=32, index_head_dim=128, index_topk=k,
                        candidate_block_size=8, candidate_topk_blocks=2048)
    return SimpleNamespace(a=a, is_candidate_source=False, uses_candidates=False)


def cutoff(rows, cut, values):
    # Adapt fp4_index_cutoff.py: on each rank the tiled scorer and the
    # unsplit call see the same tile boundaries. The last tile has one key.
    n = 2 * cut + 1
    q = mx.zeros((rows, 32, 128), mx.bfloat16)
    w = mx.zeros((rows, 32), mx.bfloat16)
    keys = mx.zeros((n, 128), mx.bfloat16)
    q[:, :, 0] = q[:, :, 32] = q[:, :, 64] = 1
    w[:, 0] = 1
    keys[:, 96] = 1
    keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    keys[-1, 0], keys[-1, 32], keys[-1, 64] = values
    for x in (q, keys):
        assert mx.array_equal(x.view(mx.uint16), fp4_act_quant(x).view(mx.uint16)).item()
    return q, w, keys, mx.full((rows,), n, mx.int32)


def inputs(folder):
    for rows in (2, 4, 8, 9, 16, 32):
        for cut in (16384, 32768, 65536):
            for case, values in enumerate(((1, 2**-26, -1), (1, -1, 2**-26), (0, 2**-26, 0))):
                q, w, keys, vis = cutoff(rows, cut, values)
                truth = ix.run_flash_indexer(layer(), q, w, vis, keys, len(keys), None)
                yield f"cutoff-{case}", q, w, keys, vis, np.asarray(truth)
    if folder is not None:
        for name in ("m3-layer2-32768.npz", "m4-layer2-262144.npz",
                     "m4-layer2-393216.npz", "m4-layer2-524288.npz"):
            with np.load(folder / name, allow_pickle=False) as src:
                keys = mx.array(src["keys"]).view(mx.bfloat16)
                for rows in (2, 8, 9, 16, 32):
                    q, w = (mx.array(src[key][-rows:]).view(mx.bfloat16) for key in ("q", "w"))
                    visible = mx.array(src["visible"][-rows:], mx.int32)
                    yield name, q, w, keys, visible, src["topk"][-rows:]


def worker(rank, sock, folder):
    mesh = Mesh.__new__(Mesh)
    mesh.rank, mesh.world, mesh.peers, mesh.socks = rank, 2, [1-rank], {1-rank: sock}
    mesh.sent, mesh.recv_s = 0, 0.
    sock.settimeout(90)
    mx.set_cache_limit(96 << 20)
    mismatches = 0
    with sock, ThreadPoolExecutor(2) as mesh._io:
        for name, q, w, keys, vis, truth in inputs(folder):
            cut = len(keys) // 2
            start, end = (cut, len(keys)) if rank else (0, cut)
            local = keys[start:end]
            before = mesh.sent
            got = ix.distributed_index_topk(layer(), q, w, vis, local, start, mesh)
            diff = int(np.count_nonzero(np.asarray(got) != truth))
            payload = mesh.sent - before
            assert payload == len(q) * 512 * (4 if len(local) <= 65535 else 6)
            print(json.dumps(dict(mlx=mx.__version__, rank=rank, case=name, rows=len(q), keys=len(keys),
                                  bytes=payload, diff=diff, expected=int(truth[0, -1]), last=got[0, -1].item())),
                  flush=True)
            mismatches += diff
    if mismatches:
        raise SystemExit(f"rank {rank}: {mismatches} mismatched IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", action="store_true", help="also check the Layer 2 captures")
    args = parser.parse_args()
    if any(key.startswith("DEEPINFER_") for key in os.environ):
        parser.error("unset DEEPINFER_* overrides to check the default path")
    with TemporaryDirectory() as tmp:
        data = None
        if args.captures:
            from unpack_frontier_captures import DEFAULT, unpack
            data = Path(tmp)
            unpack(DEFAULT, data)
        ctx = mp.get_context("spawn")
        sockets = socket.socketpair()
        children = [ctx.Process(target=worker, args=(rank, sock, data)) for rank, sock in enumerate(sockets)]
        for child in children:
            child.start()
        for sock in sockets:
            sock.close()
        for child in children:
            child.join()
        if any(child.exitcode != 0 for child in children):
            raise SystemExit("shard replay failed")
