"""Additional two-process local replay. Run at the repository root with the same baseline as index_wire_pack_ab.py."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import runpy
import socket
from statistics import median
import sys
import time

import numpy as np

ROOT = Path.cwd()
replay = runpy.run_path(str(ROOT / 'experiments/index_wire_pack_ab.py'))


def mesh_class():
    # Load only the five host methods; package import requires Metal.
    source = ROOT / 'deepinfer_mac/batch.py'
    tree = ast.parse(source.read_text())
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "Mesh")
    methods = {'_recv_exact', '_transfer', 'send', 'recv', 'exchange'}
    cls.body = [m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name in methods]
    assert len(cls.body) == len(methods)
    ns = dict(time=time, np=np)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), ns)
    return ns["Mesh"]


def worker(rank, link, barrier, result, baseline):
    mesh = object.__new__(mesh_class())
    peer = 1 - rank
    mesh.peers = [peer]
    mesh.socks = {peer: link}
    mesh.sent, mesh.recv_s = 0, 0.
    link.settimeout(10)
    codecs = [runpy.run_path(str(p)) for p in (baseline, ROOT / 'deepinfer_mac/index_wire.py')]
    with ThreadPoolExecutor(max_workers=2) as mesh._io:
        for name, pieces in replay['captures']():
            local = pieces[rank]
            for j in range(-3, 20):
                times = [0., 0.]
                for i in ((0, 1) if j % 4 in (0, 3) else (1, 0)):
                    pack = codecs[i]['pack_query_ids']
                    unpack = codecs[i]['unpack_query_ids']
                    barrier.wait(timeout=15)
                    t0 = time.perf_counter_ns()
                    for _ in range(10):
                        incoming = mesh.exchange({peer: pack(local)})
                        ids = unpack(incoming[peer])
                    times[i] = (time.perf_counter_ns() - t0) / 10000
                    np.testing.assert_array_equal(ids, pieces[peer], strict=True)
                if j >= 0:
                    result.send((name, times))
    link.close()
    result.close()


if __name__ == '__main__':
    ctx = get_context('spawn')
    barrier = ctx.Barrier(2)
    socks = socket.socketpair()
    pipes = [ctx.Pipe(duplex=False) for _ in socks]
    jobs = [ctx.Process(target=worker, args=(i, socks[i], barrier, pipes[i][1], sys.argv[1])) for i in range(2)]
    for p in jobs:
        p.start()
    for name, _ in replay['captures']():
        pairs = []
        for _ in range(20):
            times = []
            for rec, _sender in pipes:
                assert rec.poll(25), 'worker stalled'
                case, vals = rec.recv()
                assert name == case
                times.append(vals)
            pairs.append([round(max(v), 3) for v in zip(*times)])
        old, new = map(median, zip(*pairs))
        print(json.dumps(dict(capture=name, median_us=[old, new], reduction_pct=round(100*(1-new/old),2),
                              faster=sum(b<a for a,b in pairs), pairs_us=pairs)), flush=True)
    for p in jobs:
        p.join(timeout=20)
        assert p.exitcode == 0
