"""Replay captured DeepSeek frames through the real Stage queues and Mesh on a local socket pair.

Run from the repository root: PYTHONPATH=. python experiments/activation_wire_iov.py
Reports one-frame latency, not a network or generation rate. No model or listener required.
"""

from itertools import permutations
import json
from pathlib import Path
import queue
import socket
import threading
from time import perf_counter_ns

import numpy as np

from deepinfer_mac import activation_wire as wire, batch, pipeline


class Sender(pipeline.Stage):
    """Keep the copying control independent of the public encoder's allocation policy."""

    def _pack_hidden(self, hidden):
        blocks = super()._pack_hidden(hidden)
        if self.compact and blocks is not None:
            return [block.copy() for block in blocks]
        return blocks


def endpoint(stage, rank, sock):
    # Transport only: no model, planner or KV state.
    stage.mesh = batch.Mesh.__new__(batch.Mesh)
    stage.mesh.rank, stage.mesh.socks, stage.mesh.sent = rank, {1 - rank: sock}, 0
    stage.outq = {1 - rank: queue.Queue(16)}
    stage.inq, stage._err = queue.Queue(), []
    stage.activation_bytes = stage.activation_raw_bytes = stage.activation_wire_bytes = 0
    stage.pack_backend = "cpu"
    return stage


def replay(tx, rx, values):
    packed = wire.pack_activation(values)
    compressed = sum(b.nbytes for b in packed) if packed is not None else values.nbytes
    del packed
    sessions = {mode: wire.negotiate_wire_session(
        ("bf16", "cpu"), ("bf16", "cpu"), raw_bytes=values.nbytes,
        compressed_bytes=compressed, measured_bw_bytes_s=1.8e9, forced_mode=mode,
    ) for mode in ("bf16", "cpu")}
    mix = np.arange(len(values) * 4, dtype=np.float32).reshape(-1, 4)
    samples = {mode: [] for mode in ("compact", "views", "raw")}
    orders = list(permutations(samples))
    rng = np.random.default_rng(1228)
    seq = 0
    for rep in range(-2, 18):
        if rep % 6 == 0:
            rng.shuffle(orders)
        for arm in orders[rep % 6] if rep >= 0 else samples:
            tx.compact = arm == "compact"
            tx.wire_session = rx.wire_session = sessions["bf16" if arm == "raw" else "cpu"]
            tx.pack_activations = tx.wire_session.compress
            msg = [("h", 0, seq, {}), values, mix]
            before = tx.activation_wire_bytes
            start = perf_counter_ns()
            tx._enqueue_activation(1, msg)
            recv = rx.inq.get(timeout=10)
            elapsed = perf_counter_ns() - start
            assert recv[0] == msg[0] and len(recv) == len(msg)
            for a, b in zip(recv[1:], msg[1:], strict=True):
                assert a.dtype == b.dtype and np.array_equal(a, b)
            assert tx.activation_wire_bytes - before == (values.nbytes if arm == "raw" else compressed)
            del recv
            if rep >= 0:
                samples[arm].append(elapsed)
            seq += 1
    print(json.dumps(dict(
        shape=values.shape, raw_B=values.nbytes, wire_B=compressed, mix_B=mix.nbytes,
        send_buffer_B=tx.mesh.socks[1].getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF),
        recv_buffer_B=rx.mesh.socks[0].getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
        median_ns={k: float(np.median(v)) for k, v in samples.items()},
        p95_ns={k: float(np.percentile(v, 95)) for k, v in samples.items()},
        wins=sum(a < b for a, b in zip(samples["views"], samples["compact"], strict=True)),
        exact_frames=seq, ns=samples,
    )), flush=True)


def main():
    assert wire._native_lib() is not None, "Requires native CPU codec"
    capture = Path(__file__).resolve().parents[1] / "paper/logs/night18/captures/activation-wire-ma4.npz"
    with np.load(capture) as data:
        x = np.concatenate([data[name] for name in data.files])
    a, b = socket.socketpair()
    with a, b:
        # Mirror the production Mesh buffer request, not the socketpair default.
        for sock in (a, b):
            for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                sock.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
        tx = endpoint(Sender.__new__(Sender), 0, a)
        rx = endpoint(pipeline.Stage.__new__(pipeline.Stage), 1, b)
        writer = threading.Thread(target=tx._sender, args=(1,), daemon=True)
        reader = threading.Thread(target=rx._receiver, args=(0,), daemon=True)
        writer.start()
        reader.start()
        try:
            for rows in (16, 96, 512, 2048, 2560):
                replay(tx, rx, np.resize(x, (rows, 4, 5120)))
            replay(tx, rx, np.arange(65536, dtype=np.uint16).reshape(16, 4, 1024))
        finally:
            tx.outq[1].put([("stop",)])
            tx.outq[1].put(None)
            writer.join(5)
            reader.join(5)
            assert not writer.is_alive() and not reader.is_alive()
            assert not tx._err and not rx._err, (tx._err, rx._err)


if __name__ == "__main__":
    main()
