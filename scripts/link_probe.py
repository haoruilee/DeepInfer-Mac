"""Measure the link between two Macs for cross-machine expert parallelism (standard library only).

In expert-parallel decode, each MoE layer sends one hidden row to the peer (hidden_size 5120 in
bf16, 10 KiB, plus routing ids) and receives a partial expert sum of the same size: one round trip
per layer, 40 per token. Prefill sends a chunk of rows per layer. This script measures round-trip
time for those message sizes and bulk throughput, and prints the implied per-token overhead.

  peer A:  python scripts/link_probe.py serve [--port 5555]
  peer B:  python scripts/link_probe.py run HOST [--port 5555] [--out result.json]
"""
import argparse
import json
import platform
import socket
import statistics
import struct
import time

HIDDEN, LAYERS = 5120, 40
HDR = struct.Struct("!QQ")  # payload bytes sent, reply bytes requested


def recv_exact(sock, n, buf=None):
    view = memoryview(buf or bytearray(n))[:n]
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if not k:
            raise ConnectionError("peer closed")
        got += k
    return view


def serve(port):
    srv = socket.create_server(("", port), reuse_port=True)
    print(f"listening on :{port} ({platform.node()})", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("client", addr, flush=True)
        buf = bytearray(1 << 26)
        try:
            while True:
                send_n, reply_n = HDR.unpack(recv_exact(conn, HDR.size))
                left = send_n
                while left:  # drain payload in buffer-sized pieces
                    k = min(left, len(buf))
                    recv_exact(conn, k, buf)
                    left -= k
                if reply_n:
                    conn.sendall(bytes(reply_n))
                else:
                    conn.sendall(b"\0")  # ack for bulk transfers
        except ConnectionError:
            conn.close()


def run(host, port, out):
    sock = socket.create_connection((host, port), timeout=30)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    buf = bytearray(1 << 26)

    def exchange(send_n, reply_n, payload):
        sock.sendall(HDR.pack(send_n, reply_n))
        sock.sendall(payload)
        recv_exact(sock, reply_n or 1, buf)

    result = {"host": platform.node(), "peer": host, "hidden": HIDDEN, "layers": LAYERS, "rtt_ms": {}}
    row = HIDDEN * 2  # one bf16 hidden row
    for label, n in [("1 row (decode)", row + 64), ("8 rows", 8 * row), ("128 rows", 128 * row),
                     ("2048 rows (prefill chunk)", 2048 * row)]:
        payload = bytes(n)
        reps = 400 if n < 1 << 20 else 20
        for _ in range(min(20, reps)):
            exchange(n, n, payload)  # warm up
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            exchange(n, n, payload)
            ts.append((time.perf_counter() - t) * 1e3)
        ts.sort()
        r = {"bytes_each_way": n, "p50": statistics.median(ts), "p90": ts[int(0.9 * len(ts))], "min": ts[0]}
        result["rtt_ms"][label] = r
        print(f"{label:28s} {n / 1024:9.1f} KiB each way   p50 {r['p50']:7.3f} ms   p90 {r['p90']:7.3f} ms")

    chunk, total = 1 << 26, 1 << 30
    payload = bytes(chunk)
    t = time.perf_counter()
    for _ in range(total // chunk):
        exchange(chunk, 0, payload)
    gbps = total / (time.perf_counter() - t) / 1e9
    result["bulk_GB_per_s"] = gbps
    print(f"bulk one-way throughput     {gbps:.2f} GB/s")

    per_token = LAYERS * result["rtt_ms"]["1 row (decode)"]["p50"]
    result["decode_overhead_ms_per_token"] = per_token
    print(f"implied decode overhead     {per_token:.1f} ms/token ({LAYERS} round trips; "
          f"single-machine decode is about 700-950 ms/token)")
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=1)
    sock.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=5555)
    r = sub.add_parser("run")
    r.add_argument("host")
    r.add_argument("--port", type=int, default=5555)
    r.add_argument("--out")
    a = ap.parse_args()
    serve(a.port) if a.cmd == "serve" else run(a.host, a.port, a.out)
