"""Measure Thunderbolt 4 multi-hop L2 bridge0 transport vs wave-pipeline and EP communication patterns
across the 4-Mac linear chain (.1 <-> .2 <-> .3 <-> .4).

Outputs paper/logs/tb_topology_ablation.json with:
  1. Point-to-point 64 MiB activation-handoff latency & bandwidth across 1-hop, 2-hop, and 3-hop paths.
  2. RTT micro-latency (10 KiB token-ID return payload) across 1-hop, 2-hop, and 3-hop paths.
  3. Simultaneous 4-rank communication step comparison:
       - Topology-aligned 4-wave pipeline handoff (.1 -> .2 -> .3 -> .4, 1-hop activation edges)
       - Multi-hop folded 4-wave pipeline handoff (.4 -> .2 -> .3 -> .1, 2-hop contended activation edges)
       - 4-rank synchronous All-to-All MoE Expert Parallelism (80 collective rounds/step across 40 layers)
"""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper" / "logs" / "tb_topology_ablation.json"

SSH_MAP = {
    "192.168.2.1": "test-ds-2@192.168.2.1",
    "192.168.2.2": "deepinfer@192.168.2.2",
    "192.168.2.3": "LOCAL",
    "192.168.2.4": "deepinfer@192.168.2.4",
}
SSH_OPTS = ["-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=15"]


def _spawn(ip: str, py_code: str) -> subprocess.Popen:
    target = SSH_MAP[ip]
    if target == "LOCAL":
        return subprocess.Popen([str(ROOT / ".venv" / "bin" / "python"), "-c", py_code],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return subprocess.Popen(
        ["ssh", *SSH_OPTS, target, f"cd ~/DeepInfer-Mac && .venv/bin/python -c {shlex.quote(py_code)}"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def measure_p2p(src_ip: str, dst_ip: str, payload_bytes: int, trials: int = 16, port: int = 5740) -> dict:
    srv_code = f"""
import socket, struct
srv = socket.create_server(("", {port}), reuse_port=True)
srv.settimeout(30.0)
sk, _ = srv.accept()
sk.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
    sk.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
buf = bytearray(min({payload_bytes}, 4 << 20))
view = memoryview(buf)
for _ in range({trials + 2}):
    rem = {payload_bytes}
    while rem > 0:
        n = sk.recv_into(view, min(rem, len(buf)))
        if not n:
            raise EOFError("closed")
        rem -= n
    sk.sendall(b"K")
sk.close()
srv.close()
"""
    cli_code = f"""
import json, socket, time
sk = None
for _ in range(100):
    try:
        sk = socket.create_connection(("{dst_ip}", {port}), timeout=3.0)
        break
    except OSError:
        time.sleep(0.1)
if sk is None:
    raise ConnectionError("server did not start on {dst_ip}:{port}")
sk.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
    sk.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
payload = b"A" * {payload_bytes}
times = []
for i in range({trials + 2}):
    t0 = time.perf_counter()
    sk.sendall(payload)
    ack = sk.recv(1)
    assert ack == b"K"
    dt = time.perf_counter() - t0
    if i >= 2:
        times.append(dt)
sk.close()
print(json.dumps(times))
"""
    p_srv = _spawn(dst_ip, srv_code)
    time.sleep(0.35)
    p_cli = _spawn(src_ip, cli_code)
    out_cli, err_cli = p_cli.communicate(timeout=60)
    _, err_srv = p_srv.communicate(timeout=60)
    if p_cli.returncode != 0:
        raise RuntimeError(f"p2p {src_ip}->{dst_ip} failed:\nCLI: {err_cli}\nSRV: {err_srv}")
    dts = np.array(json.loads(out_cli.strip().splitlines()[-1]), dtype=np.float64)
    return {
        "src": src_ip,
        "dst": dst_ip,
        "payload_bytes": payload_bytes,
        "trials": trials,
        "mean_ms": round(float(dts.mean() * 1e3), 3),
        "p50_ms": round(float(np.median(dts) * 1e3), 3),
        "p95_ms": round(float(np.percentile(dts, 95) * 1e3), 3),
        "gbps_decimal": round(float(payload_bytes / dts.mean() / 1e9), 3),
    }


def measure_collective_pattern(hosts: list[str], mode: str, payload_bytes: int, rounds: int, base_port: int = 5760) -> dict:
    """mode='pipeline': rank r sends payload_bytes to (r+1)%N (or 10240 bytes for r==N-1 -> 0) simultaneously.
       mode='all2all': rank r exchanges payload_bytes simultaneously with all N-1 peers (modeling 1 EP collective)."""
    rank_code_tpl = """
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from deepinfer_mac.batch import Mesh

rank = __RANK__
hosts = __HOSTS__
mode = __MODE__
nbytes = __NBYTES__
rounds = __ROUNDS__
mesh = Mesh(rank, hosts, port=__PORT__, direct={})
arr = np.ones((nbytes,), dtype=np.uint8)
tok_arr = np.ones((10240,), dtype=np.uint8)

# Barrier + warmup
for _ in range(2):
    mesh.exchange({r: [tok_arr] for r in mesh.peers})

times = []
for step in range(rounds):
    mesh.exchange({r: [tok_arr[:64]] for r in mesh.peers})
    t0 = time.perf_counter()
    if mode == "pipeline":
        nxt = (rank + 1) % len(hosts)
        prv = (rank - 1) % len(hosts)
        out_pay = tok_arr if rank == len(hosts) - 1 else arr
        import threading
        err = []
        def _s():
            try: mesh.send(nxt, [out_pay])
            except BaseException as e: err.append(e)
        def _r():
            try: mesh.recv(prv)
            except BaseException as e: err.append(e)
        ts = [threading.Thread(target=_s), threading.Thread(target=_r)]
        for th in ts: th.start()
        for th in ts: th.join()
        if err: raise err[0]
    else:
        mesh.exchange({r: [arr] for r in mesh.peers})
    times.append(time.perf_counter() - t0)

print(json.dumps({"rank": rank, "host": hosts[rank], "mean_ms": float(np.mean(times)*1e3), "p95_ms": float(np.percentile(times, 95)*1e3)}))
"""
    procs = []
    for r, ip in enumerate(hosts):
        code = (
            rank_code_tpl.replace("__RANK__", str(r))
            .replace("__HOSTS__", json.dumps(hosts))
            .replace("__MODE__", json.dumps(mode))
            .replace("__NBYTES__", str(payload_bytes))
            .replace("__ROUNDS__", str(rounds))
            .replace("__PORT__", str(base_port))
        )
        procs.append((r, ip, _spawn(ip, code)))
    per_rank = []
    for r, ip, p in procs:
        out, err = p.communicate(timeout=90)
        if p.returncode != 0:
            raise RuntimeError(f"collective {mode} rank {r} ({ip}) failed: {err}")
        per_rank.append(json.loads(out.strip().splitlines()[-1]))
    max_mean_ms = max(x["mean_ms"] for x in per_rank)
    return {
        "mode": mode,
        "hosts": hosts,
        "payload_bytes_per_edge": payload_bytes,
        "rounds": rounds,
        "bottleneck_mean_ms": round(max_mean_ms, 3),
        "per_rank": per_rank,
    }


def main():
    act_bytes = 64 * 1024 * 1024   # 64 MiB: B=2560 wave boundary payload ([2560, 4, 2560] bf16 + mHC + sparse topk + new comp row)
    tok_bytes = 10 * 1024          # 10 KiB: B=2560 int32 sampled token return message (Rank 3 -> Rank 0)
    ep_edge_bytes = 11_400_000     # ~11.4 MB per peer direction x 3 peers x 2 exchanges x 40 layers = 2.74 GB/step per rank

    print("1/3 Measuring 1-hop, 2-hop, 3-hop point-to-point 64 MiB activation & 10 KiB token RTT...", flush=True)
    p2p_64mb = {
        "1_hop_r2_to_r3": measure_p2p("192.168.2.3", "192.168.2.4", act_bytes, trials=14, port=5741),
        "1_hop_r0_to_r1": measure_p2p("192.168.2.1", "192.168.2.2", act_bytes, trials=14, port=5742),
        "2_hop_r3_to_r1": measure_p2p("192.168.2.4", "192.168.2.2", act_bytes, trials=14, port=5743),
        "3_hop_r3_to_r0": measure_p2p("192.168.2.4", "192.168.2.1", act_bytes, trials=14, port=5744),
    }
    p2p_10kb_rtt = {
        "1_hop_r2_to_r3": measure_p2p("192.168.2.3", "192.168.2.4", tok_bytes, trials=30, port=5745),
        "2_hop_r3_to_r1": measure_p2p("192.168.2.4", "192.168.2.2", tok_bytes, trials=30, port=5746),
        "3_hop_r3_to_r0": measure_p2p("192.168.2.4", "192.168.2.1", tok_bytes, trials=30, port=5747),
    }

    print("2/3 Measuring simultaneous 4-wave boundary handoff: topology-aligned 1-hop vs folded multi-hop...", flush=True)
    pipe_aligned = measure_collective_pattern(
        ["192.168.2.1", "192.168.2.2", "192.168.2.3", "192.168.2.4"],
        mode="pipeline", payload_bytes=act_bytes, rounds=14, base_port=5760,
    )
    pipe_folded = measure_collective_pattern(
        ["192.168.2.4", "192.168.2.2", "192.168.2.3", "192.168.2.1"],
        mode="pipeline", payload_bytes=act_bytes, rounds=14, base_port=5770,
    )

    print("3/3 Measuring 4-rank simultaneous All-to-All EP collective round over 3-hop Thunderbolt chain...", flush=True)
    ep_round = measure_collective_pattern(
        ["192.168.2.1", "192.168.2.2", "192.168.2.3", "192.168.2.4"],
        mode="all2all", payload_bytes=ep_edge_bytes, rounds=16, base_port=5780,
    )

    # Compute implied step communication overhead for 22s 64P wave-stage (and 15s 1P wave-stage) vs 80-collective EP step
    ep_80_collectives_s = round(ep_round["bottleneck_mean_ms"] * 72 / 1e3, 3)  # 36 MoE layers x 2 exchanges = 72 collectives
    tp_80_collectives_est_s = round(ep_round["bottleneck_mean_ms"] * 80 / 1e3, 3)  # 40 layers x 2 all-reduces = 80 collectives

    res = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "physical_topology": "192.168.2.1 (M4) <-> 192.168.2.2 (M3) <-> 192.168.2.3 (M4-dev) <-> 192.168.2.4 (M4-new) over Thunderbolt bridge0",
        "p2p_64mib_activation": p2p_64mb,
        "p2p_10kib_token_return": p2p_10kb_rtt,
        "simultaneous_4rank_patterns": {
            "wave_pipeline_aligned_1hop": pipe_aligned,
            "wave_pipeline_folded_multihop": pipe_folded,
            "moe_ep_single_all2all_collective": ep_round,
        },
        "derived_step_comm_budget": {
            "wave_aligned_comm_ms_per_wave": pipe_aligned["bottleneck_mean_ms"],
            "wave_folded_comm_ms_per_wave": pipe_folded["bottleneck_mean_ms"],
            "wave_folded_extra_ms_per_wave": round(pipe_folded["bottleneck_mean_ms"] - pipe_aligned["bottleneck_mean_ms"], 3),
            "wave_aligned_pct_of_22s_stage": round(100.0 * (pipe_aligned["bottleneck_mean_ms"] / 1e3) / 22.0, 3),
            "wave_folded_pct_of_22s_stage": round(100.0 * (pipe_folded["bottleneck_mean_ms"] / 1e3) / 22.0, 3),
            "ep_72_collectives_comm_only_s_per_step": ep_80_collectives_s,
            "tp_80_collectives_comm_only_s_per_step": tp_80_collectives_est_s,
            "comm_amplification_ep_over_wave_x": round((ep_80_collectives_s * 1e3) / max(pipe_aligned["bottleneck_mean_ms"], 1e-6), 1),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {OUT_PATH}: aligned={pipe_aligned['bottleneck_mean_ms']:.1f}ms, folded={pipe_folded['bottleneck_mean_ms']:.1f}ms, "
          f"EP 72-collective comm={ep_80_collectives_s:.2f}s/step", flush=True)


if __name__ == "__main__":
    main()
