"""Tiered L2 Peer-RAM Expert Cache Pool over persistent TCP / Thunderbolt links.

In heterogeneous Apple Silicon clusters (e.g., a 64/128 GB Mac Studio or MacBook Pro paired
with 24 GB MacBook Airs), high-memory nodes hold tens of gigabytes of idle unified memory
reachable over 2.0-3.7+ GB/s Thunderbolt links (~0.07-0.15 ms 4 KiB RTT), matching or beating
local random NVMe reads with zero NAND flash wear.

Protocol design:
  - `ExpertCacheServer` pins hot expert byte records (`lay.nbytes`, without trailing disk pad)
    in unified host RAM and serves persistent binary sockets with zero JSON/pickle framing.
  - `RemoteExpertClient` caches the server's `(layer_key, expert_id)` residency directory in
    an O(1) in-process `frozenset` so L2 misses execute zero syscalls and zero network RTT.
  - On an L2 directory hit, `fetch_into` streams record bytes directly from the kernel socket
    into `Slab.iovecs(slot)` (`memoryview` slices of wired Metal buffers) via `sock.recv_into`,
    avoiding intermediate Python `bytes` allocations.
  - Any socket error, EOF, or timeout marks the peer degraded and returns `False` so
    `ExpertStore` transparently falls back to local `F_NOCACHE` `preadv` on the same slot.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import socket
import struct
import threading
import time
from collections import deque
from typing import Iterable

from . import format as F

_MAGIC = 0x4449  # "DI"
_OP_DIR = 1
_OP_GET = 2
_STATUS_OK = 0
_STATUS_MISS = 1
_HDR_REQ = struct.Struct("<HHHHII")  # magic, op, key_idx, expert_id, offset, length (16 bytes)
_HDR_RESP = struct.Struct("<HHI")    # magic, status, length (8 bytes)


def _recv_exact_into(sock: socket.socket, mv: memoryview) -> bool:
    pos = 0
    total = len(mv)
    while pos < total:
        n = sock.recv_into(mv[pos:])
        if n <= 0:
            return False
        pos += n
    return True


def _recv_exact_bytes(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray(n)
    if not _recv_exact_into(sock, memoryview(buf)):
        return None
    return bytes(buf)


class ExpertCacheServer:
    """In-memory expert donor server backed by unified RAM buffers."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        budget_bytes: int = 4 << 30,
    ):
        self.budget_bytes = budget_bytes
        self.used_bytes = 0
        self.keys: list[str] = []
        self._key_to_idx: dict[str, int] = {}
        # (key_idx, expert_id) -> memoryview of exact `lay.nbytes`
        self._records: dict[tuple[int, int], memoryview] = {}
        self._backing: list[bytearray] = []
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "hits": 0, "misses": 0, "bytes_sent": 0}

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(64)
        self.host, self.port = self._sock.getsockname()[:2]
        self._stop = threading.Event()
        self._client_socks: set[socket.socket] = set()
        self._threads: list[threading.Thread] = []
        self._accept_thread: threading.Thread | None = None

    def _register_key(self, key: str) -> int:
        idx = self._key_to_idx.get(key)
        if idx is None:
            idx = len(self.keys)
            self.keys.append(key)
            self._key_to_idx[key] = idx
        return idx

    def put_record(self, key: str, expert_id: int, data: bytes | bytearray | memoryview) -> bool:
        mv = memoryview(data)
        n = len(mv)
        with self._lock:
            kidx = self._register_key(key)
            pair = (kidx, int(expert_id))
            if pair in self._records:
                return True
            if self.used_bytes + n > self.budget_bytes:
                return False
            buf = bytearray(mv)
            self._backing.append(buf)
            self._records[pair] = memoryview(buf)
            self.used_bytes += n
            return True

    def preload_checkpoint(
        self,
        root: Path,
        *,
        layers: Iterable[str] | None = None,
        experts_per_layer: Iterable[int] | None = None,
    ) -> int:
        """Load selected `(layer, expert)` records from a converted checkpoint into donor RAM."""
        root = Path(root)
        doc = json.loads((root / "layout.json").read_text())
        meta = doc["experts"]
        chosen_layers = list(layers) if layers is not None else sorted(meta)
        loaded = 0
        for key in chosen_layers:
            if key not in meta:
                continue
            v = meta[key]
            lay = F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v.get("dim", F.DIM), v.get("inter", F.INTER))
            bin_path = root / "experts" / f"{key}.bin"
            if not bin_path.exists():
                continue
            total_e = bin_path.stat().st_size // lay.stride
            e_list = list(experts_per_layer) if experts_per_layer is not None else list(range(total_e))
            fd = os.open(bin_path, os.O_RDONLY)
            try:
                for e in e_list:
                    if not (0 <= e < total_e):
                        continue
                    if self.used_bytes + lay.nbytes > self.budget_bytes:
                        return loaded
                    raw = os.pread(fd, lay.nbytes, e * lay.stride)
                    if len(raw) == lay.nbytes and self.put_record(key, e, raw):
                        loaded += 1
            finally:
                os.close(fd)
        return loaded

    def start(self) -> "ExpertCacheServer":
        self._accept_thread = threading.Thread(target=self._accept_loop, name="remote-slab-accept", daemon=True)
        self._accept_thread.start()
        return self

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                break
            if self._stop.is_set():
                try:
                    conn.close()
                except OSError:
                    pass
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            t = threading.Thread(target=self._handle_client, args=(conn,), name="remote-slab-conn", daemon=True)
            with self._lock:
                if self._stop.is_set():
                    try:
                        conn.close()
                    except OSError:
                        pass
                    break
                self._threads = [th for th in self._threads if th.is_alive()]
                self._client_socks.add(conn)
                self._threads.append(t)
            t.start()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                hdr = _recv_exact_bytes(conn, _HDR_REQ.size)
                if not hdr:
                    break
                magic, op, kidx, eid, offset, length = _HDR_REQ.unpack(hdr)
                if magic != _MAGIC:
                    break
                if op == _OP_DIR:
                    with self._lock:
                        payload = json.dumps({
                            "keys": self.keys,
                            "entries": [[ki, ei, len(mv)] for (ki, ei), mv in self._records.items()],
                        }).encode("utf-8")
                    conn.sendall(_HDR_RESP.pack(_MAGIC, _STATUS_OK, len(payload)) + payload)
                elif op == _OP_GET:
                    with self._lock:
                        self.stats["requests"] += 1
                        rec = self._records.get((kidx, eid))
                    if rec is None or offset + length > len(rec):
                        with self._lock:
                            self.stats["misses"] += 1
                        conn.sendall(_HDR_RESP.pack(_MAGIC, _STATUS_MISS, 0))
                    else:
                        sl = rec[offset : offset + length]
                        conn.sendall(_HDR_RESP.pack(_MAGIC, _STATUS_OK, length))
                        conn.sendall(sl)
                        with self._lock:
                            self.stats["hits"] += 1
                            self.stats["bytes_sent"] += length
                else:
                    break
        except OSError:
            pass
        finally:
            with self._lock:
                self._client_socks.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        with self._lock:
            clients = list(self._client_socks)
            self._client_socks.clear()
            threads = list(self._threads)
            self._threads.clear()
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=1.0)
        for t in threads:
            if t is not threading.current_thread():
                t.join(timeout=1.0)


class RemoteExpertClient:
    """Thread-safe zero-copy L2 remote RAM client for `ExpertStore`."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        max_conns: int = 8,
        timeout_s: float = 2.0,
    ):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self._pool: queue.LifoQueue[socket.socket] = queue.LifoQueue(maxsize=max_conns)
        self._all_socks: list[socket.socket] = []
        self._lock = threading.Lock()
        self._key_to_idx: dict[str, int] = {}
        self._directory: frozenset[tuple[str, int]] = frozenset()
        self._sizes: dict[tuple[str, int], int] = {}
        self._degraded = False
        # #09 activation-traffic priority & effective bandwidth/fixed-cost tracking
        self._activation_priority = False
        self._bw_samples: deque[tuple[int, float]] = deque(maxlen=64)
        self._bw_bps: float = 2.0e9
        self._fixed_s: float = 1.5e-4
        self._active_socks: set[socket.socket] = set()
        self.stats = {
            "requests": 0,
            "hits": 0,
            "bytes": 0,
            "errors": 0,
            "aborted": 0,
            "yielded_to_activation": 0,
        }
        self.refresh_directory()

    def _connect(self) -> socket.socket:
        s = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout_s)
        with self._lock:
            self._all_socks.append(s)
        return s

    def _checkout(self) -> socket.socket:
        try:
            return self._pool.get_nowait()
        except queue.Empty:
            return self._connect()

    def _close_sock(self, sock: socket.socket) -> None:
        with self._lock:
            try:
                self._all_socks.remove(sock)
            except ValueError:
                pass
        try:
            sock.close()
        except OSError:
            pass

    def _checkin(self, sock: socket.socket) -> None:
        if self._degraded:
            self._close_sock(sock)
            return
        try:
            self._pool.put_nowait(sock)
        except queue.Full:
            self._close_sock(sock)

    def refresh_directory(self) -> int:
        """Fetch the donor's resident `(layer_key, expert_id)` table into an O(1) local set."""
        sock = self._checkout()
        try:
            sock.sendall(_HDR_REQ.pack(_MAGIC, _OP_DIR, 0, 0, 0, 0))
            rh = _recv_exact_bytes(sock, _HDR_RESP.size)
            if not rh:
                raise IOError("Empty directory response from remote slab server")
            magic, status, length = _HDR_RESP.unpack(rh)
            if magic != _MAGIC or status != _STATUS_OK:
                raise IOError("Invalid directory header from remote slab server")
            body = _recv_exact_bytes(sock, length)
            if body is None:
                raise IOError("Truncated directory payload from remote slab server")
            doc = json.loads(body.decode("utf-8"))
            keys = list(doc["keys"])
            kmap = {k: i for i, k in enumerate(keys)}
            entries = set()
            sizes = {}
            for ki, ei, nbytes in doc["entries"]:
                pair = (keys[ki], int(ei))
                entries.add(pair)
                sizes[pair] = int(nbytes)
            with self._lock:
                self._key_to_idx = kmap
                self._directory = frozenset(entries)
                self._sizes = sizes
                self._degraded = False
            self._checkin(sock)
            return len(entries)
        except OSError:
            self._close_sock(sock)
            self.close()
            return 0

    def contains(self, key: str, expert_id: int) -> bool:
        """O(1) local bitmap/set check — zero syscalls when not cached remotely."""
        if self._degraded:
            return False
        return (key, int(expert_id)) in self._directory

    def set_activation_priority(self, active: bool) -> None:
        """Yield remote link bandwidth to higher-priority activation frames (#09)."""
        with self._lock:
            self._activation_priority = bool(active)

    def allows_expert_traffic(self) -> bool:
        """Return False when link is degraded or activation traffic holds priority."""
        with self._lock:
            if self._degraded:
                return False
            if self._activation_priority:
                self.stats["yielded_to_activation"] += 1
                return False
            return True

    def estimate_bw_and_fixed(self) -> tuple[float, float]:
        """Return rolling `(effective_bytes_per_s, fixed_overhead_s)` for split scheduling (#09)."""
        with self._lock:
            return self._bw_bps, self._fixed_s

    def _record_transfer_sample(self, nbytes: int, elapsed_s: float) -> None:
        if nbytes <= 0 or elapsed_s <= 0.0:
            return
        with self._lock:
            self._bw_samples.append((int(nbytes), float(elapsed_s)))
            # Robust linear estimate when we have >= 4 samples spanning varying sizes
            if len(self._bw_samples) >= 4:
                tot_b = sum(b for b, _ in self._bw_samples)
                tot_t = sum(t for _, t in self._bw_samples)
                est_fixed = min(t for _, t in self._bw_samples) * 0.25
                denom = max(tot_t - est_fixed * len(self._bw_samples), tot_t * 0.2, 1e-9)
                self._bw_bps = max(1e6, tot_b / denom)
                self._fixed_s = max(0.0, min(0.05, est_fixed))
            else:
                self._bw_bps = max(1e6, 0.7 * self._bw_bps + 0.3 * (nbytes / elapsed_s))

    def _abort_sock(self, sock: socket.socket) -> None:
        """Immediately shut down and close an in-flight writer socket so no bytes land later."""
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._close_sock(sock)

    def fetch_into(
        self,
        key: str,
        expert_id: int,
        iovecs: list[memoryview],
        expected_bytes: int,
        offset: int = 0,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Scatter remote RAM record directly into `Slab.iovecs(slot)` via `recv_into`.
        Guarantees the writer socket is aborted and closed before returning `False` on any
        miss, cancellation, or link fault so the caller can safely overwrite the slot from SSD."""
        if cancel_event is not None and cancel_event.is_set():
            with self._lock:
                self.stats["aborted"] += 1
            return False
        if self._degraded or (key, int(expert_id)) not in self._directory:
            return False
        kidx = self._key_to_idx.get(key)
        if kidx is None:
            return False
        try:
            sock = self._checkout()
        except OSError:
            with self._lock:
                self.stats["errors"] += 1
            self.close()
            return False

        t0 = time.perf_counter()
        with self._lock:
            self.stats["requests"] += 1
            self._active_socks.add(sock)
        try:
            sock.sendall(_HDR_REQ.pack(_MAGIC, _OP_GET, kidx, int(expert_id), offset, expected_bytes))
            rh = _recv_exact_bytes(sock, _HDR_RESP.size)
            if not rh:
                raise OSError("EOF reading remote slab response header")
            magic, status, length = _HDR_RESP.unpack(rh)
            if magic != _MAGIC or status != _STATUS_OK or length != expected_bytes:
                if magic == _MAGIC and status == _STATUS_MISS:
                    self._checkin(sock)
                    return False
                raise OSError("Remote slab framing mismatch")
            rem = length
            for mv in iovecs:
                if cancel_event is not None and cancel_event.is_set():
                    with self._lock:
                        self.stats["aborted"] += 1
                    raise OSError("Remote fetch aborted by cancel_event")
                if rem <= 0:
                    break
                target = mv if len(mv) <= rem else mv[:rem]
                if not _recv_exact_into(sock, target):
                    raise OSError("EOF scattering into Metal slab iovec")
                rem -= len(target)
            if rem != 0:
                raise OSError("Incomplete iovec capacity for remote slab record")
            self._checkin(sock)
            elapsed = time.perf_counter() - t0
            self._record_transfer_sample(expected_bytes, elapsed)
            with self._lock:
                self.stats["hits"] += 1
                self.stats["bytes"] += expected_bytes
            return True
        except OSError:
            with self._lock:
                self.stats["errors"] += 1
            # Abort writer socket strictly BEFORE returning False so caller can overwrite cleanly.
            self._abort_sock(sock)
            if cancel_event is None or not cancel_event.is_set():
                self.close()
            return False
        finally:
            with self._lock:
                self._active_socks.discard(sock)

    def close(self) -> None:
        self._degraded = True
        while True:
            try:
                self._pool.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            socks = list(self._all_socks)
            self._all_socks.clear()
        for s in socks:
            try:
                s.close()
            except OSError:
                pass
