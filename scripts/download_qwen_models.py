"""Resumable multi-stream persistent-TLS downloader for Qwen3 open-weight MLX checkpoints.

Downloads `mlx-community/Qwen3-14B-4bit` (Dense GQA Transformer, 7.74 GiB) followed by
`mlx-community/Qwen3-30B-A3B-4bit` (128-Expert Top-8 GQA MoE, 16.00 GiB) into
`/Users/harvey/models/qwen_raw/<name>` on the local dev Mac (185 GiB free SSD).
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import ssl
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB resumable chunks
WORKERS = 24

MODELS = [
    ("Qwen3-14B-4bit", "mlx-community/Qwen3-14B-4bit"),
    ("Qwen3-30B-A3B-4bit", "mlx-community/Qwen3-30B-A3B-4bit"),
    ("Qwen3-235B-A22B-4bit", "mlx-community/Qwen3-235B-A22B-4bit"),  # E8: ~124 GiB, does not fit in RAM
]

META_FILES = [
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
]


def mirror_urls(repo: str, filename: str) -> list[str]:
    return [
        f"https://www.modelscope.cn/models/{repo}/resolve/master/{filename}",
        f"https://hf-mirror.com/{repo}/resolve/main/{filename}",
        f"https://huggingface.co/{repo}/resolve/main/{filename}",
    ]


def fetch_small(repo: str, filename: str, dst: Path, optional: bool = False) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    last_err = None
    for url in mirror_urls(repo, filename):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = r.read()
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return True
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    if optional:
        return False
    raise RuntimeError(f"failed to fetch {repo}/{filename}: {last_err}")


def resolve_direct_url_and_size(url: str) -> tuple[str, int]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-15"})
    with urllib.request.urlopen(req, timeout=20) as r:
        final_url = r.geturl()
        cr = r.headers.get("Content-Range", "")
        if "/" not in cr:
            raise RuntimeError(f"missing Content-Range from {url}: {cr!r}")
        total = int(cr.split("/")[-1])
        return final_url, total


class PersistentRangeClient:
    """Thread-local persistent HTTPS keep-alive client to avoid per-chunk TLS handshakes."""

    def __init__(self):
        self._local = threading.local()
        self._ctx = ssl.create_default_context()

    def get_range(self, url: str, lo: int, hi: int, timeout: float = 25.0) -> bytes:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.netloc
        expected = hi - lo + 1
        # Reverse proxies like hf-mirror close TLS sockets after one Range response; use clean urlopen there.
        if "hf-mirror" in host:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={lo}-{hi}"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
            if len(body) > expected:
                body = body[lo : hi + 1]
            if len(body) != expected:
                raise RuntimeError(f"short range {len(body)} != {expected} on {host}")
            return body

        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        conns: dict[str, http.client.HTTPSConnection] = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        conn = conns.get(host)
        if conn is None:
            conn = http.client.HTTPSConnection(host, timeout=timeout, context=self._ctx)
            conns[host] = conn
        try:
            conn.request(
                "GET",
                path,
                headers={
                    "Host": host,
                    "User-Agent": "Mozilla/5.0",
                    "Range": f"bytes={lo}-{hi}",
                    "Connection": "keep-alive",
                },
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.status not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status} on {host}")
            expected = hi - lo + 1
            if resp.status == 200 and len(body) > expected:
                body = body[lo : hi + 1]
            if len(body) != expected:
                raise RuntimeError(f"short range {len(body)} != {expected}")
            return body
        except Exception:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            conns.pop(host, None)
            raise


def verify_safetensors_header(path: Path, expected_size: int) -> None:
    actual = path.stat().st_size
    if actual != expected_size:
        raise RuntimeError(f"{path}: size {actual} != {expected_size}")
    with path.open("rb") as fp:
        raw8 = fp.read(8)
        hlen = struct.unpack("<Q", raw8)[0]
        hdr = json.loads(fp.read(hlen).decode("utf-8"))
    if not isinstance(hdr, dict) or len(hdr) < 2:
        raise RuntimeError(f"{path}: invalid safetensors header")


def download_shard(repo: str, shard: str, out_dir: Path) -> None:
    dst = out_dir / shard
    candidates = []
    total_size = None
    for m_url in mirror_urls(repo, shard):
        try:
            direct_url, sz = resolve_direct_url_and_size(m_url)
            candidates.append((m_url, direct_url))
            if total_size is None:
                total_size = sz
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] mirror probe {m_url}: {exc}", flush=True)
    if not candidates or total_size is None:
        raise RuntimeError(f"no working mirrors for {repo}/{shard}")

    if dst.exists() and dst.stat().st_size == total_size:
        verify_safetensors_header(dst, total_size)
        print(f"  [skip] {shard} already verified ({total_size / 2**30:.2f} GiB)", flush=True)
        return

    n_chunks = (total_size + CHUNK_BYTES - 1) // CHUNK_BYTES
    part_path = out_dir / f"{shard}.part"
    bmap_path = out_dir / f"{shard}.done.json"
    done_set: set[int] = set()
    if part_path.exists() and bmap_path.exists():
        try:
            meta = json.loads(bmap_path.read_text())
            if meta.get("total_size") == total_size and meta.get("chunk_bytes") == CHUNK_BYTES:
                done_set = set(meta.get("done", []))
        except Exception:  # noqa: BLE001
            done_set = set()

    fd = os.open(part_path, os.O_CREAT | os.O_RDWR, 0o644)
    os.ftruncate(fd, total_size)
    lock = threading.Lock()
    client = PersistentRangeClient()
    direct_urls = [d for _, d in candidates]
    orig_urls = [o for o, _ in candidates]
    url_lock = threading.Lock()

    todo = [idx for idx in range(n_chunks) if idx not in done_set]
    bytes_done = sum(
        min(CHUNK_BYTES, total_size - idx * CHUNK_BYTES) for idx in done_set
    )
    t0 = time.perf_counter()
    t_start_bytes = bytes_done
    last_log = t0

    print(
        f"  [start] {repo}/{shard}: {total_size / 2**30:.2f} GiB "
        f"({len(todo)}/{n_chunks} chunks remaining, {len(candidates)} mirrors)",
        flush=True,
    )

    def refresh_direct(mirror_idx: int) -> str:
        with url_lock:
            d_url, _ = resolve_direct_url_and_size(orig_urls[mirror_idx])
            direct_urls[mirror_idx] = d_url
            return d_url

    def download_one(idx: int) -> int:
        nonlocal bytes_done, last_log
        lo = idx * CHUNK_BYTES
        hi = min(total_size, lo + CHUNK_BYTES) - 1
        last_exc = None
        for attempt in range(9):
            # Stripe chunks across all working CDNs (biasing HF-Mirror + AWS HF CDN + ModelScope in parallel)
            if len(direct_urls) >= 3 and attempt == 0:
                slot = idx % 6
                m_idx = 1 if slot in (0, 1, 2) else (2 if slot in (3, 4) else 0)
            else:
                m_idx = (idx + attempt) % len(direct_urls)
            u = direct_urls[m_idx]
            try:
                buf = client.get_range(u, lo, hi, timeout=25.0)
                written = 0
                mv = memoryview(buf)
                while written < len(buf):
                    n = os.pwrite(fd, mv[written:], lo + written)
                    if n <= 0:
                        raise IOError("pwrite returned <= 0")
                    written += n
                with lock:
                    done_set.add(idx)
                    bytes_done += len(buf)
                    now = time.perf_counter()
                    if now - last_log >= 15.0 or len(done_set) == n_chunks:
                        dt = max(1e-3, now - t0)
                        rate_mibs = (bytes_done - t_start_bytes) / (1024 * 1024) / dt
                        rem_mib = (total_size - bytes_done) / (1024 * 1024)
                        eta_s = rem_mib / max(rate_mibs, 0.05)
                        bmap_tmp = bmap_path.with_suffix(".tmp")
                        bmap_tmp.write_text(
                            json.dumps(
                                {
                                    "total_size": total_size,
                                    "chunk_bytes": CHUNK_BYTES,
                                    "done": sorted(done_set),
                                }
                            )
                        )
                        bmap_tmp.replace(bmap_path)
                        print(
                            f"    [{shard}] {bytes_done / 2**20:7.1f} / {total_size / 2**20:7.1f} MiB "
                            f"({100.0 * bytes_done / total_size:5.1f}%) | {rate_mibs:5.2f} MiB/s | ETA {eta_s / 60.0:4.1f} min",
                            flush=True,
                        )
                        last_log = now
                return len(buf)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if "403" in str(exc) or "401" in str(exc):
                    try:
                        refresh_direct(m_idx)
                    except Exception:  # noqa: BLE001
                        pass
                time.sleep(min(4.0, 0.4 * (attempt + 1)))
        raise RuntimeError(f"chunk {idx} ({lo}-{hi}) failed after 8 attempts: {last_exc}")

    try:
        with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
            futs = [pool.submit(download_one, idx) for idx in todo]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    finally:
        os.fsync(fd)
        os.close(fd)

    verify_safetensors_header(part_path, total_size)
    part_path.replace(dst)
    if bmap_path.exists():
        bmap_path.unlink()
    dt_all = max(1e-3, time.perf_counter() - t0)
    print(
        f"  [done] {shard} verified ({total_size / 2**30:.2f} GiB in {dt_all / 60.0:.1f} min)",
        flush=True,
    )


def download_model(local_name: str, repo: str, base_dir: Path) -> None:
    out_dir = base_dir / local_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Downloading {repo} -> {out_dir} ===", flush=True)
    for fname in META_FILES:
        fetch_small(repo, fname, out_dir / fname, optional=(fname == "generation_config.json"))
    fetch_small(repo, "special_tokens_map.json", out_dir / "special_tokens_map.json", optional=True)
    idx = json.loads((out_dir / "model.safetensors.index.json").read_text())
    shards = sorted(set(idx["weight_map"].values()))
    for sh in shards:
        download_shard(repo, sh, out_dir)
    (out_dir / "DOWNLOAD_COMPLETE").write_text(f"{repo}\n{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(f"=== COMPLETED {local_name} ({len(shards)} shards) ===", flush=True)


def main() -> None:
    base_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/harvey/models/qwen_raw")
    only = set(sys.argv[2:]) if len(sys.argv) > 2 else None
    for local_name, repo in MODELS:
        if only and local_name not in only:
            continue
        download_model(local_name, repo, base_dir)


if __name__ == "__main__":
    main()
