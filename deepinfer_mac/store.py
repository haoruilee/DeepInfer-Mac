"""Routed experts streamed from SSD into preallocated slabs in unified memory.

Each expert is one page-aligned record on disk (format.ExpertLayout). For every distinct layout
the store owns one *slab*: nine MLX arrays [slots, ...] (w1/w3/w2 x packed/scales/biases),
allocated once. A miss takes an LRU slot and a single `preadv` on an F_NOCACHE descriptor scatters
the record straight into that slot of the nine arrays -- unified memory makes MLX allocations
directly writable, so there is no staging copy, no per-miss allocation and no MLX call off the
compute thread (MLX streams are per-thread). The model then runs all routed experts of a layer
with one `gather_qmm` per projection over slot indices.

The OS page cache is bypassed (F_NOCACHE): it would hold a second copy of experts we already hold,
which a 24 GB machine cannot afford. Measured on an M4 MacBook Air: 2.8-3.15 GB/s.

Slot safety: slots served by the last two `get_slots` calls stay pinned, because the compute that
reads them is lazy until the next routing sync; eviction never hands those out.
"""

from __future__ import annotations

import fcntl
import heapq
import json
import os
import threading
import time
from collections import Counter, OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx

from . import format as F
from .cache_plan import plan_cache
from .model.model import ExpertWeights

F_NOCACHE = 48
_DT = {"uint32": mx.uint32, "bfloat16": mx.uint16}  # bf16 slabs are stored as uint16 bits


class Slab:
    def __init__(self, layout: F.ExpertLayout, slots: int, request_limit: int, *, pack_gate_up=False):
        self.layout, self.slots = layout, slots
        self.request_limit = request_limit
        # Scatter the unchanged disk record directly into adjacent gate/up
        # rows. Each iovec still describes exactly one original component.
        self.packed = pack_gate_up and layout.bits_w1 == layout.bits_w3
        self.parts = {}
        self.spans = []
        for name, (rows, cols), dtype, _, size in layout.parts():
            pair = self.packed and name.startswith(("w1.", "w3."))
            dest = name.replace("w3.", "w1.") if pair else name
            stride = 2 * size if pair else size
            self.spans.append((dest, stride, size if dest != name else 0, size))
            if dest == name:
                self.parts[name] = mx.zeros((slots, 2 * rows if pair else rows, cols), dtype=_DT[dtype])
        mx.eval(list(self.parts.values()))
        self.nbytes = {name: n for name, _, _, _, n in layout.parts()}
        self.order = [name for name, *_ in layout.parts()]
        self.mem = {name: memoryview(a).cast("B") for name, a in self.parts.items()}
        self.bf16 = {name: a.view(mx.bfloat16) for name, a in self.parts.items() if a.dtype == mx.uint16}
        mx.eval(list(self.bf16.values()))  # evaluated views share the slab's memory (SSD writes stay visible)
        self.lru: OrderedDict[tuple[str, int], int] = OrderedDict()  # (key, expert) -> slot
        self.free = list(range(slots))
        self.pins: list[set[int]] = [set(), set()]
        self.busy: Counter[int] = Counter()  # nested demand leases, including resident hits

    def iovecs(self, slot: int) -> list[memoryview]:
        return [self.mem[name][slot * stride + off:slot * stride + off + size]
                for name, stride, off, size in self.spans]

    def moe_projections(self):
        if not self.packed:
            return self.proj("w1"), self.proj("w3"), self.proj("w2")
        both = self.parts["w1.q"], self.bf16["w1.s"], self.bf16["w1.b"], self.layout.bits_w1
        return both, None, self.proj("w2")

    def proj(self, w: str):
        """(packed, scales, biases, bits) of projection w1/w3/w2 across all slots."""
        if self.packed and w in ("w1", "w3"):
            both = self.moe_projections()[0]
            start = 0 if w == "w1" else self.layout.inter
            return (*(x[:, start:start + self.layout.inter] for x in both[:3]), both[3])
        bits = {"w1": self.layout.bits_w1, "w3": self.layout.bits_w3, "w2": self.layout.bits_w2}[w]
        return self.parts[f"{w}.q"], self.bf16[f"{w}.s"], self.bf16[f"{w}.b"], bits


class ExpertStore:
    # Let macOS's file cache keep evicted experts (a second-level cache: a "miss" becomes a memory
    # copy). Peer projects measured +22% on a 24 GB M4 with it on and a smaller slab.
    PAGE_CACHE = os.environ.get("DEEPINFER_PAGE_CACHE", "0") == "1"
    IO_SPLIT = int(os.environ.get("DEEPINFER_IO_SPLIT", "1"))  # parallel reads per expert record
    COALESCE_IO = False  # merge contiguous records when the serving path benefits
    GAP_DISCARD_BYTES = int(os.environ.get("DEEPINFER_GAP_DISCARD_BYTES", "0"))  # #13 gap-discard scatter limit
    MAX_COALESCE_RUN = int(os.environ.get("DEEPINFER_MAX_COALESCE_RUN", "4"))
    REMOTE_POLICY = os.environ.get("DEEPINFER_REMOTE_POLICY", "remote_first")  # remote_first | split | static | local_only
    # Replacement among evictable slots. "lru": least recently used. "cycle": expected next use
    # (see _victim) -- decode sweeps the layers in order, so LRU's victim is the layer about to
    # run, and LRU collapses once capacity drops below one sweep (scripts/expert_policies.py).
    # Ablation baselines: "lfu" evicts the lowest decayed use rate (cycle without the distance
    # term); "partition" gives each layer an equal share of its slab, LRU within the share.
    POLICY = os.environ.get("DEEPINFER_CACHE_POLICY", "cycle")
    CYCLE_HALF_LIFE = float(os.environ.get("DEEPINFER_CYCLE_HALF_LIFE", "4"))  # in layer sweeps
    USE_RESERVE = os.environ.get("STORE_RESERVE", "1") == "1"
    LOOP_CUT = os.environ.get("STORE_LOOP_CUT", "1") == "1"
    ADAPTIVE_PREFETCH = os.environ.get("DEEPINFER_ADAPTIVE_PREFETCH", "0") == "1"

    def __init__(self, root: Path, budget_bytes: int, threads: int = 8, max_request: int = 6, *, pack_gate_up=False):
        if threads < 1 or self.IO_SPLIT < 1:
            raise ValueError("I/O thread and split counts must be positive")
        root = Path(root)
        document = json.loads((root / "layout.json").read_text())
        meta = document["experts"]
        self.layouts = {
            k: F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v.get("dim", F.DIM), v.get("inter", F.INTER))
            for k, v in meta.items()
        }
        self.paths = {k: root / "experts" / f"{k}.bin" for k in self.layouts}
        self.fds: dict[str, int] = {}
        self._fd_lock = threading.Lock()
        self.budget = budget_bytes
        self._max_request = max_request
        self.pack_gate_up = pack_gate_up
        self._needed: set = set()  # reserved by the running/next layer, not yet used (see reserve)
        self._anchors: dict[str, set[tuple[str, int]]] = {}  # per-layer loop-cut hot anchors
        self._anchor_keys: set[tuple[str, int]] = set()
        self._shield: set[tuple[str, int]] = set()  # Shadow-Cohort next-wave eviction shield
        self.remote_client = None
        self._own_remote = False
        self._layers_per_slab: dict[int, int] = {}
        self.plan = plan_cache(self.layouts, budget_bytes, max_request)
        self.slabs: dict[str, Slab] = {}
        for lay, plan in self.plan.items():
            slab = Slab(lay, plan.slots, plan.request_limit, pack_gate_up=self.pack_gate_up)
            matched = [k for k, layout in self.layouts.items() if layout == lay]
            self.slabs.update({k: slab for k in matched})
            self._layers_per_slab[id(slab)] = len(matched)
        self.used = sum(p.reserved_bytes for p in self.plan.values())
        self.array_bytes = sum(p.array_bytes for p in self.plan.values())
        self.inflight: dict[tuple[str, int], Future] = {}
        self.lock = threading.RLock()
        self.io_threads = threads
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix="expert-io")
        self.spec_pool = ThreadPoolExecutor(1, thread_name_prefix="expert-spec")
        self._pad = threading.local()
        # stats["bytes"] tracks total scheduled fill bytes (ssd_bytes + remote_bytes);
        # stats["ssd_bytes"] tracks actual local SSD preadv bytes only.
        self.stats = {"hits": 0, "misses": 0, "prefetch_hits": 0, "bytes": 0, "spec_bytes": 0,
                      "spec_skipped": 0, "spec_used_bytes": 0, "spec_wasted_bytes": 0,
                      "far_bytes": 0, "io_requests": 0, "wait_s": 0.0,
                      "ssd_bytes": 0, "ssd_gap_bytes": 0, "ssd_total_read_bytes": 0,
                      "remote_bytes": 0, "remote_hits": 0,
                      "remote_fallbacks": 0, "shield_hits": 0,
                      "split_local_count": 0, "split_remote_count": 0,
                      "split_overlap_events": 0, "split_activation_yields": 0,
                      "remote_abort_recoveries": 0,
                      "lifecycle_forecast": 0, "lifecycle_queued": 0, "lifecycle_done": 0,
                      "lifecycle_first_use": 0, "lifecycle_evict": 0,
                      "lifecycle_upgraded": 0, "lifecycle_deduped": 0,
                      "demand_absorbed_bytes": 0, "prefetch_throttled": 0,
                      "prefetch_queue_wait_s": 0.0}
        # #09 parallel local NVMe + remote RAM split scheduler state
        self._remote_policy = self.REMOTE_POLICY
        self._static_remote_ratio = 0.58
        self._remote_pool: ThreadPoolExecutor | None = None
        self._remote_threads = max(1, min(4, threads))
        self._remote_max_queue = max(2, self._remote_threads * 2)
        self._local_backlog_bytes = 0
        self._remote_backlog_bytes = 0
        self._local_inflight_count = 0
        self._remote_inflight_count = 0
        self._local_bw_bps: float = 2.5e9
        self._local_fixed_s: float = 8e-5
        self._local_io_samples: deque[tuple[int, float]] = deque(maxlen=64)
        self._layer_read_s: dict[str, deque[float]] = {}
        self._auto_gap_discard = False
        self._prefetched: set[tuple[str, int]] = set()
        # #04 prefetch lifecycle tracking: forecast -> queued -> done -> first_use -> evict
        self._lifecycle: dict[tuple[str, int], dict] = {}
        self._inflight_priority: dict[tuple[str, int], str] = {}
        self._queue_waits: deque[float] = deque(maxlen=64)
        self._layer_lead_times: dict[str, deque[float]] = {}
        self._adaptive_prefetch = self.ADAPTIVE_PREFETCH
        self._prefetch_throttled = False
        self._inflight_byte_cap = max(64 << 20, min(budget_bytes // 2, 256 << 20))
        self._inflight_low_ratio = 0.6
        self._queue_high_water_s = 0.008
        self._queue_low_water_s = 0.004
        self._min_lookahead_depth = 0
        self._max_lookahead_depth = 4
        self._closed = False
        if self.POLICY not in ("lru", "cycle", "lfu", "partition", "cost"):
            raise ValueError(f"unknown cache policy {self.POLICY!r}")
        # sweep order: main layers L00..Lnn, then any draft layers
        keys = sorted(self.layouts, key=lambda k: (not k.startswith("L"), k))
        self._pos = {k: i for i, k in enumerate(keys)}
        self._sweep, self._at = 0, -1  # sweep counter, position of the last demand
        self._rate: dict[tuple[str, int], tuple[float, int]] = {}  # decayed use rate, its sweep
        self._lam = 0.5 ** (1 / self.CYCLE_HALF_LIFE)
        self._p0 = max_request / document.get("n_experts", 384)
        # Per-sweep exact term cache (Issue #12 comment #14): caches n * (1 - p) / p for the
        # current `_sweep` and per-layer cycle distances for the current `_at`, invalidated on
        # `_touch`, `commit_routes`, `clear_cache`, `replan_for_keys`, or sweep/pos/lam changes.
        self._cycle_term: dict[tuple[str, int], float] = {}
        self._cycle_sweep: int = -1
        self._cycle_n: int = -1
        self._cycle_lam: float = self._lam
        self._cycle_p0: float = self._p0
        self._cycle_default_term: float = 0.0
        self._layer_dist: dict[str, int] = {}
        self._layer_dist_at: int | None = None
        self._layer_dist_n: int = -1

    # -- IO

    def _fd(self, key: str) -> int:
        with self._fd_lock:
            fd = self.fds.get(key)
            if fd is None:
                fd = os.open(self.paths[key], os.O_RDONLY)
                try:
                    if not self.PAGE_CACHE:
                        fcntl.fcntl(fd, F_NOCACHE, 1)
                except BaseException:
                    os.close(fd)
                    raise
                self.fds[key] = fd
            return fd

    def _read(self, key: str, e: int, slot: int) -> None:
        """IO thread: one preadv of the whole page-aligned record, scattered into the slab."""
        self._read_records(key, [(e, slot)])

    def attach_remote(self, client, *, own: bool = False, remote_threads: int | None = None) -> None:
        """Attach an L2 `RemoteExpertClient` peer-RAM donor pool (or `None` to detach)."""
        old_pool = None
        with self.lock:
            self.remote_client = client
            self._own_remote = own
            if remote_threads is not None and remote_threads >= 1:
                self._remote_threads = int(remote_threads)
                self._remote_max_queue = max(2, self._remote_threads * 2)
            if client is not None and self._remote_pool is None:
                self._remote_pool = ThreadPoolExecutor(
                    self._remote_threads, thread_name_prefix="expert-remote-io"
                )
            elif client is None and self._remote_pool is not None:
                old_pool = self._remote_pool
                self._remote_pool = None
        if old_pool is not None:
            old_pool.shutdown(wait=True)

    def set_remote_policy(self, policy: str, *, static_remote_ratio: float = 0.58) -> None:
        """Select #09 split scheduling policy: `remote_first` | `split` | `static` | `local_only`."""
        if policy not in ("remote_first", "split", "static", "local_only"):
            raise ValueError(f"unknown remote policy {policy!r}")
        if not (0.0 <= static_remote_ratio <= 1.0):
            raise ValueError("static_remote_ratio must be in [0, 1]")
        with self.lock:
            self._remote_policy = policy
            self._static_remote_ratio = float(static_remote_ratio)

    def set_coalesce_policy(
        self,
        *,
        enabled: bool | None = None,
        gap_discard_bytes: int | None = None,
        max_run: int | None = None,
        auto_gap: bool | None = None,
    ) -> None:
        """Configure #13 read coalescing and separate-buffer gap-discard scatter."""
        if enabled is not None:
            self.COALESCE_IO = bool(enabled)
        if gap_discard_bytes is not None:
            if gap_discard_bytes < 0:
                raise ValueError("gap_discard_bytes must be nonnegative")
            self.GAP_DISCARD_BYTES = int(gap_discard_bytes)
        if max_run is not None:
            if max_run < 1:
                raise ValueError("max_run must be >= 1")
            self.MAX_COALESCE_RUN = int(max_run)
        if auto_gap is not None:
            self._auto_gap_discard = bool(auto_gap)

    def _record_local_io_sample(self, total_bytes: int, elapsed_s: float, *, key: str | None = None) -> None:
        if total_bytes <= 0 or elapsed_s <= 0.0:
            return
        with self.lock:
            self._local_io_samples.append((int(total_bytes), float(elapsed_s)))
            if key is not None:
                dq = self._layer_read_s.setdefault(key, deque(maxlen=32))
                dq.append(float(elapsed_s))
            if len(self._local_io_samples) >= 4:
                tot_b = sum(b for b, _ in self._local_io_samples)
                tot_t = sum(t for _, t in self._local_io_samples)
                est_fixed = min(t for _, t in self._local_io_samples) * 0.25
                denom = max(tot_t - est_fixed * len(self._local_io_samples), tot_t * 0.2, 1e-9)
                self._local_bw_bps = max(1e6, tot_b / denom)
                self._local_fixed_s = max(0.0, min(0.05, est_fixed))
            else:
                self._local_bw_bps = max(1e6, 0.7 * self._local_bw_bps + 0.3 * (total_bytes / elapsed_s))

    def syscall_gap_bytes(self) -> int:
        """Estimated gap bytes equivalent to one extra local `preadv` syscall (#13)."""
        with self.lock:
            return int(self._local_bw_bps * self._local_fixed_s)

    def _effective_gap_limit_locked(self) -> int:
        if self._auto_gap_discard:
            return max(self.GAP_DISCARD_BYTES, int(self._local_bw_bps * self._local_fixed_s))
        return self.GAP_DISCARD_BYTES

    def _estimate_finish_s_locked(self, target: str, nbytes: int) -> float:
        if target == "local":
            return (self._local_backlog_bytes + nbytes) / max(1e6, self._local_bw_bps) + self._local_fixed_s
        rc = self.remote_client
        if rc is None:
            return float("inf")
        if hasattr(rc, "estimate_bw_and_fixed"):
            rbw, rfix = rc.estimate_bw_and_fixed()
        else:
            rbw, rfix = 2.0e9, 1.5e-4
        return (self._remote_backlog_bytes + nbytes) / max(1e6, rbw) + rfix

    def _read_single_remote_or_fallback(self, key: str, e: int, slot: int) -> None:
        """Fetch one exclusive slot from remote RAM; on any partial/failed read, abort
        the remote writer completely and overwrite the full slot from local SSD (#09)."""
        slab, lay = self.slabs[key], self.layouts[key]
        rc = self.remote_client
        if rc is not None:
            cancel_ev = threading.Event()
            try:
                try:
                    ok = rc.fetch_into(key, e, slab.iovecs(slot), lay.nbytes, cancel_event=cancel_ev)
                except TypeError:
                    # Compatibility with duck-typed test doubles lacking cancel_event kwarg.
                    ok = rc.fetch_into(key, e, slab.iovecs(slot), lay.nbytes)
            except BaseException:
                cancel_ev.set()
                ok = False
            if ok:
                with self.lock:
                    self.stats["remote_hits"] += 1
                    self.stats["remote_bytes"] += lay.nbytes
                return
            cancel_ev.set()
            with self.lock:
                self.stats["remote_fallbacks"] += 1
                self.stats["remote_abort_recoveries"] += 1
        # Complete overwrite from local SSD guarantees zero torn/partial publishes.
        self._read_local_run(key, slab, lay, [(e, slot)])

    def set_wave_shield(self, routes_by_key: dict | None, *, max_shield_frac: float = 0.5) -> None:
        """Protect upcoming partner-wave experts from eviction when spare slots exist
        (Shadow-Cohort: cross-wave reuse at 100% pipeline occupancy without deadlock).
        Caps shielded entries per slab at `floor(slab.slots * max_shield_frac)` using
        resident-first round-robin selection across layers so budget is not wasted on
        already-evicted entries and no single layer starves the rest."""
        with self.lock:
            if not routes_by_key or max_shield_frac <= 0.0:
                self._shield.clear()
                return
            per_slab_rem: dict[int, int] = {}
            res_queues: list[tuple[int, str, list[int]]] = []
            non_queues: list[tuple[int, str, list[int]]] = []
            for k, ids in routes_by_key.items():
                slab = self.slabs.get(k)
                if slab is None or ids is None:
                    continue
                sid = id(slab)
                if sid not in per_slab_rem:
                    per_slab_rem[sid] = max(0, int(slab.slots * max_shield_frac))
                dedup = list(dict.fromkeys(int(e) for e in ids))
                resident = [e for e in dedup if (k, e) in slab.lru]
                non_res = [e for e in dedup if (k, e) not in slab.lru]
                if resident:
                    res_queues.append((sid, k, resident))
                if non_res:
                    non_queues.append((sid, k, non_res))
            new_shield: set[tuple[str, int]] = set()
            for queues in (res_queues, non_queues):
                idx = 0
                while queues:
                    next_queues = []
                    for sid, k, lst in queues:
                        if idx < len(lst) and per_slab_rem[sid] > 0:
                            pair = (k, lst[idx])
                            if pair not in new_shield:
                                new_shield.add(pair)
                                per_slab_rem[sid] -= 1
                            if idx + 1 < len(lst) and per_slab_rem[sid] > 0:
                                next_queues.append((sid, k, lst))
                    queues = next_queues
                    idx += 1
            self._shield = new_shield

    def _read_records(self, key: str, records) -> None:
        """Scatter one contiguous on-disk run into its separate physical slots, consulting
        the L2 remote RAM pool first when attached."""
        slab, lay = self.slabs[key], self.layouts[key]
        rc = self.remote_client
        if rc is not None:
            local_pending = []
            for e, slot in records:
                if rc.contains(key, e):
                    if rc.fetch_into(key, e, slab.iovecs(slot), lay.nbytes):
                        with self.lock:
                            self.stats["remote_hits"] += 1
                            self.stats["remote_bytes"] += lay.nbytes
                        continue
                    with self.lock:
                        self.stats["remote_fallbacks"] += 1
                local_pending.append((e, slot))
            if not local_pending:
                return
            local_pending.sort(key=lambda pair: pair[0])
            run = [local_pending[0]]
            for pair in local_pending[1:]:
                if pair[0] == run[-1][0] + 1:
                    run.append(pair)
                else:
                    self._read_local_run(key, slab, lay, run)
                    run = [pair]
            self._read_local_run(key, slab, lay, run)
            return
        self._read_local_run(key, slab, lay, records)

    def _read_local_run(self, key: str, slab: Slab, lay: F.ExpertLayout, records) -> None:
        """Scatter sorted records (contiguous or gap-discard #13) into exclusive slab slots."""
        if not records:
            return
        t0 = time.perf_counter()
        pad = lay.stride - lay.nbytes
        sorted_recs = sorted(records, key=lambda pair: pair[0]) if len(records) > 1 else list(records)
        bufs: list[memoryview] = []
        gap_bytes = 0
        total_span_bytes = 0
        prev_e = sorted_recs[0][0]
        # Compute required scratch buffer size (trailing pad + inter-record discarded gaps).
        max_gap = 0
        for e, _ in sorted_recs[1:]:
            if e > prev_e + 1:
                max_gap += (e - prev_e - 1) * lay.stride
            prev_e = e
        pad_total = pad * len(sorted_recs)
        if pad_total > 0 and (getattr(self._pad, "buf", None) is None or len(self._pad.buf) < pad_total):
            self._pad.buf = bytearray(max(pad_total, 1))
        if max_gap > 0 and (getattr(self._pad, "gap", None) is None or len(self._pad.gap) < max_gap):
            self._pad.gap = bytearray(max(max_gap, 1))

        gap_pos = 0
        for j, (e, slot) in enumerate(sorted_recs):
            if j > 0:
                prev_e = sorted_recs[j - 1][0]
                if e > prev_e + 1:
                    g = (e - prev_e - 1) * lay.stride
                    # Separate discard buffer guarantees slab slots never receive gap bytes.
                    bufs.append(memoryview(self._pad.gap)[gap_pos : gap_pos + g])
                    gap_pos += g
                    gap_bytes += g
                    total_span_bytes += g
            bufs.extend(slab.iovecs(slot))
            total_span_bytes += lay.nbytes
            if pad:
                bufs.append(memoryview(self._pad.buf)[j * pad : (j + 1) * pad])
                total_span_bytes += pad
        off, want = sorted_recs[0][0] * lay.stride, total_span_bytes
        while want:
            n = os.preadv(self._fd(key), bufs, off)
            if n <= 0:
                raise IOError(f"read failed on {key} expert {sorted_recs[0][0]} at {off}")
            off, want = off + n, want - n
            while bufs and n >= len(bufs[0]):  # short read: drop what was filled, continue
                n -= len(bufs[0])
                bufs.pop(0)
            if bufs and n:
                bufs[0] = bufs[0][n:]
        elapsed = time.perf_counter() - t0
        self._record_local_io_sample(total_span_bytes, elapsed, key=key)
        with self.lock:
            self.stats["ssd_bytes"] += len(sorted_recs) * lay.nbytes
            self.stats["ssd_gap_bytes"] += gap_bytes
            self.stats["ssd_total_read_bytes"] += total_span_bytes

    def _read_part(self, key: str, e: int, slot: int, i: int, n: int) -> None:
        """Bytes [i/n, (i+1)/n) of a record (16 KB-aligned cut points), into the right iovecs."""
        t0 = time.perf_counter()
        slab, lay = self.slabs[key], self.layouts[key]
        stride = lay.stride
        a = (stride * i // n) // F.ALIGN * F.ALIGN
        b = stride if i == n - 1 else (stride * (i + 1) // n) // F.ALIGN * F.ALIGN
        if b <= a:
            return
        if getattr(self._pad, "buf", None) is None or len(self._pad.buf) < stride - lay.nbytes:
            self._pad.buf = bytearray(max(stride - lay.nbytes, 1))
        bufs = slab.iovecs(slot) + ([memoryview(self._pad.buf)[: stride - lay.nbytes]] if stride > lay.nbytes else [])
        sel, pos = [], 0  # the iovec slices covering [a, b)
        for v in bufs:
            lo, hi = max(a, pos), min(b, pos + len(v))
            if lo < hi:
                sel.append(v[lo - pos : hi - pos])
            pos += len(v)
        off, want = e * stride + a, b - a
        span = want
        while want:
            got = os.preadv(self._fd(key), sel, off)
            if got <= 0:
                raise IOError(f"read failed on {key} expert {e}")
            off, want = off + got, want - got
            while sel and got >= len(sel[0]):
                got -= len(sel[0])
                sel.pop(0)
            if sel and got:
                sel[0] = sel[0][got:]
        elapsed = time.perf_counter() - t0
        self._record_local_io_sample(span, elapsed, key=key)
        logical = max(0, min(b, lay.nbytes) - a)
        if logical:
            with self.lock:
                self.stats["ssd_bytes"] += logical
                self.stats["ssd_total_read_bytes"] += span

    # -- slots

    def _evictable(self, slab: Slab, protect: set[int] = frozenset()):
        """Return eligible (expert, slot) pairs in LRU order under the store lock."""
        pinned = slab.pins[0].union(slab.pins[1], slab.busy, protect)
        lru, inflight = slab.lru, self.inflight
        if len(inflight) * 2 > len(lru):
            # The future table spans all slabs. Don't scan a dense queue for a small slab.
            get = inflight.get
            return [item for item in lru.items() if item[1] not in pinned
                    and ((fut := get(item[0])) is None or fut.done())]
        # Typically only a handful of slots still have writers. Pin those once
        # instead of looking up the (layer, expert) tuple on every LRU entry.
        for k, fut in inflight.items():
            slot = lru.get(k)
            if slot is not None and slot not in pinned and not fut.done():
                pinned.add(slot)
        return [item for item in lru.items() if item[1] not in pinned]

    def _take_slots(self, slab: Slab, count: int, optional: bool, protect: set[int], key: str):
        """Yield slots under the store lock. The caller protects each slot before resuming.

        Within one request, rates and layer distance are fixed. Rank each eligible
        tier once; only partition quotas depend on earlier replacements. Readers
        finishing during selection can add candidates, never invalidate a choice.
        """
        while count:
            limit = count
            free = len(slab.free)
            if optional and free < 3 * slab.request_limit + limit:
                # Every new read may stay in flight. Leave two pin windows and
                # one demand window even at cold start. Recheck at the boundary.
                capacity = slab.slots - 3 * slab.request_limit
                # The global table bounds the pending writers on this slab.
                # Count them exactly only if they could reduce admission.
                if len(self.inflight) + limit > capacity:
                    pending = sum(not f.done() for k, f in self.inflight.items()
                                  if k in slab.lru and slab.lru[k] not in slab.busy)
                    limit = min(limit, capacity - pending)
                    if limit <= 0:
                        return
            # With enough free space, neither admission nor replacement
            # needs a walk over the existing records.
            if not free or (optional and free < slab.request_limit + limit):
                candidates = self._evictable(slab, protect)
                if optional:
                    limit = min(limit, free + len(candidates) - slab.request_limit)
                    if limit <= 0:
                        return
            if free:
                for _ in range(min(limit, free)):
                    count -= 1
                    yield slab.free.pop()
                continue
            if self._needed or self._anchors or self._shield:
                needed, shield = self._needed, self._shield
                if self._anchors:
                    anchors = self._anchor_keys
                    spare = [c for c in candidates if c[0] not in anchors
                             and c[0] not in needed and c[0] not in shield]
                else:
                    anchors = ()
                    spare = [c for c in candidates if c[0] not in needed and c[0] not in shield]
                if optional:
                    # Optional prefetches must never evict needed, anchored, or shielded entries.
                    if not spare:
                        return
                    candidates = spare
                else:
                    if len(spare) < limit and self._shield:
                        shielded = [c for c in candidates if c[0] not in self._needed
                                    and c[0] not in anchors
                                    and c[0] in self._shield]
                        spare = spare + shielded
                    if not spare and self._needed:
                        spare = [c for c in candidates if c[0] not in self._needed]
                    candidates = spare or candidates
            if not candidates:
                raise MemoryError("expert cache too small for one layer's experts; raise --cache-gb")

            if self.POLICY == "lru":
                victims = candidates[:limit]
            elif self.POLICY == "lfu":
                victims = heapq.nsmallest(limit, candidates, key=lambda it: self._p(it[0]))
            elif self.POLICY == "partition":
                victims = [self._victim_partition(slab, candidates, key)]
            elif self.POLICY == "cost":
                victims = self._cost_victims(candidates, limit)
            else:
                victims = self._cycle_victims(candidates, limit)
            for k, slot in victims:
                self.inflight.pop(k, None)
                self._inflight_priority.pop(k, None)
                del slab.lru[k]
                if k in self._prefetched:
                    self.stats["spec_wasted_bytes"] += self.layouts[k[0]].nbytes
                    self._prefetched.discard(k)
                    self._mark_lifecycle_evict_locked(k)
                else:
                    lc = self._lifecycle.pop(k, None)
                    if lc is not None and lc["state"] != "first_use":
                        self.stats["lifecycle_evict"] += 1
                count -= 1
                yield slot

    def _p_at(self, k, sweep) -> float:
        r, t = self._rate.get(k, (self._p0, sweep))
        p = r * self._lam ** (sweep - t)
        return max(p, 1e-4)  # an unused guess keeps the prior: it is evicted before any used expert

    def _p(self, k) -> float:
        return self._p_at(k, self._sweep)

    def set_cache_policy(self, policy: str) -> None:
        """Select cache replacement policy: `lru` | `cycle` | `lfu` | `partition` | `cost` (#23)."""
        if policy not in ("lru", "cycle", "lfu", "partition", "cost"):
            raise ValueError(f"unknown cache policy {policy!r}")
        with self.lock:
            self.POLICY = policy

    def _layer_read_ms_locked(self, key: str) -> float:
        dq = self._layer_read_s.get(key)
        if dq:
            return (sum(dq) / len(dq)) * 1e3
        lay = self.layouts[key]
        return (lay.nbytes / max(1e6, self._local_bw_bps) + self._local_fixed_s) * 1e3

    def _remote_congested_locked(self) -> bool:
        rc = self.remote_client
        if rc is None:
            return False
        if getattr(rc, "_degraded", False):
            return True
        if getattr(rc, "_activation_priority", False):
            return True
        return self._remote_inflight_count >= self._remote_max_queue

    def _wait_saved_per_gib_locked(self, k: tuple[str, int]) -> float:
        """#23 estimated wait time saved (ms/GiB) by keeping expert `k` resident."""
        n = len(self._pos)
        key, e = k
        p = self._p(k)
        dist = (self._pos[key] - self._at) % n or n
        enu = dist + n * (1.0 - p) / p
        read_ms = self._layer_read_ms_locked(key)
        # Remote directory coverage lowers replacement cost when healthy & uncongested;
        # under congestion, raise replaceability cost so peers don't evict the same hot expert.
        rc = self.remote_client
        if rc is not None and rc.contains(key, e):
            remote_factor = 0.90 if self._remote_congested_locked() else 0.35
        else:
            remote_factor = 1.0
        # Prefetch timeliness: if observed lead time covers read latency, wait saved is partly hidden.
        lead_dq = self._layer_lead_times.get(key)
        if lead_dq:
            avg_lead_ms = (sum(lead_dq) / len(lead_dq)) * 1e3
            timeliness_factor = max(0.5, 1.0 - 0.5 * min(1.0, avg_lead_ms / max(read_ms, 1e-3)))
        else:
            timeliness_factor = 1.0
        slot_gib = max(self.layouts[key].stride / (1 << 30), 1e-9)
        return (read_ms * remote_factor * timeliness_factor) / (enu * slot_gib)

    def eviction_cost_breakdown(self, key: str, e: int) -> dict:
        """Inspect #23 wait-time-saving components for `(key, e)`."""
        with self.lock:
            k = (key, int(e))
            n = len(self._pos)
            p = self._p(k)
            dist = (self._pos[key] - self._at) % n or n
            enu = dist + n * (1.0 - p) / p
            read_ms = self._layer_read_ms_locked(key)
            rc = self.remote_client
            in_remote = bool(rc is not None and rc.contains(key, int(e)))
            congested = self._remote_congested_locked()
            remote_factor = (0.90 if congested else 0.35) if in_remote else 1.0
            lead_dq = self._layer_lead_times.get(key)
            avg_lead_ms = (sum(lead_dq) / len(lead_dq)) * 1e3 if lead_dq else 0.0
            timeliness_factor = (
                max(0.5, 1.0 - 0.5 * min(1.0, avg_lead_ms / max(read_ms, 1e-3))) if lead_dq else 1.0
            )
            slot_gib = max(self.layouts[key].stride / (1 << 30), 1e-9)
            score = (read_ms * remote_factor * timeliness_factor) / (enu * slot_gib)
            return {
                "key": key,
                "expert": int(e),
                "enu": enu,
                "p": p,
                "read_ms": read_ms,
                "in_remote": in_remote,
                "remote_congested": congested,
                "remote_factor": remote_factor,
                "avg_lead_ms": avg_lead_ms,
                "timeliness_factor": timeliness_factor,
                "slot_bytes": self.layouts[key].stride,
                "wait_saved_ms_per_gib": score,
            }

    def invalidate_victim_cache(self) -> None:
        """Invalidate cached per-sweep cycle terms and layer distances."""
        self._cycle_term.clear()
        self._cycle_sweep = -1
        self._layer_dist.clear()
        self._layer_dist_at = None

    def _sync_victim_caches_locked(self):
        """Ensure per-sweep `n * (1 - p) / p` cache and per-layer distance map match current state."""
        n = len(self._pos)
        sweep = self._sweep
        lam = self._lam
        p0 = self._p0
        if (
            self._cycle_sweep != sweep
            or self._cycle_n != n
            or self._cycle_lam != lam
            or self._cycle_p0 != p0
        ):
            self._cycle_term.clear()
            self._cycle_sweep = sweep
            self._cycle_n = n
            self._cycle_lam = lam
            self._cycle_p0 = p0
            p0_clamped = p0 if p0 > 1e-4 else 1e-4
            self._cycle_default_term = n * (1.0 - p0_clamped) / p0_clamped
        at = self._at
        if self._layer_dist_at != at or self._layer_dist_n != n:
            self._layer_dist = {k: ((pos - at) % n or n) for k, pos in self._pos.items()}
            self._layer_dist_at = at
            self._layer_dist_n = n
        return n, sweep, lam, self._cycle_default_term, self._cycle_term, self._layer_dist

    def _cost_victims(self, candidates, limit):
        """Evict candidates saving the fewest ms of wait per GiB of slot footprint (#23).
        Reuses the per-sweep `enu` cache and hoists per-layer factors out of the scan."""
        if not candidates or limit <= 0:
            return []
        n, sweep, lam, default_term, term_cache, dist_map = self._sync_victim_caches_locked()
        rate_get = self._rate.get
        term_get = term_cache.get
        rc = self.remote_client
        rc_contains = rc.contains if rc is not None else None
        congested = self._remote_congested_locked() if rc is not None else False
        remote_hit_factor = 0.90 if congested else 0.35

        layer_meta: dict[str, tuple[int, float, float, float]] = {}
        for item in candidates:
            lk = item[0][0]
            if lk not in layer_meta:
                read_ms = self._layer_read_ms_locked(lk)
                lead_dq = self._layer_lead_times.get(lk)
                if lead_dq:
                    avg_lead_ms = (sum(lead_dq) / len(lead_dq)) * 1e3
                    timeliness = max(0.5, 1.0 - 0.5 * min(1.0, avg_lead_ms / max(read_ms, 1e-3)))
                else:
                    timeliness = 1.0
                slot_gib = max(self.layouts[lk].stride / (1 << 30), 1e-9)
                layer_meta[lk] = (dist_map[lk], read_ms, timeliness, slot_gib)

        def score_item(item):
            k = item[0]
            lk, e = k
            term = term_get(k)
            if term is None:
                entry = rate_get(k)
                if entry is None:
                    term = default_term
                else:
                    r, t = entry
                    p = r * lam ** (sweep - t)
                    if p < 1e-4:
                        p = 1e-4
                    term = n * (1.0 - p) / p
                    term_cache[k] = term
            dist, read_ms, timeliness, slot_gib = layer_meta[lk]
            rf = remote_hit_factor if (rc_contains is not None and rc_contains(lk, e)) else 1.0
            return (read_ms * rf * timeliness) / ((dist + term) * slot_gib)

        if limit == 1:
            best_item = candidates[0]
            best_score = score_item(best_item)
            for item in candidates[1:]:
                s = score_item(item)
                if s < best_score:
                    best_score = s
                    best_item = item
            return [best_item]
        return heapq.nsmallest(limit, candidates, key=score_item)

    def _cycle_victims(self, candidates, limit):
        """The candidate with the largest expected next use, in layers: its layer comes round in
        `dist` layers and then routes to it with probability p (a decayed use rate), so
        E = dist + n (1 - p) / p.

        Reuses per-sweep probability terms and per-layer distances while preserving exact
        floating-point scores and oldest-first tie-breaking (Issue #12 comment #14)."""
        if not candidates or limit <= 0:
            return []
        n, sweep, lam, default_term, term_cache, dist_map = self._sync_victim_caches_locked()
        rate_get = self._rate.get
        term_get = term_cache.get

        if limit == 1:
            best_item = candidates[0]
            bk = best_item[0]
            bt = term_get(bk)
            if bt is None:
                entry = rate_get(bk)
                if entry is None:
                    bt = default_term
                else:
                    r, t = entry
                    p = r * lam ** (sweep - t)
                    if p < 1e-4:
                        p = 1e-4
                    bt = n * (1.0 - p) / p
                    term_cache[bk] = bt
            best_score = dist_map[bk[0]] + bt
            for item in candidates[1:]:
                k = item[0]
                term = term_get(k)
                if term is None:
                    entry = rate_get(k)
                    if entry is None:
                        term = default_term
                    else:
                        r, t = entry
                        p = r * lam ** (sweep - t)
                        if p < 1e-4:
                            p = 1e-4
                        term = n * (1.0 - p) / p
                        term_cache[k] = term
                score = dist_map[k[0]] + term
                if score > best_score:
                    best_score = score
                    best_item = item
            return [best_item]

        # Score and select in one pass. Earlier candidates win equal scores,
        # so use decreasing tie breakers and replace only above the cutoff.
        best = []
        cutoff = float("-inf")
        order = 0
        replace = heapq.heapreplace
        for item in candidates:
            k = item[0]
            term = term_get(k)
            if term is None:
                entry = rate_get(k)
                if entry is None:
                    term = default_term
                else:
                    r, t = entry
                    p = r * lam ** (sweep - t)
                    if p < 1e-4:
                        p = 1e-4
                    term = n * (1.0 - p) / p
                    term_cache[k] = term
            score = dist_map[k[0]] + term
            if score > cutoff:
                if len(best) < limit:
                    best.append((score, order, item))
                    if len(best) == limit:
                        heapq.heapify(best)
                        cutoff = best[0][0]
                else:
                    replace(best, (score, order, item))
                    cutoff = best[0][0]
                order -= 1
        best.sort(reverse=True)
        return [item for _, _, item in best]

    def _victim_partition(self, slab: Slab, candidates, key: str | None):
        """Oldest candidate of the incoming layer once it holds its share of the slab, else the
        oldest of any layer over its share, else the oldest overall."""
        quota = max(1, slab.slots // max(1, self._layers_per_slab.get(id(slab), 1)))
        held = Counter(k[0] for k in slab.lru)
        if key is not None and held[key] >= quota:
            own = [c for c in candidates if c[0][0] == key]
            if own:
                return own[0]
        over = [c for c in candidates if held[c[0][0]] > quota]
        return (over or candidates)[0]

    def _advance(self, key: str) -> None:
        pos = self._pos[key]
        if pos < self._at:
            self._sweep += 1
        self._at = pos

    def _touch(self, key: str, ids) -> None:
        """Advance the sweep clock and the use rates (lock held)."""
        self._advance(key)
        lam = self._lam
        one_minus_lam = 1.0 - lam
        sweep = self._sweep
        rate = self._rate
        term_pop = self._cycle_term.pop
        for e in ids:
            k = (key, e)
            rate[k] = (self._p(k) * lam + one_minus_lam, sweep)
            term_pop(k, None)

    def commit_routes(self, routes, count):
        """Record logical accepted inputs after a jointly verified block.

        Physical leases already advanced through the layers once. A block's
        rejected inputs consumed I/O, but its reuse estimates follow the
        accepted sequence rather than the tentative union.
        """
        with self.lock:
            base = self._sweep
            for j in range(count):
                t = base + j
                for key, rows in routes.items():
                    for e in rows[j]:
                        k = (key, int(e))
                        self._rate[k] = (self._p_at(k, t) * self._lam + (1 - self._lam), t)
            self._sweep = base + count - 1
            self._cycle_term.clear()
            self._cycle_sweep = -1

    def release_completed(self):
        """Release lazy compute pins after the caller has evaluated the target output."""
        with self.lock:
            for slab in set(self.slabs.values()):
                slab.pins = [set(), set()]

    def reserve(self, key: str, ids) -> None:
        """Declare the experts the running layer is about to use (a many-row step knows them all
        from the router). Until each is used it is not evicted in favour of anything else: under
        the cycle policy an expert read ahead for this layer otherwise looks a whole cycle away
        and is the first to go, to be read again a moment later. Replaces the last reservation."""
        if not self.USE_RESERVE:
            return
        with self.lock:
            self._needed = {(key, int(e)) for e in ids}

    def reserve_add(self, key: str, ids) -> None:
        """Union upcoming-layer read-ahead targets into the active reservation without dropping
        any unconsumed experts of the currently finishing layer."""
        if not self.USE_RESERVE:
            return
        with self.lock:
            self._needed.update((key, int(e)) for e in ids)

    def anchor_cap(self, key: str) -> int:
        """Per-layer loop-cut anchor budget leaving a 5-group streaming ring untouched
        (safeguards demand and recent `async_eval` pin windows even at minimum budget)."""
        if not self.LOOP_CUT or self.POLICY not in ("cycle", "cost"):
            return 0
        slab = self.slabs[key]
        n_lay = max(1, self._layers_per_slab.get(id(slab), 1))
        return max(0, (slab.slots - 5 * slab.request_limit) // n_lay)

    def _replace_anchors_locked(self, key: str, target: set[tuple[str, int]]) -> None:
        """Keep layer-specific rankings and a single membership index in sync."""
        previous = self._anchors.get(key)
        if previous == target:
            self._anchors[key] = target  # Keep the ranking set's own iteration order.
            return
        if not self._anchors:  # Also supports the CPU replay's constructor-free store.
            self._anchor_keys = set()
        if previous:
            # Each pair includes its layer, so layer sets cannot overlap.
            self._anchor_keys.difference_update(previous)
        self._anchor_keys.update(target)
        self._anchors[key] = target

    def update_anchors(self, key: str, ids_ranked) -> None:
        """Anchor the top `anchor_cap(key)` hottest experts of `key` against multi-wave sweep eviction."""
        cap = self.anchor_cap(key)
        if cap <= 0:
            return
        with self.lock:
            self._replace_anchors_locked(key, {(key, int(e)) for e in ids_ranked[:cap]})

    def update_anchors_hysteresis(self, key: str, ids_ranked, *, max_delta: int = 1) -> int:
        """Adjust at most `max_delta` anchors per call to prevent thrashing (#23).
        Returns the number of anchors replaced."""
        cap = self.anchor_cap(key)
        if cap <= 0 or max_delta <= 0:
            return 0
        with self.lock:
            target = {(key, int(e)) for e in ids_ranked[:cap]}
            current = set(self._anchors.get(key, ()))
            if not current:
                self._replace_anchors_locked(key, target)
                return len(target)
            add_candidates = [(key, int(e)) for e in ids_ranked[:cap] if (key, int(e)) not in current]
            drop_candidates = list(current - target)
            swaps = 0
            while swaps < max_delta and add_candidates and (len(current) < cap or drop_candidates):
                if len(current) >= cap and drop_candidates:
                    victim = min(drop_candidates, key=self._wait_saved_per_gib_locked)
                    drop_candidates.remove(victim)
                    current.discard(victim)
                new_item = add_candidates.pop(0)
                if new_item not in current:
                    current.add(new_item)
                    swaps += 1
            self._replace_anchors_locked(key, current)
            return swaps

    def replan_for_keys(self, keys, max_batch: int = 24) -> None:
        """Reallocate slabs strictly for the layer `keys` owned by this pipeline stage, reclaiming
        dead slabs of released layers and raising multi-row group sizes when budget permits."""
        import gc

        sub = {k: self.layouts[k] for k in keys if k in self.layouts}
        if not sub or set(sub) == set(self.slabs):
            return
        self.clear_cache()
        uniq = set(sub.values())
        max_req = 16 if self.budget >= sum(4 * 16 * lay.stride for lay in uniq) else self._max_request
        new_plan = plan_cache(sub, self.budget, max_req, max_batch=max_batch)
        with self.lock:
            self._needed.clear()
            self._anchors.clear()
            self._anchor_keys = set()
            self._shield.clear()
            self._layers_per_slab.clear()
            self.slabs.clear()
            self.plan = new_plan
            for lay, p in new_plan.items():
                slab = Slab(lay, p.slots, p.request_limit, pack_gate_up=self.pack_gate_up)
                matched = [k for k, layout in sub.items() if layout == lay]
                self.slabs.update({k: slab for k in matched})
                self._layers_per_slab[id(slab)] = len(matched)
            self.used = sum(p.reserved_bytes for p in new_plan.values())
            self.array_bytes = sum(p.array_bytes for p in new_plan.values())
            ordered = sorted(sub, key=lambda k: (not k.startswith("L"), k))
            self._pos = {k: i for i, k in enumerate(ordered)}
            self._sweep, self._at = 0, -1
            self.invalidate_victim_cache()
        gc.collect()
        mx.clear_cache()

    # -- #04 prefetch lifecycle, dynamic lookahead depth & inflight byte cap

    def set_adaptive_prefetch(
        self,
        enabled: bool = True,
        *,
        max_inflight_bytes: int | None = None,
        low_water_ratio: float = 0.6,
        high_water_wait_s: float = 0.008,
        low_water_wait_s: float = 0.004,
        min_depth: int = 0,
        max_depth: int = 4,
    ) -> None:
        """Configure dynamic lookahead depth and inflight byte cap with hysteresis."""
        if min_depth < 0 or max_depth < min_depth:
            raise ValueError("invalid lookahead depth bounds")
        if not (0.0 < low_water_ratio <= 1.0):
            raise ValueError("low_water_ratio must be in (0, 1]")
        with self.lock:
            self._adaptive_prefetch = bool(enabled)
            if max_inflight_bytes is not None:
                if max_inflight_bytes < 0:
                    raise ValueError("max_inflight_bytes must be nonnegative")
                self._inflight_byte_cap = int(max_inflight_bytes)
            self._inflight_low_ratio = float(low_water_ratio)
            self._queue_high_water_s = float(high_water_wait_s)
            self._queue_low_water_s = float(low_water_wait_s)
            self._min_lookahead_depth = int(min_depth)
            self._max_lookahead_depth = int(max_depth)
            if not enabled:
                self._prefetch_throttled = False

    def record_forecast(self, key: str, ids, *, ahead: int = 1, confidence: float = 1.0) -> None:
        """Record forecasted experts entering the lifecycle before queueing."""
        now = time.perf_counter()
        nbytes = self.layouts[key].nbytes
        with self.lock:
            for e in dict.fromkeys(int(x) for x in ids):
                k = (key, e)
                lc = self._lifecycle.get(k)
                if lc is None or lc["state"] in ("first_use", "evict"):
                    self._lifecycle[k] = {
                        "state": "forecast",
                        "forecast_t": now,
                        "queued_t": None,
                        "done_t": None,
                        "first_use_t": None,
                        "evict_t": None,
                        "bytes": nbytes,
                        "ahead": int(ahead),
                        "confidence": float(confidence),
                        "priority": "optional",
                    }
                    self.stats["lifecycle_forecast"] += 1

    def _mark_lifecycle_queued_locked(self, k: tuple[str, int], *, priority: str) -> None:
        now = time.perf_counter()
        nbytes = self.layouts[k[0]].nbytes
        lc = self._lifecycle.get(k)
        if lc is None:
            lc = {
                "state": "queued",
                "forecast_t": None,
                "queued_t": now,
                "done_t": None,
                "first_use_t": None,
                "evict_t": None,
                "bytes": nbytes,
                "ahead": 0,
                "confidence": 1.0,
                "priority": priority,
            }
            self._lifecycle[k] = lc
        else:
            lc["state"] = "queued"
            lc["queued_t"] = now
            lc["priority"] = priority
        self.stats["lifecycle_queued"] += 1

    def _mark_lifecycle_done_locked(self, k: tuple[str, int], queued_t: float) -> None:
        now = time.perf_counter()
        wait_s = max(0.0, now - queued_t)
        self._queue_waits.append(wait_s)
        self.stats["prefetch_queue_wait_s"] += wait_s
        lc = self._lifecycle.get(k)
        if lc is not None and lc["state"] == "queued":
            lc["state"] = "done"
            lc["done_t"] = now
            self.stats["lifecycle_done"] += 1

    def _mark_lifecycle_first_use_locked(self, k: tuple[str, int]) -> None:
        now = time.perf_counter()
        lc = self._lifecycle.pop(k, None)
        if lc is None:
            return
        lc["first_use_t"] = now
        self.stats["lifecycle_first_use"] += 1
        if lc["state"] in ("queued", "done", "forecast"):
            self.stats["demand_absorbed_bytes"] += lc["bytes"]
        done_t = lc.get("done_t")
        if done_t is not None:
            lead = max(0.0, now - done_t)
            dq = self._layer_lead_times.setdefault(k[0], deque(maxlen=16))
            dq.append(lead)

    def _mark_lifecycle_evict_locked(self, k: tuple[str, int]) -> None:
        lc = self._lifecycle.pop(k, None)
        if lc is not None:
            lc["evict_t"] = time.perf_counter()
        self.stats["lifecycle_evict"] += 1

    def _inflight_bytes_locked(self) -> int:
        return sum(self.layouts[k[0]].nbytes for k, f in self.inflight.items() if not f.done())

    def inflight_bytes(self) -> int:
        """Total logical bytes across all currently unfinished inflight expert reads."""
        with self.lock:
            return self._inflight_bytes_locked()

    def _queue_wait_p95_locked(self) -> float:
        if not self._queue_waits:
            return 0.0
        vals = sorted(self._queue_waits)
        idx = min(len(vals) - 1, int(0.95 * (len(vals) - 1)))
        return vals[idx]

    def queue_wait_p95_s(self) -> float:
        with self.lock:
            return self._queue_wait_p95_locked()

    def absorbed_byte_ratio(self) -> float:
        """Fraction of speculative/prefetched bytes that were absorbed by demand before eviction."""
        with self.lock:
            used = self.stats["spec_used_bytes"]
            wasted = self.stats["spec_wasted_bytes"]
            total = used + wasted
            return used / total if total else 1.0

    def layer_lead_time_s(self, key: str) -> float:
        with self.lock:
            dq = self._layer_lead_times.get(key)
            if not dq:
                return 0.0
            return sum(dq) / len(dq)

    def _update_prefetch_hysteresis_locked(self) -> bool:
        """Hysteresis gate preventing oscillation between normal and throttled lookahead."""
        if not self._adaptive_prefetch:
            self._prefetch_throttled = False
            return False
        ib = self._inflight_bytes_locked()
        p95 = self._queue_wait_p95_locked()
        have_waits = len(self._queue_waits) >= 4
        low_cap = int(self._inflight_byte_cap * self._inflight_low_ratio)
        if not self._prefetch_throttled:
            if ib > self._inflight_byte_cap or (have_waits and p95 > self._queue_high_water_s):
                self._prefetch_throttled = True
        else:
            if ib <= low_cap and (not have_waits or p95 <= self._queue_low_water_s):
                self._prefetch_throttled = False
        return self._prefetch_throttled

    def recommended_lookahead_depth(self, *, min_confidence: float = 0.0) -> int:
        """Compute current safe lookahead width based on inflight headroom and absorbed ratio."""
        with self.lock:
            if not self._adaptive_prefetch:
                return self._max_lookahead_depth
            if self._update_prefetch_hysteresis_locked():
                return self._min_lookahead_depth if min_confidence < 0.8 else min(1, self._max_lookahead_depth)
            cap = max(1, self._inflight_byte_cap)
            headroom = max(0.0, 1.0 - self._inflight_bytes_locked() / cap)
            used = self.stats["spec_used_bytes"]
            wasted = self.stats["spec_wasted_bytes"]
            ratio = used / (used + wasted) if (used + wasted) else 1.0
            span = self._max_lookahead_depth - self._min_lookahead_depth
            scaled = self._min_lookahead_depth + int(round(span * min(1.0, headroom * max(0.25, ratio))))
            return max(self._min_lookahead_depth, min(self._max_lookahead_depth, scaled))

    def _allow_optional_locked(self, nbytes: int, *, confidence: float = 1.0) -> bool:
        if not self._adaptive_prefetch:
            return True
        throttled = self._update_prefetch_hysteresis_locked()
        if throttled:
            if confidence < 0.8:
                return False
            # Even high-confidence forecasts cannot exceed cap.
            return self._inflight_bytes_locked() + nbytes <= self._inflight_byte_cap
        return self._inflight_bytes_locked() + nbytes <= self._inflight_byte_cap

    def prefetch_lifecycle_summary(self) -> dict:
        """Snapshot #04 lifecycle and hysteresis telemetry."""
        with self.lock:
            used = self.stats["spec_used_bytes"]
            wasted = self.stats["spec_wasted_bytes"]
            total = used + wasted
            return {
                "forecast": self.stats["lifecycle_forecast"],
                "queued": self.stats["lifecycle_queued"],
                "done": self.stats["lifecycle_done"],
                "first_use": self.stats["lifecycle_first_use"],
                "evict": self.stats["lifecycle_evict"],
                "upgraded": self.stats["lifecycle_upgraded"],
                "deduped": self.stats["lifecycle_deduped"],
                "throttled": self.stats["prefetch_throttled"],
                "demand_absorbed_bytes": self.stats["demand_absorbed_bytes"],
                "absorbed_ratio": used / total if total else 1.0,
                "inflight_bytes": self._inflight_bytes_locked(),
                "inflight_byte_cap": self._inflight_byte_cap,
                "queue_wait_p95_s": self._queue_wait_p95_locked(),
                "adaptive_enabled": self._adaptive_prefetch,
                "hysteresis_throttled": self._prefetch_throttled,
                "live_lifecycle_entries": len(self._lifecycle),
            }
    def prefetch(self, key: str, ids, optional: bool = False, cold: bool = False, *, confidence: float = 1.0) -> None:
        """Start reads for experts not resident. `optional` (lookahead) never evicts pinned
        slots and silently skips when the slab is full. Experts of this same request that are
        already resident are never evicted to make room for the others. `cold` inserts at the
        LRU end that is evicted first. Call `demand` to protect hits until compute is submitted."""
        with self.lock:
            self._prefetch_locked(key, [int(e) for e in ids], optional, cold, confidence=confidence)

    @staticmethod
    def _join_reads(parts):
        error = None
        for part in parts:
            try:
                part.result()
            except BaseException as exc:
                error = error or exc
        if error is not None:
            raise error  # all writers have stopped before the slot becomes evictable

    @staticmethod
    def _join_parts(parts) -> Future:
        """Complete after every split reader stops, without occupying an I/O worker."""
        future: Future = Future()
        lock = threading.Lock()
        remaining = len(parts)
        error: BaseException | None = None

        def done(part: Future) -> None:
            nonlocal remaining, error
            exc: BaseException | None = None
            try:
                part.result()
            except BaseException as err:
                exc = err
            with lock:
                if exc is not None and error is None:
                    error = exc
                remaining -= 1
                if remaining:
                    return
                final_error = error
            if final_error is not None:
                future.set_exception(final_error)
            else:
                future.set_result(None)

        for part in parts:
            part.add_done_callback(done)
        return future

    def _discard_failed(self, key: str, ids):
        slab = self.slabs[key]
        for e in ids:
            k = (key, e)
            fut, slot = self.inflight.get(k), slab.lru.get(k)
            if fut is not None and fut.done() and (fut.cancelled() or fut.exception() is not None) and slot not in slab.busy:
                del self.inflight[k]
                self._inflight_priority.pop(k, None)
                del slab.lru[k]
                if k in self._prefetched:
                    self._prefetched.discard(k)
                    self._mark_lifecycle_evict_locked(k)
                else:
                    self._lifecycle.pop(k, None)
                slab.free.append(slot)

    def _read_runs(self, missing, *, key: str | None = None, urgent: bool = False):
        if not self.COALESCE_IO or self.IO_SPLIT > 1:
            return [[e] for e in missing]
        position = {e: i for i, e in enumerate(missing)}
        gap_limit = 0 if urgent else self._effective_gap_limit_locked()
        stride = self.layouts[key].stride if (key is not None and key in self.layouts) else 0
        max_run = max(1, self.MAX_COALESCE_RUN)
        runs = []
        for e in sorted(missing):
            if runs and len(runs[-1]) < max_run:
                gap = (e - runs[-1][-1] - 1) * stride
                if e == runs[-1][-1] + 1 or (gap_limit > 0 and stride > 0 and gap <= gap_limit):
                    runs[-1].append(e)
                    continue
            runs.append([e])
        return sorted(runs, key=lambda run: min(position[e] for e in run))

    def _split_records_locked(self, key: str, records):
        """#09 split directory-hit records between local NVMe and remote RAM BEFORE submission."""
        rc = self.remote_client
        if rc is None or self._remote_policy == "remote_first" or self._remote_pool is None:
            return None  # legacy path handled inside _read_records
        lay = self.layouts[key]
        if self._remote_policy == "local_only":
            return [], list(records)
        allows = rc.allows_expert_traffic() if hasattr(rc, "allows_expert_traffic") else not getattr(rc, "_degraded", False)
        if not allows:
            self.stats["split_activation_yields"] += len(records)
            return [], list(records)
        remote_recs = []
        local_recs = []
        total_dir_hits = sum(1 for e, _ in records if rc.contains(key, e))
        static_budget = int(round(total_dir_hits * self._static_remote_ratio))
        for e, slot in records:
            if not rc.contains(key, e):
                local_recs.append((e, slot))
                continue
            if self._remote_inflight_count >= self._remote_max_queue:
                local_recs.append((e, slot))
                continue
            if self._remote_policy == "static":
                if len(remote_recs) < static_budget:
                    remote_recs.append((e, slot))
                else:
                    local_recs.append((e, slot))
            else:
                # Dynamic completion-time split estimator: (backlog + nbytes) / bw + fixed_cost
                t_local = self._estimate_finish_s_locked("local", lay.nbytes)
                t_remote = self._estimate_finish_s_locked("remote", lay.nbytes)
                if t_remote < t_local:
                    remote_recs.append((e, slot))
                    self._remote_backlog_bytes += lay.nbytes
                else:
                    local_recs.append((e, slot))
                    self._local_backlog_bytes += lay.nbytes
        # Undo speculative estimator increments; _submit_one_group updates real inflight backlog.
        if self._remote_policy == "split":
            self._remote_backlog_bytes -= len(remote_recs) * lay.nbytes
            self._local_backlog_bytes -= len(local_recs) * lay.nbytes
        return remote_recs, local_recs

    def _submit_one_group(self, key: str, records, *, target: str, priority: str):
        if not records:
            return
        lay = self.layouts[key]
        queued_t = time.perf_counter()
        group_bytes = len(records) * lay.nbytes
        if target == "remote" and self._remote_pool is not None:
            # Submit each remote record independently to exclusive slot so a single failure
            # aborts only that writer and performs full SSD overwrite cleanly.
            for e, slot in records:
                self._remote_backlog_bytes += lay.nbytes
                self._remote_inflight_count += 1
                if self._local_inflight_count > 0:
                    self.stats["split_overlap_events"] += 1
                self.stats["split_remote_count"] += 1
                future = self._remote_pool.submit(self._read_single_remote_or_fallback, key, e, slot)
                self.stats["io_requests"] += 1
                k = (key, e)
                self.inflight[k] = future
                self._inflight_priority[k] = priority
                if priority != "demand":
                    self._mark_lifecycle_queued_locked(k, priority=priority)

                def _on_remote_done(_fut, _k=k, _qt=queued_t, _nb=lay.nbytes):
                    with self.lock:
                        self._remote_backlog_bytes = max(0, self._remote_backlog_bytes - _nb)
                        self._remote_inflight_count = max(0, self._remote_inflight_count - 1)
                        if self.inflight.get(_k) is _fut:
                            self._inflight_priority.pop(_k, None)
                        if _k in self._lifecycle:
                            self._mark_lifecycle_done_locked(_k, _qt)

                future.add_done_callback(_on_remote_done)
            return

        # Local NVMe submission (or legacy remote_first inside _read_records)
        self._local_backlog_bytes += group_bytes
        self._local_inflight_count += 1
        if self._remote_inflight_count > 0:
            self.stats["split_overlap_events"] += 1
        self.stats["split_local_count"] += len(records)
        if self.IO_SPLIT > 1:
            e, slot = records[0]
            parts = [self.pool.submit(self._read_part, key, e, slot, i, self.IO_SPLIT)
                     for i in range(self.IO_SPLIT)]
            future = self._join_parts(parts)
            self.stats["io_requests"] += self.IO_SPLIT
        elif len(records) == 1:
            if self._remote_policy == "local_only":
                future = self.pool.submit(self._read_local_run, key, self.slabs[key], lay, records)
            else:
                future = self.pool.submit(self._read, key, *records[0])
            self.stats["io_requests"] += 1
        else:
            if self._remote_policy == "remote_first":
                future = self.pool.submit(self._read_records, key, records)
            else:
                future = self.pool.submit(self._read_local_run, key, self.slabs[key], lay, records)
            self.stats["io_requests"] += 1
        keys = [(key, e) for e, _ in records]
        for k in keys:
            self.inflight[k] = future
            self._inflight_priority[k] = priority
            if priority != "demand":
                self._mark_lifecycle_queued_locked(k, priority=priority)

        def _on_done(_fut, _keys=keys, _qt=queued_t, _nb=group_bytes):
            with self.lock:
                self._local_backlog_bytes = max(0, self._local_backlog_bytes - _nb)
                self._local_inflight_count = max(0, self._local_inflight_count - 1)
                for k in _keys:
                    if self.inflight.get(k) is _fut:
                        self._inflight_priority.pop(k, None)
                    if k in self._lifecycle:
                        self._mark_lifecycle_done_locked(k, _qt)

        future.add_done_callback(_on_done)

    def _submit_records(self, key, records, *, priority: str = "demand"):
        if not records:
            return
        split = self._split_records_locked(key, records)
        if split is None:
            self._submit_one_group(key, records, target="local", priority=priority)
            return
        remote_recs, local_recs = split
        if remote_recs:
            self._submit_one_group(key, remote_recs, target="remote", priority=priority)
        if local_recs:
            # Preserve contiguous local preadv runs among records assigned to local NVMe.
            local_recs.sort(key=lambda pair: pair[0])
            run = [local_recs[0]]
            for pair in local_recs[1:]:
                if pair[0] == run[-1][0] + 1 and len(run) < max(1, self.MAX_COALESCE_RUN):
                    run.append(pair)
                else:
                    self._submit_one_group(key, run, target="local", priority=priority)
                    run = [pair]
            self._submit_one_group(key, run, target="local", priority=priority)

    def _prefetch_locked(self, key: str, ids, optional: bool = False, cold: bool = False, *, confidence: float = 1.0):
        if self._closed:
            raise RuntimeError("expert store is closed")
        if any(e < 0 for e in ids):
            raise ValueError("expert ids must be nonnegative")
        slab = self.slabs[key]
        self._discard_failed(key, ids)
        dedup_ids = list(dict.fromkeys(ids))
        missing = []
        nbytes = self.layouts[key].nbytes
        for e in dedup_ids:
            k = (key, e)
            if k in slab.lru:
                fut = self.inflight.get(k)
                if not optional:
                    # Confirmed demand upgrades an existing optional/forecast future instead of re-reading.
                    if fut is not None and not fut.done() and self._inflight_priority.get(k, "demand") != "demand":
                        self._inflight_priority[k] = "demand"
                        if k in self._lifecycle:
                            self._lifecycle[k]["priority"] = "demand"
                        slab.lru.move_to_end(k)
                        self.stats["lifecycle_upgraded"] += 1
                    elif fut is not None and not fut.done():
                        self.stats["lifecycle_deduped"] += 1
                else:
                    self.stats["lifecycle_deduped"] += 1
            else:
                missing.append(e)
        if not missing:
            return
        if optional and self._adaptive_prefetch:
            admitted = []
            running_bytes = self._inflight_bytes_locked()
            throttled = self._update_prefetch_hysteresis_locked()
            for e in missing:
                if throttled and confidence < 0.8:
                    self.stats["prefetch_throttled"] += 1
                    continue
                if running_bytes + nbytes > self._inflight_byte_cap:
                    self.stats["prefetch_throttled"] += 1
                    continue
                admitted.append(e)
                running_bytes += nbytes
            self.stats["spec_skipped"] += len(missing) - len(admitted)
            missing = admitted
            if not missing:
                return
        protect = {slab.lru[(key, e)] for e in dedup_ids if (key, e) in slab.lru}
        slots = self._take_slots(slab, len(missing), optional, protect, key)
        scheduled = 0
        priority = "optional" if optional else "demand"
        for run in self._read_runs(missing, key=key):
            records = []
            pending = Future() if len(run) > 1 else None
            try:
                for e in run:
                    slot = next(slots, None)
                    if slot is None:
                        break
                    k = key, e
                    slab.lru[k] = slot
                    if cold:
                        slab.lru.move_to_end(k, last=False)
                    protect.add(slot)
                    # Count allocated members as pending while reserving
                    # the rest of the same contiguous run.
                    if pending is not None:
                        self.inflight[k] = pending
                        self._inflight_priority[k] = priority
                    records.append((e, slot))
                    scheduled += 1
                    self.stats["bytes"] += nbytes
                    if optional:
                        self.stats["spec_bytes"] += nbytes
                        self._prefetched.add(k)
            finally:
                self._submit_records(key, records, priority=priority)
            if len(records) < len(run):
                self.stats["spec_skipped"] += len(missing) - scheduled
                return

    def batch_size(self, key: str, wanted: int = 16) -> int:
        return min(wanted, self.slabs[key].request_limit)

    @contextmanager
    def demand(self, key: str, ids):
        """Start demand reads and atomically lease *all* requested slots, including cache hits.

        The compute thread holds this across resident/miss groups. `get_slots` then transfers
        protection to the two lazy-compute pin sets before releasing its own nested lease.
        """
        ids = [int(e) for e in ids]
        slab = self.slabs[key]
        with self.lock:
            self._prefetch_locked(key, ids)
            mine = {slab.lru[(key, e)] for e in ids}
            slab.busy.update(mine)
            reads = [self.inflight.get((key, e)) for e in ids]
        try:
            yield reads
        finally:
            with self.lock:
                slab.busy.subtract(mine)
                slab.busy += Counter()  # remove zero counts from nested leases
                self._discard_failed(key, ids)

    SPEC_WAIT = True  # ablation switches: issue guesses only after the demand reads land ...
    SPEC_COLD = True  # ... and insert them at the cold end of the LRU

    def speculate(self, key: str, ids, after) -> None:
        """Idle-window speculation: read `ids` of layer `key` only once the reads in `after`
        (the current layer's demand misses) have landed, i.e. while the GPU computes and the SSD
        would otherwise be idle. Cold insertion prefers evicting guesses; admission leaves
        capacity for demand and leases prevent evicting its hits before compute is submitted."""
        futs = [f for f in after if f is not None] if self.SPEC_WAIT else []
        if not self.SPEC_WAIT:  # ablation: guesses go straight to the I/O queue, like naive prefetch
            self.prefetch(key, ids, optional=True, cold=self.SPEC_COLD)
            return

        def go():
            for f in futs:
                try:
                    f.result()
                except Exception:  # noqa: BLE001 - the demand path reports read errors
                    pass
            self.prefetch(key, ids, optional=True, cold=self.SPEC_COLD)

        self.spec_pool.submit(go)

    def resident(self, key: str, e: int) -> bool:
        k = (key, int(e))
        with self.lock:
            fut = self.inflight.get(k)
            return k in self.slabs[key].lru and (fut is None or (fut.done() and not fut.cancelled() and fut.exception() is None))

    def _queue_lookahead_locked(self, lookahead, far_lookahead):
        if lookahead is not None:
            if len(lookahead) == 3:
                lkey, lids, lconf = lookahead
            else:
                lkey, lids = lookahead
                lconf = 1.0
            if self._adaptive_prefetch:
                # Compute inline while lock is held.
                throttled = self._update_prefetch_hysteresis_locked()
                if throttled and lconf < 0.8:
                    self.stats["prefetch_throttled"] += len(lids)
                    self.stats["spec_skipped"] += len(lids)
                    lids = []
                else:
                    cap = max(1, self._inflight_byte_cap)
                    headroom = max(0.0, 1.0 - self._inflight_bytes_locked() / cap)
                    used, wasted = self.stats["spec_used_bytes"], self.stats["spec_wasted_bytes"]
                    ratio = used / (used + wasted) if (used + wasted) else 1.0
                    span = self._max_lookahead_depth - self._min_lookahead_depth
                    depth = self._min_lookahead_depth + int(round(span * min(1.0, headroom * max(0.25, ratio))))
                    depth = max(self._min_lookahead_depth, min(self._max_lookahead_depth, depth))
                    if depth <= 0 and lconf < 0.8:
                        self.stats["prefetch_throttled"] += len(lids)
                        self.stats["spec_skipped"] += len(lids)
                        lids = []
                    elif len(lids) > max(1, depth) * 4 and lconf < 0.8:
                        trimmed = len(lids) - max(1, depth) * 4
                        self.stats["prefetch_throttled"] += trimmed
                        self.stats["spec_skipped"] += trimmed
                        lids = list(lids)[: max(1, depth) * 4]
            if lids:
                self._prefetch_locked(lkey, lids, optional=True, cold=True, confidence=lconf)
        if far_lookahead is not None:
            # The farther forecast only uses workers left idle by confirmed
            # demand and the nearest forecast, so it cannot build a long queue.
            if len(far_lookahead) == 3:
                key, ids, fconf = far_lookahead
            else:
                key, ids = far_lookahead
                fconf = 0.5
            if self._adaptive_prefetch and self._update_prefetch_hysteresis_locked():
                self.stats["prefetch_throttled"] += len(ids)
                self.stats["spec_skipped"] += len(ids)
                return
            spare = self.io_threads - sum(not f.done() for f in self.inflight.values())
            if spare > 0:
                slab = self.slabs[key]
                missing = [e for e in ids if (key, e) not in slab.lru][:spare]
                before = self.stats["bytes"]
                self._prefetch_locked(key, missing, optional=True, cold=True, confidence=fconf)
                self.stats["far_bytes"] += self.stats["bytes"] - before

    def get_slots(self, key: str, ids, *, lookahead=None, far_lookahead=None, observe=True) -> tuple[Slab, list[int]]:
        """Make `ids` resident; queue optional lookahead behind their demand reads."""
        slab = self.slabs[key]
        ids = [int(e) for e in ids]
        with self.lock:
            if observe:
                self._touch(key, ids)  # under any policy, so a switch starts from the same state
            else:
                self._advance(key)
            ready = not self._closed
            for e in ids:
                k = (key, e)
                fut = self.inflight.get(k)
                present = k in slab.lru
                available = present and (fut is None or (fut.done() and not fut.cancelled() and fut.exception() is None))
                if available:
                    self.stats["prefetch_hits" if k in self._prefetched else "hits"] += 1
                    if k in self._shield:
                        self.stats["shield_hits"] += 1
                else:
                    self.stats["misses"] += 1
                ready = ready and available
                if k in self._prefetched:
                    self.stats["spec_used_bytes"] += self.layouts[key].nbytes
                if k in self._lifecycle:
                    self._mark_lifecycle_first_use_locked(k)
                self._prefetched.discard(k)
                self._needed.discard(k)
                self._shield.discard(k)
            if ready:
                # Pin before releasing the lock; no I/O or lease is needed.
                for e in ids:
                    self.inflight.pop((key, e), None)
                    self._inflight_priority.pop((key, e), None)
                slots = self._pin(slab, key, ids)
                if lookahead is not None or far_lookahead is not None:
                    self._queue_lookahead_locked(lookahead, far_lookahead)
                return slab, slots
        with self.demand(key, ids) as reads:
            if lookahead is not None or far_lookahead is not None:
                with self.lock:
                    self._queue_lookahead_locked(lookahead, far_lookahead)
            for fut in reads:
                if fut is not None:
                    t = time.perf_counter()
                    try:
                        fut.result()
                    finally:
                        self.stats["wait_s"] += time.perf_counter() - t
            with self.lock:
                for e in ids:
                    self.inflight.pop((key, e), None)
                    self._inflight_priority.pop((key, e), None)
                return slab, self._pin(slab, key, ids)

    @staticmethod
    def _pin(slab, key, ids):
        slots = [slab.lru[(key, e)] for e in ids]
        for e in ids:
            slab.lru.move_to_end((key, e))
        slab.pins = [slab.pins[1], set(slots)]
        return slots

    def close(self):
        """Drain readers before closing their descriptors. Call from the compute thread."""
        if self._closed:
            return
        self.spec_pool.shutdown(wait=True)
        self.pool.shutdown(wait=True)
        rpool = None
        with self.lock:
            rpool = self._remote_pool
            self._remote_pool = None
        if rpool is not None:
            rpool.shutdown(wait=True)
        with self.lock, self._fd_lock:
            self._closed = True
            rc, own_rc = self.remote_client, self._own_remote
            self.remote_client = None
            for fd in self.fds.values():
                os.close(fd)
            self.fds.clear()
        if rc is not None and own_rc:
            rc.close()

    def clear_cache(self):
        """Cold-cache benchmark reset, from the sole compute thread after evaluating outputs.

        Drain queued speculation and disk writes, then synchronize submitted GPU work before
        reusing slots. This resets slab residency; it does not flush the OS page cache.
        """
        self.spec_pool.submit(lambda: None).result()
        with self.lock:
            if any(s.busy for s in self.slabs.values()):
                raise RuntimeError("cannot clear cache during a demand lease")
            reads = list(self.inflight.values())
        self._join_reads(reads)
        mx.synchronize()
        with self.lock:
            self.inflight.clear()
            self._inflight_priority.clear()
            self._prefetched.clear()
            self._lifecycle.clear()
            self._queue_waits.clear()
            self._layer_lead_times.clear()
            self._prefetch_throttled = False
            self._needed.clear()
            self._anchors.clear()
            self._anchor_keys = set()
            self._shield.clear()
            if hasattr(self, "_cw_mask"):
                self._cw_mask.clear()
                self._cw_ema.clear()
            self._rate.clear()
            self._sweep, self._at = 0, -1
            self.invalidate_victim_cache()
            for slab in set(self.slabs.values()):
                slab.lru.clear()
                slab.free = list(range(slab.slots))
                slab.pins = [set(), set()]

    def get(self, key: str, ids) -> list[ExpertWeights]:
        """Per-expert views (tests, benchmarks); the model uses get_slots + gather_qmm."""
        slab, slots = self.get_slots(key, ids)
        out = []
        for s in slots:
            out.append(ExpertWeights(*[
                (q[s], sc[s], b[s], bits, "affine") for q, sc, b, bits in (slab.proj("w1"), slab.proj("w3"), slab.proj("w2"))
            ]))
        return out

    def hit_rate(self) -> float:
        s = self.stats
        n = s["hits"] + s["misses"] + s["prefetch_hits"]
        return (s["hits"] + s["prefetch_hits"]) / n if n else 0.0
