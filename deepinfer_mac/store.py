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
from collections import Counter, OrderedDict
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
    # Replacement among evictable slots. "lru": least recently used. "cycle": expected next use
    # (see _victim) -- decode sweeps the layers in order, so LRU's victim is the layer about to
    # run, and LRU collapses once capacity drops below one sweep (scripts/expert_policies.py).
    # Ablation baselines: "lfu" evicts the lowest decayed use rate (cycle without the distance
    # term); "partition" gives each layer an equal share of its slab, LRU within the share.
    POLICY = os.environ.get("DEEPINFER_CACHE_POLICY", "cycle")
    CYCLE_HALF_LIFE = float(os.environ.get("DEEPINFER_CYCLE_HALF_LIFE", "4"))  # in layer sweeps
    USE_RESERVE = os.environ.get("STORE_RESERVE", "1") == "1"
    LOOP_CUT = os.environ.get("STORE_LOOP_CUT", "1") == "1"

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
        self.lock = threading.Lock()
        self.io_threads = threads
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix="expert-io")
        self.spec_pool = ThreadPoolExecutor(1, thread_name_prefix="expert-spec")
        self._pad = threading.local()
        # stats["bytes"] tracks total scheduled fill bytes (ssd_bytes + remote_bytes);
        # stats["ssd_bytes"] tracks actual local SSD preadv bytes only.
        self.stats = {"hits": 0, "misses": 0, "prefetch_hits": 0, "bytes": 0, "spec_bytes": 0,
                      "spec_skipped": 0, "spec_used_bytes": 0, "spec_wasted_bytes": 0,
                      "far_bytes": 0, "io_requests": 0, "wait_s": 0.0,
                      "ssd_bytes": 0, "remote_bytes": 0, "remote_hits": 0,
                      "remote_fallbacks": 0, "shield_hits": 0}
        self._prefetched: set[tuple[str, int]] = set()
        self._closed = False
        if self.POLICY not in ("lru", "cycle", "lfu", "partition"):
            raise ValueError(f"unknown cache policy {self.POLICY!r}")
        # sweep order: main layers L00..Lnn, then any draft layers
        keys = sorted(self.layouts, key=lambda k: (not k.startswith("L"), k))
        self._pos = {k: i for i, k in enumerate(keys)}
        self._sweep, self._at = 0, -1  # sweep counter, position of the last demand
        self._rate: dict[tuple[str, int], tuple[float, int]] = {}  # decayed use rate, its sweep
        self._lam = 0.5 ** (1 / self.CYCLE_HALF_LIFE)
        self._p0 = max_request / document.get("n_experts", 384)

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

    def attach_remote(self, client, *, own: bool = False) -> None:
        """Attach an L2 `RemoteExpertClient` peer-RAM donor pool (or `None` to detach)."""
        with self.lock:
            self.remote_client = client
            self._own_remote = own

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
        pad = lay.stride - lay.nbytes
        pad_total = pad * len(records)
        if getattr(self._pad, "buf", None) is None or len(self._pad.buf) < pad_total:
            self._pad.buf = bytearray(max(pad_total, 1))
        bufs = []
        for j, (_, slot) in enumerate(records):
            bufs.extend(slab.iovecs(slot))
            if pad:
                bufs.append(memoryview(self._pad.buf)[j*pad:(j+1)*pad])
        off, want = records[0][0] * lay.stride, len(records) * lay.stride
        while want:
            n = os.preadv(self._fd(key), bufs, off)
            if n <= 0:
                raise IOError(f"read failed on {key} expert {records[0][0]} at {off}")
            off, want = off + n, want - n
            while bufs and n >= len(bufs[0]):  # short read: drop what was filled, continue
                n -= len(bufs[0])
                bufs.pop(0)
            if bufs and n:
                bufs[0] = bufs[0][n:]
        with self.lock:
            self.stats["ssd_bytes"] += len(records) * lay.nbytes

    def _read_part(self, key: str, e: int, slot: int, i: int, n: int) -> None:
        """Bytes [i/n, (i+1)/n) of a record (16 KB-aligned cut points), into the right iovecs."""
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
        logical = max(0, min(b, lay.nbytes) - a)
        if logical:
            with self.lock:
                self.stats["ssd_bytes"] += logical

    # -- slots

    def _evictable(self, slab: Slab, protect: set[int] = frozenset()):
        pinned = slab.pins[0] | slab.pins[1] | set(slab.busy) | protect
        for k, slot in slab.lru.items():  # oldest first
            if slot in pinned:
                continue
            fut = self.inflight.get(k)
            if fut is None or fut.done():
                yield k, slot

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
                pending = sum(not f.done() for k, f in self.inflight.items()
                              if k in slab.lru and slab.lru[k] not in slab.busy)
                limit = min(limit, slab.slots - 3 * slab.request_limit - pending)
                if limit <= 0:
                    return
            # With enough free space, neither admission nor replacement
            # needs a walk over the existing records.
            if not free or (optional and free < slab.request_limit + limit):
                candidates = list(self._evictable(slab, protect))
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
                spare = [c for c in candidates if c[0] not in self._needed
                         and c[0] not in self._anchors.get(c[0][0], ())
                         and c[0] not in self._shield]
                if optional:
                    # Optional prefetches must never evict needed, anchored, or shielded entries.
                    if not spare:
                        return
                    candidates = spare
                else:
                    if len(spare) < limit and self._shield:
                        shielded = [c for c in candidates if c[0] not in self._needed
                                    and c[0] not in self._anchors.get(c[0][0], ())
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
            else:
                victims = self._cycle_victims(candidates, limit)
            for k, slot in victims:
                self.inflight.pop(k, None)
                del slab.lru[k]
                if k in self._prefetched:
                    self.stats["spec_wasted_bytes"] += self.layouts[k[0]].nbytes
                    self._prefetched.discard(k)
                count -= 1
                yield slot

    def _p_at(self, k, sweep) -> float:
        r, t = self._rate.get(k, (self._p0, sweep))
        p = r * self._lam ** (sweep - t)
        return max(p, 1e-4)  # an unused guess keeps the prior: it is evicted before any used expert

    def _p(self, k) -> float:
        return self._p_at(k, self._sweep)

    def _cycle_victims(self, candidates, limit):
        """The candidate with the largest expected next use, in layers: its layer comes round in
        `dist` layers and then routes to it with probability p (a decayed use rate), so
        E = dist + n (1 - p) / p."""
        n = len(self._pos)

        def enu(item):
            k = item[0]
            p = self._p(k)
            return ((self._pos[k[0]] - self._at) % n or n) + n * (1 - p) / p

        return heapq.nlargest(limit, candidates, key=enu)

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
        for e in ids:
            k = (key, e)
            self._rate[k] = (self._p(k) * self._lam + (1 - self._lam), self._sweep)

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
        """Per-layer loop-cut anchor budget leaving a 5-group streaming ring untouched."""
        if not self.LOOP_CUT or self.POLICY != "cycle":
            return 0
        slab = self.slabs[key]
        n_lay = max(1, self._layers_per_slab.get(id(slab), 1))
        return max(0, (slab.slots - 5 * slab.request_limit) // n_lay)

    def update_anchors(self, key: str, ids_ranked) -> None:
        """Anchor the top `anchor_cap(key)` hottest experts of `key` against multi-wave sweep eviction."""
        cap = self.anchor_cap(key)
        if cap <= 0:
            return
        with self.lock:
            self._anchors[key] = {(key, int(e)) for e in ids_ranked[:cap]}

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
        gc.collect()
        mx.clear_cache()

    def prefetch(self, key: str, ids, optional: bool = False, cold: bool = False) -> None:
        """Start reads for experts not resident. `optional` (lookahead) never evicts pinned
        slots and silently skips when the slab is full. Experts of this same request that are
        already resident are never evicted to make room for the others. `cold` inserts at the
        LRU end that is evicted first. Call `demand` to protect hits until compute is submitted."""
        with self.lock:
            self._prefetch_locked(key, [int(e) for e in ids], optional, cold)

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
                del slab.lru[k]
                self._prefetched.discard(k)
                slab.free.append(slot)

    def _read_runs(self, missing):
        if not self.COALESCE_IO or self.IO_SPLIT > 1:
            return [[e] for e in missing]
        position = {e: i for i, e in enumerate(missing)}
        runs = []
        for e in sorted(missing):
            if runs and e == runs[-1][-1] + 1 and len(runs[-1]) < 4:
                runs[-1].append(e)
            else:
                runs.append([e])
        return sorted(runs, key=lambda run: min(position[e] for e in run))

    def _submit_records(self, key, records):
        if not records:
            return
        if self.IO_SPLIT > 1:
            e, slot = records[0]
            parts = [self.pool.submit(self._read_part, key, e, slot, i, self.IO_SPLIT)
                     for i in range(self.IO_SPLIT)]
            future = self._join_parts(parts)
            self.stats["io_requests"] += self.IO_SPLIT
        elif len(records) == 1:
            future = self.pool.submit(self._read, key, *records[0])
            self.stats["io_requests"] += 1
        else:
            future = self.pool.submit(self._read_records, key, records)
            self.stats["io_requests"] += 1
        for e, _ in records:
            self.inflight[key, e] = future

    def _prefetch_locked(self, key: str, ids, optional: bool = False, cold: bool = False):
        if self._closed:
            raise RuntimeError("expert store is closed")
        if any(e < 0 for e in ids):
            raise ValueError("expert ids must be nonnegative")
        slab = self.slabs[key]
        self._discard_failed(key, ids)
        missing = [e for e in dict.fromkeys(ids) if (key, e) not in slab.lru]
        if not missing:
            return
        protect = {slab.lru[(key, e)] for e in ids if (key, e) in slab.lru}
        slots = self._take_slots(slab, len(missing), optional, protect, key)
        scheduled = 0
        for run in self._read_runs(missing):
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
                    records.append((e, slot))
                    scheduled += 1
                    self.stats["bytes"] += self.layouts[key].nbytes
                    if optional:
                        self.stats["spec_bytes"] += self.layouts[key].nbytes
                        self._prefetched.add(k)
            finally:
                self._submit_records(key, records)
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
            self._prefetch_locked(*lookahead, optional=True, cold=True)
        if far_lookahead is not None:
            # The farther forecast only uses workers left idle by confirmed
            # demand and the nearest forecast, so it cannot build a long queue.
            key, ids = far_lookahead
            spare = self.io_threads - sum(not f.done() for f in self.inflight.values())
            if spare > 0:
                slab = self.slabs[key]
                missing = [e for e in ids if (key, e) not in slab.lru][:spare]
                before = self.stats["bytes"]
                self._prefetch_locked(key, missing, optional=True, cold=True)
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
                self._prefetched.discard(k)
                self._needed.discard(k)
                self._shield.discard(k)
            if ready:
                # Pin before releasing the lock; no I/O or lease is needed.
                for e in ids:
                    self.inflight.pop((key, e), None)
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
            self._prefetched.clear()
            self._needed.clear()
            self._anchors.clear()
            self._shield.clear()
            if hasattr(self, "_cw_mask"):
                self._cw_mask.clear()
                self._cw_ema.clear()
            self._rate.clear()
            self._sweep, self._at = 0, -1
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
