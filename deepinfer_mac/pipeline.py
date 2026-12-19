"""Layer-pipeline batched decode: each machine runs a contiguous range of layers.

The expert-parallel form (batch.step_ep) exchanges every MoE layer's inputs and outputs, twice per
layer, and the machines wait for each other at every exchange. Here machine s owns layers
[lo_s, hi_s): it keeps only those layers' dense weights (a third of the 8 GB on three machines),
only their window KV, and reads only their experts from its SSD. A wave of rows passes through
the machines in order, one message per machine and step: the hidden streams, the mHC mix, the
attention indices in force, and the compressed-KV rows the upstream KV sources appended (each
downstream machine keeps a replica, since later layers attend to them). The last machine samples
and returns the token ids to the first.

As many waves circulate as there are machines, so every machine always has a wave to work on;
throughput is one wave's rows per stage time, and the stage boundaries are chosen so the stages
take equal time.

The boundaries move while the pipeline runs (PIPE_DYNAMIC=1). A fanless Mac that heats up slows
to half its speed within minutes, and then every other machine waits for it. Each stage reports
its time per layer with the wave; the first machine fits a speed per machine and a relative cost
per layer, and when moving a boundary by one layer would shorten the slowest stage it issues a
new plan for a wave at the moment that wave is between steps. The move is then judged by the
measured stage times and undone if it did not help. The machines that lose layers send those layers' window
KV (and, for a KV source, the compressor state) straight to the new owner, 0.14 GB per layer for
2048 rows, and the wave continues under the new plan; the other waves follow as they come round.
The tokens do not depend on the plan. Each machine keeps the dense weights of PIPE_MARGIN layers
either side of its first range, which bounds how far a boundary can move.
"""

from __future__ import annotations

import collections
import gc
import itertools
import os
import queue
import threading
import time

import mlx.core as mx
import numpy as np

from . import batch as BT
from .activation_wire import (
    pack_activation,
    pack_activation_mlx,
    pack_activation_numpy,
    unpack_activation,
    unpack_activation_mlx,
    unpack_activation_numpy,
)
from .model.model import Shared


def parse_stages(spec: str, n_layers: int) -> list[tuple[int, int]]:
    """"0-13,14-26,27-39" -> [(0, 14), (14, 27), (27, 40)]; the ranges must tile the layers."""
    out = [(int(a), int(b) + 1) for a, b in (part.split("-") for part in spec.split(","))]
    assert out[0][0] == 0 and out[-1][1] == n_layers and all(x[1] == y[0] for x, y in zip(out, out[1:])), spec
    return out


MARGIN = int(os.environ.get("PIPE_MARGIN", "4"))
DYNAMIC = os.environ.get("PIPE_DYNAMIC", "0") == "1"
SHADOW_COHORT = os.environ.get("PIPE_SHADOW_COHORT", "0") == "1"
INVARIANT_MOE = os.environ.get("PIPE_INVARIANT_MOE", "0") == "1"
READY_COALESCE_MS = float(os.environ.get("PIPE_READY_COALESCE_MS", "0"))
COALESCE_MODE = os.environ.get("PIPE_COALESCE_MODE", "off").strip().lower()
READY_COALESCE_MAX_WAVES = int(os.environ.get("PIPE_READY_COALESCE_MAX_WAVES", "2"))
_VALID_COALESCE_MODES = ("off", "slots_only", "merge_compute")
PACK_BACKEND = os.environ.get("PIPE_PACK_BACKEND", "auto").strip().lower()
_VALID_PACK_BACKENDS = ("auto", "cpu", "numpy", "metal")


def _normalize_pack_backend(backend: str | None) -> str:
    mode = (PACK_BACKEND if backend is None else backend).strip().lower()
    if mode not in _VALID_PACK_BACKENDS:
        raise ValueError(f"PIPE_PACK_BACKEND must be one of {_VALID_PACK_BACKENDS}, got {mode!r}")
    return mode
TABU = int(os.environ.get("PIPE_TABU", "40"))  # tokens before a split that measured worse is tried again
GAIN = float(os.environ.get("PIPE_GAIN", "0.05"))  # replan when the slowest stage would shorten by this much
THERMAL_ALPHA = float(os.environ.get("PIPE_THERMAL_ALPHA", "1.88"))  # 0 disables duty-cycle DVFS penalty
# test hook: "3:0-1,2-5;5:0-3,4-5" switches to that split when token 3 (5) of a wave is due
FORCE = {int(k): v for k, v in (x.split(":") for x in os.environ.get("PIPE_FORCE", "").split(";") if x)}


def best_split(speed, base, fixed, bounds, skip=(), duty=None, alpha=None):
    """Boundaries minimizing the slowest stage's predicted time.
    speed[s]: seconds per unit of layer cost on machine s; base[i]: relative cost of layer i;
    fixed[s]: per-step time outside the layers; bounds[j]: allowed (min, max) for boundary j;
    skip: boundary tuples not to propose; duty[s]: observed active compute duty cycle in (0, 1];
    alpha: passive-thermal DVFS exponent (> 1) inflating stages whose idle slack vanishes.
    -> (stages [(lo, hi)], predicted slowest stage time)"""
    n, cum = len(base), np.concatenate([[0.0], np.cumsum(base)])
    best = (None, float("inf"))
    for bs in itertools.product(*[range(a, b + 1) for a, b in bounds]):
        edges = (0, *bs, n)
        if any(y <= x for x, y in zip(edges, edges[1:])) or bs in skip:
            continue
        t = 0.0
        for s in range(len(speed)):
            cmp_s = speed[s] * (cum[edges[s + 1]] - cum[edges[s]])
            if duty is not None and alpha and alpha > 1.0 and 0.0 < duty[s] < 1.0:
                cmp_s *= duty[s] ** (-1.0 / alpha)
            t = max(t, fixed[s] + cmp_s)
        if t < best[1]:
            best = ([(edges[s], edges[s + 1]) for s in range(len(speed))], t)
    return best


class Stage:
    wire_session = None

    def __init__(self, model, st, mesh: BT.Mesh, stages, rows: int, waves: int, max_new: int, sampler, make_state=None,
                 ui_rank: int | None = None, ui_indices: list[int] | None = None,
                 reserve_states=None, on_wave_step=None, *, pack_activations=False,
                 pack_backend: str | None = None, shadow_cohort: bool | None = None,
                 invariant_moe: bool | None = None, routing_recorder=None,
                 ready_coalesce_ms: float | None = None, coalesce_mode: str | None = None,
                 ready_coalesce_max_waves: int | None = None, wire_session=None):
        """make_state(layers) -> BatchState builds one wave's state (default: `rows` copies of st)."""
        self.model, self.mesh, self.sampler = model, mesh, sampler
        self.reserve_states, self.on_wave_step = reserve_states, on_wave_step
        self.wire_session = wire_session
        if wire_session is not None:
            self.pack_activations = bool(wire_session.compress)
            self.pack_backend = _normalize_pack_backend("auto" if wire_session.mode == "bf16" else wire_session.mode)
        else:
            self.pack_activations = pack_activations
            self.pack_backend = _normalize_pack_backend(pack_backend)
        self.shadow_cohort = SHADOW_COHORT if shadow_cohort is None else shadow_cohort
        self.invariant_moe = (INVARIANT_MOE or BT.INVARIANT_MOE) if invariant_moe is None else bool(invariant_moe)
        self.routing_recorder = routing_recorder
        self.ready_coalesce_ms = max(0.0, READY_COALESCE_MS if ready_coalesce_ms is None else float(ready_coalesce_ms))
        cm = (COALESCE_MODE if coalesce_mode is None else coalesce_mode).strip().lower()
        if cm not in _VALID_COALESCE_MODES:
            raise ValueError(f"coalesce_mode must be one of {_VALID_COALESCE_MODES}, got {cm!r}")
        self.coalesce_mode = cm
        self.ready_coalesce_max_waves = max(1, READY_COALESCE_MAX_WAVES if ready_coalesce_max_waves is None else int(ready_coalesce_max_waves))
        self.ready_overlap = BT.ReadyOverlapTracker()
        self._pending_msgs: collections.deque = collections.deque()
        self.activation_bytes = self.activation_raw_bytes = self.activation_wire_bytes = 0
        self.rank, self.n = mesh.rank, mesh.world
        self.ui_rank = ui_rank
        self.ui_indices = np.asarray(ui_indices, dtype=np.int32) if ui_indices is not None else None
        assert len(stages) == self.n and self.n >= 2
        self.first, self.last = self.rank == 0, self.rank == self.n - 1
        self.a, nl = model.a, len(model.layers)
        lo, hi = stages[self.rank]
        self.plan0 = [tuple(x) for x in stages]
        self.bounds = [(max(1, b - MARGIN), min(nl - 1, b + MARGIN)) for b in (x[1] for x in stages[:-1])]
        self.rng = [(lo, hi)] * waves  # this machine's layers, per wave
        self.wplan = [self.plan0] * waves
        self.ver = [0] * waves
        self.pending = [set() for _ in range(waves)]  # layers a wave still waits for
        self.got = [set() for _ in range(waves)]  # (plan version, layer) packs received
        self.held: dict = {}  # wave -> message waiting for its plan or its packs
        # Release unowned dense weights and replan slabs BEFORE allocating multi-thousand-row BatchStates,
        # saving ~5.7 GiB of unified-memory peak and unlocking up to 4096 rows/wave on 24 GB Macs.
        keep = range(max(0, lo - MARGIN), min(nl, hi + MARGIN)) if (DYNAMIC or FORCE) else range(lo, hi)
        self.next_moe = [model.layers[i].ffn.next_moe if i in keep and i + 1 in keep else None for i in range(nl)]
        for i in range(nl):
            if i not in keep:
                model.layers[i] = None
        model.layers[keep[-1]].ffn.next_moe = None  # the last reference to a released layer
        if not self.last:
            model.head = None
        if hasattr(model.w.experts, "replan_for_keys") and os.environ.get("PIPE_REPLAN_SLABS", "1") == "1":
            model.w.experts.replan_for_keys([f"L{i:02d}" for i in keep])
        gc.collect()
        mx.clear_cache()
        if make_state is None:
            make_state = lambda layers: BT.BatchState(model, st, rows, max_new, layers=layers)  # noqa: E731
        self.states = [make_state(range(lo, hi)) for _ in range(waves)]
        gc.collect()
        mx.clear_cache()
        # planner (first machine)
        self.plan, self.plan_ver, self.cool = self.plan0, 0, 0
        self.base = np.ones(nl)
        self.speed, self.fixed = [None] * self.n, [0.0] * self.n
        self.plans: list = []  # (time, token index, stages, predicted slowest stage, slowest stage before)
        self.meas = [collections.deque(maxlen=waves) for _ in range(self.n)]  # stage times under the current plan
        self.trial = None  # (previous plan, its measured slowest stage): a move awaiting its verdict
        self.tabu: dict = {}  # boundaries that measured worse -> token index until which they are not retried
        self.inq: queue.Queue = queue.Queue()
        # A KV migration on one socket must not block activation, UI or plan
        # traffic on another. Each link still has a single FIFO writer.
        self.outq = {r: queue.Queue(maxsize=16) for r in mesh.peers}
        self.senders, self.receivers = [], []
        self.log: list = []  # per processed wave-step: dict
        self.done_at: list = []  # last stage: (time, wave, token index)
        self.tokens: dict = {}  # last stage: (wave, k) -> sampled ids
        self._err: list = []
        for r in mesh.peers:
            reader = threading.Thread(target=self._receiver, args=(r,), daemon=True)
            self.receivers.append(reader)
            reader.start()
            writer = threading.Thread(target=self._sender, args=(r,), daemon=True)
            self.senders.append(writer)
            writer.start()

    # -- transport threads: the compute thread never blocks on a socket

    def _pack_hidden(self, hidden):
        if self.pack_backend == "numpy":
            return pack_activation_numpy(hidden)
        if self.pack_backend == "metal":
            arr = hidden if isinstance(hidden, mx.array) else mx.array(hidden)
            return pack_activation_mlx(arr)
        # CPU packing runs on the writer after dequeue. Mesh.send consumes
        # all iovecs synchronously, so there is no need to copy their bytes.
        return pack_activation(hidden, compact=False)

    def _unpack_hidden(self, shape, blocks):
        if self.pack_backend == "numpy":
            return unpack_activation_numpy(shape, blocks)
        if self.pack_backend == "metal":
            return np.array(unpack_activation_mlx(shape, blocks, as_bfloat16=False), copy=True)
        return unpack_activation(shape, blocks)

    def _pack_items(self, items):
        hidden = items[1]
        size = hidden.nbytes
        self.activation_bytes += size
        self.activation_raw_bytes += size
        blocks = self._pack_hidden(hidden) if self.pack_activations else None
        if blocks is not None:
            hdr = (
                ("bf16_activation", items[0], hidden.shape, len(blocks), self.wire_session.mode)
                if self.wire_session is not None
                else ("bf16_activation", items[0], hidden.shape, len(blocks))
            )
            items = [hdr, *blocks, *items[2:]]
            size = sum(b.nbytes for b in blocks)
        elif self.wire_session is not None and self.wire_session.compress:
            hdr = ("bf16_activation", items[0], hidden.shape, 0, f"{self.wire_session.mode}:raw_passthrough")
            items = [hdr, *items[1:]]
        self.activation_wire_bytes += size
        return items

    def _decode_wire_message(self, m):
        if m[0][0] == "bf16_activation":
            hdr = m[0]
            _, header, shape, count = hdr[:4]
            if self.wire_session is not None:
                if len(hdr) >= 5:
                    tag = hdr[4]
                    if tag == f"{self.wire_session.mode}:raw_passthrough" and self.wire_session.compress:
                        return [header, *m[1:]]
                    self.wire_session.assert_frame_mode(tag)
                else:
                    self.wire_session.assert_frame_mode("cpu")
            if count == 0:
                return [header, *m[1:]]
            return [header, self._unpack_hidden(shape, m[1:1+count]), *m[1+count:]]
        if self.wire_session is not None and self.wire_session.compress and m[0][0] in ("h", "fg_h", "cohort_h"):
            self.wire_session.assert_frame_mode("bf16")
        return m

    def _enqueue_activation(self, dst, items):
        if self.pack_backend == "metal":
            items = self._pack_items(items)
        self.outq[dst].put(items)

    def _receiver(self, r):
        try:
            while True:
                m = self.mesh.recv(r)
                if m[0][0] == "bf16_activation" and self.pack_backend != "metal":
                    m = self._decode_wire_message(m)
                if m[0][0] == "stop":
                    # Rank 0 initiates the drain. Other stops only close
                    # their own FIFO receive streams.
                    if r == 0:
                        self.inq.put(m)
                    return
                self.inq.put(m)
        except BaseException as exc:  # noqa: BLE001
            self._err.append(exc)
            self.inq.put([("stop",)])

    def _sender(self, dst):
        try:
            while True:
                items = self.outq[dst].get()
                if items is None:
                    return
                if self.pack_backend != "metal" and items[0][0] in ("h", "fg_h", "cohort_h"):
                    items = self._pack_items(items)
                self.mesh.send(dst, items)
                del items  # release the scratch views before blocking on the next frame
        except BaseException as exc:  # noqa: BLE001
            self._err.append(exc)
            self.inq.put([("stop",)])

    def _drain(self):
        for q in self.outq.values():
            if not self.first:
                q.put([("stop",)])
            q.put(None)
        for writer in self.senders:
            writer.join()
        # Wait for every peer to finish its stream before any process closes
        # sockets. Stops on one TCP link cannot order data on another link.
        for reader in self.receivers:
            reader.join()
        if self._err:
            raise self._err[0]

    # -- moving layers between machines

    def _apply_plan(self, w, plan, ver):
        """Wave w is between steps: hand the layers this machine loses to their new owners and note
        the ones it must receive before the wave can run here."""
        bs = self.states[w]
        old, new = range(*self.rng[w]), range(*plan[self.rank])
        lost: dict = {}
        for L in old:
            if L not in new:
                lost.setdefault(next(r for r, (a, b) in enumerate(plan) if a <= L < b), []).append(L)
        for r, layers in lost.items():
            metas, arrays = [], []
            for L in layers:
                meta = {"L": L, "fp8": bs.fp8, "comp": None}
                arrays += [BT._np(bs.ring_kv[L]), bs.ring_pos[L]]
                if bs.fp8:
                    arrays.append(BT._np(bs.ring_scale[L]))
                    bs.ring_scale[L] = None
                bs.ring_kv[L] = None
                if L in bs.comp:  # KV source: the compressor's open group; upstream has no replica
                    c = bs.comp[L]
                    cm = {"n": c.n, "ik_n": c.ik_n, "tail": c.tail_kv is not None, "full": r < self.rank, "ik": c.ik is not None}
                    if cm["tail"]:
                        arrays += [np.array(c.tail_kv), np.array(c.tail_score)]
                    if cm["full"]:
                        arrays.append(BT._np(c.kv[:, : c.n]))
                        if cm["ik"]:
                            arrays.append(BT._np(c.ik[:, : c.ik_n]))
                    meta["comp"] = cm
                metas.append(meta)
            self.outq[r].put([("pack", w, ver, metas)] + arrays)
        if lost:
            mx.clear_cache()
        self.rng[w], self.wplan[w], self.ver[w] = plan[self.rank], plan, ver
        self.pending[w] = {L for L in new if L not in old and (ver, L) not in self.got[w]}
        self.got[w] = {g for g in self.got[w] if g[0] > ver}

    def _install(self, m):
        (_, w, ver, metas), arrays = m[0], list(m[1:])
        bs = self.states[w]
        for meta in metas:
            L = meta["L"]
            bs.ring_kv[L] = BT._mx(arrays.pop(0), not meta["fp8"])
            bs.ring_pos[L] = arrays.pop(0).copy()
            if meta["fp8"]:
                bs.ring_scale[L] = BT._mx(arrays.pop(0), True)
            cm = meta["comp"]
            if cm is not None:
                c = bs.comp[L]
                c.tail_kv, c.tail_score = (mx.array(arrays.pop(0)), mx.array(arrays.pop(0))) if cm["tail"] else (None, None)
                if cm["full"]:
                    c.kv[:, : cm["n"]] = BT._mx(arrays.pop(0), True)
                    if cm["ik"]:
                        c.ik[:, : cm["ik_n"]] = BT._mx(arrays.pop(0), True)
                assert cm["full"] or (c.n, c.ik_n) == (cm["n"], cm["ik_n"]), "downstream replica out of date"
                c.n, c.ik_n = cm["n"], cm["ik_n"]
                mx.eval(c.kv, *([c.ik] if c.ik is not None else []))
            mx.eval(bs.ring_kv[L])
            if ver == self.ver[w]:
                self.pending[w].discard(L)
            else:
                self.got[w].add((ver, L))

    def _observe(self, stats):
        """Planner: per-layer times of every stage for one wave-step -> speeds and layer costs."""
        settled = [tuple(s["range"]) for s in stats] == [tuple(x) for x in self.plan]
        for s in stats:
            t, (lo, hi) = np.array(s["layer_s"]), s["range"]
            if settled:
                self.meas[s["rank"]].append(t.sum() + s["fixed_s"])
            sp = t.sum() / self.base[lo:hi].sum()
            self.speed[s["rank"]] = sp if self.speed[s["rank"]] is None else 0.5 * self.speed[s["rank"]] + 0.5 * sp
            self.fixed[s["rank"]] = 0.5 * self.fixed[s["rank"]] + 0.5 * s["fixed_s"]
            self.base[lo:hi] = 0.7 * self.base[lo:hi] + 0.3 * t / sp
        self.base /= self.base.mean()

    def _replan(self, k):
        if k in FORCE:
            plan = parse_stages(FORCE[k], len(self.base))
            if plan != self.plan:
                self.plan, self.plan_ver = plan, self.plan_ver + 1
            return
        if not DYNAMIC or any(s is None for s in self.speed):
            return
        self.cool -= 1
        if self.cool > 0 or not all(self.meas):
            return
        # The model (a speed per machine times a cost per layer) only proposes: a machine short of
        # memory or heating up does not slow down in proportion. So a boundary moves one layer at
        # a time, the move is judged by the stage times measured after it, and a move that did not
        # help is undone and not retried for a while.
        now = max(float(np.mean(m)) for m in self.meas)
        cut = lambda plan: tuple(x[1] for x in plan[:-1])  # noqa: E731
        if self.trial is not None:
            prev, before = self.trial
            self.trial = None
            if now > (1 - GAIN / 2) * before:
                self.tabu[cut(self.plan)] = k + TABU
                self._switch(k, prev, before, now)
                return
        skip = {c for c, until in self.tabu.items() if until > k}
        bounds = [(max(a, c - 1), min(b, c + 1)) for (a, b), c in zip(self.bounds, cut(self.plan))]
        duty = [min(1.0, max(0.25, (float(np.mean(m)) - self.fixed[s]) / max(now, 1e-6))) for s, m in enumerate(self.meas)]
        plan, t = best_split(self.speed, self.base, self.fixed, bounds, skip, duty=duty, alpha=THERMAL_ALPHA)
        if plan is not None and plan != self.plan and t < (1 - GAIN) * now:
            self.trial = (self.plan, now)
            self._switch(k, plan, t, now)

    def _switch(self, k, plan, t, now):
        self.plan, self.plan_ver = plan, self.plan_ver + 1
        self.cool = 3 * len(self.states)  # a round to change over, a cold one, a measured one
        for m in self.meas:
            m.clear()
        self.plans.append((time.perf_counter(), k, plan, float(t), float(now)))

    # -- one wave through this machine's layers

    def _replace_slots(self, bs, swaps):
        for row, count, reserve in swaps:
            bs.replace_slot(row, self.reserve_states[reserve], count=count)

    @staticmethod
    def _apply_appends(bs, appends):
        for layer, kv, ik in appends:
            c = bs.comp[layer]
            if isinstance(kv, tuple):
                c.append_kv_rows(kv[0], mx.array(kv[1]).view(mx.bfloat16))
            elif kv is not None:
                c.append_kv(mx.array(kv).view(mx.bfloat16))
            if isinstance(ik, tuple):
                c.append_ik_rows(ik[0], mx.array(ik[1]).view(mx.bfloat16))
            elif ik is not None:
                c.append_ik(mx.array(ik).view(mx.bfloat16))

    @staticmethod
    def _decode_appends(tags, arrays):
        def read(tag):
            if tag == "ragged":
                return arrays.pop(0), arrays.pop(0)
            return arrays.pop(0) if tag else None

        return [(layer, read(kv), read(ik)) for layer, kv, ik in tags]

    @staticmethod
    def _encode_appends(appends, arrays):
        tags = []
        for layer, kv, ik in appends:
            codes = []
            for values in (kv, ik):
                if isinstance(values, tuple):
                    rows, payload = values
                    arrays.append(np.asarray(rows, dtype=np.int32))
                    arrays.append(payload if isinstance(payload, np.ndarray) else BT._np(payload))
                    codes.append("ragged")
                elif values is not None:
                    arrays.append(values if isinstance(values, np.ndarray) else BT._np(values))
                    codes.append(True)
                else:
                    codes.append(False)
            tags.append((layer, *codes))
        return tags

    def _run(self, w, k, h, pre_mix, hash_ids, topk, cand, appends, t_wait, stats, t_fixed=0.0, swaps=()):
        bs, st, model = self.states[w], self.model.w.experts.stats, self.model
        if not self.first and swaps and self.reserve_states is not None:
            t_sw = time.perf_counter()
            self._replace_slots(bs, swaps)
            t_fixed += time.perf_counter() - t_sw
        lo, hi = self.rng[w]
        own_src = [L for L in self.a.kv_source_layers if lo <= L < hi]
        src = max((L for L in self.a.kv_source_layers if L < lo), default=None)  # replica in force on entry
        s0, t0 = dict(st), time.perf_counter()
        self._apply_appends(bs, appends)
        for L in own_src:
            bs.comp[L].new_kv = bs.comp[L].new_ik = None
        sh = Shared()
        if src is not None:
            sh.comp = sh.index_k = bs.comp[src]
        sh.topk, sh.candidates = topk, cand
        p = bs.pos.copy() if isinstance(bs.pos, np.ndarray) else bs.pos
        layer_s = []
        nw = (w + 1) % len(self.states)
        nlo = self.rng[nw][0]
        next_wave_target = (model.layers[nlo].ffn.key, self.states[nw].last_ids.get(model.layers[nlo].ffn.key))
        with BT.routing_recorder_scope(self.routing_recorder):
            for i in range(lo, hi):
                model.layers[i].ffn.next_moe = self.next_moe[i] if i + 1 < hi else None
                t1 = time.perf_counter()
                nxt = (model.layers[i + 1].ffn.key, bs.last_ids.get(model.layers[i + 1].ffn.key)) if i + 1 < hi else next_wave_target
                h, pre_mix = BT.step_layers(model, bs, h, pre_mix, sh, hash_ids, i, i + 1, next_target=nxt,
                                            invariant=self.invariant_moe, step_idx=k, wave_idx=w)
                bs.pos = p.copy() if isinstance(p, np.ndarray) else p
                mx.eval(h, pre_mix)
                layer_s.append(time.perf_counter() - t1)
        bs.pos = p + 1
        t1 = time.perf_counter()
        if self.last:
            toks = np.array(BT.step_end(model, h, pre_mix, self.sampler)).astype(np.int32)
            if self.routing_recorder is not None:
                self.routing_recorder.attach_tokens(k, w, toks)
            me = {"rank": self.rank, "range": (lo, hi), "layer_s": layer_s, "fixed_s": time.perf_counter() - t1 + t_fixed}
            self.tokens[(w, k)] = toks
            self.done_at.append((time.perf_counter(), w, k))
            full_stats = stats + [me]
            self.outq[0].put([("tok", w, k + 1, full_stats), toks])
            if self.ui_rank is not None:
                sub = toks[self.ui_indices] if self.ui_indices is not None else toks[:64]
                if self.ui_rank == self.rank:
                    self.inq.put([("ui_tok", w, k, full_stats), sub])
                else:
                    self.outq[self.ui_rank].put([("ui_tok", w, k, full_stats), sub])
        else:
            mine = [(L, bs.comp[L].new_kv, bs.comp[L].new_ik) for L in own_src]
            arrays = [BT._wire_view(h), np.asarray(pre_mix)]
            flags = {"hash": hash_ids is not None, "topk": sh.topk is not None, "cand": sh.candidates is not None, "app": [],
                     "ver": self.ver[w]}
            if swaps:
                flags["swaps"] = list(swaps)
            if hash_ids is not None:
                arrays.append(np.asarray(hash_ids))
            if sh.topk is not None:
                arrays.append(np.array(sh.topk))
            if sh.candidates is not None:
                arrays.append(np.array(sh.candidates))
            flags["app"] = self._encode_appends(list(appends) + mine, arrays)
            flags["stats"] = stats + [{"rank": self.rank, "range": (lo, hi), "layer_s": layer_s, "fixed_s": time.perf_counter() - t1 + t_fixed}]
            self._enqueue_activation(self.rank + 1, [("h", w, k, flags)] + arrays)
        s = st
        self.log.append({"wave": w, "k": k, "s": time.perf_counter() - t0 + t_fixed, "idle_s": t_wait, "GB": (s["bytes"] - s0["bytes"]) / 1e9,
                         "ssd_wait_s": s["wait_s"] - s0["wait_s"], "t": time.perf_counter(), "range": (lo, hi)})

    def _wave_input(self, w, k, toks):
        swaps = ()
        if k > 0 and self.on_wave_step is not None:
            toks, swaps = self.on_wave_step(w, k, toks)
            self._replace_slots(self.states[w], swaps)
        return (*BT.step_begin(self.model, self.states[w], toks), swaps)

    def _begin(self, w, k, toks, t_wait):
        t0 = time.perf_counter()
        h, pre_mix, hash_ids, swaps = self._wave_input(w, k, toks)
        mx.eval(h)
        self._run(w, k, h, pre_mix, hash_ids, None, None, [], t_wait, [], time.perf_counter() - t0, swaps=swaps)

    def _unpack(self, m):
        (_, w, k, flags), arrays = m[0], list(m[1:])
        h = mx.array(arrays.pop(0)).view(mx.bfloat16)
        pre_mix = mx.array(arrays.pop(0))
        hash_ids = arrays.pop(0) if flags["hash"] else None
        topk = mx.array(arrays.pop(0)) if flags["topk"] else None
        cand = mx.array(arrays.pop(0)) if flags["cand"] else None
        appends = self._decode_appends(flags["app"], arrays)
        swaps = tuple(flags.get("swaps", ()))
        return w, k, h, pre_mix, hash_ids, topk, cand, appends, swaps

    def _ready(self, w) -> bool:
        m = self.held.get(w)
        if m is None or self.pending[w]:
            return False
        return m[0][0] == "tok" or m[0][3]["ver"] == self.ver[w]

    def _collect_ready_waves(self, first_w: int, first_m) -> tuple[list[tuple[int, list]], float]:
        """#26: collect already-ready same-layer waves within a short deadline anchored to the
        oldest ready wave (`first_w`). Never stalls network `_receiver` threads; any unrelated
        messages popped during the peek are buffered in `self._pending_msgs` in exact arrival order.
        """
        group = [(first_w, first_m)]
        if self.coalesce_mode == "off" or self.ready_coalesce_max_waves <= 1 or len(self.states) <= 1:
            return group, 0.0
        base_kind = first_m[0][0]
        base_rng = self.rng[first_w]
        t_start = time.perf_counter()
        deadline = t_start + self.ready_coalesce_ms / 1000.0

        def _scan_held():
            for cw in sorted(list(self.held)):
                if len(group) >= self.ready_coalesce_max_waves:
                    break
                if cw == first_w or not self._ready(cw):
                    continue
                cm = self.held[cw]
                if cm[0][0] == base_kind and self.rng[cw] == base_rng:
                    group.append((cw, self.held.pop(cw)))

        _scan_held()
        while len(group) < self.ready_coalesce_max_waves:
            if self._pending_msgs:
                break
            try:
                raw_m = self.inq.get_nowait()
            except queue.Empty:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                try:
                    raw_m = self.inq.get(timeout=rem)
                except queue.Empty:
                    break
            if self._err:
                raise self._err[0]
            dec_m = self._decode_wire_message(raw_m)
            kind = dec_m[0][0]
            if kind == base_kind and kind == "h":
                cw = dec_m[0][1]
                if (cw not in {gw for gw, _ in group} and not self.pending[cw]
                        and dec_m[0][3]["ver"] == self.ver[cw] and self.rng[cw] == base_rng):
                    group.append((cw, dec_m))
                    continue
            # Preserve exact ordering for pack/plan/tok/ui_tok/stop or non-matching waves.
            self._pending_msgs.append(dec_m)
            if kind == "stop":
                break
        return group, time.perf_counter() - t_start

    def _run_ready_group(self, group: list[tuple[int, list]], t_idle: float, window_wait_s: float) -> None:
        """#26: execute multiple independently ready same-layer waves without forming a cohort barrier.

        Each wave retains its own BatchState, position, ring KV, compressor state, and outgoing
        wire frame. Only the MoE layer optionally shares resident slots (`slots_only`) or merges
        computation (`merge_compute`) via `BT.coalesce_moe_waves`.
        """
        from .model.model import Block
        from .model.ops import rms_norm

        if len(group) == 1:
            w, m = group[0]
            if m[0][0] == "tok":
                self._begin(w, m[0][2], m[1].tolist(), t_idle)
            else:
                (*up_args, swaps) = self._unpack(m)
                self._run(*up_args, t_idle, m[0][3]["stats"], swaps=swaps)
            return

        model, a, eps = self.model, self.a, self.model.a.norm_eps
        st = model.w.experts.stats
        hc_post = BT._hc_post_rows if BT.HC_FAST else Block.hc_post
        s0, t0 = dict(st), time.perf_counter()
        lo, hi = self.rng[group[0][0]]
        own_src = [L for L in a.kv_source_layers if lo <= L < hi]
        src = max((L for L in a.kv_source_layers if L < lo), default=None)

        meta = []
        for w, m in group:
            bs = self.states[w]
            t_fixed = 0.0
            if m[0][0] == "tok":
                tf0 = time.perf_counter()
                h, pre_mix, hash_ids, swaps = self._wave_input(w, m[0][2], m[1].tolist())
                mx.eval(h)
                t_fixed = time.perf_counter() - tf0
                k, topk, cand, appends, stats = m[0][2], None, None, [], []
            else:
                _, k, h, pre_mix, hash_ids, topk, cand, appends, swaps = self._unpack(m)
                stats = m[0][3]["stats"]
                if not self.first and swaps and self.reserve_states is not None:
                    tf0 = time.perf_counter()
                    self._replace_slots(bs, swaps)
                    t_fixed = time.perf_counter() - tf0
            self._apply_appends(bs, appends)
            for L in own_src:
                bs.comp[L].new_kv = bs.comp[L].new_ik = None
            sh = Shared()
            if src is not None:
                sh.comp = sh.index_k = bs.comp[src]
            sh.topk, sh.candidates = topk, cand
            p = bs.pos.copy() if isinstance(bs.pos, np.ndarray) else bs.pos
            meta.append({
                "w": w, "k": k, "bs": bs, "h": h, "pre_mix": pre_mix, "hash_ids": hash_ids,
                "sh": sh, "appends": appends, "stats": stats, "swaps": swaps, "p": p,
                "t_fixed": t_fixed, "layer_s": [],
            })

        step_map = {d["w"]: d["k"] for d in meta}
        wave_last_ids = {d["w"]: d["bs"].last_ids for d in meta}
        with BT.routing_recorder_scope(self.routing_recorder):
            for i in range(lo, hi):
                layer = model.layers[i]
                t_lay = time.perf_counter()
                ffn = layer.ffn
                if not hasattr(ffn, "_rs_c"):
                    ffn._rs_c = mx.compile(ffn._route_shared)
                moe_items = []
                saved_attn = []
                for d in meta:
                    x_w, pm_w = d["h"], d["pre_mix"]
                    if layer.engram is not None:
                        x_w = layer.engram(x_w, d["hash_ids"][:, a.engram_layer_ids.index(i)], None)
                    apre, apost, acomb = layer.hc_mixes(x_w, "attn")
                    h_in = rms_norm(layer.hc_pre(x_w, pm_w), layer.attn_norm, eps)
                    h_att = BT._attention(layer.attn, h_in, d["p"], d["bs"], i, d["sh"])
                    x_w = hc_post(h_att, x_w, apost, acomb)
                    fpre, fpost, fcomb = layer.hc_mixes(x_w, "ffn")
                    h_ffn = rms_norm(layer.hc_pre(x_w, apre), layer.ffn_norm, eps)
                    bias = ffn._bias(h_ffn, None)
                    w_rt, idx_rt, xq, y = ffn._rs_c(h_ffn, bias)
                    moe_items.append((d["w"], h_ffn, xq, w_rt, np.array(idx_rt).astype(np.int64), y))
                    saved_attn.append((x_w, fpre, fpost, fcomb))
                nxt = (model.layers[i + 1].ffn.key, meta[0]["bs"].last_ids.get(model.layers[i + 1].ffn.key)) if i + 1 < hi else None
                if hasattr(ffn.experts, "get_slots"):
                    moe_outs = BT.coalesce_moe_waves(
                        ffn,
                        moe_items,
                        mode=self.coalesce_mode,
                        invariant=self.invariant_moe,
                        step_map=step_map,
                        layer_idx=i,
                        wave_last_ids=wave_last_ids,
                        next_target=nxt,
                        overlap_tracker=self.ready_overlap,
                        window_wait_s=window_wait_s if i == lo else 0.0,
                    )
                else:
                    moe_outs = [ffn(it[1]) for it in moe_items]
                for d, (x_w, fpre, fpost, fcomb), h_moe in zip(meta, saved_attn, moe_outs, strict=True):
                    d["h"] = hc_post(h_moe.astype(x_w.dtype), x_w, fpost, fcomb)
                    d["pre_mix"] = fpre
                mx.eval(*[d["h"] for d in meta], *[d["pre_mix"] for d in meta])
                dt_lay = (time.perf_counter() - t_lay) / len(meta)
                for d in meta:
                    d["layer_s"].append(dt_lay)

        dt_total = time.perf_counter() - t0
        gb_share = (st["bytes"] - s0["bytes"]) / 1e9 / len(meta)
        wait_share = (st["wait_s"] - s0["wait_s"]) / len(meta)
        for d in meta:
            w, k, bs, sh = d["w"], d["k"], d["bs"], d["sh"]
            bs.pos = d["p"] + 1
            t1 = time.perf_counter()
            if self.last:
                toks = np.array(BT.step_end(model, d["h"], d["pre_mix"], self.sampler)).astype(np.int32)
                if self.routing_recorder is not None:
                    self.routing_recorder.attach_tokens(k, w, toks)
                me = {"rank": self.rank, "range": (lo, hi), "layer_s": d["layer_s"],
                      "fixed_s": time.perf_counter() - t1 + d["t_fixed"]}
                self.tokens[(w, k)] = toks
                self.done_at.append((time.perf_counter(), w, k))
                full_stats = d["stats"] + [me]
                self.outq[0].put([("tok", w, k + 1, full_stats), toks])
                if self.ui_rank is not None:
                    sub = toks[self.ui_indices] if self.ui_indices is not None else toks[:64]
                    if self.ui_rank == self.rank:
                        self.inq.put([("ui_tok", w, k, full_stats), sub])
                    else:
                        self.outq[self.ui_rank].put([("ui_tok", w, k, full_stats), sub])
            else:
                mine = [(L, bs.comp[L].new_kv, bs.comp[L].new_ik) for L in own_src]
                arrays = [BT._wire_view(d["h"]), np.asarray(d["pre_mix"])]
                flags = {"hash": d["hash_ids"] is not None, "topk": sh.topk is not None, "cand": sh.candidates is not None,
                         "app": [], "ver": self.ver[w]}
                if d["swaps"]:
                    flags["swaps"] = list(d["swaps"])
                if d["hash_ids"] is not None:
                    arrays.append(np.asarray(d["hash_ids"]))
                if sh.topk is not None:
                    arrays.append(np.array(sh.topk))
                if sh.candidates is not None:
                    arrays.append(np.array(sh.candidates))
                flags["app"] = self._encode_appends(list(d["appends"]) + mine, arrays)
                flags["stats"] = d["stats"] + [{"rank": self.rank, "range": (lo, hi), "layer_s": d["layer_s"],
                                                "fixed_s": time.perf_counter() - t1 + d["t_fixed"]}]
                self._enqueue_activation(self.rank + 1, [("h", w, k, flags)] + arrays)
            self.log.append({
                "wave": w, "k": k, "s": dt_total / len(meta) + d["t_fixed"], "idle_s": t_idle / len(meta),
                "GB": gb_share, "ssd_wait_s": wait_share, "t": time.perf_counter(), "range": (lo, hi),
                "coalesced_waves": len(meta), "window_wait_s": window_wait_s,
            })

    def run(self, steps: int, first_tokens=None, on_step=None, on_tokens=None):
        """Decode `steps` tokens per row of every wave. first_tokens (first machine): one id list
        per wave. Returns when the pipeline has drained."""
        if self.first:
            for w, toks in enumerate(first_tokens):
                self._begin(w, 0, toks, 0.0)
        live, t_idle = len(self.states), 0.0
        # UI and stop can now arrive over independent links in either order.
        remaining_ui = live * steps if self.rank == self.ui_rank else 0
        stopped = False
        while True:
            t0 = time.perf_counter()
            if self._pending_msgs:
                m = self._pending_msgs.popleft()
            else:
                m = self.inq.get()
            dt_wait = time.perf_counter() - t0
            if self._err:
                raise self._err[0]
            m = self._decode_wire_message(m)
            kind = m[0][0]
            if kind == "ui_tok":
                remaining_ui -= 1
                if on_tokens is not None:
                    _, uw, uk, ustats = m[0]
                    on_tokens(uw, uk, m[1], ustats)
                if stopped and not remaining_ui:
                    break
                continue
            t_idle += dt_wait
            if kind == "stop":
                stopped = True
                if remaining_ui:
                    continue
                break
            if kind == "pack":
                self._install(m)
                w = m[0][1]
            elif kind == "plan":
                _, w, ver, plan = m[0]
                self._apply_plan(w, plan, ver)
            elif kind == "tok":  # first machine: the last one sampled token k for wave w
                _, w, k, stats = m[0]
                self._observe(stats)
                if k >= steps:
                    live -= 1
                    if live == 0:
                        for r in self.mesh.peers:
                            self.outq[r].put([("stop",)])
                        stopped = True
                        if not remaining_ui:
                            break
                    continue
                self._replan(k)
                if self.ver[w] != self.plan_ver:
                    for r in self.mesh.peers:
                        self.outq[r].put([("plan", w, self.plan_ver, self.plan)])
                    self._apply_plan(w, self.plan, self.plan_ver)
                self.held[w] = m
            else:
                w = m[0][1]
                self.held[w] = m
            if not self._ready(w):
                continue
            m = self.held.pop(w)
            if self.coalesce_mode != "off":
                ready_group, win_wait = self._collect_ready_waves(w, m)
                if len(ready_group) > 1:
                    self._run_ready_group(ready_group, t_idle, win_wait)
                    t_idle = 0.0
                    if on_step is not None:
                        for entry in self.log[-len(ready_group):]:
                            on_step(entry)
                    continue
            if self.shadow_cohort and len(self.states) > 1 and hasattr(self.model.w.experts, "set_wave_shield"):
                nxt_w = (w ^ 1) if ((w ^ 1) < len(self.states) and (w ^ 1) in self.held) else ((w + 1) % len(self.states))
                self.model.w.experts.set_wave_shield(self.states[nxt_w].last_ids)
            if m[0][0] == "tok":
                self._begin(w, m[0][2], m[1].tolist(), t_idle)
            else:
                (*up_args, swaps) = self._unpack(m)
                self._run(*up_args, t_idle, m[0][3]["stats"], swaps=swaps)
            t_idle = 0.0
            if on_step is not None:
                on_step(self.log[-1])
        self._drain()

    def _run_flexgen_superbatch(self, k, hs, pre_mixes, hash_list, topks, cands, appends_list, t_wait,
                                t_fixed=0.0, first_wave=0, *, wave_swaps):
        """A weight-major sweep over one cohort; each layer reads the union of its experts."""
        from .model.model import Block
        from .model.ops import rms_norm

        w_cnt = len(hs)
        states = self.states[first_wave:first_wave + w_cnt]
        circulating = w_cnt < len(self.states)
        st, model, a = self.model.w.experts.stats, self.model, self.a
        eps = a.norm_eps
        hc_post = BT._hc_post_rows if BT.HC_FAST else Block.hc_post
        lo, hi = self.rng[first_wave]
        own_src = [L for L in a.kv_source_layers if lo <= L < hi]
        src = max((L for L in a.kv_source_layers if L < lo), default=None)
        s0, t0 = dict(st), time.perf_counter()

        shs = []
        for w, bs in enumerate(states):
            if not self.first and wave_swaps[w]:
                self._replace_slots(bs, wave_swaps[w])
            self._apply_appends(bs, appends_list[w])
            for L in own_src:
                bs.comp[L].new_kv = bs.comp[L].new_ik = None
            sh = Shared()
            if src is not None:
                sh.comp = sh.index_k = bs.comp[src]
            sh.topk, sh.candidates = topks[w], cands[w]
            shs.append(sh)

        positions = [bs.pos for bs in states]
        b_rows = states[0].B
        x_cat = mx.concatenate(hs, axis=0)
        pm_cat = mx.concatenate(pre_mixes, axis=0)
        for i in range(lo, hi):
            layer = model.layers[i]
            if layer.engram is not None:
                hid_cat = np.concatenate([hm[:, a.engram_layer_ids.index(i)] for hm in hash_list], axis=0)
                x_cat = layer.engram(x_cat, hid_cat, None)
            attn_pre, attn_post, attn_comb = layer.hc_mixes(x_cat, "attn", decode=True)
            h_in = rms_norm(layer.hc_pre(x_cat, pm_cat), layer.attn_norm, eps)
            attn_outs = [
                BT._attention(layer.attn, h_in[w * b_rows : (w + 1) * b_rows], positions[w], states[w], i, shs[w])
                for w in range(w_cnt)
            ]
            x_cat = hc_post(mx.concatenate(attn_outs, axis=0), x_cat, attn_post, attn_comb)
            ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(x_cat, "ffn", decode=True)
            h_ffn = rms_norm(layer.hc_pre(x_cat, attn_pre), layer.ffn_norm, eps)
            ffn = layer.ffn
            if not hasattr(ffn, "_rs_c"):
                ffn._rs_c = mx.compile(ffn._route_shared)
            if (not self.invariant_moe and self.routing_recorder is None and h_ffn.shape[0] == 1) or not hasattr(ffn.experts, "get_slots"):
                h_moe = ffn(h_ffn)
            else:
                bias = ffn._bias(h_ffn, None)
                w_rt, idx_rt, xq, y = ffn._rs_c(h_ffn, bias)
                router_scores = None
                if self.routing_recorder is not None and hasattr(ffn, "gate_w"):
                    router_scores = mx.sqrt(mx.logaddexp(h_ffn.astype(mx.float32) @ ffn.gate_w.T, 0.0)) + bias
                nxt = (model.layers[i + 1].ffn.key, states[0].last_ids.get(model.layers[i + 1].ffn.key)) if i + 1 < hi else None
                with BT.routing_recorder_scope(self.routing_recorder):
                    h_moe = BT._moe_rows(ffn, h_ffn, xq, w_rt, np.array(idx_rt).astype(np.int64), y,
                                         last_ids=states[0].last_ids, next_target=nxt,
                                         invariant=self.invariant_moe, step_idx=k, wave_idx=first_wave,
                                         layer_idx=i, router_scores=router_scores).astype(h_ffn.dtype)
            x_cat = hc_post(h_moe, x_cat, ffn_post, ffn_comb)
            pm_cat = ffn_pre
            mx.eval(x_cat, pm_cat)

        for bs, p in zip(states, positions, strict=True):
            bs.pos = p + 1

        if self.last:
            tok_arrs = []
            for w in range(w_cnt):
                tw = np.array(BT.step_end(model, x_cat[w * b_rows : (w + 1) * b_rows],
                                          pm_cat[w * b_rows : (w + 1) * b_rows], self.sampler)).astype(np.int32)
                self.tokens[(first_wave + w, k)] = tw
                tok_arrs.append(tw)
            now = time.perf_counter()
            for w in range(w_cnt):
                self.done_at.append((now, first_wave + w, k))
            header = ("cohort_tok", first_wave, k + 1) if circulating else ("fg_tok", k + 1)
            self.outq[0].put([header] + tok_arrs)
        else:
            arrays = [BT._wire_view(x_cat), np.asarray(pm_cat)]
            w_flags = []
            for w in range(w_cnt):
                bs, sh, hm = states[w], shs[w], hash_list[w]
                mine = [(L, bs.comp[L].new_kv, bs.comp[L].new_ik) for L in own_src]
                fl = {"hash": hm is not None, "topk": sh.topk is not None, "cand": sh.candidates is not None, "app": []}
                if wave_swaps[w]:
                    fl["swaps"] = wave_swaps[w]
                if hm is not None:
                    arrays.append(np.asarray(hm))
                if sh.topk is not None:
                    arrays.append(np.array(sh.topk))
                if sh.candidates is not None:
                    arrays.append(np.array(sh.candidates))
                fl["app"] = self._encode_appends(list(appends_list[w]) + mine, arrays)
                w_flags.append(fl)
            header = ("cohort_h", first_wave, k, w_flags) if circulating else ("fg_h", k, w_flags)
            self._enqueue_activation(self.rank + 1, [header] + arrays)
        dt = time.perf_counter() - t0 + t_fixed
        gb = (st["bytes"] - s0["bytes"]) / 1e9
        wait_s = st["wait_s"] - s0["wait_s"]
        self.log.append({"wave": first_wave, "k": k, "s": dt / w_cnt, "super_s": dt, "idle_s": t_wait / w_cnt,
                         "super_idle_s": t_wait, "GB": gb / w_cnt, "super_GB": gb,
                         "ssd_wait_s": wait_s / w_cnt, "t": time.perf_counter(), "range": (lo, hi)})

    def run_flexgen(self, steps: int, first_tokens=None, on_step=None, *, cohort_size=None):
        """Run a full weight-major sweep, or circulate smaller independent cohorts."""
        w_cnt = len(self.states)
        width = w_cnt if cohort_size is None else cohort_size
        if width < 1 or w_cnt % width:
            raise ValueError("cohort size must divide the number of waves")
        b_rows = self.states[0].B
        live = w_cnt // width

        def begin(first_wave, k, ids, t_idle):
            started = time.perf_counter()
            beg = [self._wave_input(w, k, tokens) for w, tokens in
                   zip(range(first_wave, first_wave + width), ids, strict=True)]
            hs, pms, hids, swaps = zip(*beg)
            mx.eval(*hs)
            self._run_flexgen_superbatch(k, hs, pms, hids, [None] * width, [None] * width,
                                         [[] for _ in range(width)], t_idle, time.perf_counter() - started,
                                         first_wave=first_wave, wave_swaps=swaps)

        if self.first:
            for first_wave in range(0, w_cnt, width):
                begin(first_wave, 0, first_tokens[first_wave:first_wave + width], 0.0)
                if on_step is not None:
                    on_step(self.log[-1])
        t_idle = 0.0
        while True:
            t0 = time.perf_counter()
            m = self.inq.get()
            t_idle += time.perf_counter() - t0
            if self._err:
                raise self._err[0]
            m = self._decode_wire_message(m)
            kind = m[0][0]
            if kind == "stop":
                break
            if kind in ("fg_tok", "cohort_tok"):
                first_wave, k = (0, m[0][1]) if kind == "fg_tok" else m[0][1:]
                if k >= steps:
                    live -= 1
                    if live == 0:
                        for r in self.mesh.peers:
                            self.outq[r].put([("stop",)])
                        break
                    continue
                begin(first_wave, k, [tokens.tolist() for tokens in m[1:]], t_idle)
            elif kind in ("fg_h", "cohort_h"):
                first_wave, k, w_flags = (0, *m[0][1:]) if kind == "fg_h" else m[0][1:]
                arrays = list(m[1:])
                x_cat = mx.array(arrays.pop(0)).view(mx.bfloat16)
                pm_cat = mx.array(arrays.pop(0))
                hs = [x_cat[w * b_rows : (w + 1) * b_rows] for w in range(width)]
                pms = [pm_cat[w * b_rows : (w + 1) * b_rows] for w in range(width)]
                hids, topks, cands, apps, swaps = [], [], [], [], []
                for fl in w_flags:
                    hids.append(arrays.pop(0) if fl["hash"] else None)
                    topks.append(mx.array(arrays.pop(0)) if fl["topk"] else None)
                    cands.append(mx.array(arrays.pop(0)) if fl["cand"] else None)
                    apps.append(self._decode_appends(fl["app"], arrays))
                    swaps.append(fl.get("swaps", ()))
                self._run_flexgen_superbatch(k, hs, pms, hids, topks, cands, apps, t_idle,
                                             first_wave=first_wave, wave_swaps=swaps)
            t_idle = 0.0
            if on_step is not None:
                on_step(self.log[-1])
        self._drain()
