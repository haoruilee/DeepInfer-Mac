"""Record the routed experts of every multi-row MoE call (batch._moe_rows) for offline working-set
analysis (experiments/analysis/routing.py): which experts each row of each wave picked at every
decode step and layer. Calls with more than `max_rows` rows keep only the distinct ids and their
counts, which is enough for coverage and cache replay but not for per-row sibling overlap.
Single-row steps take the model's one-sequence MoE path and are not recorded.

    trace = RoutingTrace(max_rows=1024).install()       # before prefill
    trace.wrap_stage(PL.Stage)                          # pipeline: tags calls with (wave, step)
    trace.mark(wave, step)                              # single machine: before each step
    trace.save(path, meta)
"""

from __future__ import annotations

import json

import numpy as np

from deepinfer_mac import batch as BT

PHASES = {"prefill": 0, "decode": 1}


class RoutingTrace:
    def __init__(self, max_rows: int = 1024, keep_prefill: bool = False):
        self.max_rows, self.keep_prefill = max_rows, keep_prefill
        self.phase, self.wave, self.step = "prefill", -1, -1
        self.calls: list[tuple[int, int, int, int, int, int, int]] = []  # phase, wave, step, layer, rows, kind, n
        self.full: list[np.ndarray] = []  # kind 0: [rows, topk] uint16
        self.uniq: list[np.ndarray] = []  # kind 1: distinct ids uint16
        self.cnt: list[np.ndarray] = []  # kind 1: their row counts uint32
        self._orig = None

    def install(self) -> "RoutingTrace":
        orig = self._orig = BT._moe_rows

        def wrapped(ffn, x, xq, w, idx_np, y, *args, **kw):
            self.record(ffn.key, idx_np)
            return orig(ffn, x, xq, w, idx_np, y, *args, **kw)

        BT._moe_rows = wrapped
        return self

    def uninstall(self) -> None:
        if self._orig is not None:
            BT._moe_rows = self._orig
            self._orig = None

    def wrap_stage(self, stage_cls) -> None:
        """Tag pipeline calls with the wave-step that Stage._run(w, k, ...) is processing."""
        orig_run = stage_cls._run
        trace = self

        def _run(st, w, k, *args, **kw):
            trace.mark(w, k)
            return orig_run(st, w, k, *args, **kw)

        stage_cls._run = _run

    def mark(self, wave: int, step: int) -> None:
        self.phase, self.wave, self.step = "decode", int(wave), int(step)

    def record(self, key: str, idx_np) -> None:
        if not (isinstance(key, str) and key.startswith("L") and key[1:].isdigit()):
            return
        if self.phase == "prefill" and not self.keep_prefill:
            return
        idx = np.asarray(idx_np)
        layer, rows = int(key[1:]), int(idx.shape[0])
        if rows <= self.max_rows:
            self.full.append(idx.astype(np.uint16, copy=True))
            kind, n = 0, idx.size
        else:
            flat = idx.reshape(-1)
            u, c = np.unique(flat[flat >= 0], return_counts=True)
            self.uniq.append(u.astype(np.uint16))
            self.cnt.append(c.astype(np.uint32))
            kind, n = 1, u.size
        self.calls.append((PHASES[self.phase], self.wave, self.step, layer, rows, kind, int(n)))

    def save(self, path: str, meta: dict | None = None) -> None:
        topk = self.full[0].shape[1] if self.full else 0
        np.savez_compressed(
            path,
            calls=np.array(self.calls, dtype=np.int32).reshape(-1, 7),
            full=np.concatenate([a.reshape(-1) for a in self.full]) if self.full else np.zeros(0, np.uint16),
            uniq=np.concatenate(self.uniq) if self.uniq else np.zeros(0, np.uint16),
            cnt=np.concatenate(self.cnt) if self.cnt else np.zeros(0, np.uint32),
            topk=np.int32(topk),
            meta=np.array(json.dumps(meta or {})),
        )
