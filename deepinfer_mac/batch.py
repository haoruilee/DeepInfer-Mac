"""Lockstep batched decode: B sequences that share a prompt advance one token per step together.

Single-sequence decode streams ~2 GB of experts from the SSD per token. Decoding B sequences at
once reads each layer's *union* of routed experts once per step, and that union saturates
(scripts/cluster_study.py: 3.5 GB/token at B=1 falls to 0.15 GB/token at B=1024), so the run turns
compute-bound and the aggregate token rate grows with B. The use cases are parallel sampling from one
prompt: best-of-N, self-consistency, RL rollouts, synthetic data.

All B sequences sit at the same position, so their per-sequence state is stacked along a leading
batch axis: sliding-window rings [B, win, D], compressed KV and indexer keys [B, groups, D]. Every
row-wise part of the model (projections, mHC, norms, MoE, head) runs as one B-row call. The MoE uses
the prefill path, which works through the layer's experts in slab-sized groups. Attention mirrors
`Attention.__call__` for one query per sequence over that sequence's own keys.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from .model import ops
from .model.model import Block, SeqState, Shared, select_candidate_blocks, topk_positions
from .model.ops import fp4_act_quant, index_head_sum, rms_norm, rope_tail


class BatchComp:
    """A KV source layer's compressor state for B sequences, with room for `cap` groups."""

    def __init__(self, c, B: int, cap: int):
        self.ratio, self.n = c.ratio, c.kv.n
        self.kv = mx.zeros((B, cap, c.kv.dim), dtype=mx.bfloat16)
        if self.n:
            self.kv[:, : self.n] = mx.broadcast_to(c.kv.view()[None].astype(mx.bfloat16), (B, self.n, self.kv.shape[2]))
        self.ik, self.ik_n = None, 0
        if c.index_k is not None:
            self.ik_n = c.index_k.n
            self.ik = mx.zeros((B, cap, c.index_k.buf.shape[1]), dtype=mx.bfloat16)
            if self.ik_n:
                self.ik[:, : self.ik_n] = mx.broadcast_to(c.index_k.view()[None].astype(mx.bfloat16), (B, self.ik_n, self.ik.shape[2]))
        bc = lambda t: None if t is None else mx.broadcast_to(t[None], (B, *t.shape))  # noqa: E731
        self.tail_kv, self.tail_score = bc(c.tail_kv), bc(c.tail_score)

    new_kv = new_ik = None  # rows appended by the current step (a layer pipeline forwards them)

    def append_kv(self, x):
        self.new_kv = x.astype(mx.bfloat16)
        self.kv[:, self.n] = self.new_kv
        self.n += 1

    def append_ik(self, x):
        self.new_ik = x.astype(mx.bfloat16)
        self.ik[:, self.ik_n] = self.new_ik
        self.ik_n += 1


class RaggedComp:
    """Per-sequence ragged compressor state for B sequences at unequal token positions/phases."""

    def __init__(self, sts: list[SeqState], repeats: list[int], layer_id: int, cap: int):
        B = sum(repeats)
        c0 = sts[0].comp[layer_id]
        self.ratio = c0.ratio
        kv_dim = c0.kv.dim
        self.kv = mx.zeros((B, cap, kv_dim), dtype=mx.bfloat16)
        self.n_vec = np.zeros(B, dtype=np.int32)
        self.ik = None
        self.ik_n_vec = None
        if c0.index_k is not None:
            ik_dim = c0.index_k.buf.shape[1]
            self.ik = mx.zeros((B, cap, ik_dim), dtype=mx.bfloat16)
            self.ik_n_vec = np.zeros(B, dtype=np.int32)
        sc_dim = next((s.comp[layer_id].tail_score.shape[-1] for s in sts if s.comp[layer_id].tail_score is not None), 1)
        self.tail_kv = mx.zeros((B, self.ratio, kv_dim), dtype=mx.float32) if self.ratio > 1 else None
        self.tail_score = mx.zeros((B, self.ratio, sc_dim), dtype=mx.float32) if self.ratio > 1 else None
        self.tail_len = np.zeros(B, dtype=np.int32)
        r0 = 0
        for st, rep in zip(sts, repeats):
            r1 = r0 + rep
            self.load_range(r0, r1, st.comp[layer_id])
            r0 = r1

    new_kv = new_ik = None

    def load_range(self, r0: int, r1: int, cm) -> None:
        rep = r1 - r0
        kv_dim = self.kv.shape[2]
        self.n_vec[r0:r1] = cm.kv.n
        if cm.kv.n:
            self.kv[r0:r1, : cm.kv.n] = mx.broadcast_to(cm.kv.view()[None].astype(mx.bfloat16), (rep, cm.kv.n, kv_dim))
        if self.ik is not None and cm.index_k is not None:
            self.ik_n_vec[r0:r1] = cm.index_k.n
            if cm.index_k.n:
                ik_dim = self.ik.shape[2]
                self.ik[r0:r1, : cm.index_k.n] = mx.broadcast_to(
                    cm.index_k.view()[None].astype(mx.bfloat16), (rep, cm.index_k.n, ik_dim)
                )
        if self.ratio > 1:
            if cm.tail_kv is not None and cm.tail_kv.shape[0] > 0:
                tl = cm.tail_kv.shape[0]
                if cm.tail_score.shape[-1] != self.tail_score.shape[-1]:
                    new_ts = mx.zeros((self.kv.shape[0], self.ratio, cm.tail_score.shape[-1]), dtype=mx.float32)
                    self.tail_score = new_ts
                self.tail_kv[r0:r1, :tl] = mx.broadcast_to(cm.tail_kv[None].astype(mx.float32), (rep, tl, kv_dim))
                self.tail_score[r0:r1, :tl] = mx.broadcast_to(
                    cm.tail_score[None].astype(mx.float32), (rep, tl, self.tail_score.shape[-1])
                )
                self.tail_len[r0:r1] = tl
            else:
                self.tail_len[r0:r1] = 0

    def select_rows(self, rows_np: np.ndarray, rows_mx: mx.array) -> None:
        self.kv = self.kv[rows_mx]
        mx.eval(self.kv)
        self.n_vec = self.n_vec[rows_np]
        if self.ik is not None:
            self.ik = self.ik[rows_mx]
            mx.eval(self.ik)
            self.ik_n_vec = self.ik_n_vec[rows_np]
        if self.tail_kv is not None:
            self.tail_kv, self.tail_score = self.tail_kv[rows_mx], self.tail_score[rows_mx]
            mx.eval(self.tail_kv, self.tail_score)
        self.tail_len = self.tail_len[rows_np]
        self.new_kv = self.new_ik = None

    def append_kv_rows(self, rows_np: np.ndarray, x: mx.array) -> None:
        rows_np = np.asarray(rows_np, dtype=np.int32)
        if rows_np.size == 0:
            self.new_kv = None
            return
        xb = x.astype(mx.bfloat16)
        self.new_kv = (rows_np, xb)
        r_mx = mx.array(rows_np, dtype=mx.int32)
        c_mx = mx.array(self.n_vec[rows_np], dtype=mx.int32)
        self.kv[r_mx, c_mx] = xb
        self.n_vec[rows_np] += 1

    def append_ik_rows(self, rows_np: np.ndarray, x: mx.array) -> None:
        rows_np = np.asarray(rows_np, dtype=np.int32)
        if rows_np.size == 0:
            self.new_ik = None
            return
        xb = x.astype(mx.bfloat16)
        self.new_ik = (rows_np, xb)
        r_mx = mx.array(rows_np, dtype=mx.int32)
        c_mx = mx.array(self.ik_n_vec[rows_np], dtype=mx.int32)
        self.ik[r_mx, c_mx] = xb
        self.ik_n_vec[rows_np] += 1


FP8_RINGS = os.environ.get("BT_FP8_RINGS", "1") == "1"


def _fp8_encode(kv: mx.array):
    """The window KV is fp8-fake-quantized (act_quant: e4m3 values times a power-of-two scale per
    32 values), so it is stored exactly as one byte per value plus the scales: 1.06 instead of 2
    bytes per value. -> (codes uint8 [..., D], scales bf16 [..., D // 32])"""
    shape = kv.shape
    xf = kv.astype(mx.float32).reshape(*shape[:-1], shape[-1] // 32, 32)
    amax = mx.maximum(mx.abs(xf).max(axis=-1, keepdims=True), 1e-4)
    s = ops._pow2_ceil_log2(amax / ops.FP8_MAX)
    return mx.to_fp8(xf / s).reshape(shape), s.squeeze(-1).astype(mx.bfloat16)


def _fp8_decode(codes: mx.array, scales: mx.array) -> mx.array:
    shape = codes.shape
    v = mx.from_fp8(codes, dtype=mx.float32).reshape(*shape[:-1], shape[-1] // 32, 32)
    return (v * scales.astype(mx.float32)[..., None]).reshape(shape).astype(mx.bfloat16)


class BatchState:
    """B copies of one prefilled sequence, ready to diverge. `max_new` sizes the KV buffers."""

    def __init__(self, model, st: SeqState, B: int, max_new: int, fp8: bool | None = None, layers=None):
        """layers: the layers whose window KV this state holds (a pipeline stage's own; default all)."""
        a = model.a
        self.B, self.pos = B, st.pos
        self.fp8 = FP8_RINGS if fp8 is None else fp8
        own = set(range(len(st.rings)) if layers is None else layers)
        # real copies: a broadcast view would share the single sequence's buffer, and the in-place
        # ring writes would then corrupt that sequence
        if self.fp8:
            enc = [_fp8_encode(r.kv) if i in own else None for i, r in enumerate(st.rings)]
            self.ring_kv = [None if e is None else mx.repeat(e[0][None], B, axis=0) for e in enc]
            self.ring_scale = [None if e is None else mx.repeat(e[1][None], B, axis=0) for e in enc]
        else:
            self.ring_kv = [mx.repeat(r.kv[None], B, axis=0) if i in own else None for i, r in enumerate(st.rings)]
            self.ring_scale = []
        self.ring_pos = [r.pos.copy() for r in st.rings]
        end = st.pos + max_new + 1
        self.comp = {i: BatchComp(c, B, end // c.ratio + 2) for i, c in st.comp.items()}
        # engram n-gram history per sequence (the hasher only reads st.compressed_ids)
        self.ngram = [SimpleNamespace(compressed_ids=list(st.compressed_ids)) for _ in range(B)]
        self.last_ids: dict[str, list[int]] = {}  # per-wave previous-step routed experts per layer
        mx.eval(self.ring_kv, self.ring_scale, *[c.kv for c in self.comp.values()], *[c.ik for c in self.comp.values() if c.ik is not None])
        self.a = a

    def nbytes(self) -> int:
        n = sum(r.nbytes for r in self.ring_kv if r is not None) + sum(r.nbytes for r in self.ring_scale if r is not None)
        for c in self.comp.values():
            n += c.kv.nbytes + (0 if c.ik is None else c.ik.nbytes)
        return n


def concat_states(parts: list) -> BatchState:
    """The rows of several states (different prompts of one token length) as one state. The parts
    are consumed layer by layer, so the peak is one layer above the result."""
    a = parts[0]
    if len(parts) == 1:
        return a
    assert all(p.pos == a.pos and p.fp8 == a.fp8 for p in parts)
    assert all(np.array_equal(x, y) for p in parts for x, y in zip(p.ring_pos, a.ring_pos)), "prompts differ in length"

    def cat(xs):
        if xs[0] is None:
            return None
        out = mx.concatenate(xs)
        mx.eval(out)
        return out

    for name in ("ring_kv", "ring_scale"):
        for i in range(len(getattr(a, name))):
            out = cat([getattr(p, name)[i] for p in parts])
            for p in parts:
                getattr(p, name)[i] = None
            getattr(a, name)[i] = out
    for L, c in a.comp.items():
        assert all((p.comp[L].n, p.comp[L].ik_n) == (c.n, c.ik_n) for p in parts)
        for name in ("kv", "ik", "tail_kv", "tail_score"):
            out = cat([getattr(p.comp[L], name) for p in parts])
            for p in parts:
                setattr(p.comp[L], name, None)
            setattr(c, name, out)
    a.ngram = [g for p in parts for g in p.ngram]
    a.last_ids = {}
    a.B = sum(p.B for p in parts)
    mx.clear_cache()
    return a


class RaggedBatchState:
    """True ragged-position batched decode state across M sequences of arbitrary prompt lengths,
    supporting O(1) in-flight slot recycling (`replace_slot`) when individual sequences hit EOS."""

    ragged = True

    def __init__(
        self,
        model,
        sts: list[SeqState],
        max_new: int,
        repeats: list[int] | None = None,
        fp8: bool | None = None,
        layers=None,
        max_pos_cap: int | None = None,
    ):
        a = model.a
        assert len(sts) >= 1
        if repeats is None:
            repeats = [1] * len(sts)
        assert len(repeats) == len(sts) and all(r >= 1 for r in repeats)
        B = sum(repeats)
        self.B = B
        self.fp8 = FP8_RINGS if fp8 is None else fp8
        nl = len(sts[0].rings)
        win = a.window_size
        own = set(range(nl) if layers is None else layers)
        self.own = own
        self.pos = np.concatenate([np.full(rep, st.pos, dtype=np.int32) for st, rep in zip(sts, repeats)])
        max_p = max(int(self.pos.max()) + max_new + 2, max_pos_cap or 0)
        self.max_pos_cap = max_p

        head_dim = a.head_dim
        self.ring_kv = []
        self.ring_scale = [] if not self.fp8 else [None] * nl
        self.ring_pos = [np.full((B, win), -1, dtype=np.int64) if i in own else None for i in range(nl)]
        for i in range(nl):
            if i not in own:
                self.ring_kv.append(None)
                continue
            if self.fp8:
                self.ring_kv.append(mx.zeros((B, win, head_dim), dtype=mx.uint8))
                self.ring_scale[i] = mx.zeros((B, win, head_dim // 32), dtype=mx.bfloat16)
            else:
                self.ring_kv.append(mx.zeros((B, win, head_dim), dtype=mx.bfloat16))

        r0 = 0
        for st, rep in zip(sts, repeats):
            r1 = r0 + rep
            for i in own:
                self.ring_pos[i][r0:r1] = st.rings[i].pos[None, :]
                if self.fp8:
                    c_e, s_e = _fp8_encode(st.rings[i].kv)
                    self.ring_kv[i][r0:r1] = mx.broadcast_to(c_e[None], (rep, win, head_dim))
                    self.ring_scale[i][r0:r1] = mx.broadcast_to(s_e[None], (rep, win, head_dim // 32))
                else:
                    self.ring_kv[i][r0:r1] = mx.broadcast_to(st.rings[i].kv[None], (rep, win, head_dim))
            r0 = r1

        self.comp = {L: RaggedComp(sts, repeats, L, max_p // sts[0].comp[L].ratio + 4) for L in sts[0].comp}
        self.ngram = [SimpleNamespace(compressed_ids=list(st.compressed_ids)) for st, rep in zip(sts, repeats) for _ in range(rep)]
        self.last_ids: dict[str, list[int]] = {}
        mx.eval(
            *[r for r in self.ring_kv if r is not None],
            *[s for s in self.ring_scale if s is not None],
            *[c.kv for c in self.comp.values()],
            *[c.ik for c in self.comp.values() if c.ik is not None],
        )
        self.a = a

    def replace_slot(self, row_idx: int, st: SeqState, count: int = 1) -> None:
        """Hot-swap row(s) [row_idx : row_idx + count] in-place with a newly prefilled request `st`."""
        r0, r1 = int(row_idx), int(row_idx + count)
        assert 0 <= r0 < r1 <= self.B
        win = self.a.window_size
        self.pos[r0:r1] = st.pos
        for i, rk in enumerate(self.ring_kv):
            if rk is None:
                continue
            head_dim = rk.shape[2]
            self.ring_pos[i][r0:r1] = st.rings[i].pos[None, :]
            if self.fp8:
                c_e, s_e = _fp8_encode(st.rings[i].kv)
                self.ring_kv[i][r0:r1] = mx.broadcast_to(c_e[None], (count, win, head_dim))
                self.ring_scale[i][r0:r1] = mx.broadcast_to(s_e[None], (count, win, head_dim // 32))
            else:
                self.ring_kv[i][r0:r1] = mx.broadcast_to(st.rings[i].kv[None], (count, win, head_dim))
        for L, c in self.comp.items():
            need_cap = (st.pos + 4) // c.ratio + 2
            if need_cap > c.kv.shape[1]:
                extra = max(64, need_cap - c.kv.shape[1])
                c.kv = mx.concatenate([c.kv, mx.zeros((self.B, extra, c.kv.shape[2]), dtype=mx.bfloat16)], axis=1)
                if c.ik is not None:
                    c.ik = mx.concatenate([c.ik, mx.zeros((self.B, extra, c.ik.shape[2]), dtype=mx.bfloat16)], axis=1)
            c.load_range(r0, r1, st.comp[L])
        for b in range(r0, r1):
            self.ngram[b] = SimpleNamespace(compressed_ids=list(st.compressed_ids))
        mx.eval(
            *[r for r in self.ring_kv if r is not None],
            *[s for s in self.ring_scale if s is not None],
            *[c.kv for c in self.comp.values()],
            *[c.ik for c in self.comp.values() if c.ik is not None],
        )

    def select_rows(self, rows) -> None:
        """Keep only `rows`, in that order (drop finished sequences when nothing is left to swap in).
        One array is copied at a time, so the peak stays near the state's size plus one layer."""
        rows_np = np.asarray(rows, dtype=np.int64)
        assert rows_np.size >= 1
        rows_mx = mx.array(rows_np.astype(np.int32))
        self.B = int(rows_np.size)
        self.pos = self.pos[rows_np]
        for i, rk in enumerate(self.ring_kv):
            if rk is None:
                continue
            self.ring_kv[i] = rk[rows_mx]
            mx.eval(self.ring_kv[i])
            if self.fp8:
                self.ring_scale[i] = self.ring_scale[i][rows_mx]
                mx.eval(self.ring_scale[i])
            self.ring_pos[i] = self.ring_pos[i][rows_np]
        for c in self.comp.values():
            c.select_rows(rows_np, rows_mx)
        # A fork can select the same parent repeatedly. Engram mutates its history.
        self.ngram = [SimpleNamespace(compressed_ids=list(self.ngram[r].compressed_ids)) for r in rows_np]

    def nbytes(self) -> int:
        n = sum(r.nbytes for r in self.ring_kv if r is not None) + sum(r.nbytes for r in self.ring_scale if r is not None)
        for c in self.comp.values():
            n += c.kv.nbytes + (0 if c.ik is None else c.ik.nbytes)
        return n


def _compress(at, x, c: BatchComp):
    """Attention._compress for one new row per sequence: the pooled latent [B, D] or None."""
    eps = at.a.norm_eps
    if at.ratio == 1:
        return rms_norm(at.c_wkv(x), at.c_norm, eps)
    xf = x.astype(mx.float32)
    kv, score = at.c_wkv(xf)[:, None], at.c_wgate(xf)[:, None]
    if c.tail_kv is not None:
        kv, score = mx.concatenate([c.tail_kv, kv], axis=1), mx.concatenate([c.tail_score, score], axis=1)
    n = kv.shape[1]
    full = n // at.ratio * at.ratio
    c.tail_kv = kv[:, full:] if full < n else None
    c.tail_score = score[:, full:] if full < n else None
    if full == 0:
        return None
    assert full == at.ratio, "one new token completes at most one group"
    pooled = (kv[:, :full] * mx.softmax(score[:, :full], axis=1, precise=True)).sum(axis=1)
    return rms_norm(pooled.astype(x.dtype), at.c_norm, eps)


def _indexer(at, x, qr, latent, first_group, p, sh, c: BatchComp, cs):
    a, r, rd = at.a, at.ratio, at.a.rope_head_dim
    B = x.shape[0]
    if at.owns_index_k:
        if latent is not None:
            gpos = mx.full((B,), first_group * r, dtype=mx.int32)
            k = rms_norm(at.i_wk(latent), at.i_k_norm, a.norm_eps)
            c.append_ik(fp4_act_quant(rope_tail(k, at.rope.cos_sin(gpos), rd)))
        sh.index_k = c
    q = at.i_wq_b(qr).reshape(B, a.index_n_heads, a.index_head_dim)
    q = fp4_act_quant(rope_tail(q, cs, rd))
    T = (p + 1) // r
    index_k = sh.index_k.ik[:, :T]
    w = (at.i_weights_proj(x).astype(mx.float32) * (a.index_head_dim**-0.5 * a.index_n_heads**-0.5)).astype(mx.bfloat16)
    score = mx.einsum("bhd,btd->bht", q.astype(mx.bfloat16), index_k)
    score = index_head_sum(score, w).astype(mx.float32)  # [B, T]; every key is visible
    visible = mx.full((B,), T, dtype=mx.int32)
    if at.is_candidate_source:
        sh.candidates = select_candidate_blocks(score, visible, a.candidate_topk_blocks, a.candidate_block_size)
    elif at.uses_candidates:
        score = mx.where(sh.candidates, score, -mx.inf)
    k = min(a.index_topk, T)
    idx = topk_positions(score, k) if k < T else mx.broadcast_to(mx.arange(T), (B, T))
    idx = mx.sort(idx.astype(mx.int32), axis=-1)
    ok = mx.take_along_axis(score, idx, axis=-1) > -mx.inf
    idx = mx.where(ok, idx, -1).astype(mx.int32)
    # pad only to a multiple of KEY_BUCKET, not to index_topk: at short context most of the 512
    # columns are masked padding, and masked keys contribute exactly zero to the attention sums
    width = min(a.index_topk, -(-k // KEY_BUCKET) * KEY_BUCKET)
    if k < width:
        idx = mx.concatenate([idx, mx.full((B, width - k), -1, dtype=mx.int32)], axis=-1)
    return idx


def _compress_ragged(at, x, c: RaggedComp) -> tuple[np.ndarray, mx.array | None]:
    eps = at.a.norm_eps
    B = x.shape[0]
    if at.ratio == 1:
        return np.arange(B, dtype=np.int32), rms_norm(at.c_wkv(x), at.c_norm, eps)
    xf = x.astype(mx.float32)
    kv_step, sc_step = at.c_wkv(xf), at.c_wgate(xf)
    if sc_step.shape[-1] != c.tail_score.shape[-1]:
        c.tail_score = mx.zeros((B, c.ratio, sc_step.shape[-1]), dtype=mx.float32)
    rows_all = mx.arange(B, dtype=mx.int32)
    t_cols = mx.array(c.tail_len, dtype=mx.int32)
    c.tail_kv[rows_all, t_cols] = kv_step
    c.tail_score[rows_all, t_cols] = sc_step
    c.tail_len = c.tail_len + 1
    done_rows = np.flatnonzero(c.tail_len == at.ratio).astype(np.int32)
    if done_rows.size == 0:
        return done_rows, None
    dr_mx = mx.array(done_rows, dtype=mx.int32)
    pooled = (c.tail_kv[dr_mx] * mx.softmax(c.tail_score[dr_mx], axis=1, precise=True)).sum(axis=1)
    c.tail_len[done_rows] = 0
    return done_rows, rms_norm(pooled.astype(x.dtype), at.c_norm, eps)


def _indexer_ragged(at, x, qr, done_rows: np.ndarray, latent_done, first_group_vec: np.ndarray, p_vec: np.ndarray, sh, c: RaggedComp, cs):
    a, r, rd = at.a, at.ratio, at.a.rope_head_dim
    B = x.shape[0]
    if at.owns_index_k:
        if latent_done is not None and done_rows.size > 0:
            gpos = mx.array(first_group_vec[done_rows] * r, dtype=mx.int32)
            k_new = rms_norm(at.i_wk(latent_done), at.i_k_norm, a.norm_eps)
            c.append_ik_rows(done_rows, fp4_act_quant(rope_tail(k_new, at.rope.cos_sin(gpos), rd)))
        else:
            c.new_ik = None
        sh.index_k = c
    vis_np = ((p_vec + 1) // r).astype(np.int32)
    T_max = int(vis_np.max())
    if T_max <= 0:
        return mx.full((B, KEY_BUCKET), -1, dtype=mx.int32)
    q = at.i_wq_b(qr).reshape(B, a.index_n_heads, a.index_head_dim)
    q = fp4_act_quant(rope_tail(q, cs, rd))
    index_k = sh.index_k.ik[:, :T_max]
    w = (at.i_weights_proj(x).astype(mx.float32) * (a.index_head_dim**-0.5 * a.index_n_heads**-0.5)).astype(mx.bfloat16)
    score = mx.einsum("bhd,btd->bht", q.astype(mx.bfloat16), index_k)
    score = index_head_sum(score, w).astype(mx.float32)
    visible = mx.array(vis_np, dtype=mx.int32)
    reach = mx.arange(T_max, dtype=mx.int32)[None, :] < visible[:, None]
    score = mx.where(reach, score, -mx.inf)
    if at.is_candidate_source:
        sh.candidates = select_candidate_blocks(score, visible, a.candidate_topk_blocks, a.candidate_block_size)
    elif at.uses_candidates:
        score = mx.where(sh.candidates, score, -mx.inf)
    k = min(a.index_topk, T_max)
    idx = topk_positions(score, k) if k < T_max else mx.broadcast_to(mx.arange(T_max, dtype=mx.int32), (B, T_max))
    idx = mx.sort(idx.astype(mx.int32), axis=-1)
    ok = mx.take_along_axis(score, idx, axis=-1) > -mx.inf
    idx = mx.where(ok, idx, -1).astype(mx.int32)
    width = min(a.index_topk, -(-k // KEY_BUCKET) * KEY_BUCKET)
    if k < width:
        idx = mx.concatenate([idx, mx.full((B, width - k), -1, dtype=mx.int32)], axis=-1)
    return idx


ROWWISE_MOE = os.environ.get("BT_ROWWISE_MOE") == "1"
PROFILE = os.environ.get("BT_PROFILE") == "1"  # sync after each component and accumulate TIMES
TIMES: dict = {}
_MOE_HOOK = None  # set by step_ep: replaces the MoE call


def _timed(tag, t0, *arrays):
    if PROFILE:
        mx.eval(*arrays)
        t = time.perf_counter()
        TIMES[tag] = TIMES.get(tag, 0.0) + t - t0
        return t
    return t0
HEAD_BLOCK = 512  # rows per head call when sampling on the GPU
ROW_BLOCK = int(os.environ.get("BT_ROW_BLOCK", "64"))
KEY_BUCKET = int(os.environ.get("BT_KEY_BUCKET", "16"))  # compressed-key width granularity
WIN_BUCKET = 16  # active sliding-window width granularity
ACTIVE_ATTN = os.environ.get("BT_ACTIVE_ATTN", "1") == "1"


def _compiled_core_woa(at):
    fn = getattr(at, "_core_woa_c", None)
    if fn is None:
        a = at.a

        def _woa(q, g, valid, cos, sin):
            s = (q.astype(mx.float32) @ g.astype(mx.float32).swapaxes(-1, -2)) * at.scale
            s = mx.where(valid[:, None, :], s, -mx.inf)
            m = mx.maximum(s.max(-1, keepdims=True), -1e30)
            p = mx.exp(s - m)
            denom = p.sum(-1, keepdims=True) + mx.exp(at.sink[None, :, None] - m)
            o = ((p.astype(mx.bfloat16).astype(mx.float32) @ g.astype(mx.float32)) / denom).astype(q.dtype)
            o = rope_tail(o, (cos, sin), a.rope_head_dim, inverse=True)
            o = ops.act_quant(o.reshape(o.shape[0], a.o_groups, -1))
            return at.wo_a(o)

        fn = at._core_woa_c = mx.compile(_woa)
    return fn


def _attention(at, x, p, bs, layer: int, sh: Shared):
    a, rd = at.a, at.a.rope_head_dim
    B = x.shape[0]
    proj, core = at._compiled()
    use_active = ACTIVE_ATTN
    core_fn = _compiled_core_woa(at) if use_active else core
    is_ragged = getattr(bs, "ragged", False)
    t = time.perf_counter()
    if is_ragged:
        p_vec = np.asarray(p, dtype=np.int64)
        positions = mx.array(p_vec.astype(np.int32))
    else:
        positions = mx.full((B,), int(p), dtype=mx.int32)
    cos, sin = at.rope.cos_sin(positions)
    qr, q, kv = proj(x, cos, sin)
    t = _timed("attn.proj", t, qr, q, kv)

    win = a.window_size
    rk = bs.ring_kv[layer]
    ring_pos = bs.ring_pos[layer]
    if is_ragged:
        max_nw = min(win, int(p_vec.max()) + 1)
        wb = min(win, -(-max(1, max_nw) // WIN_BUCKET) * WIN_BUCKET) if use_active else win
        w_sub = p_vec[:, None] - wb + 1 + np.arange(wb, dtype=np.int64)[None, :]
        sl_sub = (w_sub % win).astype(np.int32)
        present = (w_sub >= 0) & (w_sub < p_vec[:, None]) & (np.take_along_axis(ring_pos, sl_sub, axis=1) == w_sub)
        present[:, -1] = True
        valid = mx.array(present)
        rows_all = mx.arange(B, dtype=mx.int32)
        w_slots = mx.array((p_vec % win).astype(np.int32))
        sl_mx = mx.array(sl_sub)
        if bs.fp8:
            rs = bs.ring_scale[layer]
            c_enc, s_enc = _fp8_encode(kv)
            rk[rows_all, w_slots] = c_enc
            rs[rows_all, w_slots] = s_enc
            window = lambda b0, b1: _fp8_decode(  # noqa: E731
                rk[mx.arange(b0, b1, dtype=mx.int32)[:, None], sl_mx[b0:b1]],
                rs[mx.arange(b0, b1, dtype=mx.int32)[:, None], sl_mx[b0:b1]],
            )
            t = _timed("attn.window", t, rk, rs)
        else:
            rk[rows_all, w_slots] = kv
            window = lambda b0, b1: rk[mx.arange(b0, b1, dtype=mx.int32)[:, None], sl_mx[b0:b1]]  # noqa: E731
            t = _timed("attn.window", t, rk)
        ring_pos[np.arange(B), p_vec % win] = p_vec
    else:
        # sliding window, keys oldest first as in Attention.__call__ (the new token last)
        wpos = p - win + 1 + np.arange(win)
        slots = wpos % win
        present = (wpos >= 0) & (wpos < p) & (ring_pos[slots] == wpos)
        present[-1] = True  # position p: this step's kv, written below
        if use_active:
            act_slots = slots[present]
            nw = len(act_slots)
            wb = -(-nw // WIN_BUCKET) * WIN_BUCKET
            if nw < wb:
                pad_slots = np.pad(act_slots, (0, wb - nw), constant_values=act_slots[0])
                w_mask = np.concatenate([np.ones(nw, dtype=bool), np.zeros(wb - nw, dtype=bool)])
            else:
                pad_slots = act_slots
                w_mask = np.ones(nw, dtype=bool)
            sl = mx.array(pad_slots.astype(np.int32))
            valid = mx.broadcast_to(mx.array(w_mask)[None], (B, wb))
        else:
            sl = mx.array(slots.astype(np.int32))
            valid = mx.broadcast_to(mx.array(present)[None], (B, win))
        if bs.fp8:
            rs = bs.ring_scale[layer]
            rk[:, p % win], rs[:, p % win] = _fp8_encode(kv)
            window = lambda b0, b1: _fp8_decode(rk[b0:b1][:, sl], rs[b0:b1][:, sl])  # noqa: E731
            t = _timed("attn.window", t, rk, rs)
        else:
            rk[:, p % win] = kv
            window = lambda b0, b1: rk[b0:b1][:, sl]  # noqa: E731
            t = _timed("attn.window", t, rk)
        ring_pos[p % win] = p
    gc = None

    if at.ratio:
        c = bs.comp[layer] if at.is_kv_source else sh.comp
        if is_ragged:
            first_group_vec = c.n_vec.copy()
            if at.is_kv_source:
                done_rows, latent_done = _compress_ragged(at, x, c)
                sh.comp = c
            else:
                done_rows, latent_done = np.empty(0, dtype=np.int32), None
            if at.is_index_source:
                sh.topk = _indexer_ragged(at, x, qr, done_rows, latent_done, first_group_vec, p_vec, sh, c, (cos, sin))
            t = _timed("attn.compress+indexer", t, *([sh.topk] if sh.topk is not None else []), *([latent_done] if latent_done is not None else []))
            if at.is_kv_source:
                if latent_done is not None and done_rows.size > 0:
                    gpos = mx.array(first_group_vec[done_rows] * at.ratio, dtype=mx.int32)
                    c.append_kv_rows(done_rows, fp4_act_quant(rope_tail(latent_done, at.rope.cos_sin(gpos), rd), block=16, e4m3_scale=True))
                else:
                    c.new_kv = None
        else:
            first_group = c.n
            latent = _compress(at, x, c) if at.is_kv_source else None
            if at.is_kv_source:
                sh.comp = c
            if at.is_index_source:
                if (p + 1) // at.ratio == 0:
                    sh.topk = mx.full((B, KEY_BUCKET), -1, dtype=mx.int32)
                else:
                    sh.topk = _indexer(at, x, qr, latent, first_group, p, sh, c, (cos, sin))
            t = _timed("attn.compress+indexer", t, *([sh.topk] if sh.topk is not None else []), *([latent] if latent is not None else []))
            if latent is not None:
                gpos = mx.full((B,), first_group * at.ratio, dtype=mx.int32)
                c.append_kv(fp4_act_quant(rope_tail(latent, at.rope.cos_sin(gpos), rd), block=16, e4m3_scale=True))
        ci = sh.topk
        gc = mx.take_along_axis(sh.comp.kv, mx.maximum(ci, 0)[..., None], axis=1)  # [B, topk, D]
        valid = mx.concatenate([valid, ci >= 0], axis=1)
        t = _timed("attn.comp gather", t, gc, valid)

    outs = []
    for b0 in range(0, B, ROW_BLOCK):  # the window is gathered (and fp8-decoded) per block of rows
        b1 = min(B, b0 + ROW_BLOCK)
        g = window(b0, b1)
        if gc is not None:
            g = mx.concatenate([g, gc[b0:b1]], axis=1)
        outs.append(core_fn(q[b0:b1], g, valid[b0:b1], cos[b0:b1], sin[b0:b1]))
    out = outs[0] if len(outs) == 1 else mx.concatenate(outs)
    if use_active:
        out = at.wo_b(out)
    _timed("attn.core", t, out)
    return out


GROUPS_AHEAD = int(os.environ.get("BT_GROUPS_AHEAD", "4"))  # expert groups read ahead within a layer
READAHEAD = int(os.environ.get("BT_READAHEAD", "96"))  # next layer's experts read across layer/wave tails
BATCH_EXPERT_GROUP = int(os.environ.get("BT_EXPERT_GROUP", "24"))
FUSED_GATHER_QMM = os.environ.get("BT_GATHER_QMM", "1") == "1"
HIT_FIRST = os.environ.get("BT_HIT_FIRST", "1") == "1"
ASYNC_DB = os.environ.get("BT_ASYNC_DB", "1") == "1"
CROSSWAVE_ANCHORS = os.environ.get("BT_CROSSWAVE_ANCHORS", "1") == "1"
INVARIANT_MOE = os.environ.get("BT_INVARIANT_MOE", "0") == "1"
REPLAY_SCHEMA_VERSION = 1
_POP4 = np.array([bin(i).count("1") for i in range(16)], dtype=np.float32)
_ACTIVE_RECORDER: "RoutingRecorder | None" = None
_ACTIVE_REPLAY: dict | None = None


def compute_logit_margins(scores_row: np.ndarray, topk: int) -> tuple[float | None, float | None]:
    """Return (top2_logit_margin, boundary_logit_margin) for one row of router scores."""
    flat = np.asarray(scores_row, dtype=np.float64).reshape(-1)
    if flat.size < 2:
        return None, None
    order = np.sort(flat)[::-1]
    top2_margin = float(order[0] - order[1])
    boundary_margin = float(order[topk - 1] - order[topk]) if 1 <= topk < flat.size else None
    return top2_margin, boundary_margin


def make_replay_record(
    *,
    model_family: str = "deepseek",
    mode: str = "live",
    step: int = -1,
    layer: int = -1,
    layer_key: str = "",
    row: int = 0,
    wave: int = 0,
    logical_experts: list[int],
    route_weights: list[float],
    physical_slots: list[int],
    gather_qmm_shape: list[int] | None,
    reduction_order: list[list[int]],
    top2_logit_margin: float | None = None,
    boundary_logit_margin: float | None = None,
    token_id: int | None = None,
) -> dict:
    """Construct a schema-v1 #05 routing-replay JSON record."""
    return {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "model_family": model_family,
        "mode": mode,
        "step": int(step),
        "layer": int(layer),
        "layer_key": str(layer_key),
        "row": int(row),
        "wave": int(wave),
        "logical_experts": [int(e) for e in logical_experts],
        "route_weights": [float(v) for v in route_weights],
        "physical_slots": [int(s) for s in physical_slots],
        "gather_qmm_shape": None if gather_qmm_shape is None else [int(d) for d in gather_qmm_shape],
        "reduction_order": [[int(e), int(r)] for e, r in reduction_order],
        "top2_logit_margin": None if top2_logit_margin is None else float(top2_logit_margin),
        "boundary_logit_margin": None if boundary_logit_margin is None else float(boundary_logit_margin),
        "token_id": None if token_id is None else int(token_id),
    }


class RoutingRecorder:
    """In-memory collector for schema-v1 #05 routing-replay records."""

    def __init__(self, model_family: str = "deepseek", mode: str = "live"):
        self.model_family = model_family
        self.mode = mode
        self.records: list[dict] = []

    def add(self, record: dict) -> None:
        self.records.append(record)

    def attach_tokens(self, step: int, wave: int, tokens) -> None:
        tok_list = [int(t) for t in np.asarray(tokens).reshape(-1).tolist()]
        for rec in reversed(self.records):
            if rec["step"] == step and rec["wave"] == wave:
                row = rec["row"]
                if 0 <= row < len(tok_list) and rec["token_id"] is None:
                    rec["token_id"] = tok_list[row]
            elif rec["step"] < step:
                break

    def clear(self) -> None:
        self.records.clear()

    def to_jsonl(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fp:
            for rec in self.records:
                fp.write(json.dumps(rec) + "\n")

    @staticmethod
    def from_jsonl(path: str | Path) -> list[dict]:
        with Path(path).open(encoding="utf-8") as fp:
            return [json.loads(line) for line in fp if line.strip()]


@contextmanager
def routing_recorder_scope(recorder: RoutingRecorder | None):
    """Temporarily install a RoutingRecorder for _moe_rows/_block calls."""
    global _ACTIVE_RECORDER
    prev = _ACTIVE_RECORDER
    _ACTIVE_RECORDER = recorder
    try:
        yield recorder
    finally:
        _ACTIVE_RECORDER = prev


@contextmanager
def replay_routes_scope(routes_by_key: dict | None):
    """Temporarily force fixed routing decisions keyed by (step, layer_key, wave) or (step, layer_key)."""
    global _ACTIVE_REPLAY
    prev = _ACTIVE_REPLAY
    _ACTIVE_REPLAY = routes_by_key
    try:
        yield routes_by_key
    finally:
        _ACTIVE_REPLAY = prev


def find_first_divergence(records_a: list[dict], records_b: list[dict], *, weight_tol: float = 0.0) -> dict | None:
    """Compare two schema-v1 routing-replay traces ordered by (step, wave, layer, layer_key, row).

    Returns None when identical, or a dict naming the exact first divergence field and margins.
    """
    def _key(r: dict) -> tuple:
        return (int(r.get("step", -1)), int(r.get("wave", 0)), int(r.get("layer", -1)), str(r.get("layer_key", "")), int(r.get("row", 0)))

    map_a = {_key(r): r for r in records_a}
    map_b = {_key(r): r for r in records_b}
    all_keys = sorted(set(map_a) | set(map_b))
    fields = ("logical_experts", "physical_slots", "gather_qmm_shape", "reduction_order", "route_weights", "token_id")
    for k in all_keys:
        ra, rb = map_a.get(k), map_b.get(k)
        if ra is None or rb is None:
            return {
                "step": k[0], "wave": k[1], "layer": k[2], "layer_key": k[3], "row": k[4],
                "field": "missing_record", "a": ra is not None, "b": rb is not None,
                "top2_logit_margin_a": None if ra is None else ra.get("top2_logit_margin"),
                "top2_logit_margin_b": None if rb is None else rb.get("top2_logit_margin"),
                "boundary_logit_margin_a": None if ra is None else ra.get("boundary_logit_margin"),
                "boundary_logit_margin_b": None if rb is None else rb.get("boundary_logit_margin"),
            }
        for f in fields:
            va, vb = ra.get(f), rb.get(f)
            if f == "route_weights" and va is not None and vb is not None and len(va) == len(vb):
                if all(abs(float(x) - float(y)) <= weight_tol for x, y in zip(va, vb)):
                    continue
            if va != vb:
                return {
                    "step": k[0], "wave": k[1], "layer": k[2], "layer_key": k[3], "row": k[4],
                    "field": f, "a": va, "b": vb,
                    "top2_logit_margin_a": ra.get("top2_logit_margin"),
                    "top2_logit_margin_b": rb.get("top2_logit_margin"),
                    "boundary_logit_margin_a": ra.get("boundary_logit_margin"),
                    "boundary_logit_margin_b": rb.get("boundary_logit_margin"),
                    "logical_experts_a": ra.get("logical_experts"),
                    "logical_experts_b": rb.get("logical_experts"),
                    "physical_slots_a": ra.get("physical_slots"),
                    "physical_slots_b": rb.get("physical_slots"),
                    "gather_qmm_shape_a": ra.get("gather_qmm_shape"),
                    "gather_qmm_shape_b": rb.get("gather_qmm_shape"),
                    "reduction_order_a": ra.get("reduction_order"),
                    "reduction_order_b": rb.get("reduction_order"),
                }
    return None


def _fast_batch_ffn_invariant(xr, rhs, wk, limit, p1, p3, p2):
    """Batch-invariant gather_qmm using sorted_indices=False (avoids row-count-dependent tiling).

    Empirically verified on Apple M4 / MLX 0.32.4: sorted_indices=True switches to a tiled GEMM
    path at higher multiplicity (max diff 0.5 vs [1, 1, D] reference), whereas sorted_indices=False
    is bit-identical (0.0 diff) across batch sizes, row orders, and physical slot permutations.
    """
    from .model.model import _swiglu_c
    from .model.ops import act_quant

    g = mx.gather_qmm(xr, *p1[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p1[3], sorted_indices=False)
    u = mx.gather_qmm(xr, *p3[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p3[3], sorted_indices=False)
    h = act_quant((wk * _swiglu_c(g, u, limit)).astype(xr.dtype))
    o = mx.gather_qmm(h, *p2[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p2[3], sorted_indices=False)
    return o.reshape(-1, o.shape[-1]).astype(mx.float32)


class ReadyOverlapTracker:
    """#26 offline telemetry measuring ONLY simultaneous-ready duplicate expert bytes.

    Non-simultaneous temporal reuse across sequential steps is explicitly excluded.
    """

    def __init__(self):
        self.events: list[dict] = []
        self.total_raw_bytes: float = 0.0
        self.total_union_bytes: float = 0.0
        self.total_overlap_bytes: float = 0.0

    def record(
        self,
        layer_key: str,
        wave_expert_sets: dict[int, set[int] | list[int] | np.ndarray],
        *,
        expert_bytes: float = 1.0,
        window_wait_s: float = 0.0,
    ) -> dict:
        sets = [set(int(e) for e in np.asarray(v).reshape(-1).tolist() if int(e) >= 0) for v in wave_expert_sets.values()]
        raw_exp = sum(len(s) for s in sets)
        union_exp = len(set().union(*sets)) if sets else 0
        overlap_exp = max(0, raw_exp - union_exp)
        raw_b = raw_exp * float(expert_bytes)
        union_b = union_exp * float(expert_bytes)
        overlap_b = overlap_exp * float(expert_bytes)
        ev = {
            "ts": time.perf_counter(),
            "layer_key": str(layer_key),
            "ready_waves": sorted(int(w) for w in wave_expert_sets),
            "n_waves": len(sets),
            "raw_experts": raw_exp,
            "union_experts": union_exp,
            "overlap_experts": overlap_exp,
            "raw_bytes": raw_b,
            "union_bytes": union_b,
            "overlap_bytes": overlap_b,
            "window_wait_s": float(window_wait_s),
        }
        self.events.append(ev)
        self.total_raw_bytes += raw_b
        self.total_union_bytes += union_b
        self.total_overlap_bytes += overlap_b
        return ev

    def summary(self) -> dict:
        waits = [e["window_wait_s"] * 1e3 for e in self.events]
        return {
            "events": len(self.events),
            "coalesced_events": sum(1 for e in self.events if e["n_waves"] >= 2),
            "total_raw_bytes": self.total_raw_bytes,
            "total_union_bytes": self.total_union_bytes,
            "total_overlap_bytes": self.total_overlap_bytes,
            "simultaneous_overlap_frac": (
                self.total_overlap_bytes / self.total_raw_bytes if self.total_raw_bytes > 0 else 0.0
            ),
            "mean_window_wait_ms": float(np.mean(waits)) if waits else 0.0,
            "max_window_wait_ms": float(np.max(waits)) if waits else 0.0,
            "note": "simultaneous-ready overlap only (excludes non-simultaneous temporal reuse)",
        }


def coalesce_moe_waves(
    ffn,
    wave_items: list[tuple[int, mx.array, mx.array, mx.array, np.ndarray, mx.array]],
    *,
    mode: str = "merge_compute",
    invariant: bool | None = None,
    step_map: dict[int, int] | None = None,
    layer_idx: int = -1,
    wave_last_ids: dict[int, dict] | None = None,
    next_target: tuple[str, list[int] | None] | None = None,
    overlap_tracker: ReadyOverlapTracker | None = None,
    expert_bytes: float = 1.0,
    window_wait_s: float = 0.0,
) -> list[mx.array]:
    """#26 cross-wave ready-expert coalescing on a single MoE layer.

    Each item in `wave_items` is `(wave_id, x, xq, w, idx_np, y)`.
    - `mode="slots_only"`: executes each wave independently while shielding partner waves' routed
      experts in the ExpertStore (compares slot sharing alone vs merged computation).
    - `mode="merge_compute"`: merges rows across all ready waves into a single `_moe_rows` call
      grouped by expert, then slices outputs back to each exact `(wave, row)` mapping.
    Returns `[out_wave_0, out_wave_1, ...]` matching the order of `wave_items`.
    """
    if mode not in ("slots_only", "merge_compute"):
        raise ValueError(f"coalesce mode must be 'slots_only' or 'merge_compute', got {mode!r}")
    if not wave_items:
        return []
    wave_exp_sets = {wid: np.unique(idx_np[idx_np >= 0]) for wid, _, _, _, idx_np, _ in wave_items}
    if overlap_tracker is not None:
        overlap_tracker.record(
            ffn.key,
            wave_exp_sets,
            expert_bytes=expert_bytes,
            window_wait_s=window_wait_s,
        )
    if len(wave_items) == 1 or mode == "slots_only":
        outs = []
        st = ffn.experts
        for pos_i, (wid, x, xq, w, idx_np, y) in enumerate(wave_items):
            if mode == "slots_only" and len(wave_items) > 1 and hasattr(st, "set_wave_shield"):
                partner_ids = sorted(
                    {int(e) for j, (ow, *_) in enumerate(wave_items) if j != pos_i for e in wave_exp_sets[ow].tolist()}
                )
                st.set_wave_shield({ffn.key: partner_ids})
            lid = wave_last_ids.get(wid) if wave_last_ids is not None else None
            s_idx = step_map.get(wid, -1) if step_map is not None else -1
            out = _moe_rows(
                ffn, x, xq, w, idx_np, y,
                last_ids=lid,
                next_target=next_target if pos_i + 1 == len(wave_items) else None,
                invariant=invariant,
                step_idx=s_idx,
                wave_idx=wid,
                layer_idx=layer_idx,
            )
            outs.append(out)
        return outs

    # Merged compute path: concatenate across ready waves, run one _moe_rows call, slice back cleanly.
    offsets = []
    cur = 0
    for wid, x, xq, w, idx_np, y in wave_items:
        r_cnt = int(idx_np.shape[0])
        offsets.append((wid, cur, cur + r_cnt))
        cur += r_cnt
    x_cat = mx.concatenate([it[1] for it in wave_items], axis=0)
    xq_cat = mx.concatenate([it[2] for it in wave_items], axis=0)
    w_cat = mx.concatenate([it[3] for it in wave_items], axis=0)
    idx_cat = np.concatenate([it[4] for it in wave_items], axis=0)
    y_cat = mx.concatenate([it[5] for it in wave_items], axis=0)
    # Use the first wave's step/wave index when recording merged calls.
    lead_wid = wave_items[0][0]
    lead_step = step_map.get(lead_wid, -1) if step_map is not None else -1
    merged_last: dict = {}
    y_out = _moe_rows(
        ffn, x_cat, xq_cat, w_cat, idx_cat, y_cat,
        last_ids=merged_last,
        next_target=next_target,
        invariant=invariant,
        step_idx=lead_step,
        wave_idx=lead_wid,
        layer_idx=layer_idx,
    )
    if wave_last_ids is not None:
        for wid, _, _, _, idx_np, _ in wave_items:
            if wid in wave_last_ids:
                wave_last_ids[wid][ffn.key] = sorted(int(e) for e in wave_exp_sets[wid].tolist())
    return [y_out[r0:r1] for _, r0, r1 in offsets]


def _fast_batch_ffn(xr, rhs, wk, limit, p1, p3, p2):
    """1D-sorted gather_qmm over slab slots: xr [n, 1, D], rhs [n] uint32 sorted, wk [n, 1, 1].
    Called directly without outer mx.compile so varying per-group pair counts N never accumulate
    per-shape compiled graphs over long runs (_swiglu_c and act_quant are already compiled)."""
    from .model.model import _swiglu_c
    from .model.ops import act_quant

    g = mx.gather_qmm(xr, *p1[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p1[3], sorted_indices=True)
    u = mx.gather_qmm(xr, *p3[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p3[3], sorted_indices=True)
    h = act_quant((wk * _swiglu_c(g, u, limit)).astype(xr.dtype))
    o = mx.gather_qmm(h, *p2[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p2[3], sorted_indices=True)
    return o.reshape(-1, o.shape[-1]).astype(mx.float32)


def _issue_readahead(st, key: str, ids: list[int] | None) -> None:
    if READAHEAD and ids and hasattr(st, "prefetch"):
        sub = ids[:READAHEAD]
        if hasattr(st, "reserve_add"):
            st.reserve_add(key, sub)
        elif hasattr(st, "reserve"):
            st.reserve(key, sub)
        st.prefetch(key, sub, optional=True)


def _update_anchors(st, key, max_eid, uniq_e, counts_arr, crosswave, *, visits=None):
    # Loop-cut per-layer hot anchor admission: rank by cross-wave rolling presence multiplicity + EMA
    # (preventing cross-topic anchor churn across affinity-packed waves), or single-wave count fallback.
    if hasattr(st, "anchor_cap") and st.anchor_cap(key) > 0:
        prev_anc = {e for _, e in st._anchors.get(key, ())}
        if crosswave:
            cw_m = getattr(st, "_cw_mask", None)
            if cw_m is None:
                cw_m = st._cw_mask = {}
                st._cw_ema = {}
            wm = cw_m.get(key)
            if wm is None or wm.size < max_eid:
                wm = cw_m[key] = np.zeros(max_eid, dtype=np.uint8)
                em = st._cw_ema[key] = np.zeros(max_eid, dtype=np.float32)
            else:
                em = st._cw_ema[key]
            for visit in (visits if visits is not None else (uniq_e,)):
                wm <<= 1
                wm &= 0x0F
                wm[visit] |= 1
                em *= 0.85
                em[visit] += 0.15
            elig = np.zeros(max_eid, dtype=bool)
            elig[uniq_e] = True
            if hasattr(st, "slabs") and key in st.slabs:
                # The slab spans many layers; probe only this layer's IDs.
                lru = st.slabs[key].lru
                elig |= np.fromiter(((key, e) in lru for e in range(max_eid)), bool, count=max_eid)
            cand_e = np.flatnonzero(elig)
            cnt_full = np.zeros(max_eid, dtype=np.float32)
            cnt_full[uniq_e] = counts_arr.astype(np.float32)
            p_bon = np.array([0.5 if int(e) in prev_anc else 0.0 for e in cand_e], dtype=np.float32)
            sc = _POP4[wm[cand_e]] * 10.0 + em[cand_e] * 5.0 + p_bon + cnt_full[cand_e] * 1e-4
            st.update_anchors(key, cand_e[np.argsort(-sc, kind="stable")].tolist())
        else:
            bonus = np.array([64 if int(e) in prev_anc else 0 for e in uniq_e], dtype=np.int64)
            anc_ord = np.argsort(-(counts_arr + bonus), kind="stable")
            st.update_anchors(key, uniq_e[anc_ord].tolist())


def _moe_rows(ffn, x, xq, w, idx_np, y, last_ids: dict | None = None, next_target: tuple[str, list[int] | None] | None = None,
              *, invariant: bool | None = None, step_idx: int = -1, wave_idx: int = 0,
              layer_idx: int = -1, router_scores: mx.array | None = None,
              replay_override: tuple[mx.array, np.ndarray] | None = None):
    """Multi-row routed experts with single-pass pair bucketing, 1D-sorted gather_qmm, and
    continuous cross-layer / cross-wave NVMe read-ahead during tail groups.

    When `invariant=True` (or BT_INVARIANT_MOE=1), pairs run with `sorted_indices=False`
    (shape-invariant matvec kernel) and accumulate per row in canonical ascending
    `(logical_expert, original_route_rank)` order in float32 — invariant to physical slot
    permutation, batch row permutation, group width, and hit-first reordering.
    """
    use_inv = INVARIANT_MOE if invariant is None else bool(invariant)
    rec = _ACTIVE_RECORDER
    if replay_override is not None:
        w, idx_np = replay_override
        idx_np = np.asarray(idx_np, dtype=np.int64)
    st = ffn.experts
    flat_e = idx_np.reshape(-1)
    valid_mask = flat_e >= 0
    if not valid_mask.all():
        valid_pos = np.flatnonzero(valid_mask)
        fe = flat_e[valid_pos]
        order_all = valid_pos[np.argsort(fe, kind="stable")]
        fe_sorted = flat_e[order_all]
    else:
        order_all = np.argsort(flat_e, kind="stable")
        fe_sorted = flat_e[order_all]
    if fe_sorted.size == 0:
        return y

    # Unique sorted expert ids and exact contiguous slice boundaries [bounds[i] : bounds[i+1]] per expert.
    diff_idx = np.flatnonzero(np.diff(fe_sorted)) + 1
    bounds = np.empty(diff_idx.size + 2, dtype=np.int64)
    bounds[0] = 0
    bounds[1:-1] = diff_idx
    bounds[-1] = fe_sorted.size
    uniq_e = fe_sorted[bounds[:-1]]
    counts_arr = bounds[1:] - bounds[:-1]
    ids_sorted = uniq_e.tolist()
    max_eid = max(ffn.n_routed, int(fe_sorted[-1]) + 1)

    _update_anchors(st, ffn.key, max_eid, uniq_e, counts_arr, CROSSWAVE_ANCHORS)

    # Hit-first group scheduling: execute already-resident experts on the GPU immediately while NVMe reads misses.
    # In invariant mode, keep canonical sorted logical-expert group order.
    if (not use_inv) and HIT_FIRST and FUSED_GATHER_QMM and hasattr(st, "resident") and len(ids_sorted) > 1:
        hits, misses = [], []
        for e in ids_sorted:
            (hits if st.resident(ffn.key, e) else misses).append(e)
        ids = hits + misses if (hits and misses) else ids_sorted
    else:
        ids = ids_sorted

    if last_ids is not None:
        last_ids[ffn.key] = ids
    if hasattr(st, "reserve"):
        st.reserve(ffn.key, ids)

    n = st.batch_size(ffn.key, max(ffn.EXPERT_BATCH, BATCH_EXPERT_GROUP))
    n_exp = len(ids)
    groups = [ids[i : i + n] for i in range(0, n_exp, n)]
    B_rows, topk = idx_np.shape
    slot_lut = np.empty(max_eid, dtype=np.uint32)
    lim_arr = mx.array(ffn.a.swiglu_limit, dtype=mx.float32)
    next_queued = False
    reordered = len(groups) > 1 and ids is not ids_sorted
    if reordered:
        e_start = np.empty(max_eid, dtype=np.int64)
        e_end = np.empty(max_eid, dtype=np.int64)
        e_start[uniq_e] = bounds[:-1]
        e_end[uniq_e] = bounds[1:]
    prev_y = None
    pair_out = mx.zeros((B_rows, topk, y.shape[-1]), dtype=mx.float32) if use_inv else None
    rec_slots = np.full((B_rows, topk), -1, dtype=np.int64) if rec is not None else None
    rec_order: list[list[tuple[int, int]]] | None = ([[] for _ in range(B_rows)] if rec is not None else None)
    rec_shape: list[int] | None = None
    if layer_idx < 0 and ffn.key.startswith("L") and ffn.key[1:].isdigit():
        layer_idx = int(ffn.key[1:])

    for gi, group in enumerate(groups):
        # Lease the current group's exact reads before any optional traffic
        # can use the SSD queue or evict its hits. get_slots transfers the
        # lease to the GPU pins for the two in-flight groups.
        demand = st.demand(ffn.key, group) if hasattr(st, "demand") else nullcontext()
        with demand:
            for g in groups[gi + 1 : gi + 1 + GROUPS_AHEAD]:
                st.prefetch(ffn.key, g, optional=True)
            # As soon as all groups of this layer are queued, stream the next layer (or next wave's first layer)
            # while the GPU computes the remaining groups + hc_post.
            if not next_queued and next_target is not None and gi + 1 + GROUPS_AHEAD >= len(groups):
                _issue_readahead(st, next_target[0], next_target[1])
                next_queued = True

            if (use_inv or FUSED_GATHER_QMM) and hasattr(st, "get_slots"):
                slab, slots = st.get_slots(ffn.key, group)
                slot_lut[np.asarray(group, dtype=np.int64)] = np.asarray(slots, dtype=np.uint32)
                if not reordered:
                    e0 = gi * n
                    e1 = min(e0 + n, n_exp)
                    p0, p1_idx = int(bounds[e0]), int(bounds[e1])
                    pair_pos = order_all[p0:p1_idx]
                    pair_slots = slot_lut[fe_sorted[p0:p1_idx]]
                else:
                    pair_pos = np.concatenate([order_all[e_start[e] : e_end[e]] for e in group])
                    pair_slots = slot_lut[flat_e[pair_pos]]
                if not use_inv:
                    s_ord = np.argsort(pair_slots, kind="stable")
                    pair_pos = pair_pos[s_ord]
                    pair_slots = pair_slots[s_ord]
                rows_np = (pair_pos // topk).astype(np.int32)
                cols_np = (pair_pos % topk).astype(np.int32)
                r = mx.array(rows_np)
                c = mx.array(cols_np)
                rhs = mx.array(pair_slots)
                xr = xq[r][:, None, :]
                wk = w[r, c].astype(mx.float32)[:, None, None]
                q1, q3, q2 = slab.proj("w1"), slab.proj("w3"), slab.proj("w2")
                if rec is not None and rec_shape is None:
                    rec_shape = [1, 1, int(xr.shape[-1])] if use_inv else [int(xr.shape[0]), 1, int(xr.shape[-1])]
                if rec is not None:
                    for rr, cc, sl_v in zip(rows_np.tolist(), cols_np.tolist(), pair_slots.tolist()):
                        rec_slots[rr, cc] = int(sl_v)
                        if not use_inv:
                            rec_order[rr].append((int(idx_np[rr, cc]), int(cc)))
                if use_inv:
                    o = _fast_batch_ffn_invariant(xr, rhs, wk, lim_arr, q1, q3, q2)
                    pair_out = pair_out.at[r, c].add(o)
                else:
                    o = _fast_batch_ffn(xr, rhs, wk, lim_arr, q1, q3, q2)
                    y = y.at[r].add(o)
            else:
                y = ffn._experts_into(y, x, xq, w, idx_np, group)
                if rec is not None:
                    for e in group:
                        rs, cs = np.nonzero(idx_np == e)
                        for rr, cc in zip(rs.tolist(), cs.tolist()):
                            rec_order[rr].append((int(e), int(cc)))
        if gi + 1 < len(groups):
            if use_inv:
                mx.eval(pair_out)
            elif ASYNC_DB and FUSED_GATHER_QMM:
                if prev_y is not None:
                    mx.eval(prev_y)
                mx.async_eval(y)
                prev_y = y
            else:
                mx.eval(y)
    if prev_y is not None:
        mx.eval(y)
    if use_inv and pair_out is not None:
        # Canonical float32 accumulation per row: ascending (logical_expert, original_route_rank).
        canon_cols = np.argsort(np.where(idx_np >= 0, idx_np, np.iinfo(np.int64).max), axis=1, kind="stable")
        row_arange = mx.arange(B_rows, dtype=mx.int32)
        acc = mx.zeros_like(y)
        for j in range(topk):
            c_j = canon_cols[:, j]
            valid_j = np.take_along_axis(idx_np, c_j[:, None], axis=1)[:, 0] >= 0
            if not valid_j.any():
                continue
            contrib = pair_out[row_arange, mx.array(c_j.astype(np.int32))]
            if not valid_j.all():
                contrib = mx.where(mx.array(valid_j)[:, None], contrib, 0.0)
            acc = acc + contrib
        y = y + acc
        if rec is not None:
            for rr in range(B_rows):
                rec_order[rr] = [
                    (int(idx_np[rr, cc]), int(cc))
                    for cc in canon_cols[rr].tolist()
                    if int(idx_np[rr, cc]) >= 0
                ]
    if rec is not None:
        w_np = np.asarray(w.astype(mx.float32))
        sc_np = np.asarray(router_scores.astype(mx.float32)) if router_scores is not None else None
        for rr in range(B_rows):
            t2m, bm = compute_logit_margins(sc_np[rr], topk) if sc_np is not None else (None, None)
            rec.add(
                make_replay_record(
                    model_family="deepseek",
                    mode=("invariant" if use_inv else ("replay" if replay_override is not None else rec.mode)),
                    step=step_idx,
                    layer=layer_idx,
                    layer_key=ffn.key,
                    row=rr,
                    wave=wave_idx,
                    logical_experts=idx_np[rr].tolist(),
                    route_weights=w_np[rr].tolist(),
                    physical_slots=rec_slots[rr].tolist(),
                    gather_qmm_shape=rec_shape,
                    reduction_order=[[e, c_idx] for e, c_idx in rec_order[rr]],
                    top2_logit_margin=t2m,
                    boundary_logit_margin=bm,
                )
            )
    return y


def _readahead(ffn, bs: BatchState):
    """Before a layer's attention: top up any read-ahead slots for this wave's experts at `ffn`."""
    _issue_readahead(ffn.experts, ffn.key, bs.last_ids.get(ffn.key))


@mx.compile
def _hc_post_rows(x, residual, post, comb):
    """Block._hc_post without its [rows, j, k, d] intermediate (671 MB at 2048 rows): the same
    fp32 products added in the same order, one residual stream at a time."""
    r = residual.astype(mx.float32)
    acc = comb[:, 0, :, None] * r[:, 0, None, :]
    for j in range(1, r.shape[1]):
        acc = acc + comb[:, j, :, None] * r[:, j, None, :]
    return (post[..., None] * x.astype(mx.float32)[:, None, :] + acc).astype(x.dtype)


HC_FAST = os.environ.get("BT_HC_FAST", "1") == "1"


def _block(blk, x, pre_mix, p, bs, layer, sh, next_target=None, *,
           invariant: bool | None = None, step_idx: int = -1, wave_idx: int = 0):
    eps = blk.a.norm_eps
    hc_post = _hc_post_rows if HC_FAST else blk.hc_post
    t = time.perf_counter()
    residual = x
    attn_pre, attn_post, attn_comb = blk.hc_mixes(x, "attn", decode=True)
    t = _timed("mHC mixes", t, attn_pre, attn_post, attn_comb)
    h = rms_norm(blk.hc_pre(x, pre_mix), blk.attn_norm, eps)
    t = _timed("mHC pre + norm", t, h)
    h = _attention(blk.attn, h, p, bs, layer, sh)
    t = _timed("attention", t, h)
    x = hc_post(h, residual, attn_post, attn_comb)
    t = _timed("mHC post", t, x)
    residual = x
    ffn_pre, ffn_post, ffn_comb = blk.hc_mixes(x, "ffn", decode=True)
    t = _timed("mHC mixes", t, ffn_pre, ffn_post, ffn_comb)
    h = rms_norm(blk.hc_pre(x, attn_pre), blk.ffn_norm, eps)
    t = _timed("mHC pre + norm", t, h)
    use_inv = INVARIANT_MOE if invariant is None else bool(invariant)
    replay_override = None
    if _ACTIVE_REPLAY is not None:
        replay_override = _ACTIVE_REPLAY.get((step_idx, blk.ffn.key, wave_idx))
        if replay_override is None:
            replay_override = _ACTIVE_REPLAY.get((step_idx, blk.ffn.key))
    if _MOE_HOOK is not None:
        h = _MOE_HOOK(blk.ffn, h, layer)
    elif ROWWISE_MOE:  # diagnostic: the single-sequence decode path, one row at a time
        h = mx.concatenate([blk.ffn(h[r:r + 1]) for r in range(h.shape[0])])
    elif (not use_inv and _ACTIVE_RECORDER is None and replay_override is None and h.shape[0] == 1) or not hasattr(blk.ffn.experts, "get_slots"):
        h = blk.ffn(h)
    else:
        bias = blk.ffn._bias(h, None)
        w, idx, xq, y = blk.ffn._rs_c(h, bias)
        router_scores = None
        if _ACTIVE_RECORDER is not None and hasattr(blk.ffn, "gate_w"):
            router_scores = mx.sqrt(mx.logaddexp(h.astype(mx.float32) @ blk.ffn.gate_w.T, 0.0)) + bias
        h = _moe_rows(blk.ffn, h, xq, w, np.array(idx).astype(np.int64), y,
                      last_ids=bs.last_ids, next_target=next_target,
                      invariant=use_inv, step_idx=step_idx, wave_idx=wave_idx,
                      layer_idx=layer, router_scores=router_scores,
                      replay_override=replay_override).astype(h.dtype)
    t = _timed("moe (router, shared, routed + SSD)", t, h)
    x = hc_post(h, residual, ffn_post, ffn_comb)
    _timed("mHC post", t, x)
    return x, ffn_pre


def step_begin(model, bs: BatchState, tokens):
    """Embed one token per sequence -> (h [B, hc, d], pre_mix, engram hash ids or None)."""
    a = model.a
    tokens = [int(t) for t in tokens]
    hash_ids = None
    if model.ngram is not None:
        hash_ids = np.concatenate([model.ngram(s, [t]) for s, t in zip(bs.ngram, tokens)])
    h = model.embed_tokens(tokens)
    h = mx.repeat(h[:, None, :], a.hc_mult, axis=1)
    pre_mix = mx.zeros((bs.B, a.hc_mult), dtype=mx.float32)
    pre_mix[:, 0] = 1.0
    return h, pre_mix, hash_ids


def step_layers(model, bs: BatchState, h, pre_mix, sh: Shared, hash_ids, lo: int, hi: int,
                next_target: tuple[str, list[int] | None] | None = None, *,
                invariant: bool | None = None, step_idx: int = -1, wave_idx: int = 0):
    """Layers [lo, hi) at position bs.pos; advances bs.pos. -> (h, pre_mix)"""
    a, p = model.a, bs.pos
    for i in range(lo, hi):
        layer = model.layers[i]
        if layer.engram is not None:
            h = layer.engram(h, hash_ids[:, a.engram_layer_ids.index(i)], None)
        _readahead(layer.ffn, bs)
        nxt = (model.layers[i + 1].ffn.key, bs.last_ids.get(model.layers[i + 1].ffn.key)) if i + 1 < hi else next_target
        h, pre_mix = _block(layer, h, pre_mix, p, bs, i, sh, next_target=nxt,
                            invariant=invariant, step_idx=step_idx, wave_idx=wave_idx)
    bs.pos = p + 1
    return h, pre_mix


def step_end(model, h, pre_mix, sampler=None, sample_rows=None):
    """Final norm and head: logits [B, vocab], or with `sampler` the sampled ids [B] (the head
    then runs in blocks of rows, so the [B, vocab] logits -- 1 GB at 2048 rows -- never exist)."""
    t = time.perf_counter()
    h = rms_norm(Block.hc_pre(h, pre_mix), model.norm, model.a.norm_eps)
    if sampler is None:
        out = model.head(h).astype(mx.float32)
        if sample_rows is not None:
            out = out[mx.array(sample_rows)]
    elif sample_rows is not None:
        # Project unique prefixes in bounded blocks. Restore logical sample order
        # after the draws, even if siblings are interleaved across blocks.
        rows = np.asarray(sample_rows, dtype=np.int32)
        out = mx.zeros(len(rows), dtype=mx.int32)
        for b0 in range(0, h.shape[0], HEAD_BLOCK):
            indices = np.flatnonzero((rows >= b0) & (rows < b0 + HEAD_BLOCK))
            scores = model.head(h[b0 : b0 + HEAD_BLOCK]).astype(mx.float32)
            out[mx.array(indices.astype(np.int32))] = sampler(scores, mx.array(rows[indices] - b0))
            mx.eval(out)
    else:
        parts = []
        for b0 in range(0, h.shape[0], HEAD_BLOCK):
            parts.append(sampler(model.head(h[b0 : b0 + HEAD_BLOCK]).astype(mx.float32)))
            mx.eval(parts[-1])
        out = mx.concatenate(parts)
    _timed("head", t, out)
    return out


def step(model, bs: BatchState, tokens, sampler=None, *, sample_rows=None):
    """Feed one token per sequence (len B) at position bs.pos; returns logits [B, vocab], or the
    sampled ids [B] with `sampler` (logits block -> ids, e.g. mx.random.categorical)."""
    h, pre_mix, hash_ids = step_begin(model, bs, tokens)
    h, pre_mix = step_layers(model, bs, h, pre_mix, Shared(), hash_ids, 0, len(model.layers))
    return step_end(model, h, pre_mix, sampler, sample_rows)


def prefill_equal_prompts(model, prompt_list: list[list[int]], keep_rings=None, want_logits: bool = True):
    """Prefill M equal-length prompts in ONE 40-layer SSD sweep instead of 2*M full sweeps.

    Runs per-sequence causal Attention into each prompt's own SeqState while batching Engram, mHC,
    RMSNorm, and MoE across all M*L tokens per layer so each layer's routed experts stream from
    NVMe at most once. Also captures each prompt's final-token 40-layer routing signature.
    -> (states [SeqState], last_logits [M, vocab] or None, signatures [M][n_layers])
    """
    m_cnt = len(prompt_list)
    assert m_cnt >= 1
    seq_len = len(prompt_list[0])
    assert seq_len >= 1 and all(len(p) == seq_len for p in prompt_list), "prompts must share length"
    a = model.a
    eps = a.norm_eps
    keep_set = None if keep_rings is None else set(keep_rings)
    hc_post = _hc_post_rows if HC_FAST else Block.hc_post

    sts = [model.new_state() for _ in range(m_cnt)]
    shs = [Shared() for _ in range(m_cnt)]
    hashes = []
    for st, toks in zip(sts, prompt_list):
        toks = [int(t) for t in toks]
        hashes.append(model.ngram(st, toks, None) if model.ngram is not None else None)
        st.tokens.extend(toks)
    flat_toks = [int(t) for toks in prompt_list for t in toks]
    x_cat = mx.repeat(model.embed_tokens(flat_toks)[:, None, :], a.hc_mult, axis=1)
    pm_cat = mx.zeros((m_cnt * seq_len, a.hc_mult), dtype=mx.float32)
    pm_cat[:, 0] = 1.0
    prompt_lengths = (seq_len,) * m_cnt
    positions = mx.arange(0, seq_len)
    signatures: list[list[list[int]]] = [[[] for _ in range(len(model.layers))] for _ in range(m_cnt)]

    for i, layer in enumerate(model.layers):
        if layer.engram is not None:
            hid_cat = np.concatenate([hm[:, a.engram_layer_ids.index(i)] for hm in hashes], axis=0)
            x_cat = layer.engram(x_cat, hid_cat, None)
        attn_pre, attn_post, attn_comb = layer.hc_mixes(x_cat, "attn", prompt_lengths=prompt_lengths)
        h_in = rms_norm(layer.hc_pre(x_cat, pm_cat), layer.attn_norm, eps)
        attn_outs = [
            layer.attn(h_in[m * seq_len : (m + 1) * seq_len], positions, sts[m], sts[m].rings[i], shs[m], 0, 0)
            for m in range(m_cnt)
        ]
        if keep_set is not None and i not in keep_set:
            for st in sts:
                st.rings[i].kv = None
        h_attn = attn_outs[0] if m_cnt == 1 else mx.concatenate(attn_outs, axis=0)
        x_cat = hc_post(h_attn, x_cat, attn_post, attn_comb)

        ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(x_cat, "ffn", prompt_lengths=prompt_lengths)
        h_ffn = rms_norm(layer.hc_pre(x_cat, attn_pre), layer.ffn_norm, eps)
        ffn = layer.ffn
        if not hasattr(ffn, "_rs_c"):
            ffn._rs_c = mx.compile(ffn._route_shared)
        if h_ffn.shape[0] == 1 or not hasattr(ffn.experts, "get_slots"):
            w_rt, idx_rt = ffn.route(h_ffn)
            idx_np = np.array(idx_rt).astype(np.int64)
            h_moe = ffn(h_ffn)
        else:
            w_rt, idx_rt, xq, y = ffn._rs_c(h_ffn, ffn._bias(h_ffn, None))
            idx_np = np.array(idx_rt).astype(np.int64)
            h_moe = _moe_rows(ffn, h_ffn, xq, w_rt, idx_np, y).astype(h_ffn.dtype)
        for m in range(m_cnt):
            signatures[m][i] = idx_np[(m + 1) * seq_len - 1].tolist()
        x_cat = hc_post(h_moe, x_cat, ffn_post, ffn_comb)
        pm_cat = ffn_pre
        mx.eval(x_cat, pm_cat)

    for st in sts:
        st.pos = seq_len
    logits = None
    if want_logits and model.head is not None:
        last_idx = mx.array([(m + 1) * seq_len - 1 for m in range(m_cnt)], dtype=mx.int32)
        h_last = Block.hc_pre(x_cat[last_idx], pm_cat[last_idx])
        logits = model.head(rms_norm(h_last, model.norm, eps)).astype(mx.float32)
        mx.eval(logits)
    return sts, logits, signatures


def prefill_ragged_prompts(model, prompt_list: list[list[int]], keep_rings=None, want_logits: bool = True):
    """Prefill M variable-length prompts in ONE 40-layer SSD sweep with ZERO padding tokens.

    Concatenates only the true unpadded tokens (sum_m L_m) across Engram, mHC, RMSNorm and MoE so
    each layer's routed experts stream from NVMe once without wasting compute or KV space on pad tokens,
    while executing per-sequence causal MLA/YOCO Attention into each prompt's unpadded SeqState.
    -> (states [SeqState], last_logits [M, vocab] or None, signatures [M][n_layers])
    """
    m_cnt = len(prompt_list)
    assert m_cnt >= 1 and all(len(p) >= 1 for p in prompt_list), "prompts must be non-empty"
    a = model.a
    eps = a.norm_eps
    keep_set = None if keep_rings is None else set(keep_rings)
    hc_post = _hc_post_rows if HC_FAST else Block.hc_post

    lens = [len(p) for p in prompt_list]
    offs = np.cumsum([0] + lens).tolist()
    sts = [model.new_state() for _ in range(m_cnt)]
    shs = [Shared() for _ in range(m_cnt)]
    hashes = []
    for st, toks in zip(sts, prompt_list):
        toks = [int(t) for t in toks]
        hashes.append(model.ngram(st, toks, None) if model.ngram is not None else None)
        st.tokens.extend(toks)
    flat_toks = [int(t) for toks in prompt_list for t in toks]
    x_cat = mx.repeat(model.embed_tokens(flat_toks)[:, None, :], a.hc_mult, axis=1)
    pm_cat = mx.zeros((len(flat_toks), a.hc_mult), dtype=mx.float32)
    pm_cat[:, 0] = 1.0
    prompt_lengths = tuple(lens)
    pos_per_m = [mx.arange(0, L_m) for L_m in lens]
    signatures: list[list[list[int]]] = [[[] for _ in range(len(model.layers))] for _ in range(m_cnt)]

    for i, layer in enumerate(model.layers):
        if layer.engram is not None:
            hid_cat = np.concatenate([hm[:, a.engram_layer_ids.index(i)] for hm in hashes], axis=0)
            x_cat = layer.engram(x_cat, hid_cat, None)
        attn_pre, attn_post, attn_comb = layer.hc_mixes(x_cat, "attn", prompt_lengths=prompt_lengths)
        h_in = rms_norm(layer.hc_pre(x_cat, pm_cat), layer.attn_norm, eps)
        attn_outs = [
            layer.attn(h_in[offs[m] : offs[m + 1]], pos_per_m[m], sts[m], sts[m].rings[i], shs[m], 0, 0)
            for m in range(m_cnt)
        ]
        if keep_set is not None and i not in keep_set:
            for st in sts:
                st.rings[i].kv = None
        h_attn = attn_outs[0] if m_cnt == 1 else mx.concatenate(attn_outs, axis=0)
        x_cat = hc_post(h_attn, x_cat, attn_post, attn_comb)

        ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(x_cat, "ffn", prompt_lengths=prompt_lengths)
        h_ffn = rms_norm(layer.hc_pre(x_cat, attn_pre), layer.ffn_norm, eps)
        ffn = layer.ffn
        if not hasattr(ffn, "_rs_c"):
            ffn._rs_c = mx.compile(ffn._route_shared)
        if h_ffn.shape[0] == 1 or not hasattr(ffn.experts, "get_slots"):
            w_rt, idx_rt = ffn.route(h_ffn)
            idx_np = np.array(idx_rt).astype(np.int64)
            h_moe = ffn(h_ffn)
        else:
            w_rt, idx_rt, xq, y = ffn._rs_c(h_ffn, ffn._bias(h_ffn, None))
            idx_np = np.array(idx_rt).astype(np.int64)
            h_moe = _moe_rows(ffn, h_ffn, xq, w_rt, idx_np, y).astype(h_ffn.dtype)
        for m in range(m_cnt):
            signatures[m][i] = idx_np[offs[m + 1] - 1].tolist()
        x_cat = hc_post(h_moe, x_cat, ffn_post, ffn_comb)
        pm_cat = ffn_pre
        mx.eval(x_cat, pm_cat)

    for st, L_m in zip(sts, lens):
        st.pos = L_m
    logits = None
    if want_logits and model.head is not None:
        last_idx = mx.array([offs[m + 1] - 1 for m in range(m_cnt)], dtype=mx.int32)
        h_last = Block.hc_pre(x_cat[last_idx], pm_cat[last_idx])
        logits = model.head(rms_norm(h_last, model.norm, eps)).astype(mx.float32)
        mx.eval(logits)
    return sts, logits, signatures


# ------------------------------------------------------------------ multi-machine expert parallelism


def parse_direct_links(spec: str | None = None) -> dict[tuple[int, int], str]:
    """Parse MESH_DIRECT='3-0:10.77.30.1,2-0:10.77.20.1' -> {(hi_rank, lo_rank): target_ip_of_lo_rank}."""
    raw = os.environ.get("MESH_DIRECT", "") if spec is None else spec
    out: dict[tuple[int, int], str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        pair, host = item.split(":", 1)
        a, b = (int(x) for x in pair.split("-", 1))
        if a != b:
            out[(max(a, b), min(a, b))] = host.strip()
    return out


class Mesh:
    """TCP connections between `world` machines, one per pair. Rank r listens on port + r, accepts
    the higher ranks and connects to the lower ones. `exchange` sends one list of numpy arrays to
    every peer (in threads, so simultaneous large sends cannot deadlock on full socket buffers)
    and returns {peer rank: its list}. Trusted private link only: payloads are pickled."""

    def __init__(self, rank: int, hosts: list[str], port: int = 5600, direct: dict[tuple[int, int], str] | None = None):
        import socket
        import struct

        self.rank, self.world, self.sent, self.recv_s, self.expert_s = rank, len(hosts), 0, 0.0, 0.0
        self.direct = parse_direct_links() if direct is None else dict(direct)
        self.socks: dict[int, socket.socket] = {}
        srv = (
            socket.create_server(("", port + rank), family=socket.AF_INET6, dualstack_ipv6=True, reuse_port=True)
            if rank < self.world - 1
            else None
        )
        for r in range(rank):  # lower ranks: connect, then say who we are
            target = self.direct.get((rank, r), hosts[r])
            for _ in range(600):
                try:
                    sk = socket.create_connection((target, port + r), timeout=3.0)
                    sk.settimeout(None)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise ConnectionError(f"rank {r} at {target} did not answer")
            sk.sendall(struct.pack("!I", rank))
            self.socks[r] = sk
        while len(self.socks) < self.world - 1:  # higher ranks connect to us
            sk, _ = srv.accept()
            self.socks[struct.unpack("!I", self._recv_exact(sk, 4))[0]] = sk
        if srv is not None:
            srv.close()
        for sk in self.socks.values():
            sk.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                sk.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
        self.kv_sent = 0
        self.peers = sorted(self.socks)
        # Both directions must progress even when every peer fills its send buffer.
        from concurrent.futures import ThreadPoolExecutor
        self._io = ThreadPoolExecutor(max_workers=max(1, 2 * len(self.peers)))

    @staticmethod
    def _recv_exact(sk, n):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = sk.recv_into(view[got:], n - got)
            if not k:
                raise ConnectionError("peer closed")
            got += k
        return buf

    def send(self, r: int, items: list) -> None:
        """One message to rank r: numpy arrays as raw buffers after a small pickled header (no
        copy), anything else inside the header."""
        import pickle
        import struct

        arrs = [np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v for v in items]
        head = pickle.dumps([(v.dtype.str, v.shape) if isinstance(v, np.ndarray) else ("obj", v) for v in arrs])
        sk = self.socks[r]
        buffers = [memoryview(struct.pack("!Q", len(head)) + head)]
        buffers.extend(memoryview(v).cast("B") for v in arrs if isinstance(v, np.ndarray) and v.size)
        total = sum(v.nbytes for v in buffers[1:])
        self._transfer(sk, buffers, sending=True)
        self.sent += total

    @staticmethod
    def _transfer(sk, buffers, *, sending):
        """Scatter/gather one frame without concatenating tensor storage."""
        transfer = sk.sendmsg if sending else sk.recvmsg_into
        i = 0
        while i < len(buffers):
            result = transfer(buffers[i:i + 64])
            n = result if sending else result[0]
            if not n:
                raise ConnectionError("peer closed")
            while n >= len(buffers[i]):
                n -= len(buffers[i])
                i += 1
                if not n:
                    break
            if n:
                buffers[i] = buffers[i][n:]

    def recv(self, r: int) -> list:
        import pickle
        import struct

        sk = self.socks[r]
        head = pickle.loads(self._recv_exact(sk, struct.unpack("!Q", self._recv_exact(sk, 8))[0]))
        items = [val if kind == "obj" else np.empty(val, dtype=np.dtype(kind)) for kind, val in head]
        buffers = [memoryview(v).cast("B") for v in items if isinstance(v, np.ndarray) and v.size]
        if len(buffers) == 1:
            view = buffers[0]
            while view:
                n = sk.recv_into(view)
                if not n:
                    raise ConnectionError("peer closed")
                view = view[n:]
        elif buffers:
            self._transfer(sk, buffers, sending=False)
        return items

    def exchange(self, per_peer: dict, *, overlap=None) -> dict:
        """Exchange full-duplex frames using the mesh's persistent I/O workers."""
        from concurrent.futures import wait

        t0 = time.perf_counter()
        sends = [self._io.submit(self.send, r, per_peer[r]) for r in self.peers]
        reads = {r: self._io.submit(self.recv, r) for r in self.peers}
        if overlap is not None:
            overlap()
        wait([*sends, *reads.values()])
        for task in sends:
            task.result()
        self.recv_s += time.perf_counter() - t0
        return {r: task.result() for r, task in reads.items()}


def _wire_view(a: mx.array) -> np.ndarray:
    """Pin an immutable stage output through its NumPy view until send completes."""
    return np.asarray(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)


def _np(a: mx.array) -> np.ndarray:
    """Exact host copy; bf16 travels as its uint16 bit pattern."""
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16))
    return np.array(a)


def _mx(a: np.ndarray, bf16: bool) -> mx.array:
    x = mx.array(a)
    return x.view(mx.bfloat16) if bf16 else x


_SHARES: dict = {}  # world -> current shares (EP_SHARES at start; rebalanced when EP_DYNAMIC=1)
EP_DYNAMIC = os.environ.get("EP_DYNAMIC", "0") == "1"


def ep_shares(world: int) -> list[float]:
    """Each rank's fraction of every layer's experts: EP_SHARES=0.4,0.3,0.3 or equal."""
    if world not in _SHARES:
        env = os.environ.get("EP_SHARES")
        sh = [float(v) for v in env.split(",")] if env else [1.0 / world] * world
        assert len(sh) == world and abs(sum(sh) - 1) < 1e-6, "EP_SHARES needs one fraction per rank, summing to 1"
        _SHARES[world] = sh
    return _SHARES[world]


def owner(expert: np.ndarray, layer: int, world: int = 2) -> np.ndarray:
    """Rank that holds (layer, expert). Equal shares alternate; unequal shares (machines of
    different speed) cut a fixed pseudo-random order, so a small change of shares moves few experts."""
    sh = ep_shares(world)
    if max(sh) - min(sh) < 1e-9 and not EP_DYNAMIC:
        return (expert + layer) % world
    u = ((expert * 2654435761 + layer * 40503) % 1000) / 1000.0
    return np.searchsorted(np.cumsum(sh)[:-1], u, side="right")


def rebalance(mesh: "Mesh", expert_s: float) -> list[float]:
    """After a step: every rank reports the seconds it spent on its experts, and all ranks move
    the shares toward equal expert time (thermal throttling changes the machines' speeds within
    minutes). Every rank computes the same shares from the same numbers."""
    expert_s = float(np.float32(expert_s))
    got = mesh.exchange({r: [expert_s] for r in mesh.peers})
    times = {mesh.rank: float(np.float32(expert_s)), **{r: float(np.float32(v[0])) for r, v in got.items()}}
    sh = ep_shares(mesh.world)
    mean = sum(times.values()) / mesh.world
    new = [sh[r] * (mean / max(times[r], 1e-3)) ** 0.5 for r in range(mesh.world)]
    new = [min(max(v / sum(new), 0.1), 0.8) for v in new]
    _SHARES[mesh.world] = [round(v / sum(new), 4) for v in new]
    _SHARES[mesh.world][-1] = round(1 - sum(_SHARES[mesh.world][:-1]), 4)
    return _SHARES[mesh.world]


def moe_ep(ffn, x: mx.array, mesh: Mesh, layer: int) -> mx.array:
    """MoE.__call__ for this machine's rows when the routed experts are split between the
    machines: each machine runs its own experts for every machine's rows, then returns the
    other machines' shares."""
    if not hasattr(ffn, "_ep_route"):
        ffn._ep_route = mx.compile(ffn._route_inputs)
        ffn._ep_shared = mx.compile(ffn._shared_output)
    w, idx, xq = ffn._ep_route(x, ffn._bias(x, None))
    t = time.perf_counter()
    # xq is fp8-fake-quantized: it travels exactly as one byte per value plus scales
    codes, scales = _fp8_encode(xq)
    weights = w.astype(mx.float32)
    mx.eval(idx, codes, scales, weights)
    idx_np = np.asarray(idx, dtype=np.int64)
    msg = [_wire_view(codes), _wire_view(scales), _wire_view(weights), idx_np.astype(np.int16)]

    y = ffn._ep_shared(x)

    def overlap_local():
        # Issue the independent shared expert while peers exchange routes.
        mx.async_eval(y)
        if not READAHEAD:
            return
        # Schedule known local experts only after the full-duplex exchange
        # is in flight, so CPU bucketing and SSD reads do not delay the sends.
        local = idx_np[owner(idx_np, layer, mesh.world) == mesh.rank]
        _issue_readahead(ffn.experts, ffn.key, np.unique(local).tolist())

    theirs = mesh.exchange({r: msg for r in mesh.peers}, overlap=overlap_local)
    theirs = {r: [_fp8_decode(mx.array(v[0]), _mx(v[1], True)).astype(xq.dtype), v[2], v[3].astype(np.int64)] for r, v in theirs.items()}
    t = _timed("ep.exchange-in", t)
    order = [mesh.rank] + mesh.peers  # own rows first
    xq_all = mx.concatenate([xq] + [theirs[r][0] for r in mesh.peers])
    w_all = mx.concatenate([w.astype(mx.float32)] + [mx.array(theirs[r][1]) for r in mesh.peers])
    idx_all = np.concatenate([idx_np] + [theirs[r][2] for r in mesh.peers])
    mine = owner(idx_all, layer, mesh.world) == mesh.rank
    idx_all = np.where(mine, idx_all, -1)
    w_all = mx.where(mx.array(mine), w_all, 0.0)
    n = idx_all.shape[0]
    y_all = mx.zeros((n, x.shape[1]), dtype=mx.float32)
    if mine.any():
        shape = mx.zeros((max(n, 2), 1), dtype=mx.float32)  # read for its row count and dtype only
        y_all = _moe_rows(ffn, shape, xq_all, w_all, idx_all, y_all)
    mx.eval(y_all)
    mesh.expert_s += time.perf_counter() - t
    t = _timed("ep.own experts (all ranks' rows)", t)
    output = _wire_view(y_all)
    back, o = {}, x.shape[0]
    for r in order[1:]:
        k = theirs[r][2].shape[0]
        back[r] = [output[o : o + k]]
        o += k
    y = y + y_all[: x.shape[0]]
    got = mesh.exchange(back, overlap=lambda: mx.async_eval(y))
    _timed("ep.exchange-out", t)
    for r in mesh.peers:
        y = y + mx.array(got[r][0])
    return y.astype(x.dtype)


def step_ep(model, bs: BatchState, tokens, mesh: Mesh, sampler=None):
    """`step` with the routed experts split across machines (each decodes its own rows)."""
    global _MOE_HOOK
    _MOE_HOOK = lambda ffn, h, layer: moe_ep(ffn, h, mesh, layer)  # noqa: E731
    mesh.expert_s = 0.0
    try:
        out = step(model, bs, tokens, sampler)
        mx.eval(out)
    finally:
        _MOE_HOOK = None
    if EP_DYNAMIC:
        rebalance(mesh, mesh.expert_s)
    return out


def compressor_gb() -> float:
    """GB of RAM macOS's memory compressor occupies now: the sign that a run is over its memory
    budget (compute slows by a third well before anything fails)."""
    import subprocess

    out = subprocess.check_output(["vm_stat"], text=True)
    page = int(out.split("page size of")[1].split()[0])
    for line in out.splitlines():
        if line.startswith("Pages occupied by compressor"):
            return int(line.split(":")[1].strip().rstrip(".")) * page / 1e9
    return 0.0
