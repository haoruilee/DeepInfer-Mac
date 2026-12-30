"""DeepSeek-V4.1-Flash in MLX, for one sequence at a time.

A port of the official inference/model.py. The reference only knows two shapes of call --
a prefill from position 0 and single-token decode -- whereas this one runs any chunk of tokens
at any start position (chunked prefill, prefix reuse across chat turns, DeepInfer's SWA bounded
replay, speculative verification). All per-sequence state lives in `SeqState`, so the weights
are shared and stateless.

Routed experts never live in this module: `Weights.experts.get(layer_key, ids)` hands them over
(from the SSD stream in production, from memory in tests).
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from functools import lru_cache
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from . import ops, packed_kv
from .ops import Rope, act_quant, fp4_act_quant, index_head_sum, rms_norm, rope_tail


@dataclass
class Args:
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_mtp_layers: int = 3
    n_heads: int = 64
    n_routed_experts: int = 384
    n_activated_experts: int = 6
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    q_lora_rank: int = 1280
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    kv_source_layers: tuple = (2, 8, 14, 20)
    index_source_layers: tuple = (2, 8, 14, 20, 24, 28, 32, 36)
    original_seq_len: int = 65536
    rope_theta: float = 10000.0
    rope_factor: float = 16
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple = (1, 14)
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    compress_rope_theta: float = 160000.0
    compress_ratios: tuple = ()
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_n_activated_experts: int = 3
    image_token_id: int = 129264
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 295936
    vision_max_wh_ratio: int | None = None
    vision_rope_theta: float = 10000.0

    @classmethod
    def from_dict(cls, d: dict) -> "Args":
        names = cls.__dataclass_fields__
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in names}
        return cls(**kw)

    def moe(self, layer_id: int) -> tuple[int, int]:
        if layer_id < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return self.dspark_n_routed_experts, self.dspark_n_activated_experts


# ------------------------------------------------------------------------------ linear layers


class Linear:
    """bf16/fp32 weight, MLX mxfp8 (bit-exact from the fp8 checkpoint) or affine-quantized.
    fp8-quantized weights get their activations fp8-fake-quantized first, as the reference's
    fp8_gemm path does."""

    def __init__(self, d: dict, name: str, dtype=None):
        self.w = d[name + ".weight"]
        self.scales = d.get(name + ".scales")
        self.biases = d.get(name + ".biases")
        self.mode = "affine" if self.biases is not None else "mxfp8"
        if self.scales is None and dtype is not None:
            self.w = self.w.astype(dtype)
        if self.scales is not None:
            self.bits = 32 * self.w.shape[1] // (self.scales.shape[1] * (32 if self.mode == "mxfp8" else 64)) if self.mode == "affine" else 8
            self.group = 32 if self.mode == "mxfp8" else 64

    def __call__(self, x: mx.array) -> mx.array:
        if self.scales is None:
            return x.astype(self.w.dtype) @ self.w.T
        if self.mode == "mxfp8":
            x = act_quant(x)
        return mx.quantized_matmul(
            x, self.w, self.scales, self.biases, transpose=True, group_size=self.group, bits=self.bits, mode=self.mode
        )

    def rows(self, a: int, b: int) -> "Linear":
        """The output rows [a, b) as their own Linear (for the grouped wo_a)."""
        out = object.__new__(Linear)
        out.__dict__.update(self.__dict__)
        out.w = self.w[a:b]
        out.scales = None if self.scales is None else self.scales[a:b]
        out.biases = None if self.biases is None else self.biases[a:b]
        return out


class GroupedLinear:
    """wo_a: block-diagonal over groups (each group projects only its own heads). One batched
    gather_qmm over the groups instead of a matmul per group."""

    def __init__(self, lin: Linear, groups: int):
        self.lin, self.g = lin, groups
        rows = lin.w.shape[0] // groups
        if lin.scales is not None:
            self.w = lin.w.reshape(groups, rows, -1)
            self.scales = lin.scales.reshape(groups, rows, -1)
            self.biases = None if lin.biases is None else lin.biases.reshape(groups, rows, -1)
            self.idx = mx.arange(groups, dtype=mx.uint32)
        else:
            self.w = lin.w.reshape(groups, rows, -1)

    def __call__(self, o: mx.array) -> mx.array:
        """o: [L, groups, in] -> [L, groups * rows]"""
        L = o.shape[0]
        x = o.swapaxes(0, 1)[:, None]  # [g, 1, L, in]
        if self.lin.scales is None:
            y = x.astype(self.w.dtype) @ self.w.swapaxes(-1, -2)[:, None]
        else:
            y = mx.gather_qmm(x, self.w, self.scales, self.biases, lhs_indices=self.idx, rhs_indices=self.idx,
                              transpose=True, group_size=self.lin.group, bits=self.lin.bits, mode=self.lin.mode)
        return y.reshape(self.g, L, -1).swapaxes(0, 1).reshape(L, -1)


@dataclass
class ExpertWeights:
    """One routed expert: per projection (packed, scales, biases-or-None, bits, mode)."""

    w1: tuple
    w3: tuple
    w2: tuple


def _qmm(x, p):
    q, s, b, bits, mode = p
    if s.dtype == mx.uint16 and mode == "affine":  # bf16 bits as stored on SSD
        s, b = s.view(mx.bfloat16), b.view(mx.bfloat16)
    group = 32 if mode.startswith("mx") else 64
    return mx.quantized_matmul(x, q, s, b, transpose=True, group_size=group, bits=bits, mode=mode)


def swiglu(gate: mx.array, up: mx.array, limit: float) -> mx.array:
    return _swiglu_c(gate, up, mx.array(limit, dtype=mx.float32))


@mx.compile
def _swiglu_c(gate, up, limit):
    gate, up = gate.astype(mx.float32), up.astype(mx.float32)
    up = mx.where(limit > 0, mx.clip(up, -limit, limit), up)
    gate = mx.where(limit > 0, mx.minimum(gate, limit), gate)
    return gate * mx.sigmoid(gate) * up


def run_expert(xq: mx.array, e: ExpertWeights, weights: mx.array | None, limit: float) -> mx.array:
    """xq: the fp8-fake-quantized input rows (quantized once per MoE call)."""
    key = tuple(p[3:] for p in (e.w1, e.w3, e.w2)) + (e.w1[2] is None,)
    f = _expert_fns.get(key)
    if f is None:
        f = _expert_fns[key] = mx.compile(lambda xq, w, lim, a1, b1, c1, a3, b3, c3, a2, b2, c2: _expert(
            xq, w, lim, (a1, b1, c1, *key[0]), (a3, b3, c3, *key[1]), (a2, b2, c2, *key[2])))
    w = weights if weights is not None else mx.ones((xq.shape[0], 1), dtype=mx.float32)
    return f(xq, w, mx.array(limit, dtype=mx.float32), *e.w1[:3], *e.w3[:3], *e.w2[:3])


_expert_fns: dict = {}
_ffn_fns: dict = {}


def _per_expert_ffn(x, wk, slots, p1, p3, p2, limit, dtype):
    """Prefill: pairs sorted by slot; one quantized_matmul per expert over its contiguous rows."""
    slots = np.asarray(slots)
    cuts = np.flatnonzero(np.diff(slots)) + 1
    starts, ends = np.concatenate([[0], cuts]), np.concatenate([cuts, [len(slots)]])
    lim = mx.array(limit, dtype=mx.float32)
    outs = []
    for a0, a1 in zip(starts.tolist(), ends.tolist()):
        sl = int(slots[a0])
        xe = x[a0:a1]
        mm = lambda v, p: mx.quantized_matmul(v, p[0][sl], p[1][sl], p[2][sl], transpose=True, group_size=64, bits=p[3])
        h = act_quant((wk[a0:a1] * _swiglu_c(mm(xe, p1), mm(xe, p3), lim)).astype(dtype))
        outs.append(mm(h, p2).astype(mx.float32))
    return outs[0] if len(outs) == 1 else mx.concatenate(outs)


def _slab_ffn(xr, rhs, wk, limit, p1, p3, p2):
    """Routed SwiGLU over slab slots: three gather_qmm + activation, compiled as one graph."""
    g = mx.gather_qmm(xr, *p1[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p1[3], sorted_indices=True)
    u = mx.gather_qmm(xr, *p3[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p3[3], sorted_indices=True)
    h = act_quant((wk * _swiglu_c(g, u, limit)).astype(xr.dtype))
    o = mx.gather_qmm(h, *p2[:3], rhs_indices=rhs, transpose=True, group_size=64, bits=p2[3], sorted_indices=True)
    return o.reshape(-1, o.shape[-1]).astype(mx.float32)


def _expert(xq, w, limit, p1, p3, p2):
    h = _swiglu_c(_qmm(xq, p1), _qmm(xq, p3), limit)
    return _qmm(act_quant(((w * h).astype(xq.dtype))), p2)


# ------------------------------------------------------------------------------ caches


class Ring:
    """A layer's sliding-window KV: `window` slots plus the position each one holds (-1 empty)."""

    def __init__(self, window: int, dim: int):
        self.kv = mx.zeros((window, dim), dtype=mx.bfloat16)
        self.pos = np.full(window, -1, dtype=np.int64)

    def copy(self) -> "Ring":
        r = object.__new__(Ring)
        r.kv, r.pos = self.kv, self.pos.copy()
        return r


class Growable:
    """Append-only [n, dim] buffer, grown in steps (like mlx-lm's KVCache)."""

    STEP = 1024
    packed = False

    def __init__(self, dim: int, dtype=mx.bfloat16):
        self.dim = dim
        self.buf = mx.zeros((0, dim), dtype=dtype)
        self.n = 0

    def append(self, x: mx.array):
        need = self.n + x.shape[0]
        if need > self.buf.shape[0]:
            grow = max(self.STEP, need - self.buf.shape[0])
            self.buf = mx.concatenate([self.buf, mx.zeros((grow, self.buf.shape[1]), dtype=self.buf.dtype)])
        self.buf[self.n : need] = x.astype(self.buf.dtype)
        self.n = need

    def view(self, n: int | None = None) -> mx.array:
        return self.buf[: self.n if n is None else n]

    def truncate(self, n: int):
        self.n = min(self.n, n)


class PackedKV(Growable):
    packed = True

    def __init__(self, dim):
        super().__init__(dim // 16 * 9, dtype=mx.uint8)
        self.dim = dim

    def view(self, n=None):
        return packed_kv.unpack(super().view(n), self.dim)


class StripedKV:
    """Global compressed positions, physically striped in pages across ranks."""

    PAGE = 16

    def __init__(self, dim, mesh, packed=False):
        self.mesh = mesh
        self.packed = packed
        self.local = PackedKV(dim) if packed else Growable(dim)
        self.local.STEP = max(self.PAGE, Growable.STEP // mesh.world)
        self.n = 0

    def _count(self, n):
        cycles, tail = divmod(n, self.PAGE * self.mesh.world)
        return cycles * self.PAGE + min(self.PAGE, max(0, tail - self.mesh.rank * self.PAGE))

    def append(self, x):
        end = self.n + x.shape[0]
        if self._count(end) > self.local.n:
            slots = np.arange(self.local.n, self._count(end), dtype=np.int32)
            page, offset = divmod(slots, self.PAGE)
            ids = (page * self.mesh.world + self.mesh.rank) * self.PAGE + offset
            self.local.append(x[mx.array(ids - self.n)])
            # Materialize the shard so the lazy graph can release the full chunk.
            mx.async_eval(self.local.buf)
        self.n = end

    def truncate(self, n):
        self.n = min(self.n, n)
        self.local.truncate(self._count(self.n))

    def gather(self, ci, collective=False, recent=None):
        # Candidate layers can select different rows. Request exact local slots,
        # deduplicated across the query block, then restore order on device.
        mesh = self.mesh
        before = mesh.sent
        ids, inverse = np.unique(np.asarray(ci).reshape(-1), return_inverse=True)
        start = self.n if recent is None else recent[0]
        old = (ids >= 0) & (ids < start)
        page, offset = divmod(ids, self.PAGE)
        owners = page % mesh.world
        slots = page // mesh.world * self.PAGE + offset
        where = [np.flatnonzero((owners == r) & old) for r in range(mesh.world)]
        buf = self.local.buf
        wire_dtype = mx.uint8 if self.packed else mx.uint16
        if collective:
            # Every rank has the same winner IDs and the same current chunk.
            received = {}
            if old.any():
                mine = where[mesh.rank]
                values = buf[mx.array(slots[mine])] if mine.size else None
                packet = [np.asarray(values.view(wire_dtype))] if mine.size else []
                received = mesh.exchange({r: packet for r in mesh.peers})
        else:
            requests = mesh.exchange({r: [slots[where[r]]] for r in mesh.peers})
            replies = {}
            for r, (wanted,) in requests.items():
                replies[r] = [np.asarray(buf[mx.array(wanted)].view(wire_dtype))] if wanted.size else []
            received = mesh.exchange(replies)
        mesh.kv_sent += mesh.sent - before
        rows = mx.zeros((ids.size, buf.shape[1]), dtype=buf.dtype)
        for r, idx in enumerate(where):
            if idx.size:
                values = (buf[mx.array(slots[idx])] if r == mesh.rank
                          else mx.array(received[r][0]).view(buf.dtype))
                rows[mx.array(idx.astype(np.int32))] = values
        if recent is not None:
            new = np.flatnonzero(ids >= start)
            if new.size:
                rows[mx.array(new.astype(np.int32))] = recent[1][mx.array(ids[new] - start)]
        remap = inverse.astype(np.int32)
        remap[ids[remap] < 0] = -1
        return rows, mx.array(remap.reshape(ci.shape))


import itertools

_COMP_SEQ_IDS = itertools.count(1)


@dataclass
class CompressorState:
    ratio: int
    kv: Growable | StripedKV  # RoPE'd, fp4-fake-quantized compressed latents
    index_k: Growable | None  # indexer keys derived from the same latents
    tail_kv: mx.array | None = None  # incomplete group carried over (fp32, pre-pool)
    tail_score: mx.array | None = None
    # #18: Incremental key L2-norm summary and layer-scoped HOT vote carry cache.
    index_k_rho: mx.array | None = None  # float32 [<= index_k.n], upward-rounded ||k_t||_2
    index_k_rho_len: int = 0
    history_version: int = 0
    seq_id: int = field(default_factory=lambda: next(_COMP_SEQ_IDS))
    hot_votes_by_layer: dict[tuple[int, bool], tuple[int, int, int, mx.array]] = field(default_factory=dict)
    # DoSA++ causal decode history: layer_id -> up to 3 recent (q [1,H,D], w [1,H], vis_end).
    dosa_pp_hist: dict[int, list[tuple[int, int, mx.array, mx.array, int]]] = field(default_factory=dict)
    # DoSA++ Appendix A dynamic seed votes: layer_id -> list[(seq_id, ver, winners_2d_np, vis_end)].
    dosa_pp_seed_votes: dict[int, list[tuple[int, int, object, int]]] = field(default_factory=dict)
    # DoSA++ Sec. 7 adaptive 2G/2L mix: layer_id -> (seq_id, ver, n_global).
    dosa_pp_n_global: dict[int, tuple[int, int, int]] = field(default_factory=dict)

    def truncate_indexer_cache(self, new_len: int):
        """Truncate cached key norms and drop any votes / DoSA++ history invalidated by rollback."""
        new_len = max(0, int(new_len))
        if new_len < self.index_k_rho_len:
            self.index_k_rho_len = new_len
            self.index_k_rho = self.index_k_rho[:new_len] if (self.index_k_rho is not None and new_len > 0) else None
            self.history_version += 1
        stale = [
            key for key, (sid, ver, vlen, _) in self.hot_votes_by_layer.items()
            if sid != self.seq_id or ver != self.history_version or vlen > new_len
        ]
        for key in stale:
            del self.hot_votes_by_layer[key]
        for lid in list(self.dosa_pp_hist):
            kept = [
                e for e in self.dosa_pp_hist[lid]
                if e[0] == self.seq_id and e[1] == self.history_version and e[4] <= new_len
            ]
            if kept:
                self.dosa_pp_hist[lid] = kept
            else:
                del self.dosa_pp_hist[lid]
        for lid in list(self.dosa_pp_seed_votes):
            kept_v = [
                e for e in self.dosa_pp_seed_votes[lid]
                if e[0] == self.seq_id and e[1] == self.history_version and e[3] <= new_len
            ]
            if kept_v:
                self.dosa_pp_seed_votes[lid] = kept_v
            else:
                del self.dosa_pp_seed_votes[lid]
        for lid in list(self.dosa_pp_n_global):
            sid, ver, _ = self.dosa_pp_n_global[lid]
            if sid != self.seq_id or ver != self.history_version:
                del self.dosa_pp_n_global[lid]

    def clear_indexer_cache(self):
        """Drop all cached key norms, HOT votes, and DoSA++ caches."""
        self.index_k_rho = None
        self.index_k_rho_len = 0
        self.hot_votes_by_layer.clear()
        self.dosa_pp_hist.clear()
        self.dosa_pp_seed_votes.clear()
        self.dosa_pp_n_global.clear()
        self.history_version += 1

    def fork_indexer_cache(self) -> dict:
        """Read-only snapshot descriptor for forked sequences; never aliases mutable vote state."""
        return {
            "parent_seq_id": self.seq_id,
            "history_version": self.history_version,
            "rho_len": self.index_k_rho_len,
            "rho_buf": self.index_k_rho[:self.index_k_rho_len] if (self.index_k_rho is not None and self.index_k_rho_len > 0) else None,
        }

    def attach_forked_rho(self, desc: dict):
        """Seed a newly forked CompressorState with read-only prefix norms from parent."""
        buf = desc.get("rho_buf")
        rlen = int(desc.get("rho_len", 0))
        self.index_k_rho = buf
        self.index_k_rho_len = rlen if buf is not None else 0
        self.hot_votes_by_layer.clear()
        self.dosa_pp_hist.clear()
        self.dosa_pp_seed_votes.clear()
        self.dosa_pp_n_global.clear()
        self.history_version += 1

    def get_dosa_pp_seed_votes(self, layer_id: int, valid_len: int | None = None) -> list:
        entries = self.dosa_pp_seed_votes.get(int(layer_id), [])
        out = []
        for sid, ver, winners, vis_end in entries:
            if sid != self.seq_id or ver != self.history_version:
                continue
            if valid_len is not None and vis_end > valid_len:
                continue
            out.append(winners)
        return out

    def append_dosa_pp_seed_votes(self, layer_id: int, winners, vis_end: int, max_queries: int = 1536):
        lid = int(layer_id)
        entries = [
            e for e in self.dosa_pp_seed_votes.get(lid, [])
            if e[0] == self.seq_id and e[1] == self.history_version
        ]
        arr = winners if getattr(winners, "ndim", 1) == 2 else winners[None, :]
        entries.append((self.seq_id, self.history_version, arr, int(vis_end)))
        total = 0
        kept = []
        for e in reversed(entries):
            q_cnt = int(e[2].shape[0])
            if total >= max_queries:
                break
            if total + q_cnt > max_queries:
                take = max_queries - total
                kept.append((e[0], e[1], e[2][-take:], e[3]))
                total = max_queries
                break
            kept.append(e)
            total += q_cnt
        kept.reverse()
        self.dosa_pp_seed_votes[lid] = kept

    def get_dosa_pp_n_global(self, layer_id: int, default: int = 2) -> int:
        entry = self.dosa_pp_n_global.get(int(layer_id))
        if entry is None:
            return int(default)
        sid, ver, val = entry
        if sid != self.seq_id or ver != self.history_version:
            return int(default)
        return int(val)

    def set_dosa_pp_n_global(self, layer_id: int, n_global: int):
        self.dosa_pp_n_global[int(layer_id)] = (self.seq_id, self.history_version, int(n_global))

    def get_dosa_pp_history(self, layer_id: int, max_len: int = 3) -> list[tuple[mx.array, mx.array, int]]:
        entries = self.dosa_pp_hist.get(int(layer_id), [])
        valid = [(q, w, v) for sid, ver, q, w, v in entries if sid == self.seq_id and ver == self.history_version]
        return valid[-max_len:] if max_len > 0 else []

    def append_dosa_pp_history(self, layer_id: int, q: mx.array, w: mx.array, vis_end: int, max_len: int = 3):
        lid = int(layer_id)
        entries = [e for e in self.dosa_pp_hist.get(lid, []) if e[0] == self.seq_id and e[1] == self.history_version]
        entries.append((self.seq_id, self.history_version, q, w, int(vis_end)))
        self.dosa_pp_hist[lid] = entries[-max_len:]

    def get_hot_votes(self, layer_id: int, common_vis: int, is_candidate_source: bool = False) -> mx.array | None:
        entry = self.hot_votes_by_layer.get((int(layer_id), bool(is_candidate_source)))
        if entry is None:
            return None
        sid, ver, valid_len, vote_ids = entry
        if sid != self.seq_id or ver != self.history_version or valid_len > common_vis:
            return None
        return vote_ids

    def set_hot_votes(self, layer_id: int, valid_len: int, vote_ids: mx.array | None, is_candidate_source: bool = False):
        key = (int(layer_id), bool(is_candidate_source))
        if vote_ids is None:
            self.hot_votes_by_layer.pop(key, None)
        else:
            self.hot_votes_by_layer[key] = (self.seq_id, self.history_version, int(valid_len), vote_ids)

    def indexer_cache_bytes(self) -> int:
        total = 0
        if self.index_k_rho is not None and self.index_k_rho_len > 0:
            total += int(self.index_k_rho_len) * int(self.index_k_rho.itemsize)
        for _, _, _, v in self.hot_votes_by_layer.values():
            total += int(v.nbytes)
        return total


@dataclass
class SeqState:
    """Everything one sequence carries between forward calls."""

    rings: list[Ring]
    comp: dict[int, CompressorState]
    tokens: list[int] = field(default_factory=list)
    compressed_ids: list[int] = field(default_factory=list)  # engram token history
    pos: int = 0  # tokens fed so far
    mtp_rings: list[Ring] = field(default_factory=list)

    def snapshot(self) -> dict:
        """Cheap rollback point for speculative decoding: arrays are immutable values."""
        return {
            "rings": [r.copy() for r in self.rings],
            "mtp_rings": [r.copy() for r in self.mtp_rings],
            "comp": {k: (c.kv.n, None if c.index_k is None else c.index_k.n, c.tail_kv, c.tail_score) for k, c in self.comp.items()},
            "comp_rho": {k: (c.index_k_rho_len, c.history_version) for k, c in self.comp.items()},
            "tokens": len(self.tokens),
            "compressed": len(self.compressed_ids),
            "pos": self.pos,
        }

    def restore(self, snap: dict):
        # Snapshots are reused by prefix caching and matched benchmarks. Ring objects are
        # mutable even though their MLX arrays are values.
        self.rings = [r.copy() for r in snap["rings"]]
        self.mtp_rings = [r.copy() for r in snap["mtp_rings"]]
        comp_rho = snap.get("comp_rho", {})
        for k, (n, nk, tk, ts) in snap["comp"].items():
            c = self.comp[k]
            c.kv.truncate(n)
            if c.index_k is not None:
                c.index_k.truncate(nk)
            c.tail_kv, c.tail_score = tk, ts
            if k in comp_rho:
                saved_len, saved_ver = comp_rho[k]
                if c.history_version != saved_ver:
                    c.hot_votes_by_layer.clear()
                c.truncate_indexer_cache(min(saved_len, nk if nk is not None else 0))
            elif nk is not None:
                c.truncate_indexer_cache(nk)
            else:
                c.clear_indexer_cache()
        del self.tokens[snap["tokens"] :]
        del self.compressed_ids[snap["compressed"] :]
        self.pos = snap["pos"]


@lru_cache(maxsize=2)
def _sparse_pages(packed=False):
    """Read window and selected compressed slots into the attention tile in one pass."""
    return mx.fast.metal_kernel(
        name="dosa_page_tile",
        input_names=["window", "wi", "pool", "slots"],
        output_names=["tile", "valid"],
        header=f"#define PACKED {int(packed)}\n" + (packed_kv.METAL_UNPACK if packed else ""),
        source="""
            uint i = thread_position_in_grid.x;
            uint j = i / DIM, d = i % DIM;
            uint r = j / (W + K), col = j % (W + K);
            int slot = col < W ? wi[r*W+col] : slots[r*K+col-W];
            if (!d) valid[j] = slot >= 0;
            size_t src = size_t(max(slot, 0)) * DIM + d;
            if (slot < 0) tile[i] = 0;
            else if (col < W) tile[i] = window[src];
            #if PACKED
            else tile[i] = bfloat16_t(read_fp4_kv(pool, slot, DIM, d));
            #else
            else tile[i] = pool[src];
            #endif
        """)


class Shared:
    """What attention layers hand down the stack within one forward (SharedAttentionRuntime)."""

    def __init__(self):
        self.recent_kv = None
        self.cached_selection = None
        self.collective = False
        self.comp: CompressorState | None = None
        self.index_k: Growable | None = None
        self.topk: mx.array | None = None
        self.candidates: mx.array | None = None
        self.candidate_blocks: mx.array | None = None

    def gather(self, ci):
        kv = self.comp.kv
        if isinstance(kv, StripedKV):
            if self.recent_kv is not None and self.recent_kv[0] == 0:
                return self.recent_kv[1], ci
            # Reuse a single query block across layers sharing both KV and Top-K.
            if ci.shape == self.topk.shape:
                cached = self.cached_selection
                if cached is None or cached[0] is not kv or cached[1] is not self.topk:
                    self.cached_selection = (kv, self.topk, kv.gather(ci, self.collective, self.recent_kv))
                return self.cached_selection[2]
            return kv.gather(ci, self.collective, self.recent_kv)
        return kv.buf, ci

    def attention_tile(self, window, wi, ci):
        if ci is None:
            return window[mx.maximum(wi, 0)], wi >= 0
        pool, slots = self.gather(ci)
        rows, width = wi.shape
        k, dim = ci.shape[1], window.shape[1]
        return _sparse_pages(pool.dtype == mx.uint8)(
            inputs=[window, wi, pool, slots],
            template=[("W", width), ("K", k), ("DIM", dim)],
            grid=(rows * (width + k) * dim, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, width + k, dim), (rows, width + k)],
            output_dtypes=[window.dtype, mx.bool_])


# ------------------------------------------------------------------------------ attention


class Attention:
    index_mesh = None
    INDEX_SCORE_BUDGET = 1 << 27  # elements of the [rows, heads, T] indexer score per query block

    def __init__(self, a: Args, layer_id: int, d: dict, is_backbone: bool = True):
        self.a, self.layer_id = a, layer_id
        self.ratio = a.compress_ratios[layer_id]
        self.is_kv_source = is_backbone and layer_id in a.kv_source_layers
        self.is_index_source = is_backbone and layer_id in a.index_source_layers
        self.owns_index_k = self.is_index_source and layer_id in a.kv_source_layers
        self.is_candidate_source = layer_id == a.candidate_source_layer
        self.uses_candidates = 0 <= a.candidate_source_layer < layer_id
        self.sink = d["attn.attn_sink"].astype(mx.float32)
        self.wq_a = Linear(d, "attn.wq_a")
        self.q_norm = d["attn.q_norm.weight"]
        self.wq_b = Linear(d, "attn.wq_b")
        self.wkv = Linear(d, "attn.wkv")
        self.kv_norm = d["attn.kv_norm.weight"]
        self.wo_a = GroupedLinear(Linear(d, "attn.wo_a"), a.o_groups)
        self.wo_b = Linear(d, "attn.wo_b")
        self.scale = a.head_dim**-0.5
        if self.ratio:
            self.rope = Rope(a.rope_head_dim, a.original_seq_len, a.compress_rope_theta, a.rope_factor, a.beta_fast, a.beta_slow)
        else:
            self.rope = Rope(a.rope_head_dim, 0, a.rope_theta, a.rope_factor, a.beta_fast, a.beta_slow)
        if self.is_kv_source:
            self.c_wkv = Linear(d, "attn.compressor.wkv", dtype=mx.float32 if self.ratio > 1 else None)
            self.c_wgate = Linear(d, "attn.compressor.wgate", dtype=mx.float32) if self.ratio > 1 else None
            self.c_norm = d["attn.compressor.norm.weight"]
        if self.is_index_source:
            self.i_wq_b = Linear(d, "attn.indexer.wq_b")
            self.i_weights_proj = Linear(d, "attn.indexer.weights_proj")
            if self.owns_index_k:
                self.i_wk = Linear(d, "attn.indexer.wk")
                self.i_k_norm = d["attn.indexer.k_norm.weight"]

    # -- compressor

    def _compress(self, x: mx.array, c: CompressorState) -> mx.array | None:
        """New complete groups' pooled latents (pre-RoPE, normed, bf16), or None."""
        eps = self.a.norm_eps
        if self.ratio == 1:
            return rms_norm(self.c_wkv(x), self.c_norm, eps)
        xf = x.astype(mx.float32)
        kv, score = self.c_wkv(xf), self.c_wgate(xf)
        if c.tail_kv is not None:
            kv, score = mx.concatenate([c.tail_kv, kv]), mx.concatenate([c.tail_score, score])
        n = kv.shape[0]
        full = n // self.ratio * self.ratio
        c.tail_kv = kv[full:] if full < n else None
        c.tail_score = score[full:] if full < n else None
        if full == 0:
            return None
        kv = kv[:full].reshape(-1, self.ratio, kv.shape[-1])
        score = score[:full].reshape(-1, self.ratio, score.shape[-1])
        pooled = (kv * mx.softmax(score, axis=1, precise=True)).sum(axis=1)
        return rms_norm(pooled.astype(x.dtype), self.c_norm, eps)

    # -- indexer

    def _append_index_keys(self, c, latent, first_group):
        if latent is not None:
            gpos = mx.arange(first_group, first_group + latent.shape[0]) * self.ratio
            k = rms_norm(self.i_wk(latent), self.i_k_norm, self.a.norm_eps)
            c.index_k.append(fp4_act_quant(rope_tail(k, self.rope.cos_sin(gpos), self.a.rope_head_dim)))

    def _indexer(self, x, qr, latent, first_group, positions, sh: Shared, c: CompressorState, end: int):
        a, r, rd = self.a, self.ratio, self.a.rope_head_dim
        if self.owns_index_k:
            self._append_index_keys(c, latent, first_group)
            sh.index_k = c.index_k
        L = x.shape[0]
        sh.collective = False
        q = self.i_wq_b(qr).reshape(L, a.index_n_heads, a.index_head_dim)
        q = fp4_act_quant(rope_tail(q, self.rope.cos_sin(positions), rd))
        visible = (positions + 1) // r  # compressed positions each query may see
        T = end // r
        index_k = sh.index_k.view(T).astype(mx.bfloat16)
        w = (self.i_weights_proj(x).astype(mx.float32) * (a.index_head_dim**-0.5 * a.index_n_heads**-0.5)).astype(mx.bfloat16)
        from .flash_indexer_mlx import flash_indexer_enabled, run_flash_indexer

        # When every key fits in Top-K, exchanging winners cannot prune work.
        if (self.index_mesh is not None and self.index_mesh.world > 1
                and T >= self.index_mesh.world and T > a.index_topk):
            from .flash_indexer_mlx import distributed_index_topk, distributed_query_topk, index_span

            mesh = self.index_mesh
            sh.collective = True
            if L >= 8 * mesh.world and os.environ.get("DEEPINFER_INDEX_SHARD_AXIS") != "key":
                return distributed_query_topk(self, q, w, visible, index_k, mesh)
            lo, hi = index_span(mesh, T)
            return distributed_index_topk(self, q, w, visible, index_k[lo:hi], lo, mesh)
        if flash_indexer_enabled() and T >= 2048:
            return run_flash_indexer(self, q, w, visible, index_k, T, sh)
        # query blocks keep the [rows, heads, T] score tensor near 512 MB at long context
        QB = max(1, self.INDEX_SCORE_BUDGET // (a.index_n_heads * max(T, 1)))
        outs, cands = [], []
        for b0 in range(0, L, QB):
            b1 = min(L, b0 + QB)
            idx, cand = self._index_block(q[b0:b1], w[b0:b1], visible[b0:b1], index_k, T, sh, b0, b1)
            outs.append(idx)
            if cand is not None:
                cands.append(cand)
        if cands:
            sh.candidates = cands[0] if len(cands) == 1 else mx.concatenate(cands)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs)

    def _index_block(self, q, w, visible, index_k, T, sh: Shared, b0: int, b1: int):
        a = self.a
        # Round to BF16 at the same boundaries as the reference. The indexer's scaled
        # FP4 operands fit in BF16, but products from different scale groups can still
        # lose low bits during FP32 reduction (see experiments/fp4_index_cutoff.py).
        bf = mx.bfloat16
        score = mx.einsum("lhd,td->lht", q.astype(bf), index_k)
        score = index_head_sum(score, w).astype(mx.float32)  # [rows, T]
        reach = mx.arange(T)[None, :] < visible[:, None]
        score = mx.where(reach, score, -mx.inf)
        cand = None
        if self.is_candidate_source:
            cand = select_candidate_blocks(score, visible, a.candidate_topk_blocks, a.candidate_block_size)
        elif self.uses_candidates:
            score = mx.where(sh.candidates[b0:b1], score, -mx.inf)
        n = q.shape[0]
        k = min(a.index_topk, T)
        idx = topk_positions(score, k) if k < T else mx.broadcast_to(mx.arange(T), (n, T))
        idx = mx.sort(idx.astype(mx.int32), axis=-1)
        ok = mx.take_along_axis(score, idx, axis=-1) > -mx.inf
        idx = mx.where(ok & (idx < visible[:, None]), idx, -1).astype(mx.int32)
        if k < a.index_topk:  # fixed width keeps the attention kernel's shapes constant
            idx = mx.concatenate([idx, mx.full((n, a.index_topk - k), -1, dtype=mx.int32)], axis=-1)
        mx.eval(idx, *(() if cand is None else (cand,)))
        return idx, cand

    # -- forward

    def _project_kv(self, x, cos, sin):
        return act_quant(rope_tail(rms_norm(self.wkv(x), self.kv_norm, self.a.norm_eps),
                                   (cos, sin), self.a.rope_head_dim))

    def _append_compressed(self, c, latent, first_group):
        gpos = mx.arange(first_group, first_group + latent.shape[0]) * self.ratio
        latent = rope_tail(latent, self.rope.cos_sin(gpos), self.a.rope_head_dim)
        values = packed_kv.pack(latent) if c.kv.packed else fp4_act_quant(latent, block=16, e4m3_scale=True)
        c.kv.append(values)
        return values

    def _proj(self, x, cos, sin):
        a, rd = self.a, self.a.rope_head_dim
        qr = rms_norm(self.wq_a(x), self.q_norm, a.norm_eps)
        q = rope_tail(self.wq_b(qr).reshape(x.shape[0], a.n_heads, a.head_dim), (cos, sin), rd)
        return qr, q, self._project_kv(x, cos, sin)

    def _core(self, q, g, valid, cos, sin):
        """Attention over gathered keys (== values) g [L, K, D] with sink, then inverse RoPE and the
        output projections. Mirrors kernel.sparse_attn + the tail of Attention.forward."""
        a = self.a
        s = (q.astype(mx.float32) @ g.astype(mx.float32).swapaxes(-1, -2)) * self.scale  # [L, H, K]
        s = mx.where(valid[:, None, :], s, -mx.inf)
        m = mx.maximum(s.max(-1, keepdims=True), -1e30)
        p = mx.exp(s - m)
        denom = p.sum(-1, keepdims=True) + mx.exp(self.sink[None, :, None] - m)
        o = ((p.astype(mx.bfloat16).astype(mx.float32) @ g.astype(mx.float32)) / denom).astype(q.dtype)
        o = rope_tail(o, (cos, sin), a.rope_head_dim, inverse=True)
        o = act_quant(o.reshape(o.shape[0], a.o_groups, -1))
        return self.wo_b(self.wo_a(o))

    def _compiled(self):
        if not hasattr(self, "_proj_c"):
            self._proj_c = mx.compile(self._proj)
            self._core_c = mx.compile(self._core)
        return self._proj_c, self._core_c

    Q_BLOCK = 128

    def __call__(self, x: mx.array, positions: mx.array, st: SeqState, ring: Ring, sh: Shared, start: int, floor: int = 0) -> mx.array:
        """floor: window keys below this position are invisible -- a bounded-replay chunk's decoder
        queries see the window only from the replayed suffix's start, as in DeepInfer."""
        a = self.a
        L = x.shape[0]
        proj, core = self._compiled()
        cos, sin = self.rope.cos_sin(positions)
        qr, q, kv = proj(x, cos, sin)

        # sliding window: indices into [ring (older positions) | this chunk]
        win = a.window_size
        pos_np = np.arange(start, start + L)
        wpos = pos_np[:, None] - win + 1 + np.arange(win)[None, :]
        slot = wpos % win
        in_ring = (wpos >= floor) & (wpos < start) & (ring.pos[slot] == wpos)
        widx = mx.array(np.where(wpos >= start, win + wpos - start, np.where(in_ring, slot, -1)).astype(np.int32))
        wsrc = mx.concatenate([ring.kv, kv])

        cidx = None
        if self.ratio:
            c = st.comp[self.layer_id] if self.is_kv_source else sh.comp
            first_group = c.kv.n
            latent = self._compress(x, c) if self.is_kv_source else None
            if self.is_kv_source:
                sh.comp = c
                sh.recent_kv = None
            if self.is_index_source:
                if (start + L) // self.ratio == 0:
                    sh.topk = mx.full((L, a.index_topk), -1, dtype=mx.int32)
                else:
                    sh.topk = self._indexer(x, qr, latent, first_group, positions, sh, c, start + L)
            if latent is not None:
                values = self._append_compressed(c, latent, first_group)
                if isinstance(c.kv, StripedKV):
                    sh.recent_kv = first_group, values.astype(c.kv.local.buf.dtype)
            cidx = sh.topk

        outs = []
        for b0 in range(0, L, self.Q_BLOCK):
            b1 = min(L, b0 + self.Q_BLOCK)
            ci = None if cidx is None else cidx[b0:b1]
            g, valid = sh.attention_tile(wsrc, widx[b0:b1], ci)
            outs.append(core(q[b0:b1], g, valid, cos[b0:b1], sin[b0:b1]))
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs)

        # update the ring with this chunk's newest `win` tokens. Built functionally (no in-place
        # writes) so ring snapshots taken for speculative rollback stay valid.
        keep = min(L, win)
        src = np.full(win, -1, dtype=np.int32)
        src[pos_np[-keep:] % win] = np.arange(L - keep, L)
        has = mx.array(src >= 0)
        ring.kv = mx.where(has[:, None], kv[mx.array(np.maximum(src, 0))], ring.kv)
        ring.pos = ring.pos.copy()
        ring.pos[pos_np[-keep:] % win] = pos_np[-keep:]
        return out

    def append_skipped_source(self, x, positions, st: SeqState, ring: Ring, start: int):
        """Update the last source caches for a chunk with no decoder replay."""
        a = self.a
        L = x.shape[0]
        win = a.window_size
        c = st.comp[self.layer_id]
        first_group = c.kv.n
        latent = self._compress(x, c)
        if self.owns_index_k:
            self._append_index_keys(c, latent, first_group)
        if latent is not None:
            self._append_compressed(c, latent, first_group)

        # Slice after projection. Changing its GEMM row count can change KV
        # roundings, even though the extra rows won't survive in the ring.
        kv = self._project_kv(x, *self.rope.cos_sin(positions))
        keep = min(L, win)
        pos_np = np.arange(start + L - keep, start + L)
        src = np.full(win, -1, dtype=np.int32)
        src[pos_np % win] = np.arange(L - keep, L)
        has = mx.array(src >= 0)
        ring.kv = mx.where(has[:, None], kv[mx.array(np.maximum(src, 0))], ring.kv)
        ring.pos = ring.pos.copy()
        ring.pos[pos_np % win] = pos_np


def topk_positions(score: mx.array, k: int) -> mx.array:
    """Indices of the k best entries of each row of a bf16-valued float32 [rows, T] score: higher
    score first, the earlier position on ties. A total order makes the selection independent of
    the partition kernel (and lets an exact pruned search reproduce it, see dosa.py)."""
    # At 2**20 columns MLX multi-row int64 argpartition can return
    # another row's indices. Keep the exhaustive oracle row-independent.
    if score.ndim == 2 and score.shape[0] > 1 and score.shape[1] >= 1 << 20:
        return mx.concatenate([topk_positions(row[None, :], k) for row in score], axis=0)
    score = mx.where(score == 0, 0.0, score)  # -0 ties with +0
    score = mx.where(mx.isnan(score), -mx.inf, score)  # a NaN score is never selected
    b = score.astype(mx.bfloat16).view(mx.uint16).astype(mx.int64)
    key = mx.where(b >= 0x8000, 0xFFFF - b, b | 0x8000)  # monotone in the bf16 value
    pos = mx.arange(score.shape[-1], dtype=mx.int64)
    return mx.argpartition(-((key << 32) | (0x7FFFFFFF - pos)), kth=k - 1, axis=-1)[..., :k]


def select_candidate_blocks(logits: mx.array, visible: mx.array, topk_blocks: int, block: int) -> mx.array:
    """Level one of the two-level top-k: a [L, T] bool mask of the best `topk_blocks` blocks."""
    L, T = logits.shape
    pad = -T % block
    if pad:
        logits = mx.concatenate([logits, mx.full((L, pad), -mx.inf)], axis=-1)
    scores = logits.reshape(L, -1, block).max(axis=-1)
    nb = scores.shape[-1]
    last = (visible - 1) // block
    scores = mx.where(mx.arange(nb)[None, :] == last[:, None], mx.inf, scores)
    k = min(topk_blocks, nb)
    if k < nb:
        top = topk_positions(scores, k)
        keep = mx.zeros((L, nb), dtype=mx.bool_)
        keep = mx.put_along_axis(keep, top, mx.take_along_axis(scores, top, axis=-1) > -mx.inf, axis=-1)
    else:
        keep = scores > -mx.inf
    return mx.repeat(keep, block, axis=-1)[:, :T]


# ------------------------------------------------------------------------------ MoE


class MoE:
    EXPERT_BATCH = 16  # upper bound; the store lowers it to fit the actual byte budget
    OVERLAP = True  # decode: compute resident experts while the misses load
    LOOKAHEAD = False
    LOOKAHEAD_K = 0  # 0 = all predicted experts
    SPEC_K = 3  # idle-window speculation: guess k next-layer experts, read after this layer's misses (0 = off)
    SKIP_MISS_BELOW = 0.0  # opt-in, see _prune
    PREFILL_TOPK = 0  # opt-in, see _prune
    PREFILL_KEEP = 140  # measured no gain when SSD-bound; flash-moe saw speculative routing cost 38%
    next_moe = None

    def __init__(self, a: Args, layer_id: int, d: dict, experts, key: str):
        self.a, self.key, self.experts = a, key, experts
        self.n_routed, self.topk = a.moe(layer_id)
        self.gate_w = d["ffn.gate.weight"].astype(mx.float32)
        self.bias = d["ffn.gate.bias"].astype(mx.float32)
        self.bias_vl = d.get("ffn.gate.bias_vl")
        self.shared = [Linear(d, f"ffn.shared_experts.{w}") for w in ("w1", "w2", "w3")]

    def _route_inputs(self, x, bias):
        """Gate with biased selection but unbiased mixture weights."""
        scores = mx.sqrt(mx.logaddexp(x.astype(mx.float32) @ self.gate_w.T, 0.0))
        idx = mx.argpartition(-(scores + bias), kth=self.topk - 1, axis=-1)[:, : self.topk]
        w = mx.take_along_axis(scores, idx, axis=-1)
        if self.topk > 1:
            w = w / (w.sum(-1, keepdims=True) + 1e-20)
        return w * self.a.route_scale, idx, act_quant(x)

    def _shared_output(self, x):
        w1, w2, w3 = self.shared
        return w2(swiglu(w1(x), w3(x), self.a.swiglu_limit).astype(x.dtype)).astype(mx.float32)

    def _route_shared(self, x, bias):
        return (*self._route_inputs(x, bias), self._shared_output(x))

    def _prune(self, x, w, idx_np):
        """Opt-in byte savers for SSD-bound runs. Both renormalize the surviving routing weights to
        the original sum and mark dropped (token, expert) pairs with -1.
          PREFILL_TOPK: prompt tokens before the last PREFILL_KEEP keep only their top-k experts
            (the last tokens -- those the decoder replays -- keep all of them).
          SKIP_MISS_BELOW: at decode, an expert that is not cached and carries less than this share
            of the token's routing weight is skipped instead of read."""
        L = x.shape[0]
        if (L == 1 and self.SKIP_MISS_BELOW <= 0) or (L > 1 and not self.PREFILL_TOPK):
            return w, idx_np
        drop = np.zeros(idx_np.shape, dtype=bool)
        if L > 1 and self.PREFILL_TOPK and self.PREFILL_TOPK < idx_np.shape[1]:
            wn = np.array(w.astype(mx.float32))
            rank = np.argsort(np.argsort(-wn, axis=1), axis=1)
            early = np.arange(L)[:, None] < L - self.PREFILL_KEEP
            drop |= early & (rank >= self.PREFILL_TOPK)
        if L == 1 and self.SKIP_MISS_BELOW > 0 and hasattr(self.experts, "resident"):
            wn = np.array(w.astype(mx.float32))[0]
            share = wn / wn.sum()
            order = np.argsort(share)  # skip at most one expert per token: the weakest miss
            for j in order[:1]:
                if share[j] < self.SKIP_MISS_BELOW and not self.experts.resident(self.key, int(idx_np[0, j])):
                    drop[0, j] = True
        if not drop.any():
            return w, idx_np
        keep = mx.array(~drop)
        w2 = mx.where(keep, w, 0.0)
        w2 = w2 * (w.sum(-1, keepdims=True) / mx.maximum(w2.sum(-1, keepdims=True), 1e-20))
        idx2 = idx_np.astype(np.int64)  # argpartition gives uint32; -1 marks dropped pairs
        idx2[drop] = -1
        return w2, idx2

    def _slab_moe(self, x, xq, w, idx_np, y):
        """All (token, expert) pairs of a layer through one gather_qmm per projection, over the
        store's slab slots. Decode starts every read, computes the experts already resident while
        the misses land, then the misses. Prefill works through the experts in batches so the
        working set stays within the slab; each batch's reads overlap the previous batch's compute."""
        ids = [e for e in np.unique(idx_np).tolist() if e >= 0]
        overlap = x.shape[0] == 1 and self.OVERLAP
        with self.experts.demand(self.key, ids) if overlap else nullcontext() as reads:
            if overlap:
                spec = getattr(self, "_spec", None)
                if spec is not None:  # after this layer's demand reads, never ahead of them
                    self._spec = None
                    self.experts.speculate(spec[0], spec[1], reads)
                hits = [e for e in ids if self.experts.resident(self.key, e)]
                groups = [g for g in (hits, [e for e in ids if e not in hits]) if g]
            elif x.shape[0] == 1:
                groups = [ids]
            else:
                B = self.experts.batch_size(self.key, self.EXPERT_BATCH)
                groups = [ids[i : i + B] for i in range(0, len(ids), B)]
            prev = None
            prefill = x.shape[0] > 1
            for gi, group in enumerate(groups):
                more = gi + 1 < len(groups)
                # Queue demand ahead of the next group and hold its hits
                # until get_slots transfers the lease to the lazy GPU pins.
                with self.experts.demand(self.key, group) if prefill and more else nullcontext():
                    if prefill and more:
                        self.experts.prefetch(self.key, groups[gi + 1], optional=True)
                    y = self._experts_into(y, x, xq, w, idx_np, group)
                if more:
                    # Slots from the last two groups remain pinned; finish the
                    # earlier graph before entering the iteration that releases it.
                    if prev is not None:
                        mx.eval(prev)
                    mx.async_eval(y)
                    if prefill:
                        prev = y
            if prev is not None:
                mx.eval(y)
        return y.astype(x.dtype)

    def _experts_into(self, y, x, xq, w, idx_np, group):
        slab, slots = self.experts.get_slots(self.key, group)
        slot_of = dict(zip(group, slots))
        q1, q3, q2 = slab.proj("w1"), slab.proj("w3"), slab.proj("w2")
        if x.shape[0] > 1:  # prefill: each expert's rows as one matmul
            rows, cols = np.nonzero(np.isin(idx_np, group))
            pair_slots = np.array([slot_of[e] for e in idx_np[rows, cols]])
            order = np.argsort(pair_slots, kind="stable")
            r = mx.array(rows[order].astype(np.int32))
            wk = w[r, mx.array(cols[order].astype(np.int32))].astype(mx.float32)
            xr = xq[r]
            weights = wk.reshape(-1, 1)
            rhs = pair_slots[order]
            # Small expert groups favor the per-expert matvecs. With
            # enough routed rows, one sorted launch reuses the tiles.
            if len(rows) >= 32 * len(group):
                o = _slab_ffn(xr[:, None, :], mx.array(rhs, mx.uint32), weights[:, None, :],
                              mx.array(self.a.swiglu_limit, mx.float32), q1, q3, q2)
            else:
                o = _per_expert_ffn(xr, weights, rhs, q1, q3, q2, self.a.swiglu_limit, xq.dtype)
            return y.at[r].add(o)

        # Decode has one input row. Keep only this group's columns (a pruned
        # expert is -1), in the same stable physical-slot order as prefill.
        pairs = sorted((slot_of[e], j) for j, e in enumerate(idx_np[0].tolist()) if e in slot_of)
        indices, cols = zip(*pairs)
        rhs = mx.array(indices, dtype=mx.uint32)[:, None]
        xr = mx.broadcast_to(xq, (len(pairs), 1, 1, xq.shape[-1]))
        wk = w[0, mx.array(cols)].astype(mx.float32)[:, None, None, None]
        key = (q1[3], q3[3], q2[3])
        f = _ffn_fns.get(key)
        if f is None:
            f = _ffn_fns[key] = mx.compile(lambda xr, rhs, wk, lim, a1, b1, c1, a3, b3, c3, a2, b2, c2: _slab_ffn(
                xr, rhs, wk, lim, (a1, b1, c1, key[0]), (a3, b3, c3, key[1]), (a2, b2, c2, key[2])))
        o = f(xr, rhs, wk, mx.array(self.a.swiglu_limit, dtype=mx.float32), *q1[:3], *q3[:3], *q2[:3])
        return y + o.sum(axis=0, keepdims=True)

    def route(self, x: mx.array, image_mask: mx.array | None = None):
        w, idx, _, _ = self._route_shared(x, self._bias(x, image_mask))
        return w, idx

    def _bias(self, x, image_mask):
        if image_mask is not None and self.bias_vl is not None:
            return mx.where(image_mask[:, None], self.bias_vl.astype(mx.float32), self.bias)
        return self.bias

    def __call__(self, x: mx.array, image_mask=None) -> mx.array:
        if not hasattr(self, "_rs_c"):
            self._rs_c = mx.compile(self._route_shared)
        w, idx, xq, y = self._rs_c(x, self._bias(x, image_mask))
        nxt = self.next_moe
        if nxt is not None and self.LOOKAHEAD and hasattr(self.experts, "prefetch"):
            # router lookahead: the next layer's gate on this layer's input predicts most of its
            # experts; reading them now overlaps the SSD with this layer's and the next attention's
            # compute
            # LOOKAHEAD_K: prefetch only the k most confident predictions (mispredictions cost reads)
            k = min(self.LOOKAHEAD_K or nxt.topk, nxt.topk)
            sc = mx.sqrt(mx.logaddexp(x[-1:].astype(mx.float32) @ nxt.gate_w.T, 0.0)) + nxt.bias  # the router's scoring
            pred = mx.argpartition(-sc, kth=k - 1, axis=-1)[:, :k]
            idx_np, pred_np = (np.array(a) for a in (idx, pred))
            self.experts.prefetch(nxt.key, pred_np[0].tolist(), optional=True)
        elif nxt is not None and self.SPEC_K and x.shape[0] == 1 and hasattr(self.experts, "speculate"):
            # the next layer's router (its exact scoring) on this layer's input; one sync for both
            sc = mx.sqrt(mx.logaddexp(x[-1:].astype(mx.float32) @ nxt.gate_w.T, 0.0)) + nxt.bias
            pred = mx.argpartition(-sc, kth=self.SPEC_K - 1, axis=-1)[:, : self.SPEC_K]
            idx_np, pred_np = (np.array(a) for a in (idx, pred))
            self._spec = (nxt.key, pred_np[0].tolist())
        else:
            idx_np = np.array(idx)  # the one host sync per layer: which experts to fetch
        if hasattr(self.experts, "get_slots"):
            w, idx_np = self._prune(x, w, idx_np)
            return self._slab_moe(x, xq, w, idx_np, y)
        if x.shape[0] == 1:  # decode: every routed expert sees the single token
            order = np.argsort(idx_np[0], kind="stable")  # ascending expert id, as in the prefill path
            ids = idx_np[0][order].tolist()
            for k, ew in zip(order.tolist(), self.experts.get(self.key, ids)):
                y = y + run_expert(xq, ew, w[:, k : k + 1], self.a.swiglu_limit).astype(mx.float32)
            return y.astype(x.dtype)
        ids = np.unique(idx_np).tolist()
        # expert-major: each needed expert is fetched once for all of its tokens. Batches bound the
        # working set during long prefills (a chunk can touch every expert of the layer) and let
        # the next batch's reads overlap this batch's compute.
        B = self.EXPERT_BATCH
        batches = [ids[i : i + B] for i in range(0, len(ids), B)]
        prefetch = getattr(self.experts, "prefetch", None)
        for bi, batch in enumerate(batches):
            if prefetch is not None and bi + 1 < len(batches):
                prefetch(self.key, batches[bi + 1])
            for e, ew in zip(batch, self.experts.get(self.key, batch)):
                rows, col = np.nonzero(idx_np == e)
                r = mx.array(rows.astype(np.int32))
                out = run_expert(xq[r], ew, w[r, mx.array(col.astype(np.int32))][:, None], self.a.swiglu_limit)
                y = y.at[r].add(out.astype(mx.float32))
            if len(batches) > 1:
                mx.eval(y)
        return y.astype(x.dtype)


# ------------------------------------------------------------------------------ engram


class Engram:
    def __init__(self, a: Args, layer_id: int, d: dict, table):
        self.a, self.layer_id, self.table = a, layer_id, table
        self.wkv = Linear(d, "engram.wkv")
        self.qk = (d["engram.q_weight"].astype(mx.float32) * d["engram.k_weight"].astype(mx.float32))

    def __call__(self, h: mx.array, hash_ids: np.ndarray, token_mask: mx.array | None) -> mx.array:
        a = self.a
        rows = self.table.lookup(self.layer_id, hash_ids)  # [L, n_cols, head_dim] bf16
        kv = self.wkv(rows.reshape(rows.shape[0], -1))
        key = kv[:, : a.hc_mult * a.dim].astype(mx.float32).reshape(-1, a.hc_mult, a.dim)
        value = kv[:, a.hc_mult * a.dim :].astype(mx.float32)
        hf = h.astype(mx.float32)
        eps = a.norm_eps
        rstd = mx.rsqrt(mx.square(hf).mean(-1) + eps) * mx.rsqrt(mx.square(key).mean(-1) + eps)
        dot = (hf * self.qk * key).sum(-1) * rstd * a.dim**-0.5
        gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
        if token_mask is not None:
            gate = mx.where(token_mask[:, None], gate, 0.0)
        return (hf + gate[..., None] * value[:, None, :]).astype(h.dtype)


# ------------------------------------------------------------------------------ blocks


# Short M5 projections use one GEMV per token to keep the single-row
# FP32 reduction. Keep large prefill on GEMM to reuse the mixing weights.
_HC_GEMV_ROWS = 32
_HC_TILE = 2048
_HC_TILE_THRESHOLD = 8192


@lru_cache(maxsize=1)
def _is_m5_pro():
    return mx.device_info().get("device_name") == "Apple M5 Pro"


def _m5_hc_projection():
    return mx.default_device() == mx.gpu and _is_m5_pro()


@lru_cache(maxsize=32)
def _hc_prompt_groups(lengths, projection_width):
    """Choose mHC arithmetic before flattening prompts. Never reorder tokens."""
    # In MLX 0.33 on M5 a large GEMM can leave split-K when M exceeds K/3.
    # Limit combined GEMMs to that range. A single long prompt stays intact.
    gemm_rows = min(_HC_TILE, projection_width // 3)
    groups = []
    for n in lengths:
        mode = "gemv" if n <= _HC_GEMV_ROWS else "gemm"
        limit = _HC_TILE if mode == "gemv" else gemm_rows
        if groups and groups[-1][1] == mode and groups[-1][0] + n <= limit:
            n += groups.pop()[0]
        groups.append((n, mode))
    return tuple(groups)


class Block:
    def __init__(self, a: Args, layer_id: int, d: dict, experts, engram_table=None, key=None, is_backbone=True):
        self.a, self.layer_id = a, layer_id
        self.attn = Attention(a, layer_id, d, is_backbone)
        self.ffn = MoE(a, layer_id, d, experts, key or f"L{layer_id:02d}")
        self.engram = Engram(a, layer_id, d, engram_table) if "engram.wkv.weight" in d else None
        self.attn_norm, self.ffn_norm = d["attn_norm.weight"], d["ffn_norm.weight"]
        self.hc = {k: d[f"hc_{k}"].astype(mx.float32) for k in ("attn_fn", "ffn_fn", "attn_base", "ffn_base", "attn_scale", "ffn_scale")}
        assert (a.hc_mult, a.hc_sinkhorn_iters, a.hc_eps) == (4, 20, 1e-6), "_hc_mixes_c is specialized"

    def hc_mixes(self, x, kind, *, prompt_lengths=None, decode=False):
        a = self.a
        fn, sc, base = self.hc[f"{kind}_fn"], self.hc[f"{kind}_scale"], self.hc[f"{kind}_base"]
        eps = mx.array(a.norm_eps, dtype=mx.float32)
        m5 = _m5_hc_projection()
        if (
            m5 and decode and prompt_lengths is None and 64 <= len(x) < _HC_TILE_THRESHOLD
            and x.shape[1:] == (4, 5120) and fn.shape == (24, 20480)
            and x.dtype == mx.bfloat16 and fn.dtype == mx.float32
            and os.environ.get("DEEPINFER_M5_MHC") == "1"
        ):
            # Check only resident weights. Inspecting x would force the lazy decode graph.
            # MLX selects a different single-vector reduction for transposed weight views.
            if not memoryview(fn).c_contiguous:
                xf = x.reshape(len(x), -1).astype(mx.float32)
                dots = mx.concatenate([xf[i:i + 1] @ fn.T for i in range(len(x))])
                return _hc_finish(xf, dots, sc, base, eps)
            return ops.hc_decode_m5(x, fn, sc, base, eps)
        if m5 and prompt_lengths is not None:
            assert sum(prompt_lengths) == len(x)
            groups = _hc_prompt_groups(tuple(prompt_lengths), fn.shape[1])
        else:
            mode = "gemv" if m5 and (decode or len(x) <= _HC_GEMV_ROWS) else "gemm"
            groups = ((len(x), mode),)
        if len(x) < _HC_TILE_THRESHOLD:
            if len(groups) == 1:
                return _hc_mixes_c(x, fn, sc, base, eps, groups[0][1])
            # Only split the projection. Share normalization and Sinkhorn.
            # Keep the variable prompt layout out of the compiled graph cache.
            xf = x.reshape(len(x), -1).astype(mx.float32)
            parts = []
            start = 0
            for rows, mode in groups:
                parts.append(_hc_project(xf[start:start + rows], fn, mode))
                start += rows
            return _hc_finish(xf, mx.concatenate(parts), sc, base, eps)

        mixes = []
        start = 0
        for rows, mode in groups:
            stop = start + rows
            # Keep an unsplit GEMM unsplit even when a tile would select split-K.
            if m5 and mode == "gemm" and rows > _HC_TILE and fn.shape[1] < 3 * rows:
                mode = "batched"
            while start < stop:
                end = min(start + _HC_TILE, stop)
                if m5 and mode != "gemv" and 0 < stop - end <= _HC_GEMV_ROWS:
                    # Share the last two tiles so a tiny tail cannot select GEMV.
                    end -= _HC_TILE // 2
                part = _hc_mixes_c(x[start:end], fn, sc, base, eps, mode)
                # Release the temporary FP32 input before the next tile.
                mx.eval(*part)
                mixes.append(part)
                start = end
        return tuple(mx.concatenate(parts, axis=0) for parts in zip(*mixes, strict=True))

    @staticmethod
    def hc_pre(x, pre):
        return _hc_pre_c(x, pre)

    @staticmethod
    def hc_post(x, residual, post, comb):
        return _hc_post_c(x, residual, post, comb)

    @staticmethod
    def _hc_post(x, residual, post, comb):
        # fp32 products summed over the residual streams in order, like the reference's torch.sum
        prod = comb[..., None] * residual.astype(mx.float32)[:, :, None, :]  # [L, j, k, d]
        acc = prod[:, 0]
        for j in range(1, prod.shape[1]):
            acc = acc + prod[:, j]
        y = post[..., None] * x.astype(mx.float32)[:, None, :] + acc
        return y.astype(x.dtype)

    def __call__(self, x, positions, pre_mix, st: SeqState, ring: Ring, sh: Shared, image_mask=None, start: int = 0, floor: int = 0):
        eps = self.a.norm_eps
        hc_post = ops.hc_post_metal if x.shape[0] >= 512 and mx.default_device() == mx.gpu else self.hc_post
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, "attn")
        h = rms_norm(self.hc_pre(x, pre_mix), self.attn_norm, eps)
        h = self.attn(h, positions, st, ring, sh, start, floor)
        x = hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, "ffn")
        h = rms_norm(self.hc_pre(x, attn_pre), self.ffn_norm, eps)
        h = self.ffn(h, image_mask)
        x = hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre


def _hc_project(xf, fn, mode):
    if mode == "gemv" and xf.shape[0] > 1:
        return (fn @ xf[:, :, None]).squeeze(-1)
    if mode == "batched":
        # Batch the 24 outputs as two groups. A single group permits split-K.
        weights = fn.reshape(2, 12, fn.shape[1])
        products = xf @ weights.swapaxes(1, 2)
        return products.swapaxes(0, 1).reshape(xf.shape[0], 24)
    return xf @ fn.T


@mx.compile
def _hc_finish(xf, projected, sc, base, eps):
    rs = mx.rsqrt(mx.square(xf).mean(-1, keepdims=True) + eps)
    return ops._hc_split_sinkhorn(projected * rs, sc, base, 4, 20, 1e-6)


@mx.compile
def _hc_mixes_c(x, fn, sc, base, eps, mode="gemm"):
    xf = x.reshape(x.shape[0], -1).astype(mx.float32)
    return _hc_finish(xf, _hc_project(xf, fn, mode), sc, base, eps)


@mx.compile
def _hc_pre_c(x, pre):
    return (pre[..., None] * x.astype(mx.float32)).sum(axis=1).astype(x.dtype)


_hc_post_c = mx.compile(Block._hc_post)


# ------------------------------------------------------------------------------ the model


def materialize(*objs) -> None:
    """Evaluate every mx.array reachable through the attributes of `objs`. mx.load is lazy and
    pins arrays to the loading thread's stream; materializing makes them plain data any thread
    can use, and front-loads the reads."""
    seen, arrays = set(), []

    def walk(o, depth=0):
        if depth > 6 or id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, mx.array):
            arrays.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v, depth + 1)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v, depth + 1)
        elif hasattr(o, "__dict__") and not isinstance(o, type):
            for v in vars(o).values():
                walk(v, depth + 1)

    for o in objs:
        walk(o)
    for i in range(0, len(arrays), 64):
        mx.eval(arrays[i : i + 64])


class Transformer:
    def __init__(self, a: Args, weights, ngram=None):
        self.a, self.w, self.ngram = a, weights, ngram
        self.layers = [
            Block(a, i, weights.layer(i), weights.experts, weights.engram) for i in range(a.n_layers)
        ]
        g = weights.globals
        self.norm = g["norm.weight"]
        self.head = Linear(g, "head")
        self.head.w = self.head.w if self.head.scales is not None else self.head.w.astype(mx.float32)
        materialize(self.layers, self.head, self.norm)
        for cur, nxt in zip(self.layers, self.layers[1:]):  # linked after materialize: the walk is depth-limited
            cur.ffn.next_moe = nxt.ffn

    def vision_tower(self):
        """Loaded on first use: text-only sessions never pay its 0.9 GB."""
        if getattr(self, "_vision", None) is None:
            from .vision import VisionTower

            self._vision = VisionTower(self.a, self.w.vision())
        return self._vision

    kv_mesh = None
    packed_kv = False

    def new_state(self) -> SeqState:
        a = self.a
        comp = {}
        for i in a.kv_source_layers:
            r = a.compress_ratios[i]
            if self.kv_mesh:
                kv = StripedKV(a.head_dim, self.kv_mesh, packed=self.packed_kv)
            else:
                kv = PackedKV(a.head_dim) if self.packed_kv else Growable(a.head_dim)
            comp[i] = CompressorState(r, kv, Growable(a.index_head_dim) if i in a.index_source_layers else None)
        return SeqState(rings=[Ring(a.window_size, a.head_dim) for _ in range(a.n_layers)], comp=comp)

    def embed_tokens(self, tokens: list[int]) -> mx.array:
        return self.w.embed(np.asarray(tokens, dtype=np.int64))

    def forward(
        self,
        st: SeqState,
        tokens: list[int],
        replay_from: int | None = None,
        all_logits: bool = False,
        want_hidden: bool = False,
        images: list | None = None,
        token_types: np.ndarray | None = None,
    ):
        """Feed `tokens` at positions st.pos.. and return logits (last position, or every position).

        replay_from: SWA Bounded Replay. Layers up to the last KV source (the "encoder") see every
        token; the layers after it (the "decoder", which read only that source's compressed KV
        plus their own window) see only tokens at index >= replay_from of this chunk.

        images / token_types: a vision prompt (vision.expand_images); image spans must lie in this
        chunk. Image positions route with the VL bias and take no part in Engram n-grams.
        """
        a = self.a
        L = len(tokens)
        start = st.pos
        positions = mx.arange(start, start + L)
        is_img = None if token_types is None else np.asarray(token_types) >= 0
        image_mask = None if is_img is None or not is_img.any() else mx.array(is_img)
        engram_mask = None if image_mask is None else mx.array(~is_img)
        hash_ids = self.ngram(st, tokens, None if is_img is None else ~is_img) if self.ngram is not None else None
        st.tokens.extend(tokens)

        h = self.embed_tokens(tokens)
        if images:
            h = self.vision_tower().merge(h, images)
        h = mx.repeat(h[:, None, :], a.hc_mult, axis=1)
        pre_mix = mx.zeros((L, a.hc_mult), dtype=mx.float32)
        pre_mix[:, 0] = 1.0
        sh = Shared()
        last_source = max(a.kv_source_layers)
        from .flash_indexer_mlx import flash_indexer_enabled

        hoist_min_l = int(os.environ.get("DEEPINFER_HOIST_YOCO_MIN_L", "256"))
        skip_source = bool(replay_from) and replay_from >= L and flash_indexer_enabled() and L >= hoist_min_l
        hiddens = []
        for i, layer in enumerate(self.layers):
            if replay_from and i == last_source + 1 and replay_from >= L:
                st.pos = start + L  # a non-final prefill chunk: the decoder replays nothing
                return (None, None) if want_hidden else None
            if replay_from and i == last_source + 1:
                h, pre_mix, positions = h[replay_from:], pre_mix[replay_from:], positions[replay_from:]
                if sh.topk is not None:
                    sh.topk = sh.topk[replay_from:]
                if sh.candidates is not None:
                    sh.candidates = sh.candidates[replay_from:]
                if sh.candidate_blocks is not None:
                    sh.candidate_blocks = sh.candidate_blocks[replay_from:]
                hash_ids = None if hash_ids is None else hash_ids[replay_from:]
                image_mask = None if image_mask is None else image_mask[replay_from:]
                engram_mask = None if engram_mask is None else engram_mask[replay_from:]
            if layer.engram is not None:
                h = layer.engram(h, hash_ids[:, a.engram_layer_ids.index(i)], engram_mask)
            if i in a.dspark_target_layer_ids:
                hiddens.append(h.mean(axis=1))
            if skip_source and i == last_source and i not in a.dspark_target_layer_ids:
                eps = a.norm_eps
                h_in = rms_norm(layer.hc_pre(h, pre_mix), layer.attn_norm, eps)
                layer.attn.append_skipped_source(h_in, positions, st, st.rings[i], start)
                st.pos = start + L
                return (None, None) if want_hidden else None
            replayed = bool(replay_from) and i > last_source
            q0 = start + (replay_from if replayed else 0)
            h, pre_mix = layer(h, positions, pre_mix, st, st.rings[i], sh, image_mask, start=q0, floor=q0 if replayed else 0)
        st.pos = start + L
        h = Block.hc_pre(h, pre_mix)
        if not all_logits:
            h = h[-1:]
        logits = self.head(rms_norm(h, self.norm, a.norm_eps)).astype(mx.float32)
        if want_hidden:
            # DSpark's input: the target layers' (mean over hc copies) inputs, for every position
            # the decoder processed -- the last rows of this chunk
            return logits, mx.concatenate(hiddens, axis=-1) if hiddens else None
        return logits
