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

import os
import time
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
        self.kv = mx.zeros((B, cap, c.kv.buf.shape[1]), dtype=mx.bfloat16)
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
    a.B = sum(p.B for p in parts)
    mx.clear_cache()
    return a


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
KEY_BUCKET = 64  # compressed-key width granularity: bounded recompiles of the attention core  # rows per attention-core call: bounds the [rows, K, D] fp32 gather


def _attention(at, x, p: int, bs: BatchState, layer: int, sh: Shared):
    a, rd = at.a, at.a.rope_head_dim
    B = x.shape[0]
    proj, core = at._compiled()
    t = time.perf_counter()
    positions = mx.full((B,), p, dtype=mx.int32)
    cos, sin = at.rope.cos_sin(positions)
    qr, q, kv = proj(x, cos, sin)
    t = _timed("attn.proj", t, qr, q, kv)

    # sliding window, keys oldest first as in Attention.__call__ (the new token last)
    win = a.window_size
    wpos = p - win + 1 + np.arange(win)
    slots = wpos % win
    ring_pos = bs.ring_pos[layer]
    present = (wpos >= 0) & (wpos < p) & (ring_pos[slots] == wpos)
    present[-1] = True  # position p: this step's kv, written below
    rk = bs.ring_kv[layer]
    sl = mx.array(slots.astype(np.int32))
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
    valid = mx.broadcast_to(mx.array(present)[None], (B, win))
    gc = None

    if at.ratio:
        c = bs.comp[layer] if at.is_kv_source else sh.comp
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
        outs.append(core(q[b0:b1], g, valid[b0:b1], cos[b0:b1], sin[b0:b1]))
    out = outs[0] if len(outs) == 1 else mx.concatenate(outs)
    _timed("attn.core", t, out)
    return out


GROUPS_AHEAD = int(os.environ.get("BT_GROUPS_AHEAD", "3"))  # expert groups read ahead within a layer
READAHEAD = int(os.environ.get("BT_READAHEAD", "64"))  # next layer's experts read during attention
_LAST_IDS: dict = {}  # layer key -> experts this machine ran for it at the previous step


def _moe_rows(ffn, x, xq, w, idx_np, y):
    """The routed experts of a multi-row call (MoE._slab_moe's prefill branch), with the SSD kept
    busy: reads run GROUPS_AHEAD groups ahead of the compute instead of one. With many rows the
    GPU finishes a group of experts faster than the SSD delivers the next one, so the read queue
    must never run dry. Records the experts used, for the next step's cross-layer readahead."""
    st = ffn.experts
    ids = [e for e in np.unique(idx_np).tolist() if e >= 0]
    _LAST_IDS[ffn.key] = ids
    if hasattr(st, "reserve"):
        st.reserve(ffn.key, ids)
    n = st.batch_size(ffn.key, ffn.EXPERT_BATCH)
    groups = [ids[i : i + n] for i in range(0, len(ids), n)]
    for gi, group in enumerate(groups):
        for g in groups[gi + 1 : gi + 1 + GROUPS_AHEAD]:
            st.prefetch(ffn.key, g, optional=True)
        y = ffn._experts_into(y, x, xq, w, idx_np, group)
        if gi + 1 < len(groups):
            mx.eval(y)
    return y


def _readahead(ffn):
    """Before a layer's attention: start reading the experts its MoE used at the previous step
    (with many diverged rows, nearly the same set), so the SSD works through the attention."""
    ids = _LAST_IDS.get(ffn.key)
    if READAHEAD and ids and hasattr(ffn.experts, "prefetch"):
        if hasattr(ffn.experts, "reserve"):
            ffn.experts.reserve(ffn.key, ids[:READAHEAD])
        ffn.experts.prefetch(ffn.key, ids[:READAHEAD], optional=True)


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


def _block(blk, x, pre_mix, p, bs, layer, sh):
    eps = blk.a.norm_eps
    hc_post = _hc_post_rows if HC_FAST else blk.hc_post
    t = time.perf_counter()
    residual = x
    attn_pre, attn_post, attn_comb = blk.hc_mixes(x, "attn")
    t = _timed("mHC mixes", t, attn_pre, attn_post, attn_comb)
    h = rms_norm(blk.hc_pre(x, pre_mix), blk.attn_norm, eps)
    t = _timed("mHC pre + norm", t, h)
    h = _attention(blk.attn, h, p, bs, layer, sh)
    t = _timed("attention", t, h)
    x = hc_post(h, residual, attn_post, attn_comb)
    t = _timed("mHC post", t, x)
    residual = x
    ffn_pre, ffn_post, ffn_comb = blk.hc_mixes(x, "ffn")
    t = _timed("mHC mixes", t, ffn_pre, ffn_post, ffn_comb)
    h = rms_norm(blk.hc_pre(x, attn_pre), blk.ffn_norm, eps)
    t = _timed("mHC pre + norm", t, h)
    if _MOE_HOOK is not None:
        h = _MOE_HOOK(blk.ffn, h, layer)
    elif ROWWISE_MOE:  # diagnostic: the single-sequence decode path, one row at a time
        h = mx.concatenate([blk.ffn(h[r:r + 1]) for r in range(h.shape[0])])
    elif h.shape[0] == 1 or not hasattr(blk.ffn.experts, "get_slots"):
        h = blk.ffn(h)
    else:
        w, idx, xq, y = blk.ffn._rs_c(h, blk.ffn._bias(h, None))
        h = _moe_rows(blk.ffn, h, xq, w, np.array(idx).astype(np.int64), y).astype(h.dtype)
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


def step_layers(model, bs: BatchState, h, pre_mix, sh: Shared, hash_ids, lo: int, hi: int):
    """Layers [lo, hi) at position bs.pos; advances bs.pos. -> (h, pre_mix)"""
    a, p = model.a, bs.pos
    for i in range(lo, hi):
        layer = model.layers[i]
        if layer.engram is not None:
            h = layer.engram(h, hash_ids[:, a.engram_layer_ids.index(i)], None)
        _readahead(layer.ffn)
        h, pre_mix = _block(layer, h, pre_mix, p, bs, i, sh)
    bs.pos = p + 1
    return h, pre_mix


def step_end(model, h, pre_mix, sampler=None):
    """Final norm and head: logits [B, vocab], or with `sampler` the sampled ids [B] (the head
    then runs in blocks of rows, so the [B, vocab] logits -- 1 GB at 2048 rows -- never exist)."""
    t = time.perf_counter()
    h = rms_norm(Block.hc_pre(h, pre_mix), model.norm, model.a.norm_eps)
    if sampler is None:
        out = model.head(h).astype(mx.float32)
    else:
        parts = []
        for b0 in range(0, h.shape[0], HEAD_BLOCK):
            parts.append(sampler(model.head(h[b0 : b0 + HEAD_BLOCK]).astype(mx.float32)))
            mx.eval(parts[-1])
        out = mx.concatenate(parts)
    _timed("head", t, out)
    return out


def step(model, bs: BatchState, tokens, sampler=None):
    """Feed one token per sequence (len B) at position bs.pos; returns logits [B, vocab], or the
    sampled ids [B] with `sampler` (logits block -> ids, e.g. mx.random.categorical)."""
    h, pre_mix, hash_ids = step_begin(model, bs, tokens)
    h, pre_mix = step_layers(model, bs, h, pre_mix, Shared(), hash_ids, 0, len(model.layers))
    return step_end(model, h, pre_mix, sampler)


# ------------------------------------------------------------------ multi-machine expert parallelism


class Mesh:
    """TCP connections between `world` machines, one per pair. Rank r listens on port + r, accepts
    the higher ranks and connects to the lower ones. `exchange` sends one list of numpy arrays to
    every peer (in threads, so simultaneous large sends cannot deadlock on full socket buffers)
    and returns {peer rank: its list}. Trusted private link only: payloads are pickled."""

    def __init__(self, rank: int, hosts: list[str], port: int = 5600):
        import socket
        import struct

        self.rank, self.world, self.sent, self.recv_s, self.expert_s = rank, len(hosts), 0, 0.0, 0.0
        self.socks: dict[int, socket.socket] = {}
        srv = socket.create_server(("", port + rank), reuse_port=True) if rank < self.world - 1 else None
        for r in range(rank):  # lower ranks: connect, then say who we are
            for _ in range(600):
                try:
                    sk = socket.create_connection((hosts[r], port + r))
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise ConnectionError(f"rank {r} at {hosts[r]} did not answer")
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
        self.peers = sorted(self.socks)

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
        sk.sendall(struct.pack("!Q", len(head)) + head)
        for v in arrs:
            if isinstance(v, np.ndarray) and v.size:
                sk.sendall(memoryview(v).cast("B"))
                self.sent += v.nbytes

    def recv(self, r: int) -> list:
        import pickle
        import struct

        sk = self.socks[r]
        head = pickle.loads(self._recv_exact(sk, struct.unpack("!Q", self._recv_exact(sk, 8))[0]))
        items = []
        for kind, val in head:
            if kind == "obj":
                items.append(val)
                continue
            arr = np.empty(val, dtype=np.dtype(kind))
            view, got = memoryview(arr).cast("B") if arr.size else None, 0
            while got < arr.nbytes:
                k = sk.recv_into(view[got:], arr.nbytes - got)
                if not k:
                    raise ConnectionError("peer closed")
                got += k
            items.append(arr)
        return items

    def exchange(self, per_peer: dict) -> dict:
        """per_peer: {rank: [numpy arrays or floats]}. Arrays travel as raw buffers after a small
        pickled header (no copy on send; one recv_into per array on receipt)."""
        import pickle
        import struct
        import threading

        t0 = time.perf_counter()
        out, threads, errors = {}, [], []

        def send(r):
            try:
                self.send(r, per_peer[r])
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        def recv(r):
            try:
                out[r] = self.recv(r)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        for r in self.peers:
            threads += [threading.Thread(target=send, args=(r,)), threading.Thread(target=recv, args=(r,))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        self.recv_s += time.perf_counter() - t0
        return out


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
    w, idx, xq, y = ffn._rs_c(x, ffn._bias(x, None))
    idx_np = np.array(idx).astype(np.int64)
    t = time.perf_counter()
    # xq is fp8-fake-quantized: it travels exactly as one byte per value plus scales
    codes, scales = _fp8_encode(xq)
    msg = [np.array(codes), _np(scales), np.array(w.astype(mx.float32)), idx_np.astype(np.int16)]
    theirs = mesh.exchange({r: msg for r in mesh.peers})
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
    back, o = {}, x.shape[0]
    for r in order[1:]:
        k = theirs[r][2].shape[0]
        back[r] = [np.array(y_all[o : o + k])]
        o += k
    got = mesh.exchange(back)
    _timed("ep.exchange-out", t)
    y = y + y_all[: x.shape[0]]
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
