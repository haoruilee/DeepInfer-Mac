"""16 KiB-aligned Sub-Expert Active-Tile SwiGLU streaming for unified-memory Macs.

Because affine quantization of `W2 [dim, inter]` groups along input axis `inter` with
`GROUP = 64`, partitioning `inter` into `T = inter // tile_inter` tiles where
`64 | tile_inter` decomposes `W2` with zero quantization loss:
    qmm(h, W2) == sum_{t=0}^{T-1} qmm(h[:, t*dI:(t+1)*dI], W2[:, t*dI:(t+1)*dI]).

Furthermore, bundling each expert record on disk as:
    [ W1 gate header (page-aligned) | Tile_0 (W3_0, W2_0) | ... | Tile_{T-1} (W3_{T-1}, W2_{T-1}) ]
yields zero-padding exact 16 KiB Apple Silicon physical page multiples on both flagship families:
  - Qwen3-30B-A3B (D=2048, I=768, 4-bit, dI=64, T=12): W1 = 54 * 16 KiB, each Tile = 9 * 16 KiB.
  - DeepSeek-V4.1 (D=5120, I=2304, 3-bit, dI=128, T=18): W1 = 315 * 16 KiB, each Tile = 35 * 16 KiB.

At `B = 1..4`, `SubExpertStore` evaluates `g = SiLU(x @ W1.T)`, selects only the tiles capturing
cumulative gate L2-energy fraction `energy_keep` (or top `max_tiles`), coalesces adjacent active
tiles into contiguous `F_NOCACHE` `preadv` spans straight into pre-wired Metal `TileSlab` buffers,
and executes all active tiles across all routed experts in two batched `mx.gather_qmm` launches.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import threading
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import format as F

F_NOCACHE = 48
_DT = {"uint32": mx.uint32, "bfloat16": mx.uint16}

# #30 Strict exact vs approximate quality acceptance gates
EXACT_FULL_TILE_REL_ERR_LIMIT = 1e-4
APPROX_MIN_SSD_SAVING = 0.30
APPROX_MIN_DELTA_COSINE = 0.990
APPROX_MAX_PPL_REL_INCREASE = 0.01
APPROX_MAX_TASK_DROP_PP = 1.0


def _align_up(n: int, align: int = F.ALIGN) -> int:
    return -(-n // align) * align


@dataclass(frozen=True)
class SubExpertLayout:
    """Page-aligned `[W1 gate | T * (W3_t, W2_t)]` layout derived from an `ExpertLayout`."""

    base: F.ExpertLayout
    tile_inter: int

    def __post_init__(self):
        if self.tile_inter <= 0 or self.tile_inter % F.GROUP != 0:
            raise ValueError(f"tile_inter ({self.tile_inter}) must be a positive multiple of {F.GROUP}")
        if self.base.inter % self.tile_inter != 0:
            raise ValueError(f"inter ({self.base.inter}) must be divisible by tile_inter ({self.tile_inter})")

    @property
    def n_tiles(self) -> int:
        return self.base.inter // self.tile_inter

    def gate_parts(self) -> list[tuple[str, tuple[int, int], str, int, int]]:
        qb, sb = F.affine_sizes(self.base.inter, self.base.dim, self.base.bits_w1)
        return [
            ("w1.q", (self.base.inter, self.base.dim * self.base.bits_w1 // 32), "uint32", 0, qb),
            ("w1.s", (self.base.inter, self.base.dim // F.GROUP), "bfloat16", qb, sb),
            ("w1.b", (self.base.inter, self.base.dim // F.GROUP), "bfloat16", qb + sb, sb),
        ]

    def tile_parts(self) -> list[tuple[str, tuple[int, int], str, int, int]]:
        ti, d = self.tile_inter, self.base.dim
        qb3, sb3 = F.affine_sizes(ti, d, self.base.bits_w3)
        qb2, sb2 = F.affine_sizes(d, ti, self.base.bits_w2)
        out = []
        off = 0
        for name, shape, dtype, sz in (
            ("w3.q", (ti, d * self.base.bits_w3 // 32), "uint32", qb3),
            ("w3.s", (ti, d // F.GROUP), "bfloat16", sb3),
            ("w3.b", (ti, d // F.GROUP), "bfloat16", sb3),
            ("w2.q", (d, ti * self.base.bits_w2 // 32), "uint32", qb2),
            ("w2.s", (d, ti // F.GROUP), "bfloat16", sb2),
            ("w2.b", (d, ti // F.GROUP), "bfloat16", sb2),
        ):
            out.append((name, shape, dtype, off, sz))
            off += sz
        return out

    @property
    def gate_nbytes(self) -> int:
        _, _, _, off, sz = self.gate_parts()[-1]
        return off + sz

    @property
    def gate_stride(self) -> int:
        return _align_up(self.gate_nbytes)

    @property
    def gate_padding(self) -> int:
        return self.gate_stride - self.gate_nbytes

    @property
    def tile_nbytes(self) -> int:
        _, _, _, off, sz = self.tile_parts()[-1]
        return off + sz

    @property
    def tile_stride(self) -> int:
        return _align_up(self.tile_nbytes)

    @property
    def tile_padding(self) -> int:
        return self.tile_stride - self.tile_nbytes

    @property
    def expert_stride(self) -> int:
        return self.gate_stride + self.n_tiles * self.tile_stride

    def gate_offset(self, expert_id: int) -> int:
        return expert_id * self.expert_stride

    def tile_offset(self, expert_id: int, tile_id: int) -> int:
        return expert_id * self.expert_stride + self.gate_stride + tile_id * self.tile_stride


def default_tile_inter(layout: F.ExpertLayout) -> int:
    """Choose a 16 KiB-aligned tile width dividing `layout.inter` cleanly."""
    for candidate in (64, 128):
        if layout.inter % candidate == 0:
            sub = SubExpertLayout(layout, candidate)
            if sub.tile_padding == 0 and sub.gate_padding == 0:
                return candidate
    for candidate in (64, 128, 256):
        if layout.inter % candidate == 0:
            return candidate
    raise ValueError(f"Cannot tile inter={layout.inter} by multiples of {F.GROUP}")


def compute_group_importance_perm(raw_record: bytes | memoryview, sub: SubExpertLayout) -> np.ndarray:
    """Compute descending offline group-level (`GROUP=64`) importance permutation from
    `||W1_g||_2 * ||W3_g||_2 * ||W2_{:,g}||_2` without modifying quantized bytes (#30)."""
    mv = memoryview(raw_record)
    parts = {name: mv[off : off + sz] for name, _, _, off, sz in sub.base.parts()}
    d, inter = sub.base.dim, sub.base.inter
    g = F.GROUP
    n_groups = inter // g

    def load_q(prefix: str, rows: int, cols: int, bits: int):
        q = mx.array(np.frombuffer(parts[f"{prefix}.q"], dtype=np.uint32).reshape(rows, cols * bits // 32))
        s = mx.array(np.frombuffer(parts[f"{prefix}.s"], dtype=np.uint16).reshape(rows, cols // g)).view(mx.bfloat16)
        b = mx.array(np.frombuffer(parts[f"{prefix}.b"], dtype=np.uint16).reshape(rows, cols // g)).view(mx.bfloat16)
        return mx.dequantize(q, s, b, group_size=g, bits=bits)

    w1 = np.asarray(load_q("w1", inter, d, sub.base.bits_w1).astype(mx.float32)).reshape(n_groups, g, d)
    w3 = np.asarray(load_q("w3", inter, d, sub.base.bits_w3).astype(mx.float32)).reshape(n_groups, g, d)
    w2 = np.asarray(load_q("w2", d, inter, sub.base.bits_w2).astype(mx.float32)).reshape(d, n_groups, g)
    scores = (
        np.linalg.norm(w1.reshape(n_groups, -1), axis=1)
        * np.linalg.norm(w3.reshape(n_groups, -1), axis=1)
        * np.linalg.norm(w2.transpose(1, 0, 2).reshape(n_groups, -1), axis=1)
    )
    return np.argsort(-scores, kind="stable").astype(np.int32)


def permute_expert_group_lossless(
    raw_record: bytes | memoryview,
    sub: SubExpertLayout,
    group_perm: np.ndarray | None = None,
) -> tuple[bytes, np.ndarray]:
    """Losslessly permute `W1`/`W3` row groups and `W2` column groups of size `GROUP=64` (#30).

    Copies every quantized word, scale, and bias VERBATIM (zero re-quantization!), so exact
    full-tile evaluation matches the unpermuted layout algebraically. Returns
    `(repacked_bytes, group_perm)`.
    """
    mv = memoryview(raw_record)
    parts = {name: mv[off : off + sz] for name, _, _, off, sz in sub.base.parts()}
    d, inter = sub.base.dim, sub.base.inter
    g = F.GROUP
    n_groups = inter // g
    T = sub.n_tiles
    ti = sub.tile_inter
    groups_per_tile = ti // g

    if group_perm is None:
        perm = compute_group_importance_perm(raw_record, sub)
    else:
        perm = np.asarray(group_perm, dtype=np.int32)
        if perm.shape != (n_groups,) or set(perm.tolist()) != set(range(n_groups)):
            raise ValueError(f"group_perm must be a permutation of 0..{n_groups - 1}")

    def permute_rows(prefix: str, cols: int, bits: int):
        q = np.frombuffer(parts[f"{prefix}.q"], dtype=np.uint32).reshape(n_groups, g, cols * bits // 32)
        s = np.frombuffer(parts[f"{prefix}.s"], dtype=np.uint16).reshape(n_groups, g, cols // g)
        b = np.frombuffer(parts[f"{prefix}.b"], dtype=np.uint16).reshape(n_groups, g, cols // g)
        return (
            np.ascontiguousarray(q[perm].reshape(inter, cols * bits // 32)),
            np.ascontiguousarray(s[perm].reshape(inter, cols // g)),
            np.ascontiguousarray(b[perm].reshape(inter, cols // g)),
        )

    w1_q, w1_s, w1_b = permute_rows("w1", d, sub.base.bits_w1)
    w3_q, w3_s, w3_b = permute_rows("w3", d, sub.base.bits_w3)

    q2_per_g = g * sub.base.bits_w2 // 32
    w2_q = np.frombuffer(parts["w2.q"], dtype=np.uint32).reshape(d, n_groups, q2_per_g)
    w2_s = np.frombuffer(parts["w2.s"], dtype=np.uint16).reshape(d, n_groups)
    w2_b = np.frombuffer(parts["w2.b"], dtype=np.uint16).reshape(d, n_groups)
    w2_qp = np.ascontiguousarray(w2_q[:, perm, :].reshape(d, inter * sub.base.bits_w2 // 32))
    w2_sp = np.ascontiguousarray(w2_s[:, perm])
    w2_bp = np.ascontiguousarray(w2_b[:, perm])

    out = bytearray(sub.expert_stride)
    pos = 0
    for arr in (w1_q, w1_s, w1_b):
        raw = arr.tobytes()
        out[pos : pos + len(raw)] = raw
        pos += len(raw)

    q2_tile_cols = groups_per_tile * q2_per_g
    s2_tile_cols = groups_per_tile
    for t in range(T):
        cur = sub.gate_stride + t * sub.tile_stride
        for arr in (
            w3_q[t * ti : (t + 1) * ti],
            w3_s[t * ti : (t + 1) * ti],
            w3_b[t * ti : (t + 1) * ti],
            np.ascontiguousarray(w2_qp[:, t * q2_tile_cols : (t + 1) * q2_tile_cols]),
            np.ascontiguousarray(w2_sp[:, t * s2_tile_cols : (t + 1) * s2_tile_cols]),
            np.ascontiguousarray(w2_bp[:, t * s2_tile_cols : (t + 1) * s2_tile_cols]),
        ):
            raw = arr.tobytes()
            out[cur : cur + len(raw)] = raw
            cur += len(raw)
    return bytes(out), perm


def repack_expert_record(
    raw_record: bytes | memoryview,
    sub: SubExpertLayout,
    *,
    sort_by_importance: bool = False,
    permute_mode: str | None = None,
    group_perm: np.ndarray | None = None,
) -> bytes:
    """Repack one `ExpertLayout` byte record into `SubExpertLayout` order.

    `permute_mode`:
      - `"none"` (default when `sort_by_importance=False`): verbatim original layout.
      - `"group_lossless"`: offline consistent `GROUP=64` W1/W3-row & W2-col-group
        permutation preserving exact quant groups, scales, and biases (zero re-quant).
      - `"approx_requant"` (legacy `sort_by_importance=True`): lossy dequantize+re-quantize
        per-channel sort — **approximate only**, must never be counted as exact.
    """
    if permute_mode is None:
        permute_mode = "approx_requant" if sort_by_importance else "none"
    if permute_mode == "group_lossless":
        packed, _ = permute_expert_group_lossless(raw_record, sub, group_perm=group_perm)
        return packed
    if permute_mode not in ("none", "approx_requant"):
        raise ValueError(f"unknown permute_mode {permute_mode!r}")
    sort_by_importance = permute_mode == "approx_requant"
    mv = memoryview(raw_record)
    parts = {name: mv[off : off + sz] for name, _, _, off, sz in sub.base.parts()}
    T = sub.n_tiles
    ti, d = sub.tile_inter, sub.base.dim

    if sort_by_importance:
        def load_q(prefix: str, rows: int, cols: int, bits: int):
            q = mx.array(np.frombuffer(parts[f"{prefix}.q"], dtype=np.uint32).reshape(rows, cols * bits // 32))
            s = mx.array(np.frombuffer(parts[f"{prefix}.s"], dtype=np.uint16).reshape(rows, cols // F.GROUP)).view(mx.bfloat16)
            b = mx.array(np.frombuffer(parts[f"{prefix}.b"], dtype=np.uint16).reshape(rows, cols // F.GROUP)).view(mx.bfloat16)
            return mx.dequantize(q, s, b, group_size=F.GROUP, bits=bits)

        w1_f = load_q("w1", sub.base.inter, d, sub.base.bits_w1)
        w3_f = load_q("w3", sub.base.inter, d, sub.base.bits_w3)
        w2_f = load_q("w2", d, sub.base.inter, sub.base.bits_w2)
        mx.eval(w1_f, w3_f, w2_f)
        W1_np = np.asarray(w1_f.astype(mx.float32))
        W3_np = np.asarray(w3_f.astype(mx.float32))
        W2_np = np.asarray(w2_f.astype(mx.float32))
        imp = np.linalg.norm(W1_np, axis=1) * np.linalg.norm(W3_np, axis=1) * np.linalg.norm(W2_np, axis=0)
        perm = mx.array(np.argsort(-imp).astype(np.int32))
        q1 = mx.quantize(w1_f[perm], group_size=F.GROUP, bits=sub.base.bits_w1)
        q3 = mx.quantize(w3_f[perm], group_size=F.GROUP, bits=sub.base.bits_w3)
        q2 = mx.quantize(mx.take(w2_f, perm, axis=1), group_size=F.GROUP, bits=sub.base.bits_w2)
        mx.eval(*q1, *q3, *q2)

        out = bytearray(sub.expert_stride)
        pos = 0
        for arr in (q1[0], q1[1].view(mx.uint16), q1[2].view(mx.uint16)):
            raw = bytes(memoryview(arr).cast("B"))
            out[pos : pos + len(raw)] = raw
            pos += len(raw)
        w3_q = np.asarray(q3[0])
        w3_s = np.asarray(q3[1].view(mx.uint16))
        w3_b = np.asarray(q3[2].view(mx.uint16))
        w2_q = np.asarray(q2[0])
        w2_s = np.asarray(q2[1].view(mx.uint16))
        w2_b = np.asarray(q2[2].view(mx.uint16))
    else:
        out = bytearray(sub.expert_stride)
        pos = 0
        for name in ("w1.q", "w1.s", "w1.b"):
            chunk = parts[name]
            out[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
        w3_q = np.frombuffer(parts["w3.q"], dtype=np.uint32).reshape(sub.base.inter, d * sub.base.bits_w3 // 32)
        w3_s = np.frombuffer(parts["w3.s"], dtype=np.uint16).reshape(sub.base.inter, d // F.GROUP)
        w3_b = np.frombuffer(parts["w3.b"], dtype=np.uint16).reshape(sub.base.inter, d // F.GROUP)
        w2_q = np.frombuffer(parts["w2.q"], dtype=np.uint32).reshape(d, sub.base.inter * sub.base.bits_w2 // 32)
        w2_s = np.frombuffer(parts["w2.s"], dtype=np.uint16).reshape(d, sub.base.inter // F.GROUP)
        w2_b = np.frombuffer(parts["w2.b"], dtype=np.uint16).reshape(d, sub.base.inter // F.GROUP)

    q2_cols = (sub.base.inter * sub.base.bits_w2 // 32) // T
    s2_cols = (sub.base.inter // F.GROUP) // T

    for t in range(T):
        base_off = sub.gate_stride + t * sub.tile_stride
        cur = base_off
        for arr in (
            w3_q[t * ti : (t + 1) * ti],
            w3_s[t * ti : (t + 1) * ti],
            w3_b[t * ti : (t + 1) * ti],
            np.ascontiguousarray(w2_q[:, t * q2_cols : (t + 1) * q2_cols]),
            np.ascontiguousarray(w2_s[:, t * s2_cols : (t + 1) * s2_cols]),
            np.ascontiguousarray(w2_b[:, t * s2_cols : (t + 1) * s2_cols]),
        ):
            raw = arr.tobytes()
            out[cur : cur + len(raw)] = raw
            cur += len(raw)
    return bytes(out)


def convert_layer_to_subexpert(
    src_bin: Path,
    dst_bin: Path,
    layout: F.ExpertLayout,
    *,
    tile_inter: int | None = None,
    max_experts: int | None = None,
    sort_by_importance: bool = False,
) -> SubExpertLayout:
    """Stream-convert an existing `experts/Lxx.bin` file into 16 KiB-aligned `SubExpertLayout`."""
    sub = SubExpertLayout(layout, tile_inter or default_tile_inter(layout))
    src_bin, dst_bin = Path(src_bin), Path(dst_bin)
    total = src_bin.stat().st_size // layout.stride
    count = min(total, max_experts) if max_experts is not None else total
    dst_bin.parent.mkdir(parents=True, exist_ok=True)
    with src_bin.open("rb") as fin, dst_bin.open("wb") as fout:
        for _ in range(count):
            buf = fin.read(layout.stride)
            if len(buf) < layout.nbytes:
                raise IOError(f"Short read converting {src_bin}")
            fout.write(repack_expert_record(buf, sub, sort_by_importance=sort_by_importance))
    return sub


class _WiredPartSlab:
    """Unified-memory MLX buffer pool with direct `memoryview` scatter slices for `preadv`."""

    def __init__(self, part_specs: list[tuple[str, tuple[int, int], str, int, int]], slots: int, stride: int):
        self.slots = slots
        self.stride = stride
        self.parts: dict[str, mx.array] = {}
        self.spans: list[tuple[str, int]] = []
        nbytes = 0
        for name, (rows, cols), dtype, _, sz in part_specs:
            self.parts[name] = mx.zeros((slots, rows, cols), dtype=_DT[dtype])
            self.spans.append((name, sz))
            nbytes += sz
        mx.eval(list(self.parts.values()))
        self.nbytes = nbytes
        self.pad_bytes = stride - nbytes
        self.mem = {name: memoryview(a).cast("B") for name, a in self.parts.items()}
        self.bf16 = {name: a.view(mx.bfloat16) for name, a in self.parts.items() if a.dtype == mx.uint16}
        mx.eval(list(self.bf16.values()))

    def iovecs(self, slot: int, pad_mv: memoryview | None = None) -> list[memoryview]:
        vecs = [self.mem[name][slot * sz : (slot + 1) * sz] for name, sz in self.spans]
        if self.pad_bytes > 0:
            assert pad_mv is not None and len(pad_mv) >= self.pad_bytes
            vecs.append(pad_mv[: self.pad_bytes])
        return vecs


def select_active_tiles(
    gate_act: np.ndarray,
    tile_inter: int,
    *,
    energy_keep: float = 0.98,
    min_tiles: int = 1,
    max_tiles: int | None = None,
    prefix_only: bool = False,
) -> list[int]:
    """Rank tiles by exact L2 energy of `SiLU(x @ W1.T)` (or take contiguous leading `0..cap-1`
    tiles when `prefix_only=True` on an importance-sorted checkpoint) and return sorted tile IDs."""
    # gate_act: [rows_for_expert, inter] float32
    T = gate_act.shape[-1] // tile_inter
    cap = T if max_tiles is None else min(T, max(1, max_tiles))
    if prefix_only:
        return list(range(cap))
    if energy_keep >= 1.0 and cap == T:
        return list(range(T))
    reshaped = gate_act.reshape(-1, T, tile_inter)
    energies = np.einsum("rti,rti->t", reshaped, reshaped)
    total = float(energies.sum())
    if total <= 0.0:
        return list(range(min(cap, max(1, min_tiles))))
    order = np.argsort(-energies, kind="stable")
    if energy_keep >= 1.0:
        chosen = order[:cap]
    else:
        target = energy_keep * total
        acc = 0.0
        k = 0
        for idx in order:
            acc += float(energies[idx])
            k += 1
            if acc >= target and k >= min_tiles:
                break
            if k >= cap:
                break
        chosen = order[: max(min_tiles, min(k, cap))]
    return sorted(int(i) for i in chosen)


def coalesce_tile_runs(tiles: list[int]) -> list[tuple[int, int]]:
    """Group sorted tile IDs into `(start_tile, run_length)` contiguous disk runs."""
    if not tiles:
        return []
    runs = []
    start = prev = tiles[0]
    for t in tiles[1:]:
        if t == prev + 1:
            prev = t
        else:
            runs.append((start, prev - start + 1))
            start = prev = t
    runs.append((start, prev - start + 1))
    return runs


DEFAULT_MAX_GAP_BYTES = 256 * 1024


def coalesce_tile_runs_with_gaps(
    tiles: list[int],
    *,
    max_gap_tiles: int = 0,
    tile_stride_bytes: int = 0,
    max_gap_bytes: int | None = None,
) -> list[tuple[int, int, list[int]]]:
    """Group sorted tile IDs into `(start_tile, span_length, active_offsets)` runs (#30).

    When `max_gap_tiles > 0`, runs separated by at most `max_gap_tiles` skipped tiles
    are merged so one `preadv` reads across the small gap into a separate discard buffer.
    If `max_gap_bytes` is set with `tile_stride_bytes > 0`, gaps exceeding
    `max_gap_bytes` are kept separate so large-tile layers (e.g. DeepSeek L20,
    ~560 KiB/tile) do not amplify NVMe traffic beyond syscall savings.
    """
    if not tiles:
        return []
    ordered = sorted(dict.fromkeys(int(t) for t in tiles))
    runs: list[tuple[int, int, list[int]]] = []
    start = prev = ordered[0]
    active = [0]
    for t in ordered[1:]:
        gap_tiles = t - prev - 1
        gap_ok = gap_tiles <= max_gap_tiles
        if gap_ok and gap_tiles > 0 and max_gap_bytes is not None and tile_stride_bytes > 0:
            gap_ok = gap_tiles * tile_stride_bytes <= max_gap_bytes
        if gap_ok:
            active.append(t - start)
            prev = t
        else:
            runs.append((start, prev - start + 1, active))
            start = prev = t
            active = [0]
    runs.append((start, prev - start + 1, active))
    return runs


def moe_delta_cosine(y_approx: mx.array | np.ndarray, y_exact: mx.array | np.ndarray) -> float:
    """Compute cosine similarity on raw MoE delta outputs (never post-residual) (#30)."""
    a_in = y_approx.astype(mx.float32) if isinstance(y_approx, mx.array) else y_approx
    b_in = y_exact.astype(mx.float32) if isinstance(y_exact, mx.array) else y_exact
    a = np.asarray(a_in, dtype=np.float32).reshape(-1)
    b = np.asarray(b_in, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def check_subexpert_acceptance(metrics: dict, *, track: str) -> dict:
    """Enforce #30 strict boundary between exact full-tile and approximate experiments."""
    if track == "exact":
        is_approx = bool(metrics.get("is_approximate", False))
        rel_err = float(metrics.get("rel_err", float("inf")))
        passed = (not is_approx) and rel_err < EXACT_FULL_TILE_REL_ERR_LIMIT
        return {
            "track": "exact",
            "passed": passed,
            "counts_in_exact_leaderboard": passed,
            "reason": (
                "rejected_approximate_entry"
                if is_approx
                else ("ok" if passed else f"rel_err={rel_err:.3e}>={EXACT_FULL_TILE_REL_ERR_LIMIT:.1e}")
            ),
        }
    if track == "approximate":
        ssd_saving = float(metrics.get("ssd_saving", 0.0))
        cos = float(metrics.get("delta_cosine", 0.0))
        ppl_inc = float(metrics.get("ppl_rel_increase", float("inf")))
        task_drop = float(metrics.get("task_drop_pp", float("inf")))
        checks = {
            "ssd_saving": ssd_saving >= APPROX_MIN_SSD_SAVING,
            "delta_cosine": cos >= APPROX_MIN_DELTA_COSINE,
            "ppl_rel_increase": ppl_inc <= APPROX_MAX_PPL_REL_INCREASE,
            "task_drop_pp": task_drop <= APPROX_MAX_TASK_DROP_PP,
        }
        return {
            "track": "approximate_experiment",
            "passed": all(checks.values()),
            "counts_in_exact_leaderboard": False,  # NEVER count approximate in exact results!
            "checks": checks,
        }
    raise ValueError(f"unknown subexpert track {track!r}")


class SubExpertStore:
    """Two-stage gate-guided `F_NOCACHE` sub-expert streamer for single-stream / small-batch MoE."""

    def __init__(
        self,
        paths: dict[str, Path],
        sub_layouts: dict[str, SubExpertLayout],
        *,
        gate_slots: int = 64,
        tile_slots: int = 192,
        threads: int = 8,
        nocache: bool = True,
        max_gap_tiles: int = 0,
        max_gap_bytes: int | None = DEFAULT_MAX_GAP_BYTES,
    ):
        self.paths = {k: Path(p) for k, p in paths.items()}
        self.sub_layouts = dict(sub_layouts)
        self.nocache = nocache
        self.max_gap_tiles = max(0, int(max_gap_tiles))
        self.max_gap_bytes = None if max_gap_bytes is None else max(0, int(max_gap_bytes))
        self.fds: dict[str, int] = {}
        self._fd_lock = threading.Lock()
        self._gap_local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="subexpert-io")

        # Group layers sharing identical SubExpertLayout into shared wired slabs
        unique: list[SubExpertLayout] = []
        for sub in self.sub_layouts.values():
            if sub not in unique:
                unique.append(sub)
        self.gate_slabs: dict[SubExpertLayout, _WiredPartSlab] = {}
        self.tile_slabs: dict[SubExpertLayout, _WiredPartSlab] = {}
        self.gate_cache: dict[SubExpertLayout, OrderedDict[tuple[str, int], int]] = {}
        self.tile_cache: dict[SubExpertLayout, OrderedDict[tuple[str, int, int], int]] = {}
        for sub in unique:
            self.gate_slabs[sub] = _WiredPartSlab(sub.gate_parts(), gate_slots, sub.gate_stride)
            self.tile_slabs[sub] = _WiredPartSlab(sub.tile_parts(), tile_slots, sub.tile_stride)
            self.gate_cache[sub] = OrderedDict()
            self.tile_cache[sub] = OrderedDict()

        self.stats = {
            "gate_bytes": 0,
            "tile_bytes": 0,
            "gap_bytes": 0,
            "total_bytes": 0,
            "pread_calls": 0,
            "gate_hits": 0,
            "gate_misses": 0,
            "tile_hits": 0,
            "tile_misses": 0,
            "tiles_evaluated": 0,
            "tiles_possible": 0,
            "exact_calls": 0,
            "approx_calls": 0,
            "is_last_call_exact": True,
            "io_wait_s": 0.0,
        }
        self._stats_lock = threading.Lock()

    def _fd(self, key: str) -> int:
        fd = self.fds.get(key)
        if fd is not None:
            return fd
        with self._fd_lock:
            if key not in self.fds:
                fd = os.open(self.paths[key], os.O_RDONLY)
                if self.nocache:
                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                self.fds[key] = fd
            return self.fds[key]

    def close(self):
        self.pool.shutdown(wait=True)
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()

    def clear_caches(self):
        for d in self.gate_cache.values():
            d.clear()
        for d in self.tile_cache.values():
            d.clear()

    def _preadv_exact(self, fd: int, iovecs: list[memoryview], offset: int, total_bytes: int) -> None:
        bufs = list(iovecs)
        off, want = offset, total_bytes
        calls = 0
        while want > 0:
            got = os.preadv(fd, bufs, off)
            calls += 1
            if got <= 0:
                raise IOError(f"SubExpertStore preadv failed at offset={off}")
            off += got
            want -= got
            while bufs and got >= len(bufs[0]):
                got -= len(bufs[0])
                bufs.pop(0)
            if bufs and got:
                bufs[0] = bufs[0][got:]
        with self._stats_lock:
            self.stats["pread_calls"] += calls

    def _acquire_gates(self, key: str, experts: list[int]) -> list[int]:
        sub = self.sub_layouts[key]
        gslab = self.gate_slabs[sub]
        lru = self.gate_cache[sub]
        if len(experts) > gslab.slots:
            raise MemoryError(f"gate_slots ({gslab.slots}) < requested experts ({len(experts)})")

        protected: set[int] = set()
        used: set[int] = set(lru.values())
        slots: dict[int, int] = {}
        misses: list[tuple[int, int]] = []
        for e in experts:
            ck = (key, e)
            if ck in lru:
                slot = lru[ck]
                lru.move_to_end(ck)
                slots[e] = slot
                protected.add(slot)
                self.stats["gate_hits"] += 1
            else:
                self.stats["gate_misses"] += 1
                if len(used) < gslab.slots:
                    slot = next(s for s in range(gslab.slots) if s not in used and s not in protected)
                    used.add(slot)
                else:
                    victim_k = next(vk for vk, vs in lru.items() if vs not in protected)
                    slot = lru.pop(victim_k)
                lru[ck] = slot
                slots[e] = slot
                protected.add(slot)
                misses.append((e, slot))

        if misses:
            t0 = time.perf_counter()
            fd = self._fd(key)

            def load_one(pair: tuple[int, int]):
                e, sl = pair
                pad = bytearray(gslab.pad_bytes) if gslab.pad_bytes else None
                self._preadv_exact(
                    fd,
                    gslab.iovecs(sl, memoryview(pad) if pad is not None else None),
                    sub.gate_offset(e),
                    sub.gate_stride,
                )

            if len(misses) == 1:
                load_one(misses[0])
            else:
                list(self.pool.map(load_one, misses))
            self.stats["io_wait_s"] += time.perf_counter() - t0
            bytes_read = len(misses) * sub.gate_stride
            self.stats["gate_bytes"] += bytes_read
            self.stats["total_bytes"] += bytes_read

        return [slots[e] for e in experts]

    def _acquire_tiles(self, key: str, expert_tiles: list[tuple[int, list[int]]]) -> dict[tuple[int, int], int]:
        sub = self.sub_layouts[key]
        tslab = self.tile_slabs[sub]
        lru = self.tile_cache[sub]
        total_req = sum(len(ts) for _, ts in expert_tiles)
        if total_req > tslab.slots:
            raise MemoryError(f"tile_slots ({tslab.slots}) < active tiles ({total_req})")

        protected: set[int] = set()
        used: set[int] = set(lru.values())
        slot_map: dict[tuple[int, int], int] = {}
        # Group misses per expert so adjacent (or near-adjacent w/ gap-discard) tiles coalesce
        jobs: list[tuple[int, int, int, dict[int, int]]] = []

        for e, tiles in expert_tiles:
            miss_tiles: list[int] = []
            for t in tiles:
                ck = (key, e, t)
                if ck in lru:
                    sl = lru[ck]
                    lru.move_to_end(ck)
                    slot_map[(e, t)] = sl
                    protected.add(sl)
                    self.stats["tile_hits"] += 1
                else:
                    self.stats["tile_misses"] += 1
                    if len(used) < tslab.slots:
                        sl = next(s for s in range(tslab.slots) if s not in used and s not in protected)
                        used.add(sl)
                    else:
                        vk = next(k for k, vs in lru.items() if vs not in protected)
                        sl = lru.pop(vk)
                    lru[ck] = sl
                    slot_map[(e, t)] = sl
                    protected.add(sl)
                    miss_tiles.append(t)
            for start_t, span_len, active_offsets in coalesce_tile_runs_with_gaps(
                miss_tiles,
                max_gap_tiles=self.max_gap_tiles,
                tile_stride_bytes=sub.tile_stride,
                max_gap_bytes=self.max_gap_bytes,
            ):
                offset_to_slot = {off: slot_map[(e, start_t + off)] for off in active_offsets}
                jobs.append((e, start_t, span_len, offset_to_slot))

        if jobs:
            t0 = time.perf_counter()
            fd = self._fd(key)

            def load_run(job: tuple[int, int, int, dict[int, int]]):
                e, start_t, span_len, off_slots = job
                n_active = len(off_slots)
                n_gap = span_len - n_active
                pad = bytearray(tslab.pad_bytes * n_active) if tslab.pad_bytes else None
                gap_need = n_gap * sub.tile_stride
                if gap_need > 0:
                    gbuf = getattr(self._gap_local, "buf", None)
                    if gbuf is None or len(gbuf) < gap_need:
                        gbuf = bytearray(gap_need)
                        self._gap_local.buf = gbuf
                else:
                    gbuf = None
                iovs: list[memoryview] = []
                pad_idx = 0
                gap_pos = 0
                for off in range(span_len):
                    if off in off_slots:
                        pmv = (
                            memoryview(pad)[pad_idx * tslab.pad_bytes : (pad_idx + 1) * tslab.pad_bytes]
                            if pad is not None
                            else None
                        )
                        pad_idx += 1
                        iovs.extend(tslab.iovecs(off_slots[off], pmv))
                    else:
                        # Separate discard buffer guarantees gap tiles never overwrite any slot.
                        iovs.append(memoryview(gbuf)[gap_pos : gap_pos + sub.tile_stride])
                        gap_pos += sub.tile_stride
                self._preadv_exact(fd, iovs, sub.tile_offset(e, start_t), span_len * sub.tile_stride)

            if len(jobs) == 1:
                load_run(jobs[0])
            else:
                list(self.pool.map(load_run, jobs))
            self.stats["io_wait_s"] += time.perf_counter() - t0
            active_bytes = sum(len(off_slots) * sub.tile_stride for _, _, _, off_slots in jobs)
            gap_bytes = sum((span_len - len(off_slots)) * sub.tile_stride for _, _, span_len, off_slots in jobs)
            self.stats["tile_bytes"] += active_bytes
            self.stats["gap_bytes"] += gap_bytes
            self.stats["total_bytes"] += active_bytes + gap_bytes

        return slot_map

    def forward_exact(
        self,
        key: str,
        x: mx.array,
        expert_ids: np.ndarray,
        weights: mx.array,
    ) -> mx.array:
        """Strictly exact full-tile SwiGLU evaluation (eligible for exact benchmarks) (#30)."""
        return self.forward_routed(
            key, x, expert_ids, weights, energy_keep=1.0, min_tiles=1, max_tiles=None, prefix_only=False
        )

    def forward_approximate_experiment(
        self,
        key: str,
        x: mx.array,
        expert_ids: np.ndarray,
        weights: mx.array,
        *,
        allow_approximate: bool = False,
        energy_keep: float = 0.98,
        min_tiles: int = 1,
        max_tiles: int | None = None,
        prefix_only: bool = False,
    ) -> tuple[mx.array, dict]:
        """Isolated approximate subexpert experiment path — NEVER counted in exact results (#30)."""
        if not allow_approximate:
            raise ValueError("approximate subexpert experiment requires explicit allow_approximate=True")
        y = self.forward_routed(
            key,
            x,
            expert_ids,
            weights,
            energy_keep=energy_keep,
            min_tiles=min_tiles,
            max_tiles=max_tiles,
            prefix_only=prefix_only,
        )
        return y, {
            "track": "approximate_experiment",
            "is_approximate": True,
            "counts_in_exact_leaderboard": False,
            "energy_keep": float(energy_keep),
            "max_tiles": max_tiles,
            "prefix_only": bool(prefix_only),
        }

    def forward_routed(
        self,
        key: str,
        x: mx.array,
        expert_ids: np.ndarray,
        weights: mx.array,
        *,
        energy_keep: float = 0.98,
        min_tiles: int = 1,
        max_tiles: int | None = None,
        prefix_only: bool = False,
    ) -> mx.array:
        """Evaluate routed SwiGLU MoE layer `key` on `x [B, D]` with `expert_ids [B, K]` and
        `weights [B, K]` by streaming only active `(W3_t, W2_t)` tiles."""
        is_exact = energy_keep >= 1.0 and max_tiles is None and not prefix_only
        self.stats["is_last_call_exact"] = is_exact
        if is_exact:
            self.stats["exact_calls"] += 1
        else:
            self.stats["approx_calls"] += 1
        sub = self.sub_layouts[key]
        base = sub.base
        gslab = self.gate_slabs[sub]
        tslab = self.tile_slabs[sub]
        B, K = expert_ids.shape
        ti = sub.tile_inter
        T = sub.n_tiles

        # 1. Deduplicate experts across the batch and evaluate W1 gates in one gather_qmm
        uniq_experts = sorted({int(e) for e in expert_ids.reshape(-1)})
        e_to_gslot = dict(zip(uniq_experts, self._acquire_gates(key, uniq_experts), strict=True))

        flat_rows = np.repeat(np.arange(B, dtype=np.int32), K)
        flat_exps = expert_ids.reshape(-1)
        order = np.argsort(flat_exps, kind="stable")
        s_rows = flat_rows[order]
        s_exps = flat_exps[order]
        s_gslots = mx.array([e_to_gslot[int(e)] for e in s_exps], dtype=mx.int32)
        x_pair = x[mx.array(s_rows, dtype=mx.int32)][:, None, :]

        g_raw = mx.gather_qmm(
            x_pair,
            gslab.parts["w1.q"],
            gslab.bf16["w1.s"],
            gslab.bf16["w1.b"],
            rhs_indices=s_gslots,
            transpose=True,
            group_size=F.GROUP,
            bits=base.bits_w1,
        ).squeeze(1)
        g_act = nn.silu(g_raw)
        mx.eval(g_act)
        g_np = np.asarray(g_act.astype(mx.float32))

        # 2. Select active tiles per unique expert and coalesce F_NOCACHE tile reads
        expert_tiles: list[tuple[int, list[int]]] = []
        pair_spans: list[tuple[int, int, int, list[int]]] = []
        pos = 0
        n_pairs = len(s_exps)
        while pos < n_pairs:
            e = int(s_exps[pos])
            end = pos + 1
            while end < n_pairs and int(s_exps[end]) == e:
                end += 1
            active = select_active_tiles(
                g_np[pos:end],
                ti,
                energy_keep=energy_keep,
                min_tiles=min_tiles,
                max_tiles=max_tiles,
                prefix_only=prefix_only,
            )
            expert_tiles.append((e, active))
            pair_spans.append((e, pos, end, active))
            pos = end

        self.stats["tiles_evaluated"] += sum(len(ts) for _, ts in expert_tiles)
        self.stats["tiles_possible"] += len(expert_tiles) * T
        slot_map = self._acquire_tiles(key, expert_tiles)

        # 3. Build batched index vectors for all active (pair, tile) entries -> 2 gather_qmm calls!
        pair_idx_list: list[int] = []
        tslot_list: list[int] = []
        gate_slices: list[mx.array] = []
        for e, lo, hi, active in pair_spans:
            for p in range(lo, hi):
                for t in active:
                    pair_idx_list.append(p)
                    tslot_list.append(slot_map[(e, t)])
                    gate_slices.append(g_act[p, t * ti : (t + 1) * ti])

        p_idx_mx = mx.array(pair_idx_list, dtype=mx.int32)
        tslots_mx = mx.array(tslot_list, dtype=mx.int32)
        g_tiles = mx.stack(gate_slices, axis=0)[:, None, :]  # [M, 1, ti]
        x_tiles = x_pair[p_idx_mx]  # [M, 1, D]

        u_tiles = mx.gather_qmm(
            x_tiles,
            tslab.parts["w3.q"],
            tslab.bf16["w3.s"],
            tslab.bf16["w3.b"],
            rhs_indices=tslots_mx,
            transpose=True,
            group_size=F.GROUP,
            bits=base.bits_w3,
        )
        h_tiles = (g_tiles * u_tiles).astype(x.dtype)
        y_tiles = mx.gather_qmm(
            h_tiles,
            tslab.parts["w2.q"],
            tslab.bf16["w2.s"],
            tslab.bf16["w2.b"],
            rhs_indices=tslots_mx,
            transpose=True,
            group_size=F.GROUP,
            bits=base.bits_w2,
        ).squeeze(1)  # [M, D]

        # 4. Weighted scatter-add back to output rows [B, D] in FP32
        flat_weights = weights.astype(mx.float32).reshape(-1)[mx.array(order, dtype=mx.int32)]
        tile_weights = flat_weights[p_idx_mx][:, None]
        weighted = y_tiles.astype(mx.float32) * tile_weights
        target_rows = mx.array(s_rows[np.asarray(pair_idx_list, dtype=np.int32)], dtype=mx.int32)
        out = mx.zeros((B, base.dim), dtype=mx.float32)
        out = out.at[target_rows].add(weighted)
        mx.eval(out)
        return out.astype(x.dtype)
