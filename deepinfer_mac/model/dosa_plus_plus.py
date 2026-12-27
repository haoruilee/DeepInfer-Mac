"""DoSA++ (One Query, One Scan for Sparse Attention, Fang/Pan/Meng Dec 2026)
adapted creatively for Apple Silicon / MLX.

Implements:
  1. Query Folding (Eq. 4, Prop. 1): estimates empirical head activation rates
     `p_hat_h` on the top-`rho` upper tail of probe keys and folds all H heads
     into a single direction `q_tilde = sum_h w_h * p_hat_h * q_h`, cutting the
     full-context scan from H dot products per key down to 1.
  2. Global + Local 4-Query Sharing (Eq. 6, Eq. 9-10): groups four adjacent
     queries (2 global, 2 local across L=4 contiguous segments with stratified
     deterministic probes, seed=2027), estimates cutoffs via a 512-bin histogram
     over `mr=4096` positions, applies regular-interval thinning at `C_max`, and
     shares proposals inside the common visible domain `V = min_r vis_r` via
     bitwise OR.
  3. Fused Metal 4-Query Shared-Gather Rerank: loads each unique candidate key
     in the group union ONCE into threadgroup memory and evaluates all 4 x H
     exact BF16-rounded heads before merging with the seed set `S` (Eq. 7).
  4. Apple-Silicon extensions:
     - `mode="hybrid"`: escalates any 4-query group whose calibration-tail
       folded recall drops below `min_probe_recall` to exact scoring.
     - Causal 3-step decode history sharing via `CompressorState.dosa_pp_hist`.
     - L20 dual-output folded 8-key block proposals preserving forced `last_blk`.

Strictly isolated & opt-in (`DEEPINFER_DOSA_PP=0|1|hybrid`, default `"0"`).
Approximate outputs are always tagged `profile["approximate"] = True` and
`profile["exact_guarantee"] = False` so they never mix with exact paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
from typing import Callable

import mlx.core as mx
import numpy as np

from .ops import index_head_sum

# Paper defaults (Appendix A): adapted via env vars for K=512 (DeepSeek-V4.1) vs K=2048.
DEFAULT_GROUP_SIZE = 4
DEFAULT_GLOBAL_ROWS = 2
DEFAULT_LOCAL_SEGMENTS = 4
DEFAULT_MA = 512
DEFAULT_MR = 4096
DEFAULT_TAIL_RHO = 0.02
DEFAULT_HIST_BINS = 512
DEFAULT_SEED_KEY = 2027
DEFAULT_SEED_VOTE_WINDOW = 1536
DEFAULT_ADAPT_MIX_MARGIN = 0.002
FP8_E4M3_MAX = 448.0


@dataclass(frozen=True)
class DoSAPPConfig:
    enabled: bool = False
    hybrid: bool = False
    target_b: int = 4096
    c_max: int = 8192
    seed_s: int = 4096
    n_global: int = DEFAULT_GLOBAL_ROWS
    n_segments: int = DEFAULT_LOCAL_SEGMENTS
    ma: int = DEFAULT_MA
    mr: int = DEFAULT_MR
    tail_rho: float = DEFAULT_TAIL_RHO
    min_probe_recall: float = 0.80
    scan_chunk_keys: int = 65536
    probe_seed: int = DEFAULT_SEED_KEY
    l20_block_target: int = 2048
    dynamic_seed: bool = True
    seed_vote_window: int = DEFAULT_SEED_VOTE_WINDOW
    adapt_mix: bool = False
    adapt_mix_margin: float = DEFAULT_ADAPT_MIX_MARGIN
    fp8_scan: bool = False

    @classmethod
    def from_env(cls, mode_override: str | None = None, topk: int = 512) -> "DoSAPPConfig":
        raw = (mode_override if mode_override is not None else os.environ.get("DEEPINFER_DOSA_PP", "0")).strip().lower()
        enabled = raw in ("1", "true", "on", "dosa_pp", "hybrid", "l20")
        hybrid = raw == "hybrid"
        # Scale sensible defaults to K (K=512 -> B=4096, C_max=8192, S=4096; K=2048 -> B=12288, C_max=16384, S=12288).
        def_b = 12288 if topk >= 2048 else 4096
        def_cmax = 16384 if topk >= 2048 else 8192
        def_s = 12288 if topk >= 2048 else 4096
        return cls(
            enabled=enabled,
            hybrid=hybrid,
            target_b=max(topk, int(os.environ.get("DEEPINFER_DOSA_PP_B", str(def_b)))),
            c_max=max(topk, int(os.environ.get("DEEPINFER_DOSA_PP_CMAX", str(def_cmax)))),
            seed_s=max(topk, int(os.environ.get("DEEPINFER_DOSA_PP_SEED_S", str(def_s)))),
            n_global=max(0, min(DEFAULT_GROUP_SIZE, int(os.environ.get("DEEPINFER_DOSA_PP_N_GLOBAL", str(DEFAULT_GLOBAL_ROWS))))),
            n_segments=max(1, int(os.environ.get("DEEPINFER_DOSA_PP_SEGMENTS", str(DEFAULT_LOCAL_SEGMENTS)))),
            ma=max(16, int(os.environ.get("DEEPINFER_DOSA_PP_MA", str(DEFAULT_MA)))),
            mr=max(64, int(os.environ.get("DEEPINFER_DOSA_PP_MR", str(DEFAULT_MR)))),
            tail_rho=float(os.environ.get("DEEPINFER_DOSA_PP_RHO", str(DEFAULT_TAIL_RHO))),
            min_probe_recall=float(os.environ.get("DEEPINFER_DOSA_PP_MIN_RECALL", "0.80")),
            scan_chunk_keys=max(1024, int(os.environ.get("DEEPINFER_DOSA_PP_SCAN_CHUNK", "65536"))),
            probe_seed=int(os.environ.get("DEEPINFER_DOSA_PP_SEED", str(DEFAULT_SEED_KEY))),
            l20_block_target=max(256, int(os.environ.get("DEEPINFER_DOSA_PP_L20_BLOCKS", "2048"))),
            dynamic_seed=os.environ.get("DEEPINFER_DOSA_PP_DYN_SEED", "1").strip().lower() not in ("0", "false", "no", "off"),
            seed_vote_window=max(1, int(os.environ.get("DEEPINFER_DOSA_PP_VOTE_WINDOW", str(DEFAULT_SEED_VOTE_WINDOW)))),
            adapt_mix=os.environ.get("DEEPINFER_DOSA_PP_ADAPT_MIX", "0").strip().lower() in ("1", "true", "yes", "on"),
            adapt_mix_margin=max(0.0, float(os.environ.get("DEEPINFER_DOSA_PP_ADAPT_MARGIN", str(DEFAULT_ADAPT_MIX_MARGIN)))),
            fp8_scan=os.environ.get("DEEPINFER_DOSA_PP_FP8_SCAN", "0").strip().lower() in ("1", "true", "yes", "on"),
        )


def pool_seed_votes(
    votes_list: list,
    seed_s: int,
    valid_len: int,
) -> np.ndarray:
    """TP-ready Appendix A dynamic seed voter.

    Pools winning key vote counts across any combination of per-rank vote dicts
    (`{key_id: count}`) and 1D/2D `int32` winner arrays strictly inside `[0, valid_len)`.
    Picks the top `seed_s` most frequent keys (ties broken by smaller key index),
    padding with the earliest remaining non-voted prefix keys if fewer than `seed_s`
    distinct keys have votes. Returns a strictly ascending `int32` array.
    """
    eff_s = max(0, min(int(seed_s), int(valid_len)))
    if eff_s == 0 or valid_len <= 0:
        return np.empty(0, dtype=np.int32)
    vlen = int(valid_len)
    counts: np.ndarray | None = None
    for item in votes_list or ():
        if isinstance(item, dict):
            if counts is None:
                counts = np.zeros((vlen,), dtype=np.int64)
            for k, c in item.items():
                ki = int(k)
                if 0 <= ki < vlen and c > 0:
                    counts[ki] += int(c)
        else:
            arr = np.asarray(item).ravel()
            if arr.size == 0:
                continue
            valid = arr[(arr >= 0) & (arr < vlen)]
            if valid.size > 0:
                bc = np.bincount(valid, minlength=vlen)
                if counts is None:
                    counts = bc
                else:
                    counts += bc
    if counts is None:
        return np.arange(eff_s, dtype=np.int32)
    voted = np.flatnonzero(counts > 0).astype(np.int32)
    if voted.size > 0:
        order = np.lexsort((voted, -counts[voted]))
        ranked = voted[order][:eff_s]
    else:
        ranked = np.empty(0, dtype=np.int32)
    if ranked.size < eff_s:
        need = eff_s - int(ranked.size)
        chosen = np.zeros((vlen,), dtype=bool)
        if ranked.size > 0:
            chosen[ranked] = True
        fill = np.flatnonzero(~chosen)[:need].astype(np.int32)
        ranked = np.concatenate([ranked, fill]) if ranked.size > 0 else fill
    return np.sort(ranked).astype(np.int32)


def quantize_fp8_e4m3_np(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Emulate Appendix A FP8 E4M3-scaled direction quantization (`max finite = 448.0`).

    Uses `gamma = max(|x|) / 448.0` (`1.0` if all zeros) and rounds `x / gamma` onto
    the exact IEEE-like E4M3 grid (4 exponent bits, 3 mantissa bits, subnormals `2^-9 * m`,
    normals `2^(e-7) * (1 + m/8)` for finite values `<= 448.0`).
    Returns `(q_e4m3_f32_unscaled, gamma)` such that `x ≈ gamma * q_e4m3`.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr.copy(), 1.0
    amax = float(np.max(np.abs(arr)))
    if not np.isfinite(amax) or amax == 0.0:
        return np.zeros_like(arr, dtype=np.float32), 1.0
    gamma = amax / FP8_E4M3_MAX
    y = np.clip(arr / gamma, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    sign = np.sign(y)
    ay = np.abs(y)
    # Normal threshold: 2^-6 = 0.015625; subnormal step: 2^-9 = 1/512.
    sub_step = np.float32(2.0 ** -9)
    normal_mask = ay >= np.float32(2.0 ** -6)
    q = np.zeros_like(ay, dtype=np.float32)
    if np.any(~normal_mask):
        q[~normal_mask] = np.round(ay[~normal_mask] / sub_step) * sub_step
    if np.any(normal_mask):
        vals = ay[normal_mask]
        exp = np.floor(np.log2(vals))
        step = np.exp2(exp - 3.0)
        q[normal_mask] = np.minimum(np.float32(FP8_E4M3_MAX), np.round(vals / step) * step)
    return (sign * q).astype(np.float32), float(gamma)


def quantize_fp8_e4m3_mlx(x: mx.array) -> tuple[mx.array, mx.array]:
    """Row-wise FP8 E4M3-scaled direction emulation on GPU (`gamma` shape `[..., 1]`).

    Returns `(q_e4m3_bf16, gamma_f32)` such that `x ≈ gamma * q_e4m3`.
    """
    xf = x.astype(mx.float32)
    amax = mx.max(mx.abs(xf), axis=-1, keepdims=True)
    gamma = mx.where(amax > 0.0, amax / FP8_E4M3_MAX, 1.0)
    y = mx.clip(xf / gamma, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    sign = mx.where(y < 0.0, -1.0, mx.where(y > 0.0, 1.0, 0.0))
    ay = mx.abs(y)
    sub_step = mx.array(2.0 ** -9, dtype=mx.float32)
    norm_min = mx.array(2.0 ** -6, dtype=mx.float32)
    q_sub = mx.round(ay / sub_step) * sub_step
    safe_ay = mx.maximum(ay, norm_min)
    exp = mx.floor(mx.log2(safe_ay))
    step = mx.power(mx.array(2.0, dtype=mx.float32), exp - 3.0)
    q_norm = mx.minimum(mx.round(safe_ay / step) * step, FP8_E4M3_MAX)
    q = sign * mx.where(ay >= norm_min, q_norm, q_sub)
    return q.astype(mx.bfloat16), gamma


def _uint32_uniforms(n: int, seed: int = DEFAULT_SEED_KEY) -> np.ndarray:
    """Deterministic uint32 stream for Eq. 9 stratified local probes."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    return rng.integers(0, 1 << 32, size=n, dtype=np.uint32)


def global_probe_indices(n_keys: int, vis_len: int, ma: int = DEFAULT_MA) -> np.ndarray:
    """Evenly spaced global probe indices `floor(j*(N-1)/(ma-1))`, clipped to visible."""
    if n_keys <= 0 or vis_len <= 0:
        return np.empty(0, dtype=np.int32)
    eff = min(n_keys, vis_len)
    if eff <= ma:
        return np.arange(eff, dtype=np.int32)
    j = np.arange(ma, dtype=np.int64)
    idx = (j * (eff - 1)) // max(1, ma - 1)
    return np.unique(idx).astype(np.int32)


def local_stratified_probes(
    vis_len: int,
    n_segments: int = DEFAULT_LOCAL_SEGMENTS,
    probes_per_seg: int = DEFAULT_MA,
    seed: int = DEFAULT_SEED_KEY,
) -> tuple[list[tuple[int, int]], list[np.ndarray]]:
    """Eq. 9 stratified local probes across `L` contiguous segments."""
    if vis_len <= 0:
        return [(0, 0)] * n_segments, [np.empty(0, dtype=np.int32)] * n_segments
    bounds = [int((b * vis_len) // n_segments) for b in range(n_segments + 1)]
    segs: list[tuple[int, int]] = [(bounds[b], bounds[b + 1]) for b in range(n_segments)]
    total_strata = n_segments * probes_per_seg
    u = _uint32_uniforms(total_strata, seed=seed).astype(np.uint64)
    seg_probes: list[np.ndarray] = []
    for b, (lo, hi) in enumerate(segs):
        span = hi - lo
        if span <= 0:
            seg_probes.append(np.empty(0, dtype=np.int32))
            continue
        if span <= probes_per_seg:
            seg_probes.append(np.arange(lo, hi, dtype=np.int32))
            continue
        j = np.arange(probes_per_seg, dtype=np.uint64)
        l0 = lo + (j * np.uint64(span)) // np.uint64(probes_per_seg)
        l1 = lo + ((j + 1) * np.uint64(span)) // np.uint64(probes_per_seg)
        width = np.maximum(np.uint64(1), l1 - l0)
        ub = u[b * probes_per_seg : (b + 1) * probes_per_seg]
        ij = l0 + (ub * width >> np.uint64(32))
        seg_probes.append(np.minimum(ij, hi - 1).astype(np.int32))
    return segs, seg_probes


def regular_interval_thin(ids: np.ndarray, c_max: int) -> np.ndarray:
    """Eq. 10 deterministic thinning: keep `j` iff `floor((j+1)*C_max/P) > floor(j*C_max/P)`."""
    P = int(ids.shape[0])
    if P <= c_max or c_max <= 0:
        return ids if c_max > 0 else np.empty(0, dtype=ids.dtype)
    j = np.arange(P, dtype=np.int64)
    keep = ((j + 1) * int(c_max)) // P > (j * int(c_max)) // P
    return ids[keep]


def estimate_histogram_cutoff(scores: np.ndarray, target_b: int, n_total: int, n_bins: int = DEFAULT_HIST_BINS) -> float:
    """Appendix A 512-bin descending histogram cutoff targeting `target_b` proposals out of `n_total`."""
    m = int(scores.shape[0])
    if m == 0 or n_total <= 0:
        return float("inf")
    if target_b >= n_total:
        return -float("inf")
    s = scores[np.isfinite(scores)].astype(np.float32, copy=False)
    if s.size == 0:
        return float("inf")
    s_min = float(s.min())
    s_max = float(s.max())
    if s_max <= s_min:
        return s_min
    rank = max(1.0, min(float(s.size), float(target_b) * float(s.size) / float(n_total)))
    hist, edges = np.histogram(s, bins=n_bins, range=(s_min, s_max))
    cum = 0.0
    for b in range(n_bins - 1, -1, -1):
        cnt = float(hist[b])
        if cum + cnt >= rank:
            frac = (rank - cum) / max(1.0, cnt)
            return float(edges[b + 1] - frac * (edges[b + 1] - edges[b]))
        cum += cnt
    return s_min


def fold_direction_numpy(
    q_row: np.ndarray,
    w_row: np.ndarray,
    k_probes: np.ndarray,
    *,
    rho: float = DEFAULT_TAIL_RHO,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute DoSA++ folded query direction (Eq. 4, Prop. 1) in FP32.

    Returns `(q_tilde [D] fp32, act_probs [H] fp32, probe_tail_recall float)`.
    """
    m = k_probes.shape[0]
    if m == 0:
        return np.zeros((q_row.shape[1],), dtype=np.float32), np.zeros((q_row.shape[0],), dtype=np.float32), 0.0
    q_f = q_row.astype(np.float32)
    w_f = w_row.astype(np.float32)
    k_f = k_probes.astype(np.float32)
    # x_hj = q_h^T k_j  [H, m]
    x = q_f @ k_f.T
    active = (x > 0.0).astype(np.float32)
    scores = (w_f[:, None] * np.maximum(x, 0.0)).sum(axis=0)
    k_tail = max(1, int(math.ceil(rho * m)))
    if k_tail >= m:
        tail_mask = np.ones((m,), dtype=bool)
    else:
        thr = float(np.partition(scores, m - k_tail)[m - k_tail])
        tail_mask = scores >= thr  # include ties (Appendix A)
    p_hat = active[:, tail_mask].mean(axis=1)
    q_tilde = (w_f * p_hat) @ q_f
    # Proxy self-recall on the calibration tail (guides hybrid exact rescue!).
    proxy = q_tilde @ k_f.T
    if k_tail >= m:
        recall = 1.0
    else:
        p_thr = float(np.partition(proxy, m - k_tail)[m - k_tail])
        recall = float((proxy[tail_mask] >= p_thr).mean())
    return q_tilde, p_hat, recall


@lru_cache(maxsize=None)
def _dosa_pp_shared_rerank_kernel():
    """Fused Metal 4-query shared-gather exact scorer (#DoSA++ Fig. 3b).

    Each thread handles one candidate key `u` in the shared union `U`, loads
    `k_u` (128 BF16 = 256 B) ONCE from unified memory into private registers /
    L1 cache, and scores up to `G <= 4` sibling queries across all 32 heads with
    exact repo rounding: `bf16(sum_h bf16(relu(bf16(q_h . k_u)) * w_h))`.
    """
    src = r"""
        uint u = thread_position_in_grid.x;
        uint n_u = (uint)meta[0];
        uint n_q = (uint)meta[1];
        if (u >= n_u) return;

        int key_id = cand_ids[u];
        if (key_id < 0) {
            for (uint r = 0; r < n_q; ++r) {
                out_scores[r * n_u + u] = (bfloat)(-INFINITY);
            }
            return;
        }
        const device bfloat* kp = keys + (ulong)key_id * 128ul;

        // Cache key vector once across all G sibling queries (no duplicate DRAM loads!).
        float4 k4[32];
        for (int c = 0; c < 32; ++c) {
            const device bfloat* p = kp + c * 4;
            k4[c] = float4((float)p[0], (float)p[1], (float)p[2], (float)p[3]);
        }

        for (uint r = 0; r < n_q; ++r) {
            int vis_r = vis[r];
            if (key_id < 0 || key_id >= vis_r) {
                out_scores[r * n_u + u] = (bfloat)(-INFINITY);
                continue;
            }
            const device bfloat* qr = q + (ulong)r * 4096ul;
            const device bfloat* wr = w + (ulong)r * 32ul;
            float acc = 0.0f;
            for (int h = 0; h < 32; ++h) {
                const device bfloat* qh = qr + h * 128;
                float dot = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    const device bfloat* p = qh + c * 4;
                    float4 q4 = float4((float)p[0], (float)p[1], (float)p[2], (float)p[3]);
                    dot += metal::dot(q4, k4[c]);
                }
                bfloat s_h = (bfloat)dot;
                float rel = (float)s_h > 0.0f ? (float)s_h : 0.0f;
                bfloat term = (bfloat)(rel * (float)wr[h]);
                acc += (float)term;
            }
            out_scores[r * n_u + u] = (bfloat)acc;
        }
    """
    return mx.fast.metal_kernel(
        name="dosa_pp_shared_rerank",
        input_names=["q", "w", "keys", "cand_ids", "vis", "meta"],
        output_names=["out_scores"],
        source=src,
    )


def shared_gather_rerank_bf16(
    q_group: mx.array,
    w_group: mx.array,
    keys: mx.array,
    cand_ids: mx.array,
    vis_group: mx.array,
) -> mx.array:
    """Exact BF16 scores `[G, |U|]` loading each key in `cand_ids` once across `G` sibling queries."""
    G = int(q_group.shape[0])
    n_u = int(cand_ids.shape[0])
    if G == 0 or n_u == 0:
        return mx.zeros((G, n_u), dtype=mx.bfloat16)
    if (
        G <= 4
        and q_group.shape[1:] == (32, 128)
        and keys.shape[1:] == (128,)
        and q_group.dtype == w_group.dtype == keys.dtype == mx.bfloat16
    ):
        meta = mx.array([n_u, G], dtype=mx.int32)
        tg = min(128, max(32, ((n_u + 31) // 32) * 32))
        grid = ((n_u + tg - 1) // tg) * tg
        return _dosa_pp_shared_rerank_kernel()(
            inputs=[q_group, w_group, keys, cand_ids.astype(mx.int32), vis_group.astype(mx.int32), meta],
            grid=(grid, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(G, n_u)],
            output_dtypes=[mx.bfloat16],
        )[0]
    # Generic fallback for non-(32, 128) test shapes.
    k_u = keys[cand_ids]
    sc = index_head_sum(mx.einsum("lhd,td->lht", q_group.astype(mx.bfloat16), k_u.astype(mx.bfloat16)), w_group.astype(mx.bfloat16))
    mask = (cand_ids[None, :] >= 0) & (cand_ids[None, :] < vis_group[:, None])
    return mx.where(mask, sc, mx.array(-float("inf"), dtype=mx.bfloat16))


@lru_cache(maxsize=None)
def _dosa_pp_bitpack_kernel():
    """Pack `(scores[r, j] >= theta[r])` directly from BF16 into a uint32 bitmap using SIMD ballot.

    Avoids materializing an FP32 score matrix or full bool tensor on Apple Silicon.
    One SIMD group (32 threads) processes 32 contiguous keys and emits one `uint32` word.
    """
    src = r"""
        uint t = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        uint cw = (uint)meta[0];
        uint n_words = (uint)meta[1];
        uint lane = t & 31u;
        uint word = t >> 5;
        if (word >= n_words) return;

        bool keep = false;
        if (t < cw) {
            float sc = (float)scores[(ulong)r * (ulong)cw + (ulong)t];
            keep = (sc >= thetas[r]);
        }
        uint mask = (uint)simd_vote::vote_t(simd_ballot(keep));
        if (lane == 0u) {
            out_bits[(ulong)r * (ulong)n_words + (ulong)word] = mask;
        }
    """
    return mx.fast.metal_kernel(
        name="dosa_pp_bitpack",
        input_names=["scores", "thetas", "meta"],
        output_names=["out_bits"],
        source=src,
    )


def _bitpack_chunk_bf16(scores_bf: mx.array, thetas_f32: mx.array) -> mx.array:
    """Pack `[M, cw]` BF16 proxy scores against `[M]` FP32 thresholds into `[M, ceil(cw/32)]` uint32."""
    M, cw = int(scores_bf.shape[0]), int(scores_bf.shape[1])
    n_words = (cw + 31) // 32
    if M == 0 or cw == 0:
        return mx.zeros((M, n_words), dtype=mx.uint32)
    meta = mx.array([cw, n_words], dtype=mx.int32)
    tg = min(256, max(32, n_words * 32))
    grid_x = ((n_words * 32 + tg - 1) // tg) * tg
    return _dosa_pp_bitpack_kernel()(
        inputs=[scores_bf, thetas_f32.astype(mx.float32), meta],
        grid=(grid_x, M, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(M, n_words)],
        output_dtypes=[mx.uint32],
    )[0]


def _unpack_bits_u32(words_u32: np.ndarray, length: int) -> np.ndarray:
    """Unpack little-endian uint32 bitset (LSB = lane 0) into flat indices."""
    if length <= 0 or words_u32.size == 0:
        return np.empty(0, dtype=np.int32)
    byte_view = words_u32.view(np.uint8)
    bits = np.unpackbits(byte_view, bitorder="little")[:length]
    return np.flatnonzero(bits).astype(np.int32)


def _fold_queries_mlx(
    q_bf: mx.array,
    w_bf: mx.array,
    k_probes_bf: mx.array,
    *,
    rho: float = DEFAULT_TAIL_RHO,
) -> tuple[mx.array, mx.array]:
    """Vectorized GPU query folding (Eq. 4, Prop. 1) across `N` queries in one shot.

    Returns `(q_tilde_bf [N, D] bfloat16, probe_tail_recall [N] float32)`.
    """
    N = int(q_bf.shape[0])
    m = int(k_probes_bf.shape[0])
    D = int(q_bf.shape[2])
    if N == 0 or m == 0:
        return mx.zeros((N, D), dtype=mx.bfloat16), mx.zeros((N,), dtype=mx.float32)
    x = mx.einsum("nhd,md->nhm", q_bf, k_probes_bf)  # [N, H, m] bf16 hardware MMA
    scores = index_head_sum(x, w_bf).astype(mx.float32)  # [N, m]
    k_tail = max(1, min(m, int(math.ceil(rho * m))))
    if k_tail >= m:
        tail_mask = mx.ones((N, m), dtype=mx.float32)
        recall = mx.ones((N,), dtype=mx.float32)
    else:
        # Exact top-k_tail threshold including ties (Appendix A).
        top_vals = mx.topk(scores, k_tail, axis=1)
        thr = mx.min(top_vals, axis=1, keepdims=True)
        tail_mask = (scores >= thr).astype(mx.float32)
        recall = None
    active = (x > 0).astype(mx.float32)
    denom = mx.maximum(1.0, mx.sum(tail_mask, axis=1, keepdims=True))
    p_hat = mx.sum(active * tail_mask[:, None, :], axis=2) / denom  # [N, H]
    eff_w = w_bf.astype(mx.float32) * p_hat  # [N, H]
    q_tilde = mx.sum(eff_w[:, :, None] * q_bf.astype(mx.float32), axis=1).astype(mx.bfloat16)  # [N, D]
    if recall is None:
        proxy = (q_tilde @ k_probes_bf.T).astype(mx.float32)
        p_thr = mx.min(mx.topk(proxy, k_tail, axis=1), axis=1, keepdims=True)
        p_hit = (proxy >= p_thr).astype(mx.float32)
        recall = mx.sum(p_hit * tail_mask, axis=1) / denom[:, 0]
    return q_tilde, recall


def _order_stat_cutoffs_mlx(scores_f32: mx.array, target_b: int, n_total: int) -> mx.array:
    """Exact order-statistic cutoff per row on GPU from `mr` sampled positions.

    Matches the histogram target rank `target_b * mr / n_total` without 512-bin
    quantization error and runs in a single MLX kernel launch.
    """
    M, m = int(scores_f32.shape[0]), int(scores_f32.shape[1])
    if M == 0 or m == 0 or n_total <= 0:
        return mx.full((M,), float("inf"), dtype=mx.float32)
    if target_b >= n_total:
        return mx.full((M,), -float("inf"), dtype=mx.float32)
    rank = max(1, min(m, int(round(float(target_b) * float(m) / float(n_total)))))
    if rank >= m:
        return mx.min(scores_f32, axis=1)
    top_v = mx.topk(scores_f32, rank, axis=1)
    return mx.min(top_v, axis=1)


def _popcount_u32_rows(mat: np.ndarray) -> np.ndarray:
    """Exact SWAR popcount per row of a 2D uint32 array (in-register, zero LUT traffic)."""
    x = mat.copy()
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = ((x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)
    return (x >> np.uint32(24)).sum(axis=1, dtype=np.int32)


def _pack_ids_u32(ids: np.ndarray, n_words: int) -> np.ndarray:
    """Pack relative indices back into a little-endian uint32 bitset."""
    out = np.zeros((n_words,), dtype=np.uint32)
    if ids.size == 0:
        return out
    w = ids >> 5
    b = (np.uint32(1) << (ids & 31).astype(np.uint32))
    np.bitwise_or.at(out, w, b)
    return out


def _clear_ids_from_u32_bitset(row_words: np.ndarray, ids_np: np.ndarray, scan_n: int) -> None:
    """Clear `ids_np` (in `[0, scan_n)`) from little-endian uint32 `row_words` in place."""
    total_words = int(row_words.shape[1])
    if total_words <= 0 or ids_np.size == 0:
        return
    valid_c = ids_np[(ids_np >= 0) & (ids_np < scan_n)]
    if valid_c.size == 0:
        return
    clear_mask = np.full((total_words,), np.uint32(0xFFFFFFFF), dtype=np.uint32)
    np.bitwise_and.at(
        clear_mask,
        valid_c >> 5,
        ~(np.uint32(1) << (valid_c & 31).astype(np.uint32)),
    )
    row_words &= clear_mask[None, :]


def _dedup_sorted_i32(arr: np.ndarray) -> np.ndarray:
    """Linear-time deduplication for an already non-decreasing `int32` array."""
    n = arr.size
    if n <= 1:
        return arr
    keep = np.empty((n,), dtype=bool)
    keep[0] = True
    keep[1:] = arr[1:] != arr[:-1]
    return arr[keep]


_DOSA_PP_TIE_MAX_EQ = 256


@lru_cache(maxsize=1)
def _dosa_pp_tie_collect_kernel():
    """Single-pass Metal kernel that records winner scores and boundary-tie positions.

    For each row `r`, computes:
      - `out_win_sc[r, i]`: score at `pos[r, i]` (or `-inf` when invalid)
      - `out_gt_cnt[r]`: exact count of visible columns strictly `> min_win`
      - `out_eq_cnt[r]`: exact count of visible columns `== min_win`
      - `out_eq_pos[r, :]`: up to `max_eq` column indices where `score == min_win`
    """
    src = """
        uint r = thread_position_in_grid.y;
        uint lid = thread_position_in_threadgroup.x;
        uint tg = threads_per_threadgroup.x;
        int W = meta[0];
        int K = meta[1];
        int max_eq = meta[2];
        int vis = row_vis[r];
        int eff = vis < W ? vis : W;
        ulong row_off = (ulong)r * (ulong)W;
        ulong pos_off = (ulong)r * (ulong)K;

        threadgroup float sm[256];
        threadgroup uint sc[256];
        threadgroup atomic_uint eq_slot;
        float local_min = INFINITY;
        for (int i = (int)lid; i < K; i += (int)tg) {
            int p = pos[pos_off + (ulong)i];
            if (p >= 0 && p < eff) {
                float v = (float)scores[row_off + (ulong)p];
                out_win_sc[pos_off + (ulong)i] = (bfloat)v;
                if (v < local_min) local_min = v;
            } else {
                out_win_sc[pos_off + (ulong)i] = (bfloat)(-INFINITY);
            }
        }
        sm[lid] = local_min;
        if (lid == 0u) {
            atomic_store_explicit(&eq_slot, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg >> 1; s > 0u; s >>= 1) {
            if (lid < s) sm[lid] = min(sm[lid], sm[lid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mv = sm[0];
        uint gt_local = 0u;
        ulong eq_off = (ulong)r * (ulong)max_eq;
        if (isfinite(mv) || mv == -INFINITY) {
            for (int j = (int)lid; j < eff; j += (int)tg) {
                float v = (float)scores[row_off + (ulong)j];
                if (v > mv) {
                    gt_local++;
                } else if (v == mv) {
                    uint slot = atomic_fetch_add_explicit(&eq_slot, 1u, memory_order_relaxed);
                    if ((int)slot < max_eq) {
                        out_eq_pos[eq_off + (ulong)slot] = j;
                    }
                }
            }
        }
        sc[lid] = gt_local;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg >> 1; s > 0u; s >>= 1) {
            if (lid < s) sc[lid] += sc[lid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lid == 0u) {
            out_gt_cnt[r] = (int)sc[0];
            out_eq_cnt[r] = (int)atomic_load_explicit(&eq_slot, memory_order_relaxed);
        }
    """
    return mx.fast.metal_kernel(
        name="dosa_pp_tie_collect",
        input_names=["scores", "pos", "row_vis", "meta"],
        output_names=["out_win_sc", "out_gt_cnt", "out_eq_cnt", "out_eq_pos"],
        source=src,
    )


def _bf16_desc_sort_key_u64(bf16_u16: np.ndarray) -> np.ndarray:
    """Exact order-preserving descending sort key for BF16 `uint16` bit patterns."""
    # Canonicalize -0.0 (0x8000) -> +0.0 (0x0000) so IEEE equality breaks ties by global_id.
    sc = np.where(bf16_u16 == np.uint16(0x8000), np.uint16(0), bf16_u16)
    return np.where((sc & np.uint16(0x8000)) != 0, sc, (~sc) & np.uint16(0x7FFF)).astype(np.uint64)


def _exact_topk_unsorted_global_ids(
    all_sc: mx.array,
    all_lvis: mx.array,
    col_ids_by_row_group: list[np.ndarray],
    group_row_slices: list[tuple[int, int]],
    topk: int,
    select: Callable[[mx.array, mx.array, int], mx.array],
) -> np.ndarray:
    """Select exact `(score desc, global_id asc)` Top-K over unsorted `[seed, cand]` scores.

    Avoids sorting `[seed, cand]` on every group by running `radix_topk_sorted`
    directly on the unsorted concatenation, ordering winners with a single
    vectorized `uint64` `(bf16_desc_key << 32) | global_id` sort in C, and
    resolving boundary ties via one Metal `dosa_pp_tie_collect` pass (with an
    exact single-row fallback when ties exceed `_DOSA_PP_TIE_MAX_EQ`).
    """
    M = int(all_sc.shape[0])
    W = int(all_sc.shape[1])
    K = int(topk)
    out_global = np.full((M, K), -1, dtype=np.int32)
    if M == 0 or K == 0 or W == 0:
        return out_global

    pos_mx = select(all_sc, all_lvis, K)
    meta = mx.array([W, K, _DOSA_PP_TIE_MAX_EQ], dtype=mx.int32)
    win_sc_mx, gt_cnt_mx, eq_cnt_mx, eq_pos_mx = _dosa_pp_tie_collect_kernel()(
        inputs=[all_sc, pos_mx.astype(mx.int32), all_lvis.astype(mx.int32), meta],
        grid=(256, M, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, K), (M,), (M,), (M, _DOSA_PP_TIE_MAX_EQ)],
        output_dtypes=[mx.bfloat16, mx.int32, mx.int32, mx.int32],
    )
    win_u16_mx = win_sc_mx.view(mx.uint16)
    mx.eval(pos_mx, win_u16_mx, gt_cnt_mx, eq_cnt_mx, eq_pos_mx)

    pos_np = np.asarray(pos_mx)
    win_u16_np = np.asarray(win_u16_mx)
    gt_cnt_np = np.asarray(gt_cnt_mx)
    eq_cnt_np = np.asarray(eq_cnt_mx)
    eq_pos_np = np.asarray(eq_pos_mx)
    lvis_np = np.asarray(all_lvis)

    # Map positions -> global IDs and sort ALL rows at once by (score desc, global_id asc) in C.
    gid_mat = np.full((M, K), -1, dtype=np.int32)
    valid_mat = np.zeros((M, K), dtype=bool)
    for gi, (r0, r1) in enumerate(group_row_slices):
        col_ids = col_ids_by_row_group[gi]
        eff_g = np.minimum(np.minimum(lvis_np[r0:r1], W), int(col_ids.shape[0]))[:, None]
        pg = pos_np[r0:r1]
        vm = (pg >= 0) & (pg < eff_g)
        valid_mat[r0:r1] = vm
        gid_mat[r0:r1][vm] = col_ids[pg[vm]]

    key_mat = _bf16_desc_sort_key_u64(win_u16_np)
    key_mat = np.where(valid_mat, key_mat, np.uint64(0xFFFF))
    gid_u64 = np.where(valid_mat, gid_mat.astype(np.uint64), np.uint64(0xFFFFFFFF))
    packed = (key_mat << np.uint64(32)) | gid_u64
    packed.sort(axis=1)
    sorted_gids = (packed & np.uint64(0xFFFFFFFF)).astype(np.int32)
    sorted_gids = np.where(sorted_gids == -1, -1, sorted_gids)
    out_global[:] = sorted_gids

    # Patch only rows that actually have a boundary tie (gt_c + eq_c > K and eff > K).
    for gi, (r0, r1) in enumerate(group_row_slices):
        col_ids = col_ids_by_row_group[gi]
        n_cols = int(col_ids.shape[0])
        for r in range(r0, r1):
            eff = min(int(lvis_np[r]), W, n_cols)
            if eff <= K:
                continue
            gt_c = int(gt_cnt_np[r])
            eq_c = int(eq_cnt_np[r])
            if gt_c + eq_c <= K:
                continue
            if eq_c <= _DOSA_PP_TIE_MAX_EQ:
                # Because out_global[r] is already sorted (score desc, global_id asc),
                # the first gt_c entries are provably the exact strictly-greater winners!
                need_eq = K - gt_c
                if need_eq > 0:
                    ep = eq_pos_np[r, :eq_c]
                    eq_g = col_ids[ep].copy()
                    eq_g.sort()
                    out_global[r, gt_c:K] = eq_g[:need_eq]
            else:
                # Exact fallback for rare rows with > _DOSA_PP_TIE_MAX_EQ equal boundary scores.
                row_sc = np.asarray(all_sc[r, :eff].astype(mx.float32))
                g_all = col_ids[:eff]
                ord_all = np.lexsort((g_all, -row_sc))
                take = min(K, eff)
                out_global[r, :take] = g_all[ord_all[:take]]
                if take < K:
                    out_global[r, take:] = -1
    return out_global


def _exact_rerank_group_bf16(
    q_group: mx.array,
    w_group: mx.array,
    keys: mx.array,
    cand_ids: mx.array,
    vis_group: mx.array,
) -> mx.array:
    """Fast exact BF16 rerank for a 4-query group's shared union `U`.

    On Apple Silicon, BF16 MMA (`mx.einsum`) runs ~4x faster than scalar Metal
    dot products once `|U| >= 256`, while small candidate sets reuse the fused
    single-load Metal kernel (`shared_gather_rerank_bf16`).
    """
    n_u = int(cand_ids.shape[0])
    if n_u == 0:
        return mx.zeros((int(q_group.shape[0]), 0), dtype=mx.bfloat16)
    if n_u < 256:
        return shared_gather_rerank_bf16(q_group, w_group, keys, cand_ids, vis_group)
    k_u = keys[cand_ids]
    sc = index_head_sum(mx.einsum("lhd,td->lht", q_group, k_u), w_group)
    return sc


def update_adapt_mix(
    n_global_used: int,
    rescue_by_global_rate: float,
    rescue_by_local_rate: float,
    margin: float = DEFAULT_ADAPT_MIX_MARGIN,
) -> int:
    """Section 7 adaptive 2G/2L mix controller with hysteresis and `{1, 2, 3}` clamp."""
    cur = max(1, min(3, int(n_global_used)))
    m = max(0.0, float(margin))
    if float(rescue_by_local_rate) > float(rescue_by_global_rate) + m:
        return max(1, cur - 1)
    if float(rescue_by_global_rate) > float(rescue_by_local_rate) + m:
        return min(3, cur + 1)
    return cur


def _resolve_dosa_pp_runtime(
    cfg: DoSAPPConfig,
    n_keys: int,
    common_all: int,
    comp_state,
    layer_id: int,
) -> tuple[int, np.ndarray | None, bool, int]:
    """Resolve `(n_global_used, seed_ids_np, is_dynamic, seed_vote_queries)`."""
    if (
        cfg.adapt_mix
        and comp_state is not None
        and layer_id >= 0
        and hasattr(comp_state, "get_dosa_pp_n_global")
    ):
        n_global_used = max(1, min(3, int(comp_state.get_dosa_pp_n_global(layer_id, default=cfg.n_global))))
    else:
        n_global_used = max(0, min(DEFAULT_GROUP_SIZE, int(cfg.n_global)))

    seed_n = min(cfg.seed_s, n_keys, max(0, common_all))
    seed_ids_np: np.ndarray | None = None
    is_dynamic = False
    seed_vote_queries = 0
    if (
        cfg.dynamic_seed
        and comp_state is not None
        and layer_id >= 0
        and hasattr(comp_state, "get_dosa_pp_seed_votes")
    ):
        votes = comp_state.get_dosa_pp_seed_votes(layer_id, valid_len=None)
        if votes:
            for item in votes:
                if isinstance(item, dict):
                    seed_vote_queries += 1
                else:
                    arr = np.asarray(item)
                    seed_vote_queries += int(arr.shape[0]) if arr.ndim >= 2 else (1 if arr.size > 0 else 0)
            pooled = pool_seed_votes(votes, seed_n, common_all)
            if pooled.size > 0:
                seed_ids_np = pooled
                prefix = np.arange(min(seed_n, n_keys), dtype=np.int32)
                is_dynamic = not np.array_equal(pooled, prefix)
    return n_global_used, seed_ids_np, is_dynamic, seed_vote_queries


def _batched_fold_and_bitpack(
    q_bf: mx.array,
    w_bf: mx.array,
    k_bf: mx.array,
    host_vis: np.ndarray,
    cfg: DoSAPPConfig,
    *,
    seed_n: int,
    seed_score_len: int | None = None,
    seed_ids_np: np.ndarray | None = None,
    seed_score_ids_np: np.ndarray | None = None,
    clear_ids_np: np.ndarray | None = None,
    n_global_used: int | None = None,
):
    """Shared single-pass GPU query folding, quantile cutoffs, 1-dot BF16 MMA scan,
    and SIMD-ballot bitpacking used by both `dosa_pp_topk` and `dosa_pp_l20_dual_topk`.

    Supports both static prefix seeds (`seed_ids_np is None` or equal to `0..seed_n-1`)
    and Appendix A dynamic non-contiguous seeds (zero physical shuffle of `index_k`,
    bitmask-cleared so zero keys are duplicated), plus optional FP8 E4M3 direction
    emulation (`cfg.fp8_scan=True`) with `gamma` folded into `theta_r / gamma`.
    """
    R, _, D = q_bf.shape
    T = int(k_bf.shape[0])
    s_len = seed_n if seed_score_len is None else min(T, max(seed_n, int(seed_score_len)))
    common_all = min(T, int(host_vis.min()))
    eff_n_global = max(
        0, min(DEFAULT_GROUP_SIZE, cfg.n_global if n_global_used is None else int(n_global_used))
    )
    is_dynamic = (
        seed_ids_np is not None
        and seed_ids_np.size > 0
        and (
            seed_ids_np.shape[0] != seed_n
            or not np.array_equal(seed_ids_np, np.arange(seed_n, dtype=np.int32))
        )
    )
    scan_base = 0 if is_dynamic else seed_n
    scan_n = common_all - scan_base
    n_groups = (R + DEFAULT_GROUP_SIZE - 1) // DEFAULT_GROUP_SIZE

    pos_in_g = np.arange(R, dtype=np.int32) % DEFAULT_GROUP_SIZE
    global_idx_arr = np.flatnonzero(pos_in_g < eff_n_global).astype(np.int32)
    local_idx_arr = np.flatnonzero(pos_in_g >= eff_n_global).astype(np.int32)

    g_probes = global_probe_indices(T, common_all, ma=cfg.ma)
    segs, seg_probes = local_stratified_probes(
        common_all, n_segments=cfg.n_segments, probes_per_seg=cfg.ma, seed=cfg.probe_seed
    )
    row_recalls_np = np.ones((R,), dtype=np.float32)
    qg_all_bf = None
    ql_all_segs_bf: list[mx.array] = []
    fold_eval = []

    if global_idx_arr.size > 0:
        g_rows_mx = mx.array(global_idx_arr, dtype=mx.int32)
        kg_bf = k_bf[mx.array(g_probes, dtype=mx.int32)]
        qg_all_bf, rec_g = _fold_queries_mlx(q_bf[g_rows_mx], w_bf[g_rows_mx], kg_bf, rho=cfg.tail_rho)
        fold_eval.extend([qg_all_bf, rec_g])
    else:
        rec_g = None

    rec_l_parts = []
    if local_idx_arr.size > 0:
        l_rows_mx = mx.array(local_idx_arr, dtype=mx.int32)
        ql_src = q_bf[l_rows_mx]
        wl_src = w_bf[l_rows_mx]
        for b in range(cfg.n_segments):
            pb = seg_probes[b]
            if pb.size == 0:
                ql_all_segs_bf.append(mx.zeros((int(local_idx_arr.size), D), dtype=mx.bfloat16))
                continue
            kb_bf = k_bf[mx.array(pb, dtype=mx.int32)]
            qb_fold, rb = _fold_queries_mlx(ql_src, wl_src, kb_bf, rho=cfg.tail_rho)
            ql_all_segs_bf.append(qb_fold)
            rec_l_parts.append(rb)
            fold_eval.extend([qb_fold, rb])

    if cfg.hybrid and fold_eval:
        mx.eval(*fold_eval)
        if rec_g is not None:
            row_recalls_np[global_idx_arr] = np.asarray(rec_g)
        if rec_l_parts:
            row_recalls_np[local_idx_arr] = np.mean([np.asarray(x) for x in rec_l_parts], axis=0)
        rec_l_mean_mx = None
    elif rec_l_parts:
        rec_l_mean_mx = mx.mean(mx.stack(rec_l_parts, axis=0), axis=0)
    else:
        rec_l_mean_mx = None

    group_escalate = np.zeros((n_groups,), dtype=bool)
    probe_recalls = []
    if cfg.hybrid:
        for g in range(n_groups):
            g0 = g * DEFAULT_GROUP_SIZE
            g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
            min_rec = float(row_recalls_np[g0:g1].min())
            probe_recalls.append(min_rec)
            if min_rec < cfg.min_probe_recall:
                group_escalate[g] = True
        act_g_mask = np.array([not group_escalate[r // DEFAULT_GROUP_SIZE] for r in global_idx_arr], dtype=bool)
        act_l_mask = np.array([not group_escalate[r // DEFAULT_GROUP_SIZE] for r in local_idx_arr], dtype=bool)
        act_global_rows = global_idx_arr[act_g_mask]
        act_local_rows = local_idx_arr[act_l_mask]
        qg_act_bf = qg_all_bf[mx.array(np.flatnonzero(act_g_mask), dtype=mx.int32)] if act_global_rows.size > 0 else None
        ql_act_segs_bf = (
            [qs[mx.array(np.flatnonzero(act_l_mask), dtype=mx.int32)] for qs in ql_all_segs_bf]
            if act_local_rows.size > 0
            else []
        )
    else:
        act_global_rows = global_idx_arr
        act_local_rows = local_idx_arr
        qg_act_bf = qg_all_bf
        ql_act_segs_bf = ql_all_segs_bf

    mr_idx = scan_base + global_probe_indices(scan_n, scan_n, ma=cfg.mr)
    k_mr_bf = k_bf[mx.array(mr_idx, dtype=mx.int32)]
    th_g_mx = None
    qg_scan_bf = qg_act_bf
    if act_global_rows.size > 0:
        mr_sg = (qg_act_bf @ k_mr_bf.T).astype(mx.float32)
        th_g_mx = _order_stat_cutoffs_mlx(mr_sg, cfg.target_b, scan_n)
        if cfg.fp8_scan:
            qg_scan_bf, gamma_g = quantize_fp8_e4m3_mlx(qg_act_bf)
            th_g_mx = th_g_mx / gamma_g[:, 0]
    th_l_mx = None
    ql_scan_segs_bf = ql_act_segs_bf
    if act_local_rows.size > 0:
        mr_sl_parts = []
        for b, (lo, hi) in enumerate(segs):
            m_seg = (mr_idx >= lo) & (mr_idx < hi)
            if m_seg.any():
                kb_bf = k_mr_bf[mx.array(np.flatnonzero(m_seg), dtype=mx.int32)]
                mr_sl_parts.append((ql_act_segs_bf[b] @ kb_bf.T).astype(mx.float32))
        mr_sl = mr_sl_parts[0] if len(mr_sl_parts) == 1 else mx.concatenate(mr_sl_parts, axis=1)
        th_l_mx = _order_stat_cutoffs_mlx(mr_sl, cfg.target_b, scan_n)
        if cfg.fp8_scan:
            ql_cat = mx.concatenate(ql_act_segs_bf, axis=1)
            ql_cat_q, gamma_l = quantize_fp8_e4m3_mlx(ql_cat)
            ql_scan_segs_bf = [ql_cat_q[:, b * D : (b + 1) * D] for b in range(cfg.n_segments)]
            th_l_mx = th_l_mx / gamma_l[:, 0]

    total_words = (scan_n + 31) // 32
    chunk_sz = max(1024, (cfg.scan_chunk_keys // 32) * 32)
    g_bits_chunks = []
    l_bits_chunks = []
    if seed_score_ids_np is not None:
        k_seed_sc = k_bf[mx.array(seed_score_ids_np, dtype=mx.int32)]
    elif is_dynamic:
        k_seed_sc = k_bf[mx.array(seed_ids_np, dtype=mx.int32)]
    else:
        k_seed_sc = k_bf[:s_len]
    all_seed_sc = index_head_sum(mx.einsum("lhd,td->lht", q_bf, k_seed_sc), w_bf)

    for c0 in range(scan_base, common_all, chunk_sz):
        c1 = min(common_all, c0 + chunk_sz)
        kc = k_bf[c0:c1]
        if act_global_rows.size > 0:
            g_bits_chunks.append(_bitpack_chunk_bf16(qg_scan_bf @ kc.T, th_g_mx))
        if act_local_rows.size > 0:
            sl_parts = []
            for b, (lo, hi) in enumerate(segs):
                s0 = max(c0, lo)
                s1 = min(c1, hi)
                if s1 <= s0:
                    continue
                sl_parts.append(ql_scan_segs_bf[b] @ kc[s0 - c0 : s1 - c0].T)
            sl_bf = sl_parts[0] if len(sl_parts) == 1 else mx.concatenate(sl_parts, axis=1)
            l_bits_chunks.append(_bitpack_chunk_bf16(sl_bf, th_l_mx))

    g_bits_all = (g_bits_chunks[0] if len(g_bits_chunks) == 1 else mx.concatenate(g_bits_chunks, axis=1)) if g_bits_chunks else None
    l_bits_all = (l_bits_chunks[0] if len(l_bits_chunks) == 1 else mx.concatenate(l_bits_chunks, axis=1)) if l_bits_chunks else None

    to_eval_scan = [all_seed_sc]
    if g_bits_all is not None:
        to_eval_scan.append(g_bits_all)
    if l_bits_all is not None:
        to_eval_scan.append(l_bits_all)
    if not cfg.hybrid:
        if rec_g is not None:
            to_eval_scan.append(rec_g)
        if rec_l_mean_mx is not None:
            to_eval_scan.append(rec_l_mean_mx)
    mx.eval(*to_eval_scan)

    if not cfg.hybrid:
        if rec_g is not None:
            row_recalls_np[global_idx_arr] = np.asarray(rec_g)
        if rec_l_mean_mx is not None:
            row_recalls_np[local_idx_arr] = np.asarray(rec_l_mean_mx)
        for g in range(n_groups):
            g0 = g * DEFAULT_GROUP_SIZE
            g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
            probe_recalls.append(float(row_recalls_np[g0:g1].min()))

    row_words = np.zeros((R, total_words), dtype=np.uint32)
    if g_bits_all is not None:
        row_words[act_global_rows] = np.asarray(g_bits_all)[:, :total_words]
    if l_bits_all is not None:
        row_words[act_local_rows] = np.asarray(l_bits_all)[:, :total_words]

    # Dynamic seed: clear seed IDs (or aligned seed_tok_ids for L20) from scanned bitsets
    # via bitwise_and.at (handles shared uint32 words cleanly).
    clr_ids = clear_ids_np if clear_ids_np is not None else seed_ids_np
    if is_dynamic and clr_ids is not None and total_words > 0:
        _clear_ids_from_u32_bitset(row_words, clr_ids, common_all)

    per_row_props: dict[int, np.ndarray | None] = {}
    group_unions: list[np.ndarray] = []
    group_cands: list[np.ndarray] = []
    g_or_by_group: list[np.ndarray] = []
    l_or_by_group: list[np.ndarray] = []
    for g in range(n_groups):
        if group_escalate[g]:
            group_unions.append(np.empty(0, dtype=np.int32))
            group_cands.append(np.empty(0, dtype=np.int32))
            g_or_by_group.append(np.zeros((total_words,), dtype=np.uint32))
            l_or_by_group.append(np.zeros((total_words,), dtype=np.uint32))
            continue
        g0 = g * DEFAULT_GROUP_SIZE
        g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
        rows_g = row_words[g0:g1]
        counts = _popcount_u32_rows(rows_g)
        g_or_w = np.zeros((total_words,), dtype=np.uint32)
        l_or_w = np.zeros((total_words,), dtype=np.uint32)
        if np.any(counts > cfg.c_max):
            or_words = np.zeros((total_words,), dtype=np.uint32)
            for off in range(g1 - g0):
                r = g0 + off
                if counts[off] > cfg.c_max:
                    rel = _unpack_bits_u32(rows_g[off], scan_n)
                    rel = regular_interval_thin(rel, cfg.c_max)
                    w_r = _pack_ids_u32(rel, total_words)
                    per_row_props[r] = rel + scan_base
                else:
                    w_r = rows_g[off]
                    per_row_props[r] = None
                or_words |= w_r
                if off < eff_n_global:
                    g_or_w |= w_r
                else:
                    l_or_w |= w_r
        else:
            or_words = np.bitwise_or.reduce(rows_g, axis=0)
            for off in range(g1 - g0):
                per_row_props[g0 + off] = None
                if off < eff_n_global:
                    g_or_w |= rows_g[off]
                else:
                    l_or_w |= rows_g[off]
        g_or_by_group.append(g_or_w)
        l_or_by_group.append(l_or_w)
        union_ids = _unpack_bits_u32(or_words, scan_n) + scan_base
        group_unions.append(union_ids)
        max_vis_g = min(T, int(host_vis[g0:g1].max()))
        if max_vis_g > common_all:
            tail_ids = np.arange(common_all, max_vis_g, dtype=np.int32)
            cand_ids = np.concatenate([union_ids, tail_ids]) if union_ids.size > 0 else tail_ids
        else:
            cand_ids = union_ids
        group_cands.append(cand_ids)

    return (
        all_seed_sc,
        row_words,
        group_unions,
        group_cands,
        per_row_props,
        probe_recalls,
        group_escalate,
        common_all,
        scan_base,
        g_or_by_group,
        l_or_by_group,
    )


def _dosa_pp_topk_batched(
    q_bf: mx.array,
    w_bf: mx.array,
    k_bf: mx.array,
    vis32: mx.array,
    host_vis: np.ndarray,
    topk: int,
    cfg: DoSAPPConfig,
    exact_fallback: Callable[[mx.array, mx.array, mx.array, mx.array, int], mx.array] | None,
    select: Callable[[mx.array, mx.array, int], mx.array],
    profile: dict | None,
    *,
    comp_state=None,
    layer_id: int = -1,
    record_votes: bool = True,
) -> mx.array:
    """Single-pass GPU-native batched DoSA++ for Apple Silicon unified memory.

    Performs probe folding, quantile cutoff estimation, 1-dot BF16 MMA scan,
    and SIMD-ballot uint32 bitpacking entirely on GPU in one pass over `index_k`,
    then executes exact Eq. 10 thinning (only on overflowing rows) + bitwise-OR
    sharing, one batched seed `S` matmul, micro-batched BF16 MMA rerank of `U`,
    and one batched `radix_topk_sorted`.
    """
    R = int(q_bf.shape[0])
    T = int(k_bf.shape[0])
    seed_n = min(cfg.seed_s, T)
    common_all_pre = min(T, int(host_vis.min()))
    n_global_used, seed_ids_np, is_dynamic, seed_vote_queries = _resolve_dosa_pp_runtime(
        cfg, T, common_all_pre, comp_state, layer_id
    )
    active_seed_ids = seed_ids_np if is_dynamic and seed_ids_np is not None else np.arange(seed_n, dtype=np.int32)
    seed_mask = np.zeros((T,), dtype=bool)
    if active_seed_ids.size > 0:
        seed_mask[active_seed_ids] = True
    n_groups = (R + DEFAULT_GROUP_SIZE - 1) // DEFAULT_GROUP_SIZE

    (
        all_seed_sc,
        row_words,
        group_unions,
        group_cands,
        per_row_props,
        probe_recalls,
        group_escalate,
        common_all,
        scan_base,
        g_or_by_group,
        l_or_by_group,
    ) = _batched_fold_and_bitpack(
        q_bf,
        w_bf,
        k_bf,
        host_vis,
        cfg,
        seed_n=seed_n,
        seed_ids_np=seed_ids_np if is_dynamic else None,
        n_global_used=n_global_used,
    )

    # 5. Exact rerank of each group's shared union U in micro-batches (low peak memory + fast BF16 MMA!),
    #    then run ONE batched `radix_topk_sorted` across all non-escalated rows!
    non_esc_groups = [g for g in range(n_groups) if not group_escalate[g]]
    outs_by_group: dict[int, mx.array] = {}
    escalated = int(group_escalate.sum())
    rescue_sum = 0.0
    rescue_g_sum = 0.0
    rescue_l_sum = 0.0
    overlap_sum = 0.0
    rescue_cnt = 0
    union_sizes = [int(group_unions[g].shape[0]) for g in non_esc_groups]
    need_rescue_stats = (profile is not None) or cfg.adapt_mix

    if non_esc_groups:
        max_cand = max((int(group_cands[g].shape[0]) for g in non_esc_groups), default=0)
        cand_sc_map: dict[int, mx.array] = {}
        micro_b = 8
        for i0 in range(0, len(non_esc_groups), micro_b):
            chunk_g = non_esc_groups[i0 : i0 + micro_b]
            to_eval = []
            for g in chunk_g:
                c_np = group_cands[g]
                if c_np.size == 0:
                    continue
                g0 = g * DEFAULT_GROUP_SIZE
                g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
                sc_g = _exact_rerank_group_bf16(
                    q_bf[g0:g1], w_bf[g0:g1], k_bf, mx.array(c_np, dtype=mx.int32), vis32[g0:g1]
                )
                cand_sc_map[g] = sc_g
                to_eval.append(sc_g)
            if to_eval:
                mx.eval(*to_eval)

        n_seed_cols = int(active_seed_ids.shape[0])
        active_vis_list = []
        active_all_ids = []
        sc_rows_list = []
        group_row_slices: list[tuple[int, int]] = []
        neg_inf = mx.array(-float("inf"), dtype=mx.bfloat16)
        cursor = 0
        for g in non_esc_groups:
            g0 = g * DEFAULT_GROUP_SIZE
            g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
            G = g1 - g0
            c_np = group_cands[g]
            s_g = all_seed_sc[g0:g1]
            vis_np = host_vis[g0:g1]
            if c_np.size > 0:
                u_g = cand_sc_map[g]
                pad_n = max_cand - int(c_np.shape[0])
                if pad_n > 0:
                    u_g = mx.concatenate([u_g, mx.broadcast_to(neg_inf, (G, pad_n))], axis=1)
                row_sc = mx.concatenate([s_g, u_g], axis=1)
                full_ids = np.concatenate([active_seed_ids, c_np])
                # Both static and dynamic keep all seed IDs < common_all <= vis_np and c_np sorted ascending.
                lv = n_seed_cols + np.searchsorted(c_np, np.minimum(vis_np, T), side="left").astype(np.int32)
            else:
                row_sc = mx.concatenate([s_g, mx.broadcast_to(neg_inf, (G, max_cand))], axis=1) if max_cand > 0 else s_g
                full_ids = active_seed_ids
                lv = np.searchsorted(active_seed_ids, np.minimum(vis_np, T), side="left").astype(np.int32)
            sc_rows_list.append(row_sc)
            active_all_ids.append(full_ids)
            active_vis_list.append(lv)
            group_row_slices.append((cursor, cursor + G))
            cursor += G

        all_sc_batch = sc_rows_list[0] if len(sc_rows_list) == 1 else mx.concatenate(sc_rows_list, axis=0)
        all_lvis_batch = mx.array(np.concatenate(active_vis_list), dtype=mx.int32)
        if is_dynamic:
            # Skip per-group argsort+take; exact Metal tie-collect guarantees bit-exact (score desc, global_id asc).
            global_batch_np = _exact_topk_unsorted_global_ids(
                all_sc_batch, all_lvis_batch, active_all_ids, group_row_slices, topk, select
            )
        else:
            pos_batch_np = np.asarray(select(all_sc_batch, all_lvis_batch, topk))
            global_batch_np = np.full(pos_batch_np.shape, -1, dtype=np.int32)
            for gi, (r0, r1) in enumerate(group_row_slices):
                full_ids = active_all_ids[gi]
                pos_g = pos_batch_np[r0:r1]
                valid = pos_g >= 0
                global_batch_np[r0:r1][valid] = full_ids[pos_g[valid]]

        for gi, g in enumerate(non_esc_groups):
            g0 = g * DEFAULT_GROUP_SIZE
            g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
            G = g1 - g0
            r0, r1 = group_row_slices[gi]
            global_ids = global_batch_np[r0:r1]
            outs_by_group[g] = mx.array(global_ids, dtype=mx.int32)

            if need_rescue_stats:
                valid_m = global_ids >= 0
                denom_arr = np.maximum(1, valid_m.sum(axis=1))
                safe_g = np.where(valid_m, global_ids, 0)
                is_seed_m = valid_m & seed_mask[safe_g]
                overlap_sum += float((is_seed_m.sum(axis=1) / denom_arr).sum())
                cand_m = valid_m & (safe_g < common_all) & (~is_seed_m)
                g_or_w = g_or_by_group[g]
                l_or_w = l_or_by_group[g]
                for off in range(G):
                    r = g0 + off
                    denom = float(denom_arr[off])
                    cm = cand_m[off]
                    if np.any(cm):
                        cand_w = safe_g[off, cm]
                        prop_r = per_row_props[r]
                        if prop_r is not None:
                            resc_ids = cand_w[~np.isin(cand_w, prop_r, assume_unique=True)]
                        else:
                            rel_w = cand_w - scan_base
                            rw = row_words[r]
                            miss = ((rw[rel_w >> 5] >> (rel_w & 31).astype(np.uint32)) & np.uint32(1)) == 0
                            resc_ids = cand_w[miss]
                        rescued = int(resc_ids.size)
                        if rescued > 0:
                            rel_r = resc_ids - scan_base
                            in_g = ((g_or_w[rel_r >> 5] >> (rel_r & 31).astype(np.uint32)) & np.uint32(1)) != 0
                            in_l = ((l_or_w[rel_r >> 5] >> (rel_r & 31).astype(np.uint32)) & np.uint32(1)) != 0
                            rescued_g = int(np.sum(in_g & ~in_l))
                            rescued_l = int(np.sum(in_l & ~in_g))
                        else:
                            rescued_g = 0
                            rescued_l = 0
                    else:
                        rescued = 0
                        rescued_g = 0
                        rescued_l = 0
                    rescue_sum += rescued / denom
                    rescue_g_sum += rescued_g / denom
                    rescue_l_sum += rescued_l / denom
                    rescue_cnt += 1

    # 6. Run exact fallback only for escalated hybrid groups.
    for g in range(n_groups):
        if group_escalate[g]:
            g0 = g * DEFAULT_GROUP_SIZE
            g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
            qg, wg, vg = q_bf[g0:g1], w_bf[g0:g1], vis32[g0:g1]
            if exact_fallback is not None:
                outs_by_group[g] = exact_fallback(qg, wg, vg, k_bf, topk)
            else:
                sc = index_head_sum(mx.einsum("lhd,td->lht", qg, k_bf), wg)
                outs_by_group[g] = select(sc, vg, topk)

    outs = [outs_by_group[g] for g in range(n_groups)]
    res = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
    r_total = float(rescue_sum / max(1, rescue_cnt))
    r_global = float(rescue_g_sum / max(1, rescue_cnt))
    r_local = float(rescue_l_sum / max(1, rescue_cnt))
    seed_overlap = float(overlap_sum / max(1, rescue_cnt))
    n_global_next = (
        update_adapt_mix(n_global_used, r_global, r_local, margin=cfg.adapt_mix_margin)
        if cfg.adapt_mix
        else n_global_used
    )
    if comp_state is not None and layer_id >= 0:
        if cfg.adapt_mix and hasattr(comp_state, "set_dosa_pp_n_global"):
            comp_state.set_dosa_pp_n_global(layer_id, n_global_next)
        if cfg.dynamic_seed and record_votes and hasattr(comp_state, "append_dosa_pp_seed_votes"):
            comp_state.append_dosa_pp_seed_votes(
                layer_id,
                np.asarray(res),
                min(T, int(host_vis.max())),
                max_queries=cfg.seed_vote_window,
            )
    if profile is not None:
        profile.update({
            "path": "dosa_pp_hybrid" if cfg.hybrid else "dosa_pp",
            "engine": "gpu_batched_bitpack_mma",
            "approximate": True,
            "exact_guarantee": False,
            "groups": n_groups,
            "escalated_groups": escalated,
            "mean_union": float(np.mean(union_sizes)) if union_sizes else 0.0,
            "mean_probe_tail_recall": float(np.mean(probe_recalls)) if probe_recalls else 0.0,
            "neighbor_rescue_rate": r_total,
            "rescue_by_global_rate": r_global,
            "rescue_by_local_rate": r_local,
            "seed_mode": "dynamic" if is_dynamic else "static",
            "seed_vote_queries": seed_vote_queries,
            "seed_overlap_frac": seed_overlap,
            "n_global_used": n_global_used,
            "n_global_next": n_global_next,
            "fp8_scan_emul": bool(cfg.fp8_scan),
            "target_b": cfg.target_b,
            "c_max": cfg.c_max,
            "seed_s": cfg.seed_s,
        })
    return res


def _fold_and_scan_group(
    q_np: np.ndarray,
    w_np: np.ndarray,
    k_mx: mx.array,
    vis_np: np.ndarray,
    cfg: DoSAPPConfig,
    n_keys: int,
    *,
    seed_ids_np: np.ndarray | None = None,
    n_global_used: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray], float, dict]:
    """Fold queries (`n_global` global + rest local across `L` segments), run 1-dot scan
    in chunks, estimate 512-bin cutoffs, thin to `c_max`, and bitwise-OR share on `V`.

    Returns `(union_ids_int32, per_row_proposals, min_probe_recall, stats)`.
    """
    G = int(q_np.shape[0])
    seed_n = min(cfg.seed_s, n_keys)
    common_vis = int(vis_np.min()) if G > 0 else 0
    eff_n_global = max(
        0, min(DEFAULT_GROUP_SIZE, cfg.n_global if n_global_used is None else int(n_global_used))
    )
    is_dynamic = (
        seed_ids_np is not None
        and seed_ids_np.size > 0
        and (
            seed_ids_np.shape[0] != seed_n
            or not np.array_equal(seed_ids_np, np.arange(seed_n, dtype=np.int32))
        )
    )
    if (not is_dynamic and common_vis <= seed_n) or common_vis <= 0:
        return np.empty(0, dtype=np.int32), [np.empty(0, dtype=np.int32) for _ in range(G)], 1.0, {
            "fold_ms": 0.0, "scan_ms": 0.0, "n_union": 0, "private_extra": 0,
            "g_union_set": set(), "l_union_set": set(),
        }

    scan_base = 0 if is_dynamic else seed_n
    # Global probe indices (shared across global rows in the group).
    g_probes = global_probe_indices(n_keys, common_vis, ma=cfg.ma)
    # Local stratified probes on each local row's segment boundaries (use common_vis for aligned chunk scan,
    # then cover any private tail [common_vis, vis_r) explicitly!).
    segs, seg_probes = local_stratified_probes(
        common_vis, n_segments=cfg.n_segments, probes_per_seg=cfg.ma, seed=cfg.probe_seed
    )

    # Batch-gather unique calibration probe keys once.
    all_p_list = [g_probes] + [p for p in seg_probes if p.size > 0]
    uniq_p = np.unique(np.concatenate(all_p_list))
    k_probes_np = np.asarray(k_mx[mx.array(uniq_p, dtype=mx.int32)].astype(mx.float32))
    pos_to_row = {int(pid): i for i, pid in enumerate(uniq_p)}

    g_rows_idx = np.array([pos_to_row[int(pid)] for pid in g_probes], dtype=np.int32)
    kg_np = k_probes_np[g_rows_idx]
    seg_k_np = [
        k_probes_np[np.array([pos_to_row[int(pid)] for pid in p], dtype=np.int32)] if p.size > 0 else np.empty((0, q_np.shape[2]), dtype=np.float32)
        for p in seg_probes
    ]

    # Fold each query: first `eff_n_global` global, remainder local across `L` segments.
    D = q_np.shape[2]
    q_global = np.zeros((G, D), dtype=np.float32)
    q_local = np.zeros((G, cfg.n_segments, D), dtype=np.float32)
    is_local = np.zeros((G,), dtype=bool)
    min_recall = 1.0

    for r in range(G):
        if r < min(eff_n_global, G):
            qf, _, rec = fold_direction_numpy(q_np[r], w_np[r], kg_np, rho=cfg.tail_rho)
            q_global[r] = qf
            min_recall = min(min_recall, rec)
        else:
            is_local[r] = True
            recs = []
            for b in range(cfg.n_segments):
                qf, _, rec = fold_direction_numpy(q_np[r], w_np[r], seg_k_np[b], rho=cfg.tail_rho)
                q_local[r, b] = qf
                if seg_k_np[b].shape[0] > 0:
                    recs.append(rec)
            if recs:
                min_recall = min(min_recall, float(np.mean(recs)))

    # Hybrid early-out before full scan if calibration tail recall is low.
    if cfg.hybrid and min_recall < cfg.min_probe_recall:
        return np.empty(0, dtype=np.int32), [np.empty(0, dtype=np.int32) for _ in range(G)], min_recall, {
            "escalate": True, "n_union": 0, "private_extra": 0,
            "g_union_set": set(), "l_union_set": set(),
        }

    # Estimate cutoffs via 512-bin histogram over `mr` evenly spaced non-seed positions in [scan_base, common_vis).
    scan_n = common_vis - scan_base
    mr_idx = scan_base + global_probe_indices(scan_n, scan_n, ma=cfg.mr)
    k_mr_mx = k_mx[mx.array(mr_idx, dtype=mx.int32)]  # [mr, D]
    k_mr_f = k_mr_mx.astype(mx.float32)

    # Global proxy scores on mr samples.
    qg_mx = mx.array(q_global, dtype=mx.float32)  # [G, D]
    mr_scores_g = np.asarray(qg_mx @ k_mr_f.T)  # [G, mr]
    thetas = np.empty((G,), dtype=np.float32)
    q_global_scan = q_global.copy()
    q_local_scan = q_local.copy()
    for r in range(G):
        if not is_local[r]:
            th_r = estimate_histogram_cutoff(mr_scores_g[r], cfg.target_b, scan_n)
            if cfg.fp8_scan:
                qr, gamma_r = quantize_fp8_e4m3_np(q_global[r])
                q_global_scan[r] = qr
                th_r = float(th_r) / gamma_r
            thetas[r] = th_r
        else:
            sc_l = np.empty((mr_idx.shape[0],), dtype=np.float32)
            for b, (lo, hi) in enumerate(segs):
                m_seg = (mr_idx >= lo) & (mr_idx < hi)
                if m_seg.any():
                    kb = np.asarray(k_mr_f[mx.array(np.flatnonzero(m_seg), dtype=mx.int32)])
                    sc_l[m_seg] = kb @ q_local[r, b]
            th_r = estimate_histogram_cutoff(sc_l, cfg.target_b, scan_n)
            if cfg.fp8_scan:
                qr, gamma_r = quantize_fp8_e4m3_np(q_local[r].reshape(-1))
                q_local_scan[r] = qr.reshape(cfg.n_segments, D)
                th_r = float(th_r) / gamma_r
            thetas[r] = th_r

    # 1-dot-per-key chunked scan over [scan_base, common_vis): hardware MMA on M4, tiny memory!
    # Keep a compact bool mask `[G, scan_n]` -> OR across G yields the shared union U!
    local_rows = np.flatnonzero(is_local)
    global_rows = np.flatnonzero(~is_local)
    keep_chunks = []
    if global_rows.size > 0:
        qg_sub = mx.array(q_global_scan[global_rows], dtype=mx.bfloat16)
        th_g = mx.array(thetas[global_rows], dtype=mx.float32)[:, None]
    for c0 in range(scan_base, common_vis, cfg.scan_chunk_keys):
        c1 = min(common_vis, c0 + cfg.scan_chunk_keys)
        kc = k_mx[c0:c1]  # [cw, D] bf16
        cw = c1 - c0
        chunk_keep = np.zeros((G, cw), dtype=bool)
        if global_rows.size > 0:
            sg = (qg_sub @ kc.T).astype(mx.float32)
            chunk_keep[global_rows] = np.asarray(sg >= th_g)
        if local_rows.size > 0:
            for b, (lo, hi) in enumerate(segs):
                s0 = max(c0, lo)
                s1 = min(c1, hi)
                if s1 <= s0:
                    continue
                ql_b = mx.array(q_local_scan[local_rows, b], dtype=mx.bfloat16)
                th_l = mx.array(thetas[local_rows], dtype=mx.float32)[:, None]
                sl = (ql_b @ k_mx[s0:s1].T).astype(mx.float32)
                chunk_keep[local_rows, s0 - c0 : s1 - c0] = np.asarray(sl >= th_l)
        keep_chunks.append(chunk_keep)

    keep_all = np.concatenate(keep_chunks, axis=1) if len(keep_chunks) > 1 else keep_chunks[0]
    if is_dynamic and seed_ids_np is not None:
        valid_s = seed_ids_np[(seed_ids_np >= 0) & (seed_ids_np < common_vis)]
        if valid_s.size > 0:
            keep_all[:, valid_s] = False

    # Per-row regular-interval thinning cap (Eq. 10) BEFORE bitwise-OR sharing (Eq. 6)!
    per_row_props: list[np.ndarray] = []
    shared_bits = np.zeros((scan_n,), dtype=bool)
    g_bits = np.zeros((scan_n,), dtype=bool)
    l_bits = np.zeros((scan_n,), dtype=bool)
    for r in range(G):
        rel = np.flatnonzero(keep_all[r])
        if rel.shape[0] > cfg.c_max:
            rel = regular_interval_thin(rel, cfg.c_max)
        shared_bits[rel] = True
        if is_local[r]:
            l_bits[rel] = True
        else:
            g_bits[rel] = True
        per_row_props.append((rel + scan_base).astype(np.int32))
    union_ids = (np.flatnonzero(shared_bits) + scan_base).astype(np.int32)
    g_union_set = set(int(x) for x in (np.flatnonzero(g_bits) + scan_base).tolist())
    l_union_set = set(int(x) for x in (np.flatnonzero(l_bits) + scan_base).tolist())
    return union_ids, per_row_props, min_recall, {
        "escalate": False,
        "n_union": int(union_ids.shape[0]),
        "mean_proposed": float(np.mean([p.shape[0] for p in per_row_props])),
        "union_frac": float(union_ids.shape[0]) / float(max(1, scan_n)),
        "private_extra": int(max(0, int(vis_np.max()) - common_vis)),
        "g_union_set": g_union_set,
        "l_union_set": l_union_set,
    }


def dosa_pp_topk(
    q: mx.array,
    w: mx.array,
    visible: mx.array,
    index_k: mx.array,
    topk: int,
    *,
    comp_state=None,
    layer_id: int = -1,
    cfg: DoSAPPConfig | None = None,
    exact_fallback: Callable[[mx.array, mx.array, mx.array, mx.array, int], mx.array] | None = None,
    radix_fn: Callable[[mx.array, mx.array, int], mx.array] | None = None,
    profile: dict | None = None,
    record_votes: bool = True,
) -> mx.array:
    """Run DoSA++ (Algorithm 1) in groups of 4 adjacent queries.

    Returns int32 Top-K indices `[R, topk]` with exact repo tie-breaking inside
    `S U C_r`. Always records `approximate=True` and `exact_guarantee=False`.
    """
    from .flash_indexer_mlx import radix_topk_sorted as _radix

    cfg = cfg or DoSAPPConfig.from_env(topk=topk)
    select = radix_fn or _radix
    R = int(q.shape[0])
    T = int(index_k.shape[0])
    if R == 0:
        return mx.zeros((0, topk), dtype=mx.int32)

    q_bf = q.astype(mx.bfloat16)
    w_bf = w.astype(mx.bfloat16)
    k_bf = index_k.astype(mx.bfloat16)
    vis32 = visible.astype(mx.int32)
    host_vis = np.asarray(vis32)
    # Small prefixes fit completely inside the seed set S (exact zero-miss fallback!).
    if T <= cfg.seed_s:
        if exact_fallback is not None:
            return exact_fallback(q_bf, w_bf, vis32, k_bf, topk)
        sc = index_head_sum(mx.einsum("lhd,td->lht", q_bf, k_bf), w_bf)
        return select(sc, vis32, topk)

    # Fast single-pass batched GPU scan for contiguous prefill / decode visibility spreads
    # (skips host q/w float32 conversion completely!).
    min_all_vis = min(T, int(host_vis.min()))
    max_all_vis = min(T, int(host_vis.max()))
    if min_all_vis > cfg.seed_s and (max_all_vis - min_all_vis) <= max(2048, cfg.seed_s // 2) and R >= DEFAULT_GROUP_SIZE:
        return _dosa_pp_topk_batched(
            q_bf,
            w_bf,
            k_bf,
            vis32,
            host_vis,
            topk,
            cfg,
            exact_fallback,
            select,
            profile,
            comp_state=comp_state,
            layer_id=layer_id,
            record_votes=record_votes,
        )

    q_np = np.asarray(q_bf.astype(mx.float32))
    w_np = np.asarray(w_bf.astype(mx.float32))

    # Pre-score the shared seed set S once across all rows (exact BF16).
    seed_n = min(cfg.seed_s, T)
    n_global_used, seed_ids_np, is_dynamic, seed_vote_queries = _resolve_dosa_pp_runtime(
        cfg, T, min_all_vis, comp_state, layer_id
    )
    active_seed_ids = seed_ids_np if is_dynamic and seed_ids_np is not None else np.arange(seed_n, dtype=np.int32)
    seed_id_set = set(int(x) for x in active_seed_ids.tolist())
    k_seed = k_bf[mx.array(active_seed_ids, dtype=mx.int32)] if is_dynamic else k_bf[:seed_n]
    outs = []
    n_groups = (R + DEFAULT_GROUP_SIZE - 1) // DEFAULT_GROUP_SIZE
    escalated = 0
    rescue_sum = 0.0
    rescue_g_sum = 0.0
    rescue_l_sum = 0.0
    overlap_sum = 0.0
    rescue_cnt = 0
    union_sizes = []
    probe_recalls = []

    for g0 in range(0, R, DEFAULT_GROUP_SIZE):
        g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
        G = g1 - g0
        qg = q_bf[g0:g1]
        wg = w_bf[g0:g1]
        vg = vis32[g0:g1]
        vis_np = host_vis[g0:g1]
        common_vis = int(vis_np.min())

        # If group is too small for sharing or hybrid escalates, run exact fallback for this group.
        union_ids_np, per_row_props, min_rec, gstats = _fold_and_scan_group(
            q_np[g0:g1],
            w_np[g0:g1],
            k_bf,
            vis_np,
            cfg,
            T,
            seed_ids_np=seed_ids_np if is_dynamic else None,
            n_global_used=n_global_used,
        )
        probe_recalls.append(min_rec)
        if gstats.get("escalate", False):
            escalated += 1
            if exact_fallback is not None:
                outs.append(exact_fallback(qg, wg, vg, k_bf, topk))
            else:
                sc = index_head_sum(mx.einsum("lhd,td->lht", qg, k_bf), wg)
                outs.append(select(sc, vg, topk))
            continue

        # Any private tail keys in [common_vis, vis_r) are always evaluated verbatim (causal safety!).
        max_vis_g = min(T, int(vis_np.max()))
        if max_vis_g > common_vis:
            tail_ids = np.arange(common_vis, max_vis_g, dtype=np.int32)
            cand_np = np.concatenate([union_ids_np, tail_ids]) if union_ids_np.size > 0 else tail_ids
        else:
            cand_np = union_ids_np

        # Exact multi-head score on seed S (always exact) and shared union U (1 gather per key!).
        seed_sc = index_head_sum(mx.einsum("lhd,td->lht", qg, k_seed), wg)
        if cand_np.size > 0:
            cand_mx = mx.array(cand_np, dtype=mx.int32)
            cand_sc = shared_gather_rerank_bf16(qg, wg, k_bf, cand_mx, vg)
            all_ids_np = np.concatenate([active_seed_ids, cand_np])
            all_sc = mx.concatenate([seed_sc, cand_sc], axis=1)
            if is_dynamic:
                order_ids = np.argsort(all_ids_np, kind="stable")
                all_ids_np = all_ids_np[order_ids]
                all_sc = mx.take(all_sc, mx.array(order_ids, dtype=mx.int32), axis=1)
        else:
            all_ids_np = active_seed_ids
            all_sc = seed_sc

        # Final Top-K over S U U using exact repo tie-breaking (smaller global ID wins!).
        # Since all_ids_np is strictly increasing, relative rank order == global ID order!
        local_vis = mx.array(
            np.searchsorted(all_ids_np, np.minimum(vis_np, T), side="left").astype(np.int32)
        )
        local_pos = select(all_sc, local_vis, topk)
        pos_np = np.asarray(local_pos)
        valid_pos = pos_np >= 0
        global_ids = np.full(pos_np.shape, -1, dtype=np.int32)
        global_ids[valid_pos] = all_ids_np[pos_np[valid_pos]]
        outs.append(mx.array(global_ids, dtype=mx.int32))

        # Section 7 diagnostic: neighbor-rescue rate + global-only vs local-only origin.
        g_set = gstats.get("g_union_set", set())
        l_set = gstats.get("l_union_set", set())
        for r in range(G):
            own_set = set(int(x) for x in per_row_props[r])
            winners = global_ids[r]
            denom = max(1, int((winners >= 0).sum()))
            ov = sum(1 for x in winners if x >= 0 and int(x) in seed_id_set)
            overlap_sum += ov / denom
            resc_ids = [
                int(x)
                for x in winners
                if x >= 0 and x < common_vis and int(x) not in seed_id_set and int(x) not in own_set
            ]
            rescued = len(resc_ids)
            rescued_g = sum(1 for x in resc_ids if x in g_set and x not in l_set)
            rescued_l = sum(1 for x in resc_ids if x in l_set and x not in g_set)
            rescue_sum += rescued / denom
            rescue_g_sum += rescued_g / denom
            rescue_l_sum += rescued_l / denom
            rescue_cnt += 1
        union_sizes.append(int(union_ids_np.shape[0]))

    res = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
    r_total = float(rescue_sum / max(1, rescue_cnt))
    r_global = float(rescue_g_sum / max(1, rescue_cnt))
    r_local = float(rescue_l_sum / max(1, rescue_cnt))
    seed_overlap = float(overlap_sum / max(1, rescue_cnt))
    n_global_next = (
        update_adapt_mix(n_global_used, r_global, r_local, margin=cfg.adapt_mix_margin)
        if cfg.adapt_mix
        else n_global_used
    )
    if comp_state is not None and layer_id >= 0:
        if cfg.adapt_mix and hasattr(comp_state, "set_dosa_pp_n_global"):
            comp_state.set_dosa_pp_n_global(layer_id, n_global_next)
        if cfg.dynamic_seed and record_votes and hasattr(comp_state, "append_dosa_pp_seed_votes"):
            comp_state.append_dosa_pp_seed_votes(
                layer_id,
                np.asarray(res),
                max_all_vis,
                max_queries=cfg.seed_vote_window,
            )
    if profile is not None:
        profile.update({
            "path": "dosa_pp_hybrid" if cfg.hybrid else "dosa_pp",
            "approximate": True,
            "exact_guarantee": False,
            "groups": n_groups,
            "escalated_groups": escalated,
            "mean_union": float(np.mean(union_sizes)) if union_sizes else 0.0,
            "mean_probe_tail_recall": float(np.mean(probe_recalls)) if probe_recalls else 0.0,
            "neighbor_rescue_rate": r_total,
            "rescue_by_global_rate": r_global,
            "rescue_by_local_rate": r_local,
            "seed_mode": "dynamic" if is_dynamic else "static",
            "seed_vote_queries": seed_vote_queries,
            "seed_overlap_frac": seed_overlap,
            "n_global_used": n_global_used,
            "n_global_next": n_global_next,
            "fp8_scan_emul": bool(cfg.fp8_scan),
            "target_b": cfg.target_b,
            "c_max": cfg.c_max,
            "seed_s": cfg.seed_s,
        })
    return res


def dosa_pp_decode_step(
    q_cur: mx.array,
    w_cur: mx.array,
    vis_cur: int,
    index_k: mx.array,
    topk: int,
    *,
    comp_state=None,
    layer_id: int = -1,
    cfg: DoSAPPConfig | None = None,
    radix_fn: Callable[[mx.array, mx.array, int], mx.array] | None = None,
    profile: dict | None = None,
) -> mx.array:
    """Causal decode DoSA++ (Appendix A): shares proposals across the current query
    and up to 3 previous decode tokens cached inside `comp_state.dosa_pp_hist`."""
    eff_cfg = cfg or DoSAPPConfig.from_env(topk=topk)
    hist = []
    if comp_state is not None and hasattr(comp_state, "get_dosa_pp_history"):
        hist = comp_state.get_dosa_pp_history(layer_id, max_len=3)
    if hist:
        qs = [hq for hq, _, _ in hist] + [q_cur]
        ws = [hw for _, hw, _ in hist] + [w_cur]
        vs = [int(hv) for _, _, hv in hist] + [int(vis_cur)]
        q_grp = mx.concatenate(qs, axis=0)
        w_grp = mx.concatenate(ws, axis=0)
        v_grp = mx.array(vs, dtype=mx.int32)
        out_grp = dosa_pp_topk(
            q_grp, w_grp, v_grp, index_k, topk,
            comp_state=comp_state, layer_id=layer_id,
            cfg=eff_cfg, radix_fn=radix_fn, profile=profile,
            record_votes=False,
        )
        out = out_grp[-1:]
    else:
        out = dosa_pp_topk(
            q_cur, w_cur, mx.array([int(vis_cur)], dtype=mx.int32), index_k, topk,
            comp_state=comp_state, layer_id=layer_id,
            cfg=eff_cfg, radix_fn=radix_fn, profile=profile,
            record_votes=False,
        )
    if comp_state is not None:
        if hasattr(comp_state, "append_dosa_pp_history"):
            comp_state.append_dosa_pp_history(layer_id, q_cur, w_cur, int(vis_cur), max_len=3)
        if eff_cfg.dynamic_seed and layer_id >= 0 and hasattr(comp_state, "append_dosa_pp_seed_votes"):
            comp_state.append_dosa_pp_seed_votes(
                layer_id, np.asarray(out), int(vis_cur), max_queries=eff_cfg.seed_vote_window
            )
    return out


def _dosa_pp_l20_dual_topk_batched(
    q_bf: mx.array,
    w_bf: mx.array,
    k_bf: mx.array,
    vis32: mx.array,
    host_vis: np.ndarray,
    topk: int,
    cand_topk_blocks: int,
    block_size: int,
    cfg: DoSAPPConfig,
    select: Callable[[mx.array, mx.array, int], mx.array],
    profile: dict | None,
    *,
    comp_state=None,
    layer_id: int = -1,
) -> tuple[mx.array, mx.array]:
    """Single-pass GPU-batched L20 dual-output DoSA++ (token Top-K + independent 8-key block-max Top-K).

    Reuses `_batched_fold_and_bitpack`, micro-batched BF16 MMA rerank, GPU block-max pooling,
    and one batched `radix_topk_sorted` per output while forcing each row's global `last_blk`
    active via `+inf` on GPU.
    """
    R = int(q_bf.shape[0])
    T = int(k_bf.shape[0])
    nb_total = (T + block_size - 1) // block_size
    max_blk_k = min(cand_topk_blocks, nb_total)
    seed_n = min(cfg.seed_s, T)
    common_all_pre = min(T, int(host_vis.min()))
    n_global_used, seed_ids_np, is_dynamic, seed_vote_queries = _resolve_dosa_pp_runtime(
        cfg, T, common_all_pre, comp_state, layer_id
    )
    offsets_blk = np.arange(block_size, dtype=np.int32)[None, :]
    if is_dynamic and seed_ids_np is not None:
        seed_blks = _dedup_sorted_i32((seed_ids_np // block_size).astype(np.int32))
        seed_blks = seed_blks[(seed_blks >= 0) & (seed_blks < nb_total)]
        seed_tok_ids = (seed_blks[:, None] * block_size + offsets_blk).reshape(-1)
        seed_tok_ids = seed_tok_ids[seed_tok_ids < T].astype(np.int32)
        seed_nb = int(seed_blks.shape[0])
        seed_end = int(seed_tok_ids.shape[0])
        seed_blk_mask = np.zeros((nb_total,), dtype=bool)
        if seed_blks.size > 0:
            seed_blk_mask[seed_blks] = True
        true_seed_ids = seed_ids_np
    else:
        seed_nb = (seed_n + block_size - 1) // block_size
        seed_end = min(T, seed_nb * block_size)
        seed_blks = np.arange(seed_nb, dtype=np.int32)
        seed_tok_ids = np.arange(seed_end, dtype=np.int32)
        seed_blk_mask = None
        true_seed_ids = np.arange(seed_n, dtype=np.int32)
    true_seed_mask = np.zeros((T,), dtype=bool)
    if true_seed_ids.size > 0:
        true_seed_mask[true_seed_ids] = True
    seed_blk_tok_mask = np.zeros((T,), dtype=bool)
    if seed_tok_ids.size > 0:
        seed_blk_tok_mask[seed_tok_ids] = True
    n_groups = (R + DEFAULT_GROUP_SIZE - 1) // DEFAULT_GROUP_SIZE
    neg_inf = mx.array(-float("inf"), dtype=mx.bfloat16)
    pos_inf = mx.array(float("inf"), dtype=mx.bfloat16)

    # Always run non-hybrid inside L20 dual-output batched scan (caller can gate externally).
    scan_cfg = DoSAPPConfig(
        enabled=cfg.enabled,
        hybrid=False,
        target_b=cfg.target_b,
        c_max=cfg.c_max,
        seed_s=cfg.seed_s,
        n_global=n_global_used,
        n_segments=cfg.n_segments,
        ma=cfg.ma,
        mr=cfg.mr,
        tail_rho=cfg.tail_rho,
        min_probe_recall=cfg.min_probe_recall,
        scan_chunk_keys=cfg.scan_chunk_keys,
        probe_seed=cfg.probe_seed,
        l20_block_target=cfg.l20_block_target,
        dynamic_seed=cfg.dynamic_seed,
        seed_vote_window=cfg.seed_vote_window,
        adapt_mix=cfg.adapt_mix,
        adapt_mix_margin=cfg.adapt_mix_margin,
        fp8_scan=cfg.fp8_scan,
    )
    (
        all_seed_sc,
        _row_words,
        _group_unions,
        group_cands,
        _per_row_props,
        probe_recalls,
        _group_escalate,
        _common_all,
        _scan_base,
        _g_or_by_group,
        _l_or_by_group,
    ) = _batched_fold_and_bitpack(
        q_bf,
        w_bf,
        k_bf,
        host_vis,
        scan_cfg,
        seed_n=seed_n,
        seed_score_len=seed_end if not is_dynamic else None,
        seed_ids_np=seed_ids_np if is_dynamic else None,
        seed_score_ids_np=seed_tok_ids if is_dynamic else None,
        clear_ids_np=seed_tok_ids if is_dynamic else None,
        n_global_used=n_global_used,
    )

    # Mask any future tokens in a partial last visible block before GPU block-max pooling.
    if seed_end > 0:
        seed_tok_mx = mx.array(seed_tok_ids, dtype=mx.int32)[None, :]
        all_seed_sc_vis = mx.where(seed_tok_mx < vis32[:, None], all_seed_sc, neg_inf)
    else:
        all_seed_sc_vis = all_seed_sc
    seed_pad_len = seed_nb * block_size
    if seed_end < seed_pad_len:
        seed_padded = mx.concatenate(
            [all_seed_sc_vis, mx.broadcast_to(neg_inf, (R, seed_pad_len - seed_end))], axis=1
        )
    else:
        seed_padded = all_seed_sc_vis
    all_seed_blk_sc = mx.max(seed_padded.reshape(R, seed_nb, block_size), axis=2) if seed_nb > 0 else mx.zeros((R, 0), dtype=mx.bfloat16)

    # Build unique aligned non-seed blocks per 4-query group (forcing every row's last_blk active!).
    group_prop_blks: list[np.ndarray] = []
    group_tok_ids: list[np.ndarray] = []
    for g in range(n_groups):
        g0 = g * DEFAULT_GROUP_SIZE
        g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
        vis_np = host_vis[g0:g1]
        cand_np = group_cands[g]
        u_blks = np.empty(0, dtype=np.int32)
        if cand_np.size > 0:
            # group_cands[g] is already sorted ascending, so linear adjacent dedup replaces np.unique!
            pblks = _dedup_sorted_i32((cand_np // block_size).astype(np.int32))
            pblks = pblks[(pblks >= 0) & (pblks < nb_total)]
            if seed_blk_mask is not None:
                pblks = pblks[~seed_blk_mask[pblks]]
            else:
                pblks = pblks[pblks >= seed_nb]
            u_blks = pblks
        last_blks_g = (np.maximum(1, vis_np) - 1) // block_size
        last_blks_g = last_blks_g[(last_blks_g >= 0) & (last_blks_g < nb_total)]
        if seed_blk_mask is not None:
            last_non_seed = last_blks_g[~seed_blk_mask[last_blks_g]]
        else:
            last_non_seed = last_blks_g[last_blks_g >= seed_nb]
        if last_non_seed.size > 0:
            extra = [int(b) for b in last_non_seed if int(b) not in set(u_blks.tolist())] if u_blks.size <= 16 else (
                last_non_seed[
                    (np.searchsorted(u_blks, last_non_seed) >= u_blks.size)
                    | (u_blks[np.minimum(np.searchsorted(u_blks, last_non_seed), max(0, u_blks.size - 1))] != last_non_seed)
                ]
            )
            if len(extra) > 0:
                extra_arr = np.unique(np.asarray(extra, dtype=np.int32))
                u_blks = np.sort(np.concatenate([u_blks, extra_arr])) if u_blks.size > 0 else extra_arr
        if u_blks.size > 0:
            toks = (u_blks[:, None] * block_size + offsets_blk).reshape(-1)
            toks = toks[toks < T].astype(np.int32)
        else:
            toks = np.empty(0, dtype=np.int32)
        group_prop_blks.append(u_blks)
        group_tok_ids.append(toks)

    # Micro-batched BF16 MMA reranking of non-seed aligned token blocks.
    cand_sc_map: dict[int, mx.array] = {}
    cand_blk_sc_map: dict[int, mx.array] = {}
    micro_b = 8
    for i0 in range(0, n_groups, micro_b):
        to_eval = []
        for g in range(i0, min(n_groups, i0 + micro_b)):
            toks = group_tok_ids[g]
            if toks.size == 0:
                continue
            g0 = g * DEFAULT_GROUP_SIZE
            g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
            G = g1 - g0
            sc_g = _exact_rerank_group_bf16(
                q_bf[g0:g1], w_bf[g0:g1], k_bf, mx.array(toks, dtype=mx.int32), vis32[g0:g1]
            )
            n_cb = int(group_prop_blks[g].shape[0])
            pad_len = n_cb * block_size
            if toks.size < pad_len:
                sc_pad = mx.concatenate([sc_g, mx.broadcast_to(neg_inf, (G, pad_len - int(toks.size)))], axis=1)
            else:
                sc_pad = sc_g
            blk_sc_g = mx.max(sc_pad.reshape(G, n_cb, block_size), axis=2)
            cand_sc_map[g] = sc_g
            cand_blk_sc_map[g] = blk_sc_g
            to_eval.extend([sc_g, blk_sc_g])
        if to_eval:
            mx.eval(*to_eval)

    # Assemble padded token & block score matrices for ONE batched radix_topk_sorted each.
    max_tok_cand = max((int(t.shape[0]) for t in group_tok_ids), default=0)
    max_blk_cand = max((int(b.shape[0]) for b in group_prop_blks), default=0)

    tok_rows_list = []
    blk_rows_list = []
    tok_vis_list = []
    blk_vis_list = []
    full_tok_ids_by_g: list[np.ndarray] = []
    full_blk_ids_by_g: list[np.ndarray] = []
    group_row_slices: list[tuple[int, int]] = []

    for g in range(n_groups):
        g0 = g * DEFAULT_GROUP_SIZE
        g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
        G = g1 - g0
        vis_np = host_vis[g0:g1]
        last_blks_g = (np.maximum(1, vis_np) - 1) // block_size
        toks = group_tok_ids[g]
        blks = group_prop_blks[g]

        s_tok = all_seed_sc_vis[g0:g1]
        s_blk = all_seed_blk_sc[g0:g1]

        if toks.size > 0:
            u_tok = cand_sc_map[g]
            pad_t = max_tok_cand - int(toks.size)
            if pad_t > 0:
                u_tok = mx.concatenate([u_tok, mx.broadcast_to(neg_inf, (G, pad_t))], axis=1)
            tok_row = mx.concatenate([s_tok, u_tok], axis=1)
            full_toks = np.concatenate([seed_tok_ids, toks])
            tv = seed_end + np.searchsorted(toks, np.minimum(vis_np, T), side="left").astype(np.int32)
        else:
            tok_row = mx.concatenate([s_tok, mx.broadcast_to(neg_inf, (G, max_tok_cand))], axis=1) if max_tok_cand > 0 else s_tok
            full_toks = seed_tok_ids
            tv = np.searchsorted(seed_tok_ids, np.minimum(vis_np, T), side="left").astype(np.int32)

        if blks.size > 0:
            u_blk = cand_blk_sc_map[g]
            pad_b = max_blk_cand - int(blks.size)
            if pad_b > 0:
                u_blk = mx.concatenate([u_blk, mx.broadcast_to(neg_inf, (G, pad_b))], axis=1)
            blk_row = mx.concatenate([s_blk, u_blk], axis=1)
            full_blks = np.concatenate([seed_blks, blks])
            bv = seed_nb + np.searchsorted(blks, last_blks_g + 1, side="left").astype(np.int32)
        else:
            blk_row = mx.concatenate([s_blk, mx.broadcast_to(neg_inf, (G, max_blk_cand))], axis=1) if max_blk_cand > 0 else s_blk
            full_blks = seed_blks
            bv = np.searchsorted(seed_blks, last_blks_g + 1, side="left").astype(np.int32)

        # Force each row's global last visible block to +inf on GPU (before batched radix).
        full_blks_pad_len = seed_nb + max_blk_cand
        if full_blks.size < full_blks_pad_len:
            b_idx_pad = np.concatenate([full_blks, np.full((full_blks_pad_len - full_blks.size,), -1, dtype=np.int32)])
        else:
            b_idx_pad = full_blks
        b_idx_mx = mx.array(b_idx_pad, dtype=mx.int32)[None, :]
        lb_mx = mx.array(last_blks_g, dtype=mx.int32)[:, None]
        blk_row = mx.where(b_idx_mx == lb_mx, pos_inf, blk_row)

        tok_rows_list.append(tok_row)
        blk_rows_list.append(blk_row)
        full_tok_ids_by_g.append(full_toks)
        full_blk_ids_by_g.append(full_blks)
        tok_vis_list.append(tv)
        blk_vis_list.append(bv)
        group_row_slices.append((g0, g1))

    all_tok_sc = tok_rows_list[0] if len(tok_rows_list) == 1 else mx.concatenate(tok_rows_list, axis=0)
    all_blk_sc = blk_rows_list[0] if len(blk_rows_list) == 1 else mx.concatenate(blk_rows_list, axis=0)
    all_tok_vis = mx.array(np.concatenate(tok_vis_list), dtype=mx.int32)
    all_blk_vis = mx.array(np.concatenate(blk_vis_list), dtype=mx.int32)

    if is_dynamic:
        tok_global = _exact_topk_unsorted_global_ids(
            all_tok_sc, all_tok_vis, full_tok_ids_by_g, group_row_slices, topk, select
        )
        blk_sel = _exact_topk_unsorted_global_ids(
            all_blk_sc, all_blk_vis, full_blk_ids_by_g, group_row_slices, max_blk_k, select
        )
        blk_global = np.full((R, cand_topk_blocks), -1, dtype=np.int32)
        blk_global[:, :max_blk_k] = blk_sel
    else:
        tok_pos_np = np.asarray(select(all_tok_sc, all_tok_vis, topk))
        blk_pos_np = np.asarray(select(all_blk_sc, all_blk_vis, max_blk_k))
        tok_global = np.full((R, topk), -1, dtype=np.int32)
        blk_global = np.full((R, cand_topk_blocks), -1, dtype=np.int32)
        for g in range(n_groups):
            g0, g1 = group_row_slices[g]
            ft = full_tok_ids_by_g[g]
            fb = full_blk_ids_by_g[g]
            tp = tok_pos_np[g0:g1]
            ok_t = tp >= 0
            tok_global[g0:g1][ok_t] = ft[tp[ok_t]]
            bp = blk_pos_np[g0:g1]
            ok_b = bp >= 0
            blk_global[g0:g1, :max_blk_k][ok_b] = fb[bp[ok_b]]

    valid_tok_m = tok_global >= 0
    denom_tok = np.maximum(1, valid_tok_m.sum(axis=1))
    safe_tok = np.where(valid_tok_m, tok_global, 0)
    seed_overlap = float(((valid_tok_m & true_seed_mask[safe_tok]).sum(axis=1) / denom_tok).mean())
    seed_blk_overlap = float(((valid_tok_m & seed_blk_tok_mask[safe_tok]).sum(axis=1) / denom_tok).mean())

    if comp_state is not None and layer_id >= 0 and cfg.dynamic_seed and hasattr(comp_state, "append_dosa_pp_seed_votes"):
        comp_state.append_dosa_pp_seed_votes(
            layer_id, tok_global, min(T, int(host_vis.max())), max_queries=cfg.seed_vote_window
        )

    if profile is not None:
        profile.update({
            "path": "dosa_pp_l20_dual",
            "engine": "gpu_batched_bitpack_mma",
            "approximate": True,
            "exact_guarantee": False,
            "groups": n_groups,
            "mean_union_blocks": float(np.mean([int(b.shape[0]) for b in group_prop_blks])) if group_prop_blks else 0.0,
            "mean_probe_tail_recall": float(np.mean(probe_recalls)) if probe_recalls else 0.0,
            "seed_mode": "dynamic" if is_dynamic else "static",
            "seed_vote_queries": seed_vote_queries,
            "seed_overlap_frac": seed_overlap,
            "seed_block_overlap_frac": seed_blk_overlap,
            "n_global_used": n_global_used,
            "fp8_scan_emul": bool(cfg.fp8_scan),
            "target_b": cfg.target_b,
            "c_max": cfg.c_max,
            "seed_s": cfg.seed_s,
        })
    return mx.array(tok_global, dtype=mx.int32), mx.array(blk_global, dtype=mx.int32)


def dosa_pp_l20_dual_topk(
    q: mx.array,
    w: mx.array,
    visible: mx.array,
    index_k: mx.array,
    topk: int = 512,
    cand_topk_blocks: int = 2048,
    block_size: int = 8,
    *,
    comp_state=None,
    layer_id: int = -1,
    cfg: DoSAPPConfig | None = None,
    radix_fn: Callable[[mx.array, mx.array, int], mx.array] | None = None,
    profile: dict | None = None,
) -> tuple[mx.array, mx.array]:
    """Creative L20 adaptation: 1-scan folded 8-key block-max proposal pooling.

    Returns `(token_topk [R, topk], cand_blocks [R, cand_topk_blocks])`, computing
    token winners and block-max winners independently while preserving the global
    `last_blk` force-active invariant for DeepSeek-V4.1 Layers 24/28/32/36.
    """
    from .flash_indexer_mlx import radix_topk_sorted as _radix

    cfg = cfg or DoSAPPConfig.from_env(topk=topk)
    select = radix_fn or _radix
    R = int(q.shape[0])
    T = int(index_k.shape[0])
    if R == 0:
        return mx.zeros((0, topk), dtype=mx.int32), mx.zeros((0, cand_topk_blocks), dtype=mx.int32)
    nb_total = (T + block_size - 1) // block_size
    k_bf = index_k.astype(mx.bfloat16)
    q_bf = q.astype(mx.bfloat16)
    w_bf = w.astype(mx.bfloat16)
    vis32 = visible.astype(mx.int32)
    host_vis = np.asarray(vis32)
    seed_n = min(cfg.seed_s, T)
    seed_end = min(T, ((seed_n + block_size - 1) // block_size) * block_size)
    min_all_vis = min(T, int(host_vis.min()))
    max_all_vis = min(T, int(host_vis.max()))

    # Fast single-pass GPU-batched path (same visibility/batch guards as dosa_pp_topk).
    if (
        T > seed_end
        and min_all_vis > seed_end
        and (max_all_vis - min_all_vis) <= max(2048, cfg.seed_s // 2)
        and R >= DEFAULT_GROUP_SIZE
    ):
        return _dosa_pp_l20_dual_topk_batched(
            q_bf,
            w_bf,
            k_bf,
            vis32,
            host_vis,
            topk,
            cand_topk_blocks,
            block_size,
            cfg,
            select,
            profile,
            comp_state=comp_state,
            layer_id=layer_id,
        )

    q_np = np.asarray(q_bf.astype(mx.float32))
    w_np = np.asarray(w_bf.astype(mx.float32))
    n_global_used, seed_ids_np, is_dynamic, seed_vote_queries = _resolve_dosa_pp_runtime(
        cfg, T, min_all_vis, comp_state, layer_id
    )
    if is_dynamic and seed_ids_np is not None:
        seed_blks = _dedup_sorted_i32((seed_ids_np // block_size).astype(np.int32))
        seed_blks = seed_blks[(seed_blks >= 0) & (seed_blks < nb_total)]
        true_seed_ids = seed_ids_np
    else:
        seed_blks = np.arange((seed_n + block_size - 1) // block_size, dtype=np.int32)
        true_seed_ids = np.arange(seed_n, dtype=np.int32)
    seed_tok_ids = (seed_blks[:, None] * block_size + np.arange(block_size, dtype=np.int32)[None, :]).reshape(-1)
    seed_tok_ids = seed_tok_ids[seed_tok_ids < T].astype(np.int32)
    true_seed_mask = np.zeros((T,), dtype=bool)
    if true_seed_ids.size > 0:
        true_seed_mask[true_seed_ids] = True
    seed_blk_tok_mask = np.zeros((T,), dtype=bool)
    if seed_tok_ids.size > 0:
        seed_blk_tok_mask[seed_tok_ids] = True

    # Fallback per-group loop for R < 4, T <= seed_end, or wildly heterogeneous visibility.
    tok_outs = []
    blk_outs = []
    max_blk_k = min(cand_topk_blocks, nb_total)
    for g0 in range(0, R, DEFAULT_GROUP_SIZE):
        g1 = min(R, g0 + DEFAULT_GROUP_SIZE)
        G = g1 - g0
        vis_np = host_vis[g0:g1]
        union_ids_np, _, _, _ = _fold_and_scan_group(
            q_np[g0:g1],
            w_np[g0:g1],
            k_bf,
            vis_np,
            cfg,
            T,
            seed_ids_np=seed_ids_np if is_dynamic else None,
            n_global_used=n_global_used,
        )
        prop_blks = (union_ids_np // block_size).astype(np.int32) if union_ids_np.size > 0 else np.empty(0, dtype=np.int32)
        last_blks = np.array([(max(1, int(v)) - 1) // block_size for v in vis_np], dtype=np.int32)
        cand_blks = np.unique(np.concatenate([seed_blks, prop_blks, last_blks]))
        tok_ids = (cand_blks[:, None] * block_size + np.arange(block_size, dtype=np.int32)[None, :]).reshape(-1)
        tok_ids = tok_ids[tok_ids < T]
        tok_sc = shared_gather_rerank_bf16(q_bf[g0:g1], w_bf[g0:g1], k_bf, mx.array(tok_ids, dtype=mx.int32), vis32[g0:g1])

        local_vis = mx.array(np.searchsorted(tok_ids, np.minimum(vis_np, T), side="left").astype(np.int32))
        lpos = select(tok_sc, local_vis, topk)
        lpos_np = np.asarray(lpos)
        g_tok = np.full(lpos_np.shape, -1, dtype=np.int32)
        ok = lpos_np >= 0
        g_tok[ok] = tok_ids[lpos_np[ok]]
        tok_outs.append(mx.array(g_tok, dtype=mx.int32))

        n_cb = int(cand_blks.shape[0])
        pad_len = n_cb * block_size
        tok_sc_np = np.asarray(tok_sc.astype(mx.float32))
        if tok_sc_np.shape[1] < pad_len:
            pad = np.full((G, pad_len - tok_sc_np.shape[1]), -np.inf, dtype=np.float32)
            tok_sc_np = np.concatenate([tok_sc_np, pad], axis=1)
        blk_max = tok_sc_np.reshape(G, n_cb, block_size).max(axis=2)
        for r in range(G):
            lb = (max(1, int(vis_np[r])) - 1) // block_size
            pos = int(np.searchsorted(cand_blks, lb))
            if pos < n_cb and cand_blks[pos] == lb:
                blk_max[r, pos] = np.inf
        blk_vis = mx.array(
            np.searchsorted(cand_blks, (np.maximum(1, vis_np) - 1) // block_size + 1, side="left").astype(np.int32)
        )
        bpos = select(mx.array(blk_max, dtype=mx.bfloat16), blk_vis, max_blk_k)
        bpos_np = np.asarray(bpos)
        g_blk = np.full((G, cand_topk_blocks), -1, dtype=np.int32)
        bok = bpos_np >= 0
        g_blk[:, :max_blk_k][bok] = cand_blks[bpos_np[bok]]
        blk_outs.append(mx.array(g_blk, dtype=mx.int32))

    tok_res = tok_outs[0] if len(tok_outs) == 1 else mx.concatenate(tok_outs, axis=0)
    blk_res = blk_outs[0] if len(blk_outs) == 1 else mx.concatenate(blk_outs, axis=0)
    tok_res_np = np.asarray(tok_res)
    valid_tok_m = tok_res_np >= 0
    denom_tok = np.maximum(1, valid_tok_m.sum(axis=1))
    safe_tok = np.where(valid_tok_m, tok_res_np, 0)
    seed_overlap = float(((valid_tok_m & true_seed_mask[safe_tok]).sum(axis=1) / denom_tok).mean())
    seed_blk_overlap = float(((valid_tok_m & seed_blk_tok_mask[safe_tok]).sum(axis=1) / denom_tok).mean())
    if comp_state is not None and layer_id >= 0 and cfg.dynamic_seed and hasattr(comp_state, "append_dosa_pp_seed_votes"):
        comp_state.append_dosa_pp_seed_votes(
            layer_id, tok_res_np, max_all_vis, max_queries=cfg.seed_vote_window
        )
    if profile is not None:
        profile.update({
            "path": "dosa_pp_l20_dual",
            "engine": "group_loop_fallback",
            "approximate": True,
            "exact_guarantee": False,
            "seed_mode": "dynamic" if is_dynamic else "static",
            "seed_vote_queries": seed_vote_queries,
            "seed_overlap_frac": seed_overlap,
            "seed_block_overlap_frac": seed_blk_overlap,
            "n_global_used": n_global_used,
            "fp8_scan_emul": bool(cfg.fp8_scan),
        })
    return tok_res, blk_res
