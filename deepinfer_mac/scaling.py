"""Coupled passive-thermal and storage scaling model, minimax stage partitioner, and
expert-affinity wave scheduler for SSD-streamed MoE inference across fanless laptops.

In a wave-circulating layer pipeline of N machines, stage s owns contiguous layers [lo_s, hi_s)
and processes N waves of B rows. Unlike active-cooled accelerators with fixed throughput, a
fanless laptop has a passive chassis thermal budget P_therm: when GPU compute occupies duty cycle
u_s = T_cmp,s / T_cycle of the pipeline period T_cycle, DVFS throttles active frequency f_s along
P_act(f) = P_peak * (f / f_0)^alpha so that u_s * P_act(f_s) <= P_therm. Substituting
f_0 / f_s = T_cmp,s / tau_0,s yields the closed-form thermally coupled compute time

    T_cmp,s(a, b | T) = max(tau_0,s, tau_0,s^(alpha / (alpha - 1)) * (P_peak / (P_therm * T))^(1 / (alpha - 1)))

which grows superlinearly in assigned work tau_0,s whenever idle and SSD-wait slack vanish.
Because T_s(a, b | T) = t_fix,s + T_cmp,s(a, b | T) + tau_io,s(a, b) is non-increasing in T, the
globally coupled minimax problem min_Pi T(Pi) decouples exactly into a bottleneck-path dynamic
program over each slice's self-consistent root T_s*(a, b) = {T : T_s(a, b | T) = T}, solved
optimally in O(N * L^2) time (plan_thermal_io_stages).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np

N_EXPERTS_DEFAULT = 384
TOP_K_DEFAULT = 6
REF_ROWS = 2048


@dataclass(frozen=True)
class NodeSpec:
    """Physical parameters of one pipeline machine (calibrated at B_ref = 2048 rows).

    layer_rate: unthrottled layers/s at nominal peak clock f_0 (B = 2048, low expert fan-out)
    ssd_gbs: sustained F_NOCACHE preadv bandwidth in GB/s (decimal, 1e9 bytes/s)
    p_peak_w: active GPU power (W) at unthrottled clock f_0 during dense/qmm bursts
    p_therm_w: steady-state passive GPU thermal dissipation budget (W) at ambient temperature
    dvfs_alpha: CMOS power-frequency exponent in P(f) = p_peak_w * (f / f_0)^dvfs_alpha (> 1)
    f0_mhz: nominal unthrottled active GPU clock (MHz), used for frequency telemetry prediction
    overlap: fraction of unthrottled GPU compute time hidden behind asynchronous SSD read-ahead
    fixed_s: per-stage boundary serialization / launch overhead (s)
    """

    name: str
    layer_rate: float = 1.02
    ssd_gbs: float = 3.05
    p_peak_w: float = 13.8
    p_therm_w: float = 5.65
    dvfs_alpha: float = 1.88
    f0_mhz: float = 1375.0
    overlap: float = 0.78
    fixed_s: float = 0.35


@dataclass(frozen=True)
class LayerSpec:
    """Per-layer storage and compute profile of an MoE checkpoint."""

    index: int
    expert_bytes: int  # bytes of one routed-expert record on disk
    n_experts: int = N_EXPERTS_DEFAULT
    top_k: int = TOP_K_DEFAULT
    has_engram: bool = False
    is_kv_source: bool = False

    @property
    def full_expert_gb(self) -> float:
        return self.expert_bytes * self.n_experts / 1e9


def preset_node(kind: str, ambient: str = "cold", name: str | None = None) -> NodeSpec:
    """Calibrated profiles for fanless MacBook Airs (M4, M3) and active-cooled Macs."""
    amb = ambient.lower()
    k = kind.lower()
    if k in ("m4", "m4_air"):
        p_th = 5.65 if amb == "cold" else 4.05
        return NodeSpec(name or f"M4-{amb}", layer_rate=1.24, ssd_gbs=3.15, p_peak_w=13.8, p_therm_w=p_th,
                        dvfs_alpha=1.88, f0_mhz=1375.0, overlap=0.78, fixed_s=0.25)
    if k in ("m4_dev", "dev"):
        p_th = 7.40 if amb == "cold" else 5.20
        return NodeSpec(name or f"M4-dev-{amb}", layer_rate=1.26, ssd_gbs=3.05, p_peak_w=13.8, p_therm_w=p_th,
                        dvfs_alpha=1.88, f0_mhz=1375.0, overlap=0.76, fixed_s=0.25)
    if k in ("m3", "m3_air"):
        p_th = 5.15 if amb == "cold" else 3.65
        return NodeSpec(name or f"M3-{amb}", layer_rate=1.14, ssd_gbs=3.25, p_peak_w=9.2, p_therm_w=p_th,
                        dvfs_alpha=1.62, f0_mhz=1320.0, overlap=0.80, fixed_s=0.25)
    if k in ("m4_active", "pro"):
        return NodeSpec(name or "M4-active", layer_rate=1.26, ssd_gbs=4.50, p_peak_w=13.8, p_therm_w=14.0,
                        dvfs_alpha=1.88, f0_mhz=1375.0, overlap=0.80, fixed_s=0.20)
    raise ValueError(f"unknown node preset {kind!r}")


def default_v41_layers() -> list[LayerSpec]:
    """Exact 40-layer record-byte and Engram layout of converted DeepSeek-V4.1-Flash."""
    # 3-bit layers (15.48 MB/expert), 2/3-bit layers (12.53 MB/expert), 4-bit L39 (19.91 MB/expert)
    b_mid = 15_482_880
    b_low = 12_533_760
    b_top = 19_906_560
    three_bit = {0, 1, 2, 3, 8, 14, *range(20, 39)}
    engram = {1, 14}
    kv_src = {19, 39}
    out = []
    for i in range(40):
        eb = b_top if i == 39 else (b_mid if i in three_bit else b_low)
        out.append(LayerSpec(i, expert_bytes=eb, has_engram=i in engram, is_kv_source=i in kv_src))
    return out


def layers_from_checkpoint(root: str | Path) -> list[LayerSpec]:
    """Build LayerSpec list directly from a converted checkpoint's layout.json."""
    from . import format as F

    root = Path(root)
    lay = json.loads((root / "layout.json").read_text())
    ex = lay["experts"]
    engram = set(lay.get("engram", {}).get("layers", []))
    keys = sorted((k for k in ex if k.startswith("L") and k[1:].isdigit()), key=lambda k: int(k[1:]))
    out = []
    for k in keys:
        idx = int(k[1:])
        v = ex[k]
        el = F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v.get("dim", F.DIM), v.get("inter", F.INTER))
        out.append(LayerSpec(idx, expert_bytes=el.stride, has_engram=idx in engram))
    return out


def expected_expert_fraction(eff_streams: float, n_experts: int = N_EXPERTS_DEFAULT, top_k: int = TOP_K_DEFAULT) -> float:
    """Expected fraction of a layer's experts touched by `eff_streams` independent routings."""
    if eff_streams <= 0:
        return 0.0
    return float(1.0 - (1.0 - top_k / n_experts) ** eff_streams)


def effective_streams(prompts: int, rows: int = REF_ROWS, step: float = 22.0) -> float:
    """Effective independent expert-routing contexts at decode `step` for `prompts` distinct prompts.

    At step 0 all `rows // prompts` sequences of a prompt share one context (`eff = prompts`); as
    temperature-sampled continuations diverge over `step` tokens, effective diversity grows smoothly
    toward `rows`. Calibrated against single-prompt (23.5% expert union at steps 15..29) and
    16-prompt (78.0% expert union at steps 15..29) 2048-row trajectories.
    """
    p = max(1, int(prompts))
    if rows <= p:
        return float(rows)
    # Intra-prompt divergence contributes ~0.73 effective independent contexts per step up to saturation.
    div = 1.0 + 0.73 * max(0.0, float(step)) * (1.0 - np.exp(-(rows / p - 1) / 64.0))
    return float(min(rows, p * (1.0 + (div - 1.0) / (1.0 + 0.035 * (p - 1)))))


def _slice_work_and_bytes(
    layers: Sequence[LayerSpec],
    lo: int,
    hi: int,
    rows: int,
    eff_streams: float,
    cache_gb: float = 4.0,
    n_waves: int = 3,
    affinity_reduction: float = 0.0,
) -> tuple[float, float]:
    """-> (unthrottled layer-equivalents of GPU compute, expected SSD GB read per wave-step)."""
    assert 0 <= lo < hi <= len(layers)
    sub = layers[lo:hi]
    mean_full = float(np.mean([x.full_expert_gb for x in layers]))
    u_exp = expected_expert_fraction(eff_streams, sub[0].n_experts, sub[0].top_k)
    # Routed gather_qmm dispatch grows mildly with the number of distinct active experts per layer.
    dispatch_factor = 1.0 + 0.22 * u_exp
    row_scale = rows / REF_ROWS
    work = 0.0
    raw_gb = 0.0
    for lay in sub:
        w_l = 0.76 + 0.24 * (lay.full_expert_gb / mean_full) + (0.04 if lay.has_engram else 0.0)
        work += w_l * dispatch_factor * row_scale
        raw_gb += lay.full_expert_gb * u_exp
    raw_gb *= max(0.0, 1.0 - affinity_reduction)
    # Across `n_waves` circulating waves sharing one `cache_gb` slab, cross-wave hits occur only
    # when the union across all waves of this slice is comparable to `cache_gb`.
    wave_union_gb = sum(lay.full_expert_gb for lay in sub) * expected_expert_fraction(
        min(rows * n_waves, eff_streams * (1.0 + 0.35 * (n_waves - 1))), sub[0].n_experts, sub[0].top_k
    ) * max(0.0, 1.0 - affinity_reduction)
    hit_frac = min(0.92, max(0.0, 0.45 * cache_gb / max(wave_union_gb, 1e-6)))
    read_gb = raw_gb * (1.0 - hit_frac)
    return float(work), float(read_gb)


def stage_time(
    node: NodeSpec,
    layers: Sequence[LayerSpec],
    lo: int,
    hi: int,
    rows: int,
    eff_streams: float,
    T_cycle: float,
    cache_gb: float = 4.0,
    n_waves: int = 3,
    affinity_reduction: float = 0.0,
) -> dict[str, float]:
    """Evaluate stage `node` on layers `[lo, hi)` given global pipeline cycle period `T_cycle`."""
    work, read_gb = _slice_work_and_bytes(layers, lo, hi, rows, eff_streams, cache_gb, n_waves, affinity_reduction)
    tau0 = work / node.layer_rate
    io_raw = read_gb / node.ssd_gbs

    alpha = node.dvfs_alpha
    T = max(T_cycle, 1e-6)
    if node.p_therm_w >= node.p_peak_w:
        t_cmp = tau0
    else:
        throttled = (tau0 ** (alpha / (alpha - 1.0))) * ((node.p_peak_w / (node.p_therm_w * T)) ** (1.0 / (alpha - 1.0)))
        t_cmp = max(tau0, throttled)
    # Asynchronous preadv overlaps with actual wall-clock GPU execution t_cmp (since 1 - overlap >= 0,
    # t_cmp + io_stall remains strictly non-increasing in T, preserving Proposition 2).
    startup_io = min(io_raw, 0.025 * read_gb)
    io_stall = max(startup_io, io_raw - node.overlap * t_cmp)
    total = node.fixed_s + t_cmp + io_stall
    freq_ratio = min(1.0, tau0 / max(t_cmp, 1e-9))
    duty = min(1.0, t_cmp / max(T, total))
    return {
        "total_s": float(total),
        "cmp_s": float(t_cmp),
        "tau0_s": float(tau0),
        "io_stall_s": float(io_stall),
        "read_gb": float(read_gb),
        "duty_cycle": float(duty),
        "freq_mhz": float(node.f0_mhz * freq_ratio),
        "freq_ratio": float(freq_ratio),
    }


def self_consistent_stage_root(
    node: NodeSpec,
    layers: Sequence[LayerSpec],
    lo: int,
    hi: int,
    rows: int,
    eff_streams: float,
    cache_gb: float = 4.0,
    n_waves: int = 3,
    affinity_reduction: float = 0.0,
) -> float:
    """Unique root T* > 0 of T_s(lo, hi | T*) = T* (Proposition 2 slice bottleneck cost)."""
    work, read_gb = _slice_work_and_bytes(layers, lo, hi, rows, eff_streams, cache_gb, n_waves, affinity_reduction)
    tau0 = work / node.layer_rate
    io_raw = read_gb / node.ssd_gbs
    startup_io = min(io_raw, 0.025 * read_gb)
    t_unthrottled = node.fixed_s + tau0 + max(startup_io, io_raw - node.overlap * tau0)
    if node.p_therm_w >= node.p_peak_w:
        return float(t_unthrottled)
    alpha = node.dvfs_alpha
    gamma = 1.0 / (alpha - 1.0)
    coeff = (tau0 ** (alpha * gamma)) * ((node.p_peak_w / node.p_therm_w) ** gamma)
    if coeff * (t_unthrottled ** (-gamma)) <= tau0:
        return float(t_unthrottled)

    def eval_t(t: float) -> float:
        tc = max(tau0, coeff * (t ** (-gamma)))
        return node.fixed_s + tc + max(startup_io, io_raw - node.overlap * tc)

    lo_t = t_unthrottled
    hi_t = max(lo_t * 1.5, node.fixed_s + tau0 * ((node.p_peak_w / node.p_therm_w) ** (1.0 / alpha)) + io_raw)
    while eval_t(hi_t) > hi_t:
        hi_t *= 2.0
    for _ in range(32):
        mid = 0.5 * (lo_t + hi_t)
        if eval_t(mid) > mid:
            lo_t = mid
        else:
            hi_t = mid
    return float(hi_t)


def pipeline_fixed_point(
    nodes: Sequence[NodeSpec],
    layers: Sequence[LayerSpec],
    stages: Sequence[tuple[int, int]],
    rows: int = REF_ROWS,
    eff_streams: float = 17.0,
    cache_gb: float = 4.0,
    affinity_reduction: float = 0.0,
) -> dict:
    """Steady-state cycle period T(Pi), aggregate tok/s, and per-stage thermal/I/O telemetry."""
    assert len(nodes) == len(stages) and len(nodes) >= 1
    n_waves = len(nodes)
    roots = [
        self_consistent_stage_root(nodes[s], layers, lo, hi, rows, eff_streams, cache_gb, n_waves, affinity_reduction)
        for s, (lo, hi) in enumerate(stages)
    ]
    t_cycle = max(roots)
    per_stage = []
    for s, (lo, hi) in enumerate(stages):
        m = stage_time(nodes[s], layers, lo, hi, rows, eff_streams, t_cycle, cache_gb, n_waves, affinity_reduction)
        m["rank"] = s
        m["node"] = nodes[s].name
        m["layers"] = f"{lo}-{hi - 1}"
        m["n_layers"] = hi - lo
        m["idle_s"] = max(0.0, t_cycle - m["total_s"])
        per_stage.append(m)
    return {
        "T_cycle_s": float(t_cycle),
        "tok_s": float(rows / t_cycle),
        "stages": list(stages),
        "spec": ",".join(f"{a}-{b - 1}" for a, b in stages),
        "per_stage": per_stage,
    }


def plan_thermal_io_stages(
    nodes: Sequence[NodeSpec],
    layers: Sequence[LayerSpec],
    rows: int = REF_ROWS,
    eff_streams: float = 17.0,
    cache_gb: float = 4.0,
    affinity_reduction: float = 0.0,
) -> dict:
    """Globally optimal contiguous N-stage partition minimizing coupled thermal-I/O cycle time.

    By Proposition 2, max_s T_s(lo_s, hi_s | T) <= T holds iff max_s T_s*(lo_s, hi_s) <= T,
    reducing the non-linearly coupled minimax problem to an exact O(N * L^2) bottleneck DP.
    Ties in the bottleneck stage time are broken by minimizing the sum of stage roots.
    """
    n_nodes, n_layers = len(nodes), len(layers)
    assert 1 <= n_nodes <= n_layers
    if n_nodes == 1:
        return pipeline_fixed_point(nodes, layers, [(0, n_layers)], rows, eff_streams, cache_gb, affinity_reduction)

    # Precompute slice roots cost[s, a, b] = T_s*(a, b) for valid slices (cached across identical NodeSpecs).
    cost = np.full((n_nodes, n_layers, n_layers + 1), np.inf, dtype=np.float64)
    cache_by_spec: dict[tuple, np.ndarray] = {}
    for s in range(n_nodes):
        nd = nodes[s]
        key = (nd.layer_rate, nd.ssd_gbs, nd.p_peak_w, nd.p_therm_w, nd.dvfs_alpha, nd.overlap, nd.fixed_s)
        mat = cache_by_spec.get(key)
        if mat is None:
            mat = np.full((n_layers, n_layers + 1), np.nan, dtype=np.float64)
            cache_by_spec[key] = mat
        lo_min = s
        hi_max = n_layers - (n_nodes - 1 - s)
        for a in range(lo_min, hi_max):
            for b in range(a + 1, hi_max + 1):
                v = mat[a, b]
                if np.isnan(v):
                    v = self_consistent_stage_root(nd, layers, a, b, rows, eff_streams, cache_gb, n_nodes, affinity_reduction)
                    mat[a, b] = v
                cost[s, a, b] = v

    # dp_max[s, b]: min bottleneck over stages 0..s covering layers 0..b-1; dp_sum breaks ties.
    dp_max = np.full((n_nodes, n_layers + 1), np.inf, dtype=np.float64)
    dp_sum = np.full((n_nodes, n_layers + 1), np.inf, dtype=np.float64)
    parent = np.full((n_nodes, n_layers + 1), -1, dtype=np.int32)

    for b in range(1, n_layers - (n_nodes - 1) + 1):
        dp_max[0, b] = cost[0, 0, b]
        dp_sum[0, b] = cost[0, 0, b]
        parent[0, b] = 0

    for s in range(1, n_nodes):
        b_lo = s + 1
        b_hi = n_layers - (n_nodes - 1 - s)
        for b in range(b_lo, b_hi + 1):
            best_key = (np.inf, np.inf)
            best_a = -1
            for a in range(s, b):
                c = cost[s, a, b]
                m = max(dp_max[s - 1, a], c)
                sm = dp_sum[s - 1, a] + c
                key = (round(m, 9), sm)
                if key < best_key:
                    best_key = key
                    best_a = a
            dp_max[s, b], dp_sum[s, b], parent[s, b] = best_key[0], best_key[1], best_a

    stages: list[tuple[int, int]] = []
    cur = n_layers
    for s in range(n_nodes - 1, -1, -1):
        prev = int(parent[s, cur])
        stages.append((prev, cur))
        cur = prev
    stages.reverse()
    return pipeline_fixed_point(nodes, layers, stages, rows, eff_streams, cache_gb, affinity_reduction)


def analytical_roofline(
    n_nodes: float,
    node: NodeSpec,
    layers: Sequence[LayerSpec],
    rows: int = REF_ROWS,
    eff_streams: float = 17.0,
    affinity_reduction: float = 0.0,
) -> dict[str, float]:
    """Closed-form continuous two-regime Scaling Law for N homogeneous fanless laptops.

    1. Compute-thermal ceiling (u_s -> 1, SSD hidden):
           Theta_therm(N) = N * (rows * layer_rate / W_total) * (P_therm / P_peak)^(1 / alpha)
    2. Aggregate SSD-bandwidth ceiling (each node streams its 1/N slice from its own NVMe SSD):
           Theta_io(N)    = N * rows * beta_ssd / ((1 - rho) * D_model(eff_streams))
    The coupled realization is bounded by both and accounts for non-overlapped I/O duty cycling.
    """
    mean_full = float(np.mean([x.full_expert_gb for x in layers]))
    u_exp = expected_expert_fraction(eff_streams, layers[0].n_experts, layers[0].top_k)
    dispatch_factor = 1.0 + 0.22 * u_exp
    w_total = sum((0.76 + 0.24 * (x.full_expert_gb / mean_full) + (0.04 if x.has_engram else 0.0)) * dispatch_factor for x in layers)
    d_total = sum(x.full_expert_gb for x in layers) * u_exp * max(0.0, 1.0 - affinity_reduction)

    therm_factor = min(1.0, (node.p_therm_w / node.p_peak_w) ** (1.0 / node.dvfs_alpha))
    theta_unthrottled = n_nodes * (REF_ROWS * node.layer_rate / w_total)
    theta_thermal = theta_unthrottled * therm_factor
    theta_io = float("inf") if d_total <= 1e-9 else n_nodes * (rows * node.ssd_gbs / d_total)
    return {
        "tok_s_thermal_ceiling": float(theta_thermal),
        "tok_s_unthrottled_ceiling": float(theta_unthrottled),
        "tok_s_io_ceiling": float(theta_io),
        "tok_s_roofline": float(min(theta_thermal, theta_io)),
        "d_model_gb": float(d_total),
    }


def group_waves_by_affinity(
    signatures: Sequence[Sequence[set[int] | Sequence[int]]],
    n_waves: int,
    record_bytes: Sequence[float] | None = None,
    n_experts: int = N_EXPERTS_DEFAULT,
) -> list[list[int]]:
    """Partition M = n_waves * P requests into `n_waves` equal-sized waves minimizing byte-weighted
    routed-expert union per wave, using only prefill-end routing signatures (zero lookahead).

    signatures[i][l]: iterable of routed expert ids chosen by request i at layer l.
    Returns a list of `n_waves` index lists, each of length M // n_waves.
    """
    m = len(signatures)
    if n_waves < 1 or m % n_waves != 0:
        raise ValueError(f"request count {m} must be divisible by n_waves={n_waves}")
    per_wave = m // n_waves
    if n_waves == 1 or per_wave == 0:
        return [list(range(m))]
    n_layers = len(signatures[0])
    weights = np.ones(n_layers, dtype=np.float64) if record_bytes is None else np.asarray(record_bytes, dtype=np.float64)
    sig_sets = [[set(s[l]) for l in range(n_layers)] for s in signatures]

    # Build weighted indicator matrix [M, L * E] for fast pairwise weighted-Jaccard similarity.
    mat = np.zeros((m, n_layers, n_experts), dtype=np.float32)
    sqrt_w = np.sqrt(weights).astype(np.float32)
    for i in range(m):
        for l in range(n_layers):
            if sig_sets[i][l]:
                mat[i, l, list(sig_sets[i][l])] = sqrt_w[l]
    flat = mat.reshape(m, -1)
    norms = np.sum(flat * flat, axis=1, keepdims=True)
    dots = flat @ flat.T
    sim = dots / np.maximum(norms + norms.T - dots, 1e-9)

    # 1. Furthest-point wave seeds + greedy affinity-balanced packing.
    rem = set(range(m))
    seeds = [0]
    rem.remove(0)
    for _ in range(n_waves - 1):
        nxt = min(rem, key=lambda i: (max(float(sim[i, s]) for s in seeds), i))
        seeds.append(nxt)
        rem.remove(nxt)
    groups = [[s] for s in seeds]
    while rem:
        best: tuple[float, int, int] | None = None
        for w in range(n_waves):
            if len(groups[w]) >= per_wave:
                continue
            for i in sorted(rem):
                score = float(np.mean([sim[i, j] for j in groups[w]]))
                if best is None or score > best[0]:
                    best = (score, w, i)
        assert best is not None
        _, w, i = best
        groups[w].append(i)
        rem.remove(i)

    # 2. Exact 2-opt swap refinement on byte-weighted union cost.
    def wave_cost(grp: list[int]) -> float:
        total = 0.0
        for l in range(n_layers):
            u: set[int] = set()
            for idx in grp:
                u |= sig_sets[idx][l]
            total += len(u) * float(weights[l])
        return total

    costs = [wave_cost(g) for g in groups]
    improved = True
    while improved:
        improved = False
        for w1 in range(n_waves):
            for w2 in range(w1 + 1, n_waves):
                base = costs[w1] + costs[w2]
                for p1 in range(per_wave):
                    for p2 in range(per_wave):
                        g1 = groups[w1][:p1] + [groups[w2][p2]] + groups[w1][p1 + 1 :]
                        g2 = groups[w2][:p2] + [groups[w1][p1]] + groups[w2][p2 + 1 :]
                        c1, c2 = wave_cost(g1), wave_cost(g2)
                        if c1 + c2 < base - 1e-6:
                            groups[w1], groups[w2] = g1, g2
                            costs[w1], costs[w2] = c1, c2
                            base = c1 + c2
                            improved = True
                            break
                    if improved:
                        break
    return [sorted(g) for g in groups]
