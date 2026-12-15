"""Trace-calibrated working-set model of out-of-core MoE decode on 1-N laptops (THEORY.md, section 2).

  existing   fit on the paper's 1-Mac and 2-Mac logs (paper/logs), predict its 3- and 4-Mac logs
  calibrate  fit the free parameters on E0 calibration runs -> experiments/model/params.json
  predict    the E1/E2 grid (single / dp / pp / hybrid x C x cache x siblings), the pool-vs-replicate
             crossover C* and the stage splits to run -> experiments/model/predictions_e1.json
             (commit it before E1 starts: it is the pre-registration)
  validate   predictions vs results/summary.jsonl (experiments/analysis/collect.py): error per run, median
             absolute percentage error (kill criterion K1) and how often the model picks the faster arm
  limits     analytic ceilings (THEORY.md section 6): rows that fit, reads under the fitted and the uniform
             routing, compute cap, long outputs, sustained siblings, N Airs as dp / pp / expert parallel
             -> experiments/model/limits.json

  .venv/bin/python experiments/model/working_set.py existing
  .venv/bin/python experiments/model/working_set.py calibrate --summary experiments/results/summary.jsonl \
        --pattern 'e0_cal_*' --popularity experiments/results/routing_stats_e0.json
  .venv/bin/python experiments/model/working_set.py predict
  .venv/bin/python experiments/model/working_set.py validate experiments/results/summary.jsonl
  .venv/bin/python experiments/model/working_set.py limits

`existing` also adds the 31 decode steps of `deepinfer-mac batch` (1 prompt x 1024 samples on one Air,
paper/logs/batch_cli_1024x32_m4.*) to the calibration and checks the 100-step four-Air run.

The model. A wave-step runs b rows, drawn from P prompts (S = b / P rows each), through one stage's layers.
  working set  U_l(n) = sum_e 1 - (1 - q_le)^n distinct experts at layer l. q_le is the probability that a
               token routes to expert e (sum_e q_le = top_k), from a routing trace smoothed with beta pseudo-
               tokens; n = kappa P D^gamma effective independent routings. D is the number of distinct
               contexts among a prompt's S siblings at this decode step: siblings whose generated tokens
               still agree route identically. D grows from 1 toward S as they drift apart, measured from the
               tokens (experiments/analysis/divergence.py) or D = S^(1 - lam^t) at decode step t; gamma < 1:
               distinct continuations of one prompt still share experts more than different prompts do.
  windows      tok/s and bytes are averaged over the run's second half, as collect.py reports runs.
  cache        the stage's slab plan as ExpertStore.replan_for_keys makes it. Each layer keeps
               c_l = (slots - arena_req * request_limit) / layers_in_slab anchored slots for its c_l most
               popular experts (hit with efficiency eta). The rest of the slab is a streaming arena; experts
               loaded since this wave's last visit are still there with probability min(1, xi arena / misses
               per sweep) (xi < 1: read-ahead and speculation occupy part of the arena). "Since" means the
               previous token of the same rows (one wave; overlap from the measured token-to-token novelty
               theta) or the other W - 1 waves (different prompts, or more siblings of the same ones), whose
               experts the runtime's cross-wave anchors keep.
  bytes        R = (1 + omega) sum_l s_l (U_l - H_l)   (omega: speculative read-ahead that is never used)
  time         latency-bound a_lay |L| + a_exp sum_l U_l plus throughput-bound a_row b |L|; only the latter is
               slowed by the passive-thermal DVFS model of deepinfer_mac.scaling at the stage's duty cycle;
               T = t_fix + t_cmp + max(0, R / BW - ov t_cmp)
  arms         single / dp: one Mac (each of N Macs) runs its rows through all layers: tok/s = C / T
               pp: W waves of C / W rows over N stages: period = max(W max_s T_s, sum_s T_s + comm)
               hybrid: N / 2 two-Mac pipelines with 2 waves each; tok/s = C / period, TPOT = period
"""

from __future__ import annotations

import argparse
import functools
import gzip
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "analysis"))
from deepinfer_mac import format as F  # noqa: E402
from deepinfer_mac.scaling import preset_node  # noqa: E402
from routing import slab_groups  # noqa: E402

N_LAYERS, N_EXP, TOP_K = 40, 384, 6
RING_BYTES = 128 * (512 + 512 // 32 * 2)  # per row and layer: 128-position window, fp8 head + bf16 scales
KV_SOURCES = {2: 2, 8: 2, 14: 2, 20: 1}    # KV source layer -> compression ratio; layer l reads the last source <= l
GROUP_BYTES = (512 + 128) * 2              # per compressed group: bf16 latent + bf16 indexer key
TRACE_M3 = REPO / "paper" / "logs" / "expert_trace_m3.json.gz"
LOGS = REPO / "paper" / "logs"
CLI_RUN = LOGS / "batch_cli_1024x32_m4"
PARAMS = HERE / "params.json"
PREDICTIONS = HERE / "predictions_e1.json"


@dataclass
class Params:
    kappa: float = 1.0        # effective independent routings per distinct context
    gamma: float = 0.6        # D distinct contexts of one prompt count as D^gamma (1: as many different prompts)
    lam: float = 0.92         # sibling divergence: S siblings have D = S^(1 - lam^t) distinct contexts at step t
    theta: float = 0.70       # novelty of a row's next token: two consecutive steps touch U(n (1 + theta))
    eta: float = 0.9          # hit efficiency of the anchored slots
    xi: float = 0.5           # survival efficiency of the streaming arena between visits of a layer
    omega: float = 0.1        # speculative read-ahead waste, fraction of demand bytes
    beta: float = 64.0        # popularity smoothing, pseudo-tokens spread uniformly over the experts
    arena_req: float = 5.0    # streaming arena per slab, in request_limit units (store.anchor_cap)
    a_lay: float = 0.03       # s per layer per wave-step
    a_row: float = 4.4e-4     # s per row-layer
    a_exp: float = 2e-4       # s per distinct expert
    ov: float = 0.78          # fraction of compute time that hides SSD reads
    t_fix: float = 0.25       # s per stage per wave-step
    bw_gbs: float = 3.15      # F_NOCACHE preadv bandwidth (GB/s)
    thermal: bool = True
    node: str = "m4"
    ambient: str = "cold"
    comm_lat_s: float = 0.005
    comm_kb_row: float = 40.0  # hidden state handed to the next stage: hc_mult 4 x dim 5120 x bf16
    link_gbs: float = 1.0
    base_gib: float = 7.85     # resident memory besides expert slabs and rows, Mac holding every layer
    dense_gib: float = 3.9     # part of base_gib a pipeline stage holds only for its own layers (decode)
    act_mib_row: float = 0.7   # per row of the running wave: activations and logits at peak (KV: kv_mib)
    budget_gib: float = 21.0
    prompt_tokens: float = 300.0
    prefill_tok_s: float = 55.0
    prefill_chunk_s: float = 120.0  # one prefill chunk sweeps nearly every expert once
    prefill_chunk: int = 64
    host_speed: tuple = ()     # step-time multiplier of each Mac (HOSTS order) from E0's identical runs; () = all 1

    @classmethod
    def load(cls, path: Path) -> "Params":
        d = json.loads(Path(path).read_text())
        return cls.from_dict(d.get("params", d))

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        """Ignores fields this version no longer has (older params.json / existing_fit.json)."""
        names = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in names}
        if "host_speed" in d:
            d["host_speed"] = tuple(d["host_speed"])
        return cls(**d)

    def speed(self, host: int | None) -> float:
        return self.host_speed[host] if host is not None and 0 <= host < len(self.host_speed) else 1.0


# ------------------------------------------------------------------------------ routing popularity


class Popularity:
    """Per-layer routing probabilities q[l, e] (each row sums to TOP_K) and experts by popularity."""

    def __init__(self, counts: np.ndarray, tokens: np.ndarray, beta: float, source: str):
        self.counts, self.tokens, self.beta, self.source = counts, tokens, beta, source
        q = (counts + beta * TOP_K / N_EXP) / (tokens[:, None] + beta)
        self.q = np.clip(q, 0.0, 0.999)
        self.log1m = np.log1p(-self.q)
        self.order = np.argsort(-self.q, axis=1)
        self._beta_cache = {beta: self}

    def with_beta(self, beta: float) -> "Popularity":
        if beta not in self._beta_cache:
            if len(self._beta_cache) > 4096:
                self._beta_cache = {self.beta: self}
            self._beta_cache[beta] = Popularity(self.counts, self.tokens, beta, self.source)
        return self._beta_cache[beta]

    def pi(self, layer: int, n: float) -> np.ndarray:
        """P(expert e is used by at least one of n independent routings) at `layer`."""
        return -np.expm1(n * self.log1m[layer])

    def U(self, layer: int, n: float) -> float:
        return float(self.pi(layer, n).sum())


def m3_sequences(path: Path = TRACE_M3) -> list[np.ndarray]:
    """The paper's single-stream routing trace -> per case [tokens, layers, top_k] decode routings."""
    t = json.load(gzip.open(path))
    out = []
    for r in t["runs"]:
        toks = [d for d in r["decode"] if d["phase"] == "decode"]
        out.append(np.array([[d["layers"][str(L)][0] for L in range(N_LAYERS)] for d in toks], dtype=np.int64))
    return out


def load_popularity(path: str | Path | None, beta: float) -> Popularity:
    counts = np.zeros((N_LAYERS, N_EXP))
    if path is None or str(path).endswith(".json.gz"):
        p = Path(path) if path else TRACE_M3
        for seq in m3_sequences(p):
            for L in range(N_LAYERS):
                np.add.at(counts[L], seq[:, L].reshape(-1), 1)
        source = str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)
    else:
        res = json.loads(Path(path).read_text())  # routing.py stats --out
        for r in res.values():
            for L, c in r.get("popularity", {}).items():
                if int(L) < N_LAYERS:
                    counts[int(L)] += np.asarray(c, dtype=float)
        source = str(path)
    tokens = counts.sum(1) / TOP_K
    missing = tokens == 0
    if missing.any():  # layers a trace never saw: uniform
        counts[missing] = 1.0
        tokens[missing] = N_EXP / TOP_K
    return Popularity(counts, tokens, beta, source)


def measure_theta(pop: Popularity, path: Path = TRACE_M3) -> float:
    """theta such that U(1 + theta) matches the distinct experts of two consecutive tokens of one row."""
    seqs = m3_sequences(path)
    pair = np.mean([len(set(s[k, L]) | set(s[k - 1, L])) for s in seqs for k in range(1, len(s)) for L in range(N_LAYERS)])
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if np.mean([pop.U(L, 1 + mid) for L in range(N_LAYERS)]) < pair:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 3)


# ------------------------------------------------------------------------------ one stage, one wave-step


@functools.lru_cache(maxsize=None)
def _slabs(layers: tuple[int, ...], cache_gb: float):
    return slab_groups(list(layers), cache_gb)


def contexts(pr: Params, S: float, t: float) -> float:
    """Distinct contexts among S siblings of one prompt at decode step t (t = inf: fully diverged)."""
    return max(1.0, S) ** (1.0 - pr.lam ** t)


def n_eff(pr: Params, P: float, S: float, t: float = math.inf, D: float | None = None) -> float:
    """Effective independent routings of P prompts x S siblings at decode step t; D: measured distinct
    contexts per prompt instead of the modeled ones."""
    return pr.kappa * P * (contexts(pr, S, t) if D is None else max(1.0, D)) ** pr.gamma


def _sig(x: float) -> float:
    return float(f"{x:.7g}")


_STAGE_CACHE: dict = {}


def stage_bytes(pr: Params, pop: Popularity, layers: tuple[int, ...], cache_gb: float, P: float, S: float,
                prev: str, W: int = 1, t: float = math.inf, D: float | None = None) -> tuple[list[float], list[float], float]:
    """-> (U per layer, hits per layer, bytes read) for one wave-step of a stage owning `layers` at decode
    step t (D: measured distinct contexts per prompt).

    prev: what this layer saw since this wave's last visit. "next" = the same rows one token earlier
    (one wave), "distinct" = the other W - 1 waves, of different prompts, "same" = the other W - 1
    waves, siblings of the same prompts. Cross-wave anchors keep what earlier waves loaded."""
    n = n_eff(pr, P, S, t, D)
    m = max(1, W - 1)
    if prev == "next":
        n_prev, n_u = n, n * (1 + pr.theta)
    elif prev == "distinct":
        n_prev, n_u = m * n, (m + 1) * n
    elif prev == "same":
        n_prev, n_u = n_eff(pr, P, m * S, t), n_eff(pr, P, (m + 1) * S, t)
    else:
        raise ValueError(prev)
    key = (pop.source, pop.beta, pr.eta, pr.xi, pr.omega, pr.arena_req, layers, cache_gb, _sig(n), _sig(n_prev), _sig(n_u))
    if key not in _STAGE_CACHE:
        if len(_STAGE_CACHE) > 200_000:
            _STAGE_CACHE.clear()
        _STAGE_CACHE[key] = _stage_bytes(pr, pop, layers, cache_gb, n, n_prev, n_u)
    return _STAGE_CACHE[key]


def _stage_bytes(pr, pop, layers, cache_gb, n, n_prev, n_u):
    U, H, read = [], [], 0.0
    for g_layers, slots, stride, req in _slabs(layers, cache_gb):
        nl = len(g_layers)
        c = max(0, int((slots - pr.arena_req * req) // nl))
        arena = slots - c * nl
        per = []
        for L in g_layers:
            pi_n = pop.pi(L, n)
            both = np.clip(pi_n + pop.pi(L, n_prev) - pop.pi(L, n_u), 0.0, None)
            top = pop.order[L][:c]
            anchored = pr.eta * float(pi_n[top].sum())
            reuse = float(both.sum() - both[top].sum())
            per.append((float(pi_n.sum()), anchored, reuse))
        sigma = 0.0
        for _ in range(50):
            misses = sum(u - a - sigma * r for u, a, r in per)
            new = 1.0 if misses <= pr.xi * arena else pr.xi * arena / misses
            if abs(new - sigma) < 1e-6:
                break
            sigma = new
        for u, a, r in per:
            h = min(u, a + sigma * r)
            U.append(u)
            H.append(h)
            read += stride * (u - h)
    return U, H, read * (1.0 + pr.omega)


def t_compute(pr: Params, work: tuple[float, float], T: float) -> float:
    """work = (latency-bound s, throughput-bound s). Only the throughput-bound part (row work) draws
    peak GPU power, so only it is slowed by DVFS when its duty cycle over T exceeds the thermal budget."""
    lat, row = work
    node = preset_node(pr.node, pr.ambient)
    if not pr.thermal or node.p_therm_w >= node.p_peak_w or row <= 0:
        return lat + row
    a = node.dvfs_alpha
    return lat + max(row, row ** (a / (a - 1)) * (node.p_peak_w / (node.p_therm_w * max(T, 1e-6))) ** (1 / (a - 1)))


def stage_work(pr: Params, n_layers: int, b: float, U_sum: float) -> tuple[float, float]:
    return pr.a_lay * n_layers + pr.a_exp * U_sum, pr.a_row * b * n_layers


def stage_time(pr: Params, work: tuple[float, float], R: float, T: float, f: float = 1.0) -> float:
    """f: the host's step-time multiplier. E0 measures it on whole steps of one shape, which cannot tell a
    slower SSD from a slower GPU, so it scales the whole stage time."""
    tc = t_compute(pr, work, T)
    return f * (pr.t_fix + tc + max(0.0, R / 1e9 / pr.bw_gbs - pr.ov * tc))


def period(pr: Params, stages: list[tuple[tuple[float, float], float]], W: int, comm: float,
           f: list[float] | None = None) -> tuple[float, list[float]]:
    """Steady period of W waves over the stages [(work, R)]: the fixed point of the thermal coupling,
    where each stage's duty cycle is its compute time over the per-wave cycle period / W. f: each stage
    host's step-time multiplier."""
    f = f or [1.0] * len(stages)

    def g(Tc: float) -> float:
        Ts = [stage_time(pr, t0, R, Tc, fs) for (t0, R), fs in zip(stages, f)]
        return max(W * max(Ts), sum(Ts) + comm) / W

    hi = g(1e12)
    while g(hi) > hi:
        hi *= 2.0
    lo = 1e-6
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g(mid) > mid:
            lo = mid
        else:
            hi = mid
    Ts = [stage_time(pr, t0, R, hi, fs) for (t0, R), fs in zip(stages, f)]
    return max(W * max(Ts), sum(Ts) + comm), Ts


def eval_job(pr: Params, pop: Popularity, *, b: float, P: float, S: float, stages: list[tuple[int, ...]], W: int,
             prev: str, cache_gb: float, t: float = math.inf, D: float | None = None, read_scale: float | None = None,
             speeds: list[float] | None = None) -> dict:
    """One pipeline (one Mac when there is one stage) decoding W waves of b rows at decode step t; speeds[s]
    is the step-time multiplier of stage s's Mac. read_scale multiplies the stages' bytes (measured over
    modeled bytes of a run, used to fit the compute terms); read_mb_tok stays the model's."""
    hops = len(stages) - 1
    comm = (hops * (pr.comm_lat_s + b * pr.comm_kb_row * 1e3 / (pr.link_gbs * 1e9)) + pr.comm_lat_s) if hops else 0.0
    ev = [stage_bytes(pr, pop, lay, cache_gb, P, S, prev, W, t, D) for lay in stages]
    R = [r for _, _, r in ev]
    model_mb_tok = sum(R) / b / 1e6
    if read_scale:
        R = [r * read_scale for r in R]
    work = [stage_work(pr, len(lay), b, sum(U)) for lay, (U, _, _) in zip(stages, ev)]
    per, Ts = period(pr, list(zip(work, R)), W, comm, speeds)
    U_tot = sum(sum(U) for U, _, _ in ev)
    H_tot = sum(sum(H) for _, H, _ in ev)
    return {"period_s": per, "stage_s": Ts, "stage_read_gb": [r / 1e9 for r in R], "read_mb_tok": model_mb_tok,
            "U_per_layer": U_tot / sum(len(s) for s in stages), "hit_rate": H_tot / max(U_tot, 1e-9)}


# ------------------------------------------------------------------------------ arms


def parse_stages(spec: str) -> list[tuple[int, ...]]:
    out = []
    for part in spec.split(","):
        a, b = (int(x) for x in part.split("-"))
        out.append(tuple(range(a, b + 1)))
    return out


def stages_spec(stages: list[tuple[int, ...]]) -> str:
    return ",".join(f"{s[0]}-{s[-1]}" for s in stages)


def split_stages(pr: Params, pop: Popularity, n: int, b: float, P: float, S: float, cache_gb: float,
                 prev: str = "distinct", W: int | None = None) -> list[tuple[int, ...]]:
    """Contiguous split of the layers into n stages minimizing the slowest stage's unthrottled time."""
    upr = replace(pr, thermal=False)

    @functools.lru_cache(maxsize=None)
    def cost(lo: int, hi: int) -> float:
        lay = tuple(range(lo, hi))
        U, _, R = stage_bytes(upr, pop, lay, cache_gb, P, S, prev, W or n)
        return stage_time(upr, stage_work(upr, len(lay), b, sum(U)), R, 1.0)

    L = N_LAYERS
    best = {(0, j): (cost(0, j), [j]) for j in range(1, L + 1)}
    for s in range(1, n):
        for j in range(s + 1, L + 1):
            best[(s, j)] = min((max(best[(s - 1, i)][0], cost(i, j)), best[(s - 1, i)][1] + [j])
                               for i in range(s, j) if (s - 1, i) in best)
    cuts = [0] + best[(n - 1, L)][1]
    return [tuple(range(cuts[i], cuts[i + 1])) for i in range(n)]


def kv_mib(layers: tuple[int, ...], positions: float) -> float:
    """KV state of one row for `layers`: their sliding-window rings plus the compressed KV of every source
    they read (a pipeline stage keeps a replica of the source in force on entry, pipeline.py). The engine
    allocates it for the longest prompt + max_tokens up front (batch.RaggedBatchState)."""
    srcs = {max(s for s in KV_SOURCES if s <= L) for L in layers if L >= min(KV_SOURCES)}
    return (len(layers) * RING_BYTES + positions * sum(GROUP_BYTES / KV_SOURCES[s] for s in srcs)) / 2**20


def memory_gib(pr: Params, layers: tuple[int, ...], rows_resident: float, rows_wave: float, cache_gb: float,
               positions: float) -> float:
    """Peak memory of a Mac owning `layers`: KV of every resident row, activations of the running wave."""
    f = len(layers) / N_LAYERS
    rows_mib = rows_resident * kv_mib(layers, positions) + rows_wave * pr.act_mib_row
    return pr.base_gib - pr.dense_gib * (1 - f) + cache_gb + rows_mib / 1024


def max_rows(pr: Params, layers: tuple[int, ...], W: int, cache_gb: float, positions: float) -> int:
    """Largest rows per wave (W waves resident) that keep memory_gib within budget_gib."""
    free = pr.budget_gib - pr.base_gib + pr.dense_gib * (1 - len(layers) / N_LAYERS) - cache_gb
    return max(0, int(free * 1024 / (W * kv_mib(layers, positions) + pr.act_mib_row)))


def prefill_s(pr: Params, prompts_per_mac: float) -> float:
    chunks = math.ceil(prompts_per_mac / max(1, pr.prefill_chunk))
    return chunks * pr.prefill_chunk_s + prompts_per_mac * pr.prompt_tokens / pr.prefill_tok_s


def predict(pr: Params, pop: Popularity, arm: str, C: int, sib: int = 1, nodes: int = 4, cache_gb: float = 4.0,
            steps: int = 128, waves: int | None = None, stages: list[tuple[int, ...]] | None = None,
            prev: str | None = None, obs_read_mb_tok: float | None = None, hosts: tuple | None = None,
            window: tuple[int, int] | None = None, contexts_per_step: list[float] | None = None) -> dict:
    """Cluster-level decode of C concurrent rows (C / sib distinct prompts) for `steps` decode steps.
    tok/s, TPOT, read MB/token, U and hit rate are over the decode steps window = (first, last), by
    default the run's second half as collect.py reports it; makespan covers prefill and every step.
    Siblings drift apart over the steps (contexts); contexts_per_step: measured distinct contexts per
    prompt at each step (index t - 1) instead. obs_read_mb_tok: the run's measured bytes over the window
    (fits the compute terms). hosts: the Macs in rank order (default 0..nodes-1; hybrid pipelines are
    consecutive pairs), for pr.host_speed."""
    pop = pop.with_beta(pr.beta)
    positions = pr.prompt_tokens + steps
    if arm in ("single", "dp"):
        n = 1 if arm == "single" else nodes
        b = C / n
        hs = tuple(hosts) if hosts else ((None,) if arm == "single" else tuple(range(n)))
        kw = dict(b=b, P=b / sib, S=sib, stages=[tuple(range(N_LAYERS))], W=1, prev=prev or "next", cache_gb=cache_gb)
        mem = memory_gib(pr, tuple(range(N_LAYERS)), b, b, cache_gb, positions)
        pre = prefill_s(pr, b / sib)
        st = None

        def step(t, D, scale):
            by_f = {f: eval_job(pr, pop, **kw, t=t, D=D, read_scale=scale, speeds=[f]) for f in {pr.speed(h) for h in hs}}
            jobs = [by_f[pr.speed(h)] for h in hs]
            rate = sum(b / j["period_s"] for j in jobs)
            return rate, C / rate, max(j["period_s"] for j in jobs), jobs[0]
    elif arm in ("pp", "hybrid"):
        n = nodes if arm == "pp" else 2
        W = waves or (n if arm == "pp" else 2)
        b = C / W if arm == "pp" else C / nodes
        P = b / sib
        prev = prev or ("distinct" if P >= 1 else "same")
        st = stages or split_stages(pr, pop, n, b, P, sib, cache_gb, prev, W)
        hs = tuple(hosts) if hosts else tuple(range(nodes if arm == "hybrid" else len(st)))
        groups = [hs[i:i + len(st)] for i in range(0, len(hs), len(st))] if arm == "hybrid" else [hs]
        mem = max(memory_gib(pr, s, W * b, b, cache_gb, positions) for s in st)
        pre = prefill_s(pr, W * b / sib / n)

        def step(t, D, scale):
            jobs = [eval_job(pr, pop, b=b, P=P, S=sib, stages=st, W=W, prev=prev, cache_gb=cache_gb, t=t, D=D,
                             read_scale=scale, speeds=[pr.speed(h) for h in g]) for g in groups]
            rate = sum(W * b / j["period_s"] for j in jobs)
            return rate, float(np.mean([j["period_s"] for j in jobs])), max(j["period_s"] for j in jobs), jobs[0]
    else:
        raise ValueError(arm)

    memo = {}

    def at(t, scale=None):
        D = contexts_per_step[t - 1] if contexts_per_step and t <= len(contexts_per_step) else None
        lt = 0.0 if sib <= 1 or D is not None or pr.lam ** t < 1e-6 else _sig(pr.lam ** t)
        key = (D, lt, scale)
        if key not in memo:
            memo[key] = step(t if lt else math.inf, D, scale)
        return memo[key]

    first, last = window or (steps // 2 + 1, steps)
    win = range(first, last + 1)
    scale = None
    if obs_read_mb_tok:
        scale = obs_read_mb_tok / max(float(np.mean([at(t)[3]["read_mb_tok"] for t in win])), 1e-9)
    res = [at(t, scale) for t in win]
    jobs = [r[3] for r in res]
    out = {"arm": arm, "nodes": nodes if arm != "single" else 1, "C": C, "sib": sib, "cache_gb": cache_gb,
           "steps": steps, "window": [first, last], "tok_s": len(res) / sum(1 / r[0] for r in res),
           "tpot_s": float(np.mean([r[1] for r in res]))}
    for k in ("read_mb_tok", "U_per_layer", "hit_rate"):
        out[k] = float(np.mean([j[k] for j in jobs]))
    for k in ("stage_s", "stage_read_gb"):
        out[k] = np.mean([j[k] for j in jobs], axis=0).tolist()
    out.update(mem_gib=mem, feasible=mem <= pr.budget_gib, prefill_s=pre,
               makespan_s=pre + sum(at(t, scale)[2] for t in range(1, steps + 1)))
    if st is not None:
        out["stages"] = stages_spec(st)
    return out


# ------------------------------------------------------------------------------ observations


def paper_observations() -> list[dict]:
    """The paper's matched-B logs. Shared-prefix runs replicate one prompt over every row and wave;
    "multi" runs give each 2560-row wave 16 prompts. Stage splits as scripts/v8_conference_defense_suite.sh."""
    d = json.loads((LOGS / "single_mac_batched_m4.json").read_text())
    v = json.loads((LOGS / "v8_scaling_and_poisson.json").read_text())
    obs = []
    for r in d["shared_prefix_sweep"]:
        obs.append({"name": f"single_shared_b{r['rows_B']}", "arm": "single", "C": r["rows_B"], "sib": r["rows_B"],
                    "steps": r["steps"], "cache_gb": d["cache_gb"], "tok_s": r["tok_s_steady"],
                    "read_mb_tok": r["nvme_mb_per_token_steady"]})
    for r in d["multiprompt16_sweep"]:
        obs.append({"name": f"single_multi16_b{r['rows_B']}", "arm": "single", "C": r["rows_B"],
                    "sib": r["rows_B"] // r["prompts_P"], "steps": r["steps"], "cache_gb": d["cache_gb"],
                    "tok_s": r["tok_s_steady"], "read_mb_tok": r["nvme_mb_per_token_steady"]})
    splits = {2: "0-20,21-39", 3: "0-12,13-23,24-39", 4: "0-8,9-18,19-29,30-39"}
    for B, per in v["matched_B_scaling_matrix_shared_prefix"].items():
        for n, r in per.items():
            n, B_ = int(n), int(B)
            if n == 1:
                continue
            obs.append({"name": f"pp{n}_shared_b{B_}", "arm": "pp", "nodes": n, "C": B_ * n, "sib": B_, "waves": n,
                        "stages": splits[n], "prev": "same", "steps": 12 if (n > 2 or B_ == 2560) else 10,
                        "cache_gb": 4.2, "tok_s": r["tok_s_steady"], "read_mb_tok": r["nvme_mb_per_tok"]})
    for n, r in v["matched_B2560_scaling_matrix_multiprompt"].items():
        n = int(n)
        if n == 1:
            continue
        obs.append({"name": f"pp{n}_multi16_b2560", "arm": "pp", "nodes": n, "C": 2560 * n, "sib": 160, "waves": n,
                    "stages": splits[n], "prev": "distinct", "steps": 12, "cache_gb": 4.1, "tok_s": r["tok_s_steady"],
                    "read_mb_tok": r["nvme_mb_per_tok"]})
    return obs


def cli_trajectory(windows=((1, 8), (9, 16), (17, 24), (25, 31))) -> list[dict]:
    """`deepinfer-mac batch`, 1 prompt x 1024 samples at temperature 0.6 on the dev M4 Air, as four windows of
    its 31 decode steps: seconds and GB read per step from the log, distinct contexts per step from the
    answers (divergence.py). That Air ran desktop apps (4-11 GB compressed memory): every GB read added
    1 / 3.3 GB/s to its step, so its reads did not overlap compute (ov = 0) and its times are not fitted."""
    import re

    log = (CLI_RUN.parent / (CLI_RUN.name + ".log")).read_text()
    st = [(float(s), float(g)) for s, g in re.findall(r"step \d+: ([\d.]+)s, ([\d.]+) GB read", log)]
    summ = json.loads((CLI_RUN.parent / (CLI_RUN.name + ".summary.json")).read_text())
    ctx = json.loads((CLI_RUN.parent / (CLI_RUN.name + ".contexts.json")).read_text())["contexts"]
    rows = summ["rows"]
    obs = []
    for a, b in windows:
        w = st[a - 1:b]
        obs.append({"name": f"cli_b1024_steps{a}-{b}", "arm": "single", "C": rows, "sib": summ["samples"],
                    "steps": len(st), "window": (a, b), "contexts": ctx, "cache_gb": summ["cache_gb"],
                    "tok_s": rows * len(w) / sum(s for s, _ in w), "read_mb_tok": 1e3 * float(np.mean([g for _, g in w])) / rows,
                    "fit_time": False, "params": {"ov": 0.0}})
    return obs


def marathon_check(pr: Params, pop: Popularity) -> dict:
    """The 100-step four-Air run (paper/logs/cluster_scaling.json, fan_p4_v5_marathon100_mixed64_b2560): 4 waves
    of 2560 rows, each 16 prompts x 160 samples, through stages 0-8,9-17,18-28,29-39. Its log keeps the last
    stage's mean time per quarter of the run. An older engine (v5), fans and an M3 in the ring are not in
    the model, so the check is the shape of that curve (each quarter over the last) with thermal off."""
    cs = json.loads((LOGS / "cluster_scaling.json").read_text())
    run = cs["runs"]["fan_p4_v5_marathon100_mixed64_b2560"]
    meas = cs["v5_fan_breakthrough_ab"]["marathon_100step_1m_tokens"]["r3_quartile_mean_stage_s"]
    st = parse_stages(run["stages"])
    kw = dict(arm="pp", C=run["rows"] * run["waves"], sib=run["rows"] // (run["prompts"] // run["waves"]), nodes=4,
              cache_gb=4.2, steps=run["steps"], waves=run["waves"], stages=st, prev="distinct")
    q = run["steps"] // 4
    model = [predict(replace(pr, thermal=False), pop, **kw, window=(i * q + 1, (i + 1) * q))["stage_s"][-1] for i in range(4)]
    return {"measured_last_stage_s": meas, "model_last_stage_s": model,
            "measured_shape": [m / meas[-1] for m in meas], "model_shape": [m / model[-1] for m in model]}


def summary_observations(path: Path, pattern: str = "*", arms=("single", "dp", "pp", "hybrid")) -> list[dict]:
    import fnmatch

    obs = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") != "ok" or r.get("arm") not in arms or not r.get("tok_s") or not fnmatch.fnmatch(r["tag"], pattern):
            continue
        o = {"name": r["tag"], "arm": r["arm"], "nodes": int(r.get("nodes") or 1), "C": int(r["C"]),
             "sib": int(r.get("sib") or 1), "steps": int(r["steps"]), "cache_gb": float(r.get("cache_gb") or 4.0),
             "tok_s": float(r["tok_s"]), "read_mb_tok": r.get("read_mb_tok")}
        for k in ("stages", "waves"):
            if r.get(k):
                o[k] = r[k]
        if r.get("hosts") not in (None, ""):
            o["hosts"] = tuple(int(h) for h in str(r["hosts"]).split(","))
        if o["arm"] == "hybrid":
            o["nodes"] = int(r.get("nodes") or 4)
        obs.append(o)
    return obs


def predict_obs(pr: Params, pop: Popularity, o: dict, use_obs_bytes: bool = False) -> dict:
    st = parse_stages(o["stages"]) if o.get("stages") else None
    nodes = o.get("nodes", 1)
    if o["arm"] == "pp" and st is not None:
        nodes = len(st)
    return predict(replace(pr, **o.get("params", {})), pop, o["arm"], o["C"], o["sib"], nodes, o["cache_gb"], o["steps"],
                   o.get("waves"), st, o.get("prev"), o.get("read_mb_tok") if use_obs_bytes else None, o.get("hosts"),
                   o.get("window"), o.get("contexts"))


# ------------------------------------------------------------------------------ fitting


def nelder_mead(f, x0, step: float = 0.4, iters: int = 500, tol: float = 1e-10):
    pts = [np.asarray(x0, float)]
    for i in range(len(x0)):
        x = np.asarray(x0, float).copy()
        x[i] += step
        pts.append(x)
    vals = [f(p) for p in pts]
    for _ in range(iters):
        idx = np.argsort(vals)
        pts, vals = [pts[i] for i in idx], [vals[i] for i in idx]
        if vals[-1] - vals[0] < tol:
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0] + 0.5 * (p - pts[0]) for p in pts]
                vals = [f(p) for p in pts]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


UNIT = {"ov", "eta", "gamma", "lam", "xi"}


def _fit(pr: Params, names: list[str], loss) -> tuple[Params, float]:
    def to_x(p):
        out = []
        for k in names:
            v = min(max(getattr(p, k), 1e-6), 1 - 1e-6) if k in UNIT else max(getattr(p, k), 1e-6)
            out.append(math.log(v / (1 - v)) if k in UNIT else math.log(v))
        return out

    def from_x(x):
        p = replace(pr, **{k: (1 / (1 + math.exp(-v)) if k in UNIT else math.exp(v)) for k, v in zip(names, x)})
        return replace(p, beta=max(p.beta, 1.0))  # every expert keeps a nonzero routing probability

    best = None
    for restart in range(3):
        x0 = to_x(pr if best is None else best[0])
        x, v = nelder_mead(lambda x: loss(from_x(x)), x0, step=0.6 / (restart + 1))
        if best is None or v < best[1]:
            best = (from_x(x), v)
    return best


def _log_err(a: float, b: float) -> float:
    return (math.log(max(a, 1e-9)) - math.log(max(b, 1e-9))) ** 2


def calibrate(pr: Params, pop: Popularity, obs: list[dict], verbose: bool = True, fit_t_fix: bool = False) -> Params:
    """Bytes first (read MB/token), then the compute terms on tok/s with each run's measured bytes, so the
    two fits do not trade errors. Sibling sharing (gamma) is fitted only when sibling runs are present, their
    divergence rate (lam) only when some have no measured contexts, arena survival (xi) only when pipeline
    runs are. Runs with fit_time False count for bytes only. The per-stage fixed cost t_fix keeps its prior
    (scaling.preset_node fixed_s) unless fit_t_fix: every Mac of a pipeline adds it, so a value fitted on
    one host pair carries that pair's quirks into every larger pipeline."""
    has_pp = any(o["arm"] in ("pp", "hybrid") for o in obs)
    sib = [o for o in obs if o["sib"] > 1]
    names_b = (["kappa", "omega", "beta"] + (["gamma"] if sib else []) + (["lam"] if any(not o.get("contexts") for o in sib) else [])
               + (["xi"] if has_pp else []))
    names_t = (["t_fix"] if has_pp and fit_t_fix else []) + ["a_lay", "a_row", "a_exp", "ov"]
    with_bytes = [o for o in obs if o.get("read_mb_tok")]
    timed = [o for o in obs if o.get("fit_time", True)]
    pr, lb = _fit(pr, names_b, lambda p: float(np.mean([_log_err(predict_obs(p, pop, o)["read_mb_tok"], o["read_mb_tok"])
                                                        for o in with_bytes])))
    pr, lt = _fit(pr, names_t, lambda p: float(np.mean([_log_err(predict_obs(p, pop, o, True)["tok_s"], o["tok_s"])
                                                        for o in timed])))
    if verbose:
        print(f"calibrated on {len(obs)} runs ({len(with_bytes)} for bytes, {len(timed)} for time): "
              f"rms log error bytes {math.sqrt(lb):.3f}, time {math.sqrt(lt):.3f}")
        print("  " + "  ".join(f"{k}={getattr(pr, k):.4g}" for k in names_b + names_t))
    return pr


def report(pr: Params, pop: Popularity, obs: list[dict], title: str) -> dict:
    rows = []
    print(f"\n{title}\n{'run':26s} {'tok/s':>8s} {'model':>8s} {'err':>7s} {'MB/tok':>8s} {'model':>8s} {'err':>7s} {'hit':>5s}")
    for o in obs:
        p = predict_obs(pr, pop, o)
        e_t = p["tok_s"] / o["tok_s"] - 1
        e_b = p["read_mb_tok"] / o["read_mb_tok"] - 1 if o.get("read_mb_tok") else None
        rows.append({"name": o["name"], "arm": o["arm"], "C": o["C"], "sib": o["sib"], "cache_gb": o["cache_gb"],
                     "obs_tok_s": o["tok_s"], "model_tok_s": p["tok_s"], "err_tok_s": e_t,
                     "obs_read_mb_tok": o.get("read_mb_tok"), "model_read_mb_tok": p["read_mb_tok"], "err_read": e_b,
                     "hit_rate": p["hit_rate"], "U_per_layer": p["U_per_layer"]})
        eb = f"{100 * e_b:+6.0f}%" if e_b is not None else "      -"
        print(f"{o['name'][:26]:26s} {o['tok_s']:8.2f} {p['tok_s']:8.2f} {100 * e_t:+6.0f}% "
              f"{(o.get('read_mb_tok') or 0):8.1f} {p['read_mb_tok']:8.1f} {eb} {p['hit_rate']:5.2f}")
    ape = [abs(r["err_tok_s"]) for r in rows]
    apb = [abs(r["err_read"]) for r in rows if r["err_read"] is not None]
    s = {"median_ape_tok_s": float(np.median(ape)), "mean_ape_tok_s": float(np.mean(ape)),
         "median_ape_read": float(np.median(apb)) if apb else None, "rows": rows}
    print(f"median |error| tok/s {100 * s['median_ape_tok_s']:.0f}%  (mean {100 * s['mean_ape_tok_s']:.0f}%)"
          + (f"   read MB/tok {100 * s['median_ape_read']:.0f}%" if apb else ""))
    return s


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()

    return {"git": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}


# ------------------------------------------------------------------------------ commands


def cmd_existing(args):
    pop = load_popularity(args.popularity, args.beta)
    base = replace(Params(beta=args.beta), theta=measure_theta(pop))
    obs = paper_observations()
    traj = cli_trajectory()
    cal = [o for o in obs if o["arm"] == "single" or o.get("nodes") == 2] + traj
    held = [o for o in obs if o not in cal]
    out = {"popularity": pop.source, "theta": base.theta, "calibration": [o["name"] for o in cal], "fits": {}}
    if args.reuse:
        out["fits"] = json.loads(Path(args.out).read_text())["fits"]
        print(f"reusing the fits in {args.out}; recomputing the choice and the checks below")
    configs = [] if args.reuse else [(th, tf) for th in (True, False) for tf in (False, True)]
    for thermal, fit_t_fix in configs:
        name = f"thermal_{'on' if thermal else 'off'}{'_tfix_fitted' if fit_t_fix else ''}"
        print(f"\n=== {name}: fit on {len(cal)} runs (1 Mac, 2-Mac pipelines, the 1-Mac CLI run's 4 windows), "
              f"predict {len(held)} (3- and 4-Mac pipelines)")
        pr = calibrate(replace(base, thermal=thermal), pop, cal, fit_t_fix=fit_t_fix)
        fit = report(pr, pop, cal, "in-sample (the CLI windows' times are not fitted: that Air did not overlap reads, ov = 0)")
        test = report(pr, pop, held, "held out")
        out["fits"][name] = {"params": asdict(pr), "in_sample": fit, "held_out": test}
    best = min(out["fits"], key=lambda k: out["fits"][k]["held_out"]["mean_ape_tok_s"])
    out["chosen"] = best
    print(f"\nlowest mean held-out error: {best}")
    pr = Params.from_dict(out["fits"][best]["params"])
    pop = pop.with_beta(pr.beta)

    traj_ov = report(pr, pop, [{k: v for k, v in o.items() if k != "params"} for o in traj],
                     f"the CLI run with the fitted overlap ov = {pr.ov:.2f} instead of 0")
    out["cli_run_fitted_ov"] = traj_ov

    print("\nidentifiability: the same bytes fit without the CLI run, then the CLI run's bytes predicted from its measured contexts")
    short = [o for o in cal if o not in traj]
    names_b = ["kappa", "omega", "beta", "gamma", "lam", "xi"]
    ps, ls = _fit(pr, names_b, lambda p: float(np.mean([_log_err(predict_obs(p, pop, o)["read_mb_tok"], o["read_mb_tok"])
                                                        for o in short if o.get("read_mb_tok")])))
    print(f"  short windows only: rms log error {math.sqrt(ls):.3f}; " + "  ".join(f"{k}={getattr(ps, k):.3g}" for k in names_b))
    errs = []
    for o in traj:
        m = predict_obs(ps, pop.with_beta(ps.beta), o)["read_mb_tok"]
        errs.append(m / o["read_mb_tok"] - 1)
        print(f"  {o['name']:22s} measured {o['read_mb_tok'] * o['C'] / 1e3:6.1f} GB/step  predicted {m * o['C'] / 1e3:6.1f}  {100 * errs[-1]:+5.0f}%")
    out["identifiability"] = {"params_short_windows": {k: getattr(ps, k) for k in names_b}, "rms_log_err_short": math.sqrt(ls),
                              "cli_read_err": errs}

    mar = marathon_check(pr, pop)
    out["marathon"] = mar
    print("\nfour Airs, 100 steps, 64 prompts x 160 samples: last stage's mean seconds per quarter of the run")
    for k in ("measured", "model"):
        print(f"  {k:8s} " + "  ".join(f"{s:5.1f}" for s in mar[f"{k}_last_stage_s"]) + "   over the last quarter: "
              + "  ".join(f"{s:.3f}" for s in mar[f"{k}_shape"]))

    print("\none Air, 4 GB cache: first 8 decode steps vs steps 129-256 (GB read per step, tok/s; dev-Air tok/s with ov = 0)")
    sus = []
    for rows in (256, 1024, 2560):
        for label, sib in (("1 prompt", rows), ("16 prompts", rows // 16), ("distinct", 1)):
            r = {"rows": rows, "workload": label, "sib": sib}
            for tag, win in (("first8", (1, 8)), ("sustained", (129, 256))):
                p = predict(pr, pop, "single", rows, sib, 1, 4.0, 256, window=win)
                q = predict(replace(pr, ov=0.0), pop, "single", rows, sib, 1, 4.0, 256, window=win)
                r[tag] = {"gb_step": p["read_mb_tok"] * rows / 1e3, "tok_s": p["tok_s"], "tok_s_ov0": q["tok_s"]}
            sus.append(r)
            print(f"  {rows:5d} rows {label:10s}: first 8 {r['first8']['gb_step']:6.1f} GB {r['first8']['tok_s']:6.1f} tok/s"
                  f"   sustained {r['sustained']['gb_step']:6.1f} GB {r['sustained']['tok_s']:6.1f} tok/s"
                  f" (ov 0: {r['sustained']['tok_s_ov0']:5.1f})")
    out["sustained"] = sus
    print("\npool vs replicate at the paper's matched B (model, 4 Macs, equal 4.2 GB cache):")
    for label, sib_of in (("shared prefix", lambda B: B), ("distinct prompts", lambda B: 1)):
        for B in (16, 64, 256, 1024, 2560):
            prev = "same" if label == "shared prefix" else "distinct"
            pp = predict(pr, pop, "pp", 4 * B, sib_of(B), 4, 4.2, 12, 4, parse_stages("0-8,9-18,19-29,30-39"), prev)
            dp = predict(pr, pop, "dp", 4 * B, sib_of(B), 4, 4.2, 12)
            print(f"  {label:16s} C={4 * B:6d}: pp {pp['tok_s']:7.1f}  dp {dp['tok_s']:7.1f}  "
                  f"rho = pp/dp = {pp['tok_s'] / dp['tok_s']:.2f}")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"-> {args.out}")


def cmd_calibrate(args):
    pr = Params.load(args.params) if args.params and Path(args.params).exists() else Params()
    pr = replace(pr, beta=args.beta, thermal=not args.no_thermal)
    if args.host_speed:
        pr = replace(pr, host_speed=tuple(json.loads(Path(args.host_speed).read_text())["factors"]))
        print(f"host step-time factors (E0 identical runs): {pr.host_speed}")
    pop = load_popularity(args.popularity, args.beta)
    pr = replace(pr, theta=measure_theta(pop))
    if args.summary:
        obs = summary_observations(Path(args.summary), args.pattern)
    else:
        obs = [o for o in paper_observations() if o["arm"] == "single" or o.get("nodes") == 2]
    pr = calibrate(pr, pop, obs)
    report(pr, pop, obs, "in-sample")
    Path(args.out).write_text(json.dumps({"params": asdict(pr), "popularity": pop.source, "runs": [o["name"] for o in obs],
                                          "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **_git()}, indent=1))
    print(f"-> {args.out}")


def crossover(points: list[dict], a: str, b: str, cache: float) -> int | None:
    """Smallest C at which arm b is at least as fast as arm a (None: never on the grid)."""
    by = {(p["arm"], p["C"]): p for p in points if p["cache_gb"] == cache and p["sib"] == 1}
    for C in sorted({p["C"] for p in points}):
        if (a, C) in by and (b, C) in by and by[(b, C)]["tok_s"] >= by[(a, C)]["tok_s"]:
            return C
    return None


def load_params(path: str) -> tuple[Params, str]:
    src = Path(path)
    if src.exists():
        return Params.load(src), str(src)
    ex = HERE / "existing_fit.json"
    if not ex.exists():
        raise SystemExit(f"no {src} and no {ex}: run `calibrate` (after E0) or `existing` first")
    e = json.loads(ex.read_text())
    print(f"(no {src.name}: using the fit on the paper's logs, {ex.name}; after E0 run `calibrate` and predict again)")
    return Params.from_dict(e["fits"][e["chosen"]]["params"]), str(ex)


def cmd_predict(args):
    pr, source = load_params(args.params)
    pop = load_popularity(args.popularity, pr.beta)
    N = args.nodes
    Cs = [int(c) for c in args.C.split(",")]
    caches = [float(c) for c in args.cache_sweep.split(",")]
    st_n = split_stages(pr, pop.with_beta(pr.beta), N, 1024 / N, 1024 / N, 1, args.cache_gb)
    st_2 = split_stages(pr, pop.with_beta(pr.beta), 2, 1024 / N, 1024 / N, 1, args.cache_gb)
    print(f"stage splits (model minimax at C=1024): PP_STAGES_{N}={stages_spec(st_n)}  PP_STAGES_2={stages_spec(st_2)}")

    def run(arm, C, sib, gb, steps):
        st = st_n if arm == "pp" else st_2 if arm == "hybrid" else None
        return predict(pr, pop, arm, C, sib, N, gb, steps, stages=st)

    pts = [run(arm, C, 1, args.cache_gb, args.steps if C < 4096 else args.steps // 2)
           for C in Cs for arm in ("single", "dp", "pp", "hybrid") if not (arm == "single" and C > 2048)]
    pts += [run(arm, C, 1, gb, args.steps) for C in (256, 1024) for gb in caches if gb != args.cache_gb
            for arm in ("dp", "pp", "hybrid")]
    e2 = [run(arm, 256 if arm != "single" else 64, S, args.cache_gb, 256) for S in (1, 4, 16, 64)
          for arm in ("single", "dp", "pp")]
    cx = {"dp_catches_pp": crossover(pts, "pp", "dp", args.cache_gb),
          "dp_catches_hybrid": crossover(pts, "hybrid", "dp", args.cache_gb),
          "hybrid_catches_pp": crossover(pts, "pp", "hybrid", args.cache_gb)}
    print(f"\n{'arm':7s} {'C':>6s} {'GB':>5s} {'tok/s':>8s} {'TPOT s':>8s} {'MB/tok':>8s} {'U/layer':>8s} {'hit':>6s} {'mem GiB':>8s}")
    for p in pts:
        print(f"{p['arm']:7s} {p['C']:6d} {p['cache_gb']:5.1f} {p['tok_s']:8.1f} {p['tpot_s']:8.1f} {p['read_mb_tok']:8.1f} "
              f"{p['U_per_layer']:8.1f} {p['hit_rate']:6.3f} {p['mem_gib']:7.1f}{'' if p['feasible'] else '!'}")
    print("\npool / replicate ratio rho = pp tok/s / dp tok/s at equal cache:")
    by = {(p["arm"], p["C"]): p for p in pts if p["cache_gb"] == args.cache_gb}
    for C in Cs:
        if ("pp", C) in by and ("dp", C) in by:
            print(f"  C={C:6d}: rho={by[('pp', C)]['tok_s'] / by[('dp', C)]['tok_s']:.2f}  "
                  f"hybrid/dp={by[('hybrid', C)]['tok_s'] / by[('dp', C)]['tok_s']:.2f}")
    print(f"crossover C* (smallest C on the grid where the named arm is at least as fast; None = never): {cx}")
    print("\nE2 siblings, steps 129-256 of 256 (C=256 on the cluster, 64 on one Mac; P = C / S prompts):")
    u1 = {p["arm"]: p["U_per_layer"] for p in e2 if p["sib"] == 1}
    for p in e2:
        p["U_discount"] = u1[p["arm"]] / p["U_per_layer"]
        print(f"  {p['arm']:6s} S={p['sib']:3d}: tok/s {p['tok_s']:7.1f}  MB/tok {p['read_mb_tok']:7.1f}  U/layer {p['U_per_layer']:6.1f}"
              f"  U(S=1)/U(S) {p['U_discount']:.2f}")
    out = {"params": asdict(pr), "params_source": source, "popularity": pop.source,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **_git(),
           "stages": {str(N): stages_spec(st_n), "2": stages_spec(st_2)}, "points": pts, "crossover": cx, "e2": e2}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"-> {args.out}")


def cmd_validate(args):
    pre = json.loads(Path(args.predictions).read_text())
    pr = Params.from_dict(pre["params"])
    pop_src = args.popularity or (None if pre["popularity"].endswith(".json.gz") else pre["popularity"])
    pop = load_popularity(pop_src, pr.beta)
    obs = summary_observations(Path(args.summary), args.pattern)
    for o in obs:
        if "stages" not in o:
            key = str(o["nodes"]) if o["arm"] == "pp" else "2" if o["arm"] == "hybrid" else None
            if key and key in pre["stages"]:
                o["stages"] = pre["stages"][key]
    s = report(pr, pop, obs, f"validation against {args.summary} ({args.pattern})")
    # The deployment rule: at each (C, siblings, cache), does the model pick the arm that was faster? Runs
    # tagged _max (every arm at the largest cache it holds, E0 limits) are compared with each other.
    meas, model = {}, {}
    for o, r in zip(obs, s["rows"]):
        key = (o["C"], o["sib"], -1.0 if "_max" in o["name"] else o["cache_gb"])
        meas.setdefault(key, {}).setdefault(o["arm"], []).append(o["tok_s"])
        model.setdefault(key, {})[o["arm"]] = r["model_tok_s"]
    meas = {k: {a: float(np.mean(v)) for a, v in per.items()} for k, per in meas.items()}
    picks = []
    for key in sorted(meas):
        arms = [a for a in meas[key] if a in ("dp", "pp", "hybrid")]
        if len(arms) < 2:
            continue
        best_m = max(arms, key=lambda a: model[key][a])
        best_o = max(arms, key=lambda a: meas[key][a])
        regret = 1 - meas[key][best_m] / meas[key][best_o]
        picks.append({"C": key[0], "sib": key[1], "cache_gb": key[2], "model_pick": best_m, "best": best_o, "regret": regret,
                      "measured": meas[key], "model": {a: model[key][a] for a in arms}})
        gb = "max" if key[2] < 0 else f"{key[2]:.1f}"
        print(f"  C={key[0]:5d} sib={key[1]:3d} {gb:>4s} GB: model picks {best_m:6s} measured best {best_o:6s} "
              f"(throughput lost by following the model {100 * regret:.0f}%)")
    if picks:
        acc = np.mean([p["model_pick"] == p["best"] for p in picks])
        print(f"decision accuracy {100 * acc:.0f}% over {len(picks)} settings, mean regret "
              f"{100 * np.mean([p['regret'] for p in picks]):.1f}%")
        pp_wins = [p for p in picks if p["measured"].get("pp", 0) > max(v for a, v in p["measured"].items() if a != "pp")]
        print(f"K2: the 4-stage pipeline was fastest in {len(pp_wins)} of {len(picks)} settings")
    k1 = s["median_ape_tok_s"] <= 0.25
    print(f"K1 (median |error| <= 25%): {'pass' if k1 else 'FAIL'}")
    s.update(picks=picks, k1_pass=bool(k1))
    Path(args.out).write_text(json.dumps(s, indent=1))
    print(f"-> {args.out}")


# ------------------------------------------------------------------------------ limits (THEORY.md section 6)


MIN_CACHE_GB = 1.2  # cache_plan.plan_cache refuses budgets under 1.07 GiB


def store_gb() -> float:
    """Every expert of every layer once: the most one decode step can read."""
    return sum(N_EXP * F.expert_layout_for(L, N_LAYERS).stride for L in range(N_LAYERS)) / 1e9


def uniform_popularity() -> Popularity:
    """Every expert equally likely. For independent rows sum_e 1 - (1 - q_e)^n is largest at uniform q (it
    is concave in q), so with kappa = 1 its bytes bound any batch of distinct prompts; load-balanced routing
    over many unrelated prompts approaches it."""
    return Popularity(np.ones((N_LAYERS, N_EXP)), np.full(N_LAYERS, N_EXP / TOP_K), 0.0, "uniform")


def one_mac(pr: Params, pop: Popularity, b: float, S: float = 1, cache_gb: float = 4.0, ov: float | None = None,
            io: bool = True) -> dict:
    """One Mac decoding b rows of b / S prompts, siblings fully diverged. ov overrides the overlap (1: reads
    fully hidden behind compute); io=False leaves only compute and the fixed cost."""
    p = pr if ov is None else replace(pr, ov=ov)
    j = eval_job(p, pop, b=b, P=b / S, S=S, stages=[tuple(range(N_LAYERS))], W=1, prev="next", cache_gb=cache_gb,
                 read_scale=None if io else 1e-12)
    return {"tok_s": b / j["period_s"], "step_s": j["period_s"], "gb_step": j["stage_read_gb"][0], "U": j["U_per_layer"]}


def expert_parallel(pr: Params, pop: Popularity, C: float, N: int, cache_gb: float = 4.0, ov: float | None = None) -> dict:
    """N Macs, each owning 1/N of every layer's experts and the attention and KV of C / N rows. Every step all
    C rows route through one sweep of the store split over N SSDs; each row's MoE input and output cross the
    links (dim 5120 bf16 each way) to the Macs that own its experts."""
    p = pr if ov is None else replace(pr, ov=ov)
    U, _, R = stage_bytes(p, pop, tuple(range(N_LAYERS)), N * cache_gb, C, 1, "next")
    fan = (N - 1) * (1 - (1 - 1 / N) ** TOP_K)
    comm = N_LAYERS * (2 * p.comm_lat_s + C / N * fan * 2 * 5120 * 2 / (p.link_gbs * 1e9))
    per, _ = period(p, [(stage_work(p, N_LAYERS, C / N, sum(U) / N), R / N)], 1, comm)
    return {"tok_s": C / per, "step_s": per, "gb_step_mac": R / N / 1e9, "comm_s": comm}


def cmd_limits(args):
    pr, source = load_params(args.params)
    pop = load_popularity(args.popularity, pr.beta).with_beta(pr.beta)
    routings = {"trace": (pr, pop), "uniform": (replace(pr, kappa=1.0), uniform_popularity())}
    store, p0, N, lo = store_gb(), pr.prompt_tokens, args.nodes, MIN_CACHE_GB
    ALL = tuple(range(N_LAYERS))
    even = [tuple(range(i * N_LAYERS // N, (i + 1) * N_LAYERS // N)) for i in range(N)]

    def pp_rows(gb, pos):
        return min(max_rows(pr, s, N, gb, pos) for s in even)

    out = {"params_source": source, "store_gb": store, "sweep_s": store / pr.bw_gbs, **_git()}
    print(f"store {store:.1f} GB: one sweep {store / pr.bw_gbs:.1f} s at {pr.bw_gbs} GB/s; memory budget {pr.budget_gib} GiB "
          f"= {pr.base_gib} resident + expert cache + rows; a row holds {kv_mib(ALL, 0):.3f} MiB of rings + "
          f"{(kv_mib(ALL, 1) - kv_mib(ALL, 0)) * 1024:.3f} KiB per position + {pr.act_mib_row} MiB of activations")

    print("\nmost rows one Air holds (KV allocated for prompt + output positions up front; paged = for the mean, "
          f"prompt {p0:.0f} + half the output; {lo} GB is about the smallest expert cache the engine accepts)")
    mem = []
    for pos in (300, 556, 1068, 2000, 4000, 8000, 16000):
        paged = p0 + (pos - p0) / 2 if pos > p0 else pos
        r = {"positions": pos, "row_mib": kv_mib(ALL, pos) + pr.act_mib_row,
             "rows_4gb": max_rows(pr, ALL, 1, 4.0, pos), "rows_min_cache": max_rows(pr, ALL, 1, lo, pos),
             "rows_paged_min_cache": max_rows(pr, ALL, 1, lo, paged), f"pp{N}_rows_per_wave_4gb": pp_rows(4.0, pos)}
        mem.append(r)
        print(f"  {pos:6d} positions: {r['row_mib']:5.2f} MiB/row   cache 4 GB {r['rows_4gb']:5d}   {lo} GB {r['rows_min_cache']:5d}"
              f"   paged + {lo} GB {r['rows_paged_min_cache']:5d}   pp{N}, rows per wave (4 GB) {r[f'pp{N}_rows_per_wave_4gb']:5d}")
    out["memory"] = mem

    short = p0 + 256
    bmax4, bmax_lo = max_rows(pr, ALL, 1, 4.0, short), max_rows(pr, ALL, 1, lo, short)
    print(f"\none Air, distinct prompts, {short:.0f} positions: GB read per step; tok/s with the fitted overlap ov = {pr.ov:.2f} / "
          "reads fully hidden / no overlap; compute only (thermal steady state)")
    air = []
    for name, (p, pp) in routings.items():
        for b, gb in ((64, 4.0), (256, 4.0), (1024, 4.0), (bmax4, 4.0), (bmax_lo, lo)):
            fit, hid, no = (one_mac(p, pp, b, 1, gb, ov) for ov in (None, 1.0, 0.0))
            comp = one_mac(p, pp, b, 1, gb, io=False)
            bal = (fit["gb_step"] / p.bw_gbs) / (comp["step_s"] / b)
            r = {"routing": name, "rows": b, "cache_gb": gb, "gb_step": fit["gb_step"], "tok_s": fit["tok_s"],
                 "tok_s_hidden": hid["tok_s"], "tok_s_no_overlap": no["tok_s"], "tok_s_compute": comp["tok_s"],
                 "balance_rows": bal}
            air.append(r)
            print(f"  {name:7s} {b:5d} rows ({gb:.1f} GB cache): {r['gb_step']:6.1f} GB  {r['tok_s']:5.1f} / {r['tok_s_hidden']:5.1f}"
                  f" / {r['tok_s_no_overlap']:5.1f} tok/s   compute only {r['tok_s_compute']:5.1f}   reads = compute at {bal:5.0f} rows")
    unthrottled = one_mac(replace(pr, thermal=False), pop, 4096, 1, 4.0, io=False)["tok_s"]
    out.update(one_air=air, compute_cap_unthrottled=unthrottled)
    print(f"  compute cap without DVFS (4096 rows): {unthrottled:.1f} tok/s")

    print("\nlong outputs, one Air, uniform routing: rows, tok/s with the fitted overlap / reads hidden, and hours per sample")
    p, pp = routings["uniform"]
    lng = []
    for pos in (1068, 2000, 4000, 8000, 16000):
        for label, b, gb in (("static, 4 GB", max_rows(pr, ALL, 1, 4.0, pos), 4.0),
                             (f"paged, {lo} GB", max_rows(pr, ALL, 1, lo, p0 + (pos - p0) / 2), lo)):
            fit, hid = one_mac(p, pp, b, 1, gb), one_mac(p, pp, b, 1, gb, 1.0)
            r = {"positions": pos, "alloc": label, "rows": b, "tok_s": fit["tok_s"], "tok_s_hidden": hid["tok_s"],
                 "step_s": fit["step_s"], "sample_h": (pos - p0) * fit["step_s"] / 3600}
            lng.append(r)
            print(f"  {pos:6d} positions {label:12s}: {b:5d} rows  {r['tok_s']:5.1f} / {r['tok_s_hidden']:5.1f} tok/s"
                  f"   {r['step_s']:5.1f} s/step  {r['sample_h']:6.1f} h per sample")
    out["long_outputs"] = lng

    print(f"\nsiblings, fully diverged (fitted routing, gamma = {pr.gamma:.2f}): U per layer, tok/s, and U(S=1) / U(S); "
          f"no batch can beat S^(1 - gamma)")
    sib = []
    for b in (64, 256, 1024, bmax4):
        base_u = one_mac(pr, pop, b, 1)["U"]
        for S in (1, 4, 16, 64):
            r = one_mac(pr, pop, b, S)
            sib.append({"rows": b, "S": S, "U": r["U"], "tok_s": r["tok_s"], "U_discount": base_u / r["U"],
                        "bound": S ** (1 - pr.gamma)})
            print(f"  {b:5d} rows S={S:3d}: U {r['U']:6.1f}  {r['tok_s']:5.1f} tok/s  discount {base_u / r['U']:4.2f}"
                  f"  (bound {S ** (1 - pr.gamma):4.2f})")
    out["siblings"] = sib

    pos = p0 + args.quality_steps
    b_dp, b_pp = max_rows(pr, ALL, 1, 4.0, pos), pp_rows(4.0, pos)
    per = args.prompts / N
    print(f"\n{N} Airs, distinct prompts, {pos:.0f} positions: dp {b_dp} rows per Mac, pp{N} {b_pp} rows per wave, "
          f"expert parallel (ep) {N} x {b_dp} rows; then {args.prompts} prompts x {args.quality_steps} steps "
          f"({per:.0f} rows per Mac) as an upper bound on the makespan (every row runs to the budget)")
    clu = []
    for name, (p, pp) in routings.items():
        dp = N * one_mac(p, pp, b_dp)["tok_s"]
        pl = predict(p, pp, "pp", N * b_pp, 1, N, 4.0, args.quality_steps, waves=N, stages=even)["tok_s"]
        ep = expert_parallel(p, pp, N * b_dp, N)
        dp_job, ep_job = one_mac(p, pp, per), expert_parallel(p, pp, args.prompts, N)
        pre = prefill_s(p, per)
        r = {"routing": name, "dp_tok_s": dp, "pp_tok_s": pl, "ep_tok_s": ep["tok_s"], "ep_comm_s": ep["comm_s"],
             "job_dp_step_s": dp_job["step_s"], "job_ep_step_s": ep_job["step_s"], "prefill_h": pre / 3600,
             "job_dp_h": (pre + args.quality_steps * dp_job["step_s"]) / 3600,
             "job_ep_h": (pre + args.quality_steps * ep_job["step_s"]) / 3600}
        clu.append(r)
        print(f"  {name:7s} at the memory limit: dp {dp:6.1f}  pp{N} {pl:6.1f}  ep {ep['tok_s']:6.1f} tok/s "
              f"(ep links {ep['comm_s']:.1f} s/step)")
        print(f"  {name:7s} job: dp {dp_job['step_s']:5.1f} s/step -> {r['job_dp_h']:5.1f} h   ep {ep_job['step_s']:5.1f} s/step"
              f" -> {r['job_ep_h']:5.1f} h   (prefill {r['prefill_h']:.1f} h of each)")
    out["cluster"] = clu
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"-> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("existing")
    a.add_argument("--popularity", default=None, help="routing.py stats JSON or a .json.gz trace (default: paper's M3 trace)")
    a.add_argument("--beta", type=float, default=64.0, help="starting value; fitted")
    a.add_argument("--out", default=str(HERE / "existing_fit.json"))
    a.add_argument("--reuse", action="store_true", help="keep the fits already in --out, redo only the choice and the checks")
    c = sub.add_parser("calibrate")
    c.add_argument("--summary", default="", help="results/summary.jsonl (default: the paper's 1- and 2-Mac logs)")
    c.add_argument("--pattern", default="e0_cal_*")
    c.add_argument("--popularity", default=None)
    c.add_argument("--params", default="", help="start from these parameters")
    c.add_argument("--beta", type=float, default=64.0, help="starting value; fitted")
    c.add_argument("--no-thermal", action="store_true")
    c.add_argument("--host-speed", default="", help="results/e0_hosts.json: per-Mac step-time factors")
    c.add_argument("--out", default=str(PARAMS))
    p = sub.add_parser("predict")
    p.add_argument("--params", default=str(PARAMS))
    p.add_argument("--popularity", default=None)
    p.add_argument("--nodes", type=int, default=4)
    p.add_argument("--C", default="16,32,64,128,256,512,1024,2048,4096,8192")
    p.add_argument("--cache-gb", type=float, default=4.0)
    p.add_argument("--cache-sweep", default="4,6,8,10")
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--out", default=str(PREDICTIONS))
    v = sub.add_parser("validate")
    v.add_argument("summary")
    v.add_argument("--predictions", default=str(PREDICTIONS))
    v.add_argument("--popularity", default=None)
    v.add_argument("--pattern", default="e1_*")
    v.add_argument("--out", default=str(HERE / "validation_e1.json"))
    m = sub.add_parser("limits")
    m.add_argument("--params", default=str(PARAMS))
    m.add_argument("--popularity", default=None)
    m.add_argument("--nodes", type=int, default=4)
    m.add_argument("--prompts", type=int, default=3200, help="the graded suite (E3)")
    m.add_argument("--quality-steps", type=int, default=768, help="E3's decode budget (config.sh QUALITY_STEPS)")
    m.add_argument("--out", default=str(HERE / "limits.json"))
    args = ap.parse_args()
    {"existing": cmd_existing, "calibrate": cmd_calibrate, "predict": cmd_predict, "validate": cmd_validate,
     "limits": cmd_limits}[args.cmd](args)


if __name__ == "__main__":
    main()
