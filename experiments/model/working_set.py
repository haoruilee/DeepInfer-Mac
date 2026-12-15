"""Trace-calibrated working-set model of out-of-core MoE decode on 1-N laptops (THEORY.md, section 2).

  existing   fit on the paper's 1-Mac and 2-Mac logs (paper/logs), predict its 3- and 4-Mac logs
  calibrate  fit the free parameters on E0 calibration runs -> experiments/model/params.json
  predict    the E1/E2 grid (single / dp / pp / hybrid x C x cache x siblings), the pool-vs-replicate
             crossover C* and the stage splits to run -> experiments/model/predictions_e1.json
             (commit it before E1 starts: it is the pre-registration)
  validate   predictions vs results/summary.jsonl (experiments/analysis/collect.py): error per run, median
             absolute percentage error (kill criterion K1) and how often the model picks the faster arm

  .venv/bin/python experiments/model/working_set.py existing
  .venv/bin/python experiments/model/working_set.py calibrate --summary experiments/results/summary.jsonl \
        --pattern 'e0_cal_*' --popularity experiments/results/routing_stats_e0.json
  .venv/bin/python experiments/model/working_set.py predict
  .venv/bin/python experiments/model/working_set.py validate experiments/results/summary.jsonl

The model. A wave-step runs b rows, drawn from P prompts (S = b / P rows each), through one stage's layers.
  working set  U_l(n) = sum_e 1 - (1 - q_le)^n distinct experts at layer l. q_le is the probability that a
               token routes to expert e (sum_e q_le = top_k), from a routing trace smoothed with beta pseudo-
               tokens; n = kappa P S^gamma effective independent routings (siblings of one prompt share
               experts: gamma = 0 identical, 1 independent).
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
from deepinfer_mac.scaling import preset_node  # noqa: E402
from routing import slab_groups  # noqa: E402

N_LAYERS, N_EXP, TOP_K = 40, 384, 6
TRACE_M3 = REPO / "paper" / "logs" / "expert_trace_m3.json.gz"
LOGS = REPO / "paper" / "logs"
PARAMS = HERE / "params.json"
PREDICTIONS = HERE / "predictions_e1.json"


@dataclass
class Params:
    kappa: float = 1.0        # effective independent routings per distinct prompt
    gamma: float = 0.2        # sibling sharing exponent: S siblings of a prompt count as S^gamma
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
    row_mb: float = 3.43       # KV + activations per decoded row over all layers
    budget_gib: float = 21.0
    prompt_tokens: float = 300.0
    prefill_tok_s: float = 55.0
    prefill_chunk_s: float = 120.0  # one prefill chunk sweeps nearly every expert once
    prefill_chunk: int = 64
    host_speed: tuple = ()     # step-time multiplier of each Mac (HOSTS order) from E0's identical runs; () = all 1

    @classmethod
    def load(cls, path: Path) -> "Params":
        d = json.loads(Path(path).read_text())
        d = d.get("params", d)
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


def n_eff(pr: Params, P: float, S: float) -> float:
    return pr.kappa * P * max(1.0, S) ** pr.gamma


_STAGE_CACHE: dict = {}


def stage_bytes(pr: Params, pop: Popularity, layers: tuple[int, ...], cache_gb: float, P: float, S: float,
                prev: str, W: int = 1) -> tuple[list[float], list[float], float]:
    """-> (U per layer, hits per layer, bytes read) for one wave-step of a stage owning `layers`.

    prev: what this layer saw since this wave's last visit. "next" = the same rows one token earlier
    (one wave), "distinct" = the other W - 1 waves, of different prompts, "same" = the other W - 1
    waves, siblings of the same prompts. Cross-wave anchors keep what earlier waves loaded."""
    key = (pop.source, pop.beta, pr.kappa, pr.gamma, pr.theta, pr.eta, pr.xi, pr.omega, pr.arena_req, layers, cache_gb,
           P, S, prev, W)
    if key not in _STAGE_CACHE:
        if len(_STAGE_CACHE) > 200_000:
            _STAGE_CACHE.clear()
        _STAGE_CACHE[key] = _stage_bytes(pr, pop, layers, cache_gb, P, S, prev, W)
    return _STAGE_CACHE[key]


def _stage_bytes(pr, pop, layers, cache_gb, P, S, prev, W):
    n = n_eff(pr, P, S)
    m = max(1, W - 1)
    n_prev, n_u = {"next": (n, n * (1 + pr.theta)),
                   "distinct": (m * n, (m + 1) * n),
                   "same": (n_eff(pr, P, m * S), n_eff(pr, P, (m + 1) * S))}[prev]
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
             prev: str, cache_gb: float, obs_read_mb_tok: float | None = None, speeds: list[float] | None = None) -> dict:
    """One pipeline (one Mac when there is one stage) decoding W waves of b rows; speeds[s] is the
    step-time multiplier of stage s's Mac. With obs_read_mb_tok the stages' bytes are scaled to the
    measured total (used to fit the compute terms)."""
    hops = len(stages) - 1
    comm = (hops * (pr.comm_lat_s + b * pr.comm_kb_row * 1e3 / (pr.link_gbs * 1e9)) + pr.comm_lat_s) if hops else 0.0
    ev = [stage_bytes(pr, pop, lay, cache_gb, P, S, prev, W) for lay in stages]
    R = [r for _, _, r in ev]
    model_mb_tok = sum(R) / b / 1e6
    if obs_read_mb_tok:
        R = [r * obs_read_mb_tok / max(model_mb_tok, 1e-9) for r in R]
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


def memory_gib(pr: Params, n_layers: int, rows_resident: float, rows_wave: float, cache_gb: float) -> float:
    f = n_layers / N_LAYERS
    rows = 0.5 * rows_resident * f + 0.5 * rows_wave  # half KV (all resident rows, own layers), half activations
    return pr.base_gib - pr.dense_gib * (1 - f) + cache_gb + rows * pr.row_mb / 1024


def prefill_s(pr: Params, prompts_per_mac: float) -> float:
    chunks = math.ceil(prompts_per_mac / max(1, pr.prefill_chunk))
    return chunks * pr.prefill_chunk_s + prompts_per_mac * pr.prompt_tokens / pr.prefill_tok_s


def predict(pr: Params, pop: Popularity, arm: str, C: int, sib: int = 1, nodes: int = 4, cache_gb: float = 4.0,
            steps: int = 128, waves: int | None = None, stages: list[tuple[int, ...]] | None = None,
            prev: str | None = None, obs_read_mb_tok: float | None = None, hosts: tuple | None = None) -> dict:
    """Cluster-level steady decode of C concurrent rows (C / sib distinct prompts). hosts: the Macs in
    rank order (default 0..nodes-1; hybrid pipelines are consecutive pairs), for pr.host_speed."""
    pop = pop.with_beta(pr.beta)
    if arm in ("single", "dp"):
        n = 1 if arm == "single" else nodes
        b = C / n
        hs = tuple(hosts) if hosts else ((None,) if arm == "single" else tuple(range(n)))
        kw = dict(b=b, P=b / sib, S=sib, stages=[tuple(range(N_LAYERS))], W=1, prev=prev or "next", cache_gb=cache_gb,
                  obs_read_mb_tok=obs_read_mb_tok)
        by_f = {f: eval_job(pr, pop, **kw, speeds=[f]) for f in {pr.speed(h) for h in hs}}
        jobs = [by_f[pr.speed(h)] for h in hs]
        rate = sum(b / j["period_s"] for j in jobs)
        tpot, slowest = C / rate, max(j["period_s"] for j in jobs)
        r = jobs[0]
        mem = memory_gib(pr, N_LAYERS, b, b, cache_gb)
        pre = prefill_s(pr, b / sib)
        st = None
    elif arm in ("pp", "hybrid"):
        n = nodes if arm == "pp" else 2
        W = waves or (n if arm == "pp" else 2)
        b = C / W if arm == "pp" else C / nodes
        P = b / sib
        prev = prev or ("distinct" if P >= 1 else "same")
        st = stages or split_stages(pr, pop, n, b, P, sib, cache_gb, prev, W)
        hs = tuple(hosts) if hosts else tuple(range(nodes if arm == "hybrid" else len(st)))
        groups = [hs[i:i + len(st)] for i in range(0, len(hs), len(st))] if arm == "hybrid" else [hs]
        jobs = [eval_job(pr, pop, b=b, P=P, S=sib, stages=st, W=W, prev=prev, cache_gb=cache_gb,
                         obs_read_mb_tok=obs_read_mb_tok, speeds=[pr.speed(h) for h in g]) for g in groups]
        rate = sum(W * b / j["period_s"] for j in jobs)
        tpot = float(np.mean([j["period_s"] for j in jobs]))
        slowest = max(j["period_s"] for j in jobs)
        r = jobs[0]
        mem = max(memory_gib(pr, len(s), W * b, b, cache_gb) for s in st)
        pre = prefill_s(pr, W * b / sib / n)
    else:
        raise ValueError(arm)
    out = {"arm": arm, "nodes": nodes if arm != "single" else 1, "C": C, "sib": sib, "cache_gb": cache_gb,
           "steps": steps, "tok_s": rate, "tpot_s": tpot, "read_mb_tok": r["read_mb_tok"],
           "U_per_layer": r["U_per_layer"], "hit_rate": r["hit_rate"], "stage_s": r["stage_s"],
           "stage_read_gb": r["stage_read_gb"], "mem_gib": mem, "feasible": mem <= pr.budget_gib,
           "prefill_s": pre, "makespan_s": pre + steps * slowest}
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
    return predict(pr, pop, o["arm"], o["C"], o["sib"], nodes, o["cache_gb"], o["steps"], o.get("waves"), st,
                   o.get("prev"), o.get("read_mb_tok") if use_obs_bytes else None, o.get("hosts"))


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


UNIT = {"ov", "eta", "gamma", "xi"}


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
    two fits do not trade errors. Sibling sharing (gamma) is fitted only when sibling runs are present,
    arena survival (xi) only when pipeline runs are. The per-stage fixed cost t_fix keeps its prior
    (scaling.preset_node fixed_s) unless fit_t_fix: every Mac of a pipeline adds it, so a value fitted on
    one host pair carries that pair's quirks into every larger pipeline."""
    has_pp = any(o["arm"] in ("pp", "hybrid") for o in obs)
    names_b = ["kappa", "omega", "beta"] + (["gamma"] if any(o["sib"] > 1 for o in obs) else []) + (["xi"] if has_pp else [])
    names_t = (["t_fix"] if has_pp and fit_t_fix else []) + ["a_lay", "a_row", "a_exp", "ov"]
    with_bytes = [o for o in obs if o.get("read_mb_tok")]
    pr, lb = _fit(pr, names_b, lambda p: float(np.mean([_log_err(predict_obs(p, pop, o)["read_mb_tok"], o["read_mb_tok"])
                                                        for o in with_bytes])))
    pr, lt = _fit(pr, names_t, lambda p: float(np.mean([_log_err(predict_obs(p, pop, o, True)["tok_s"], o["tok_s"])
                                                        for o in obs])))
    if verbose:
        print(f"calibrated on {len(obs)} runs: rms log error bytes {math.sqrt(lb):.3f}, time {math.sqrt(lt):.3f}")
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
    cal = [o for o in obs if o["arm"] == "single" or o.get("nodes") == 2]
    held = [o for o in obs if o not in cal]
    out = {"popularity": pop.source, "theta": base.theta, "calibration": [o["name"] for o in cal], "fits": {}}
    for thermal in (True, False):
        for fit_t_fix in (False, True):
            name = f"thermal_{'on' if thermal else 'off'}{'_tfix_fitted' if fit_t_fix else ''}"
            print(f"\n=== {name}: fit on {len(cal)} runs (1 Mac, 2-Mac pipelines), predict {len(held)} (3- and 4-Mac pipelines)")
            pr = calibrate(replace(base, thermal=thermal), pop, cal, fit_t_fix=fit_t_fix)
            fit = report(pr, pop, cal, "in-sample")
            test = report(pr, pop, held, "held out")
            out["fits"][name] = {"params": asdict(pr), "in_sample": fit, "held_out": test}
    best = min(out["fits"], key=lambda k: out["fits"][k]["held_out"]["median_ape_tok_s"])
    out["chosen"] = best
    print(f"\nlower held-out error: {best}")
    pr = Params(**out["fits"][best]["params"])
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


def cmd_predict(args):
    src = Path(args.params)
    if src.exists():
        pr, source = Params.load(src), str(src)
    else:
        ex = HERE / "existing_fit.json"
        if not ex.exists():
            raise SystemExit(f"no {src} and no {ex}: run `calibrate` (after E0) or `existing` first")
        e = json.loads(ex.read_text())
        pr, source = Params(**e["fits"][e["chosen"]]["params"]), str(ex)
        print(f"(no {src.name}: using the fit on the paper's logs, {ex.name}; after E0 run `calibrate` and predict again)")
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
    print("\nE2 siblings (C=256 on the cluster, 64 on one Mac; P = C / S prompts):")
    for p in e2:
        print(f"  {p['arm']:6s} S={p['sib']:3d}: tok/s {p['tok_s']:7.1f}  MB/tok {p['read_mb_tok']:7.1f}  U/layer {p['U_per_layer']:6.1f}")
    out = {"params": asdict(pr), "params_source": source, "popularity": pop.source,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **_git(),
           "stages": {str(N): stages_spec(st_n), "2": stages_spec(st_2)}, "points": pts, "crossover": cx, "e2": e2}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"-> {args.out}")


def cmd_validate(args):
    pre = json.loads(Path(args.predictions).read_text())
    pr = Params(**{k: v for k, v in pre["params"].items() if k in {f.name for f in fields(Params)}})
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
        print(f"K2: the 4-stage pipeline was fastest in {len(pp_wins)} of {len(picks)} settings"
              + (" -> pooling never paid: report the predicted negative result" if not pp_wins else ""))
    k1 = s["median_ape_tok_s"] <= 0.25
    print(f"K1 (median |error| <= 25%): {'pass' if k1 else 'FAIL -> present the model as descriptive only'}")
    s.update(picks=picks, k1_pass=bool(k1))
    Path(args.out).write_text(json.dumps(s, indent=1))
    print(f"-> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("existing")
    a.add_argument("--popularity", default=None, help="routing.py stats JSON or a .json.gz trace (default: paper's M3 trace)")
    a.add_argument("--beta", type=float, default=64.0, help="starting value; fitted")
    a.add_argument("--out", default=str(HERE / "existing_fit.json"))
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
    args = ap.parse_args()
    {"existing": cmd_existing, "calibrate": cmd_calibrate, "predict": cmd_predict, "validate": cmd_validate}[args.cmd](args)


if __name__ == "__main__":
    main()
