"""Routing working sets from PIPE_ROUTE_TRACE files (scripts/routing_trace.py).

  python experiments/analysis/routing.py stats results/e2_* [--out results/routing_stats.json]
  python experiments/analysis/routing.py replay results/e6_trace_x --cache-gb 3,4.5 --policies lru,lfu,partition,cycle,opt

stats, per run: distinct experts per layer per decode step U (and U / rows, the expert reads one
row costs before caching), the U(b) curve from random row subsets, per-layer routing perplexity,
and for sibling workloads (group_rows > 1) the per-prompt distinct count against the same number
of rows drawn from different prompts, as a function of decode step (the sibling discount).

replay: the decode demand stream (each layer's distinct experts of each wave-step, in execution
order) through cache policies at the runtime's slab capacities (deepinfer_mac.cache_plan), with
the experts of the running layer protected, as the store does. Reports hit rate and GB read per
step. "opt" is Belady's MIN over the same stream: an upper bound for any online policy.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import load_trace, trace_files  # noqa: E402

N_EXPERTS = 384


def merged_steps(files: list[str]):
    """Traces of one job (a pipeline writes one per rank) -> meta, {(wave, step): {layer: (full|None, uniq)}}."""
    steps: dict = defaultdict(dict)
    meta = None
    for f in files:
        t = load_trace(f)
        meta = meta or t.meta
        for c, full, uniq in zip(t.calls, t.full, t.uniq):
            if int(c[0]) != 1:  # decode only
                continue
            steps[(int(c[1]), int(c[2]))][int(c[3])] = (full, uniq)
    return meta, dict(sorted(steps.items()))


def jobs_in(run_dir: str | Path) -> dict[str, list[str]]:
    jobs = defaultdict(list)
    for f in trace_files(run_dir):
        jobs[Path(f).name.rsplit(".r", 1)[0]].append(f)
    return dict(jobs)


# ------------------------------------------------------------------------------ stats


def _distinct(a: np.ndarray) -> int:
    v = a.reshape(-1)
    return int(np.unique(v[v < 65535]).size)


def stats(files: list[str], bs=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024), reps: int = 4, seed: int = 0) -> dict:
    meta, steps = merged_steps(files)
    g = int(meta.get("group_rows", 1))
    rng = np.random.default_rng(seed)
    U, U2, rows_seen = defaultdict(list), defaultdict(list), []
    ks = sorted({k for _, k in steps})
    second_half = set(ks[len(ks) // 2:])
    curve = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: np.zeros(N_EXPERTS, np.int64))
    sib = defaultdict(lambda: defaultdict(list))  # step -> {"within": [], "across": []}
    for (w, k), layers in steps.items():
        for L, (full, uniq) in layers.items():
            U[L].append(int(uniq.size))
            if k in second_half:
                U2[L].append(int(uniq.size))
            if full is None:
                continue
            R = full.shape[0]
            rows_seen.append(R)
            v = full.reshape(-1)
            counts[L] += np.bincount(v[v < N_EXPERTS].astype(np.int64), minlength=N_EXPERTS)
            for b in bs:
                if b > R:
                    break
                for _ in range(reps if b < R else 1):
                    curve[b][L].append(_distinct(full[rng.choice(R, b, replace=False)]))
            if g > 1 and R >= 2 * g:
                n_groups = R // g
                within = [_distinct(full[i * g : (i + 1) * g]) for i in range(n_groups)]
                across = []
                for _ in range(min(n_groups, 8)):
                    pick = rng.choice(n_groups, min(g, n_groups), replace=False) * g + rng.integers(0, g, size=min(g, n_groups))
                    across.append(_distinct(full[pick]))
                sib[k]["within"].append(float(np.mean(within)))
                sib[k]["across"].append(float(np.mean(across)))
    ppl = {}
    for L, c in counts.items():
        p = c / max(1, c.sum())
        nz = p[p > 0]
        ppl[L] = float(np.exp(-(nz * np.log(nz)).sum()))
    R = int(np.median(rows_seen)) if rows_seen else 0
    out = {
        "meta": {k: meta.get(k) for k in ("rows", "waves", "group_rows", "steps", "temp", "prompt_file", "layers")},
        "rows": R,
        "U_mean": float(np.mean([np.mean(v) for v in U.values()])) if U else None,
        "U_mean_second_half": float(np.mean([np.mean(v) for v in U2.values()])) if U2 else None,
        "U_per_layer": {int(L): float(np.mean(v)) for L, v in sorted(U.items())},
        "reads_per_row": float(np.mean([np.mean(v) for v in U.values()]) / max(1, R)) if U else None,
        "U_curve": {int(b): float(np.mean([np.mean(v) for v in per.values()])) for b, per in sorted(curve.items())},
        "U_curve_uniform": {int(b): N_EXPERTS * (1 - (1 - 6 / N_EXPERTS) ** b) for b in sorted(curve)},
        "perplexity_mean": float(np.mean(list(ppl.values()))) if ppl else None,
        "perplexity_per_layer": {int(L): v for L, v in sorted(ppl.items())},
        "popularity": {int(L): c.tolist() for L, c in sorted(counts.items())},
    }
    if sib:
        ks = sorted(sib)
        out["sibling"] = {
            "group_rows": g,
            "by_step": {int(k): {"within": float(np.mean(sib[k]["within"])), "across": float(np.mean(sib[k]["across"]))} for k in ks},
        }
        half = ks[len(ks) // 2 :]
        wi = float(np.mean([np.mean(sib[k]["within"]) for k in half]))
        ac = float(np.mean([np.mean(sib[k]["across"]) for k in half]))
        out["sibling"]["discount_second_half"] = ac / wi if wi else None
    return out


# ------------------------------------------------------------------------------ replay


def slab_groups(layers: list[int], cache_gb: float, n_layers: int = 40) -> list[tuple[list[int], int, int, int]]:
    """-> [(layers of one slab, slots, record bytes, request limit)] as ExpertStore.replan_for_keys
    plans them for a batch stage owning `layers`."""
    from deepinfer_mac import format as F
    from deepinfer_mac.cache_plan import plan_cache

    lays = {f"L{i:02d}": F.expert_layout_for(i, n_layers) for i in layers}
    budget = int(cache_gb * (1 << 30))
    max_req = 16 if budget >= sum(4 * 16 * lay.stride for lay in set(lays.values())) else 6
    plan = plan_cache(lays, budget, max_req, max_batch=24)
    out = []
    for lay, p in plan.items():
        out.append(([int(k[1:]) for k, v in lays.items() if v == lay], p.slots, lay.stride, p.request_limit))
    return out


class Cache:
    def __init__(self, cap: int, policy: str, n_pos: int, layers_in_slab: int, half_life: float = 4.0, p0: float = 6 / 384):
        self.cap, self.policy, self.n = cap, policy, n_pos
        self.lru: OrderedDict = OrderedDict()
        self.rate: dict = {}
        self.lam, self.p0 = 0.5 ** (1 / half_life), p0
        self.sweep, self.at = 0, -1
        self.quota = max(1, cap // max(1, layers_in_slab))

    def _p(self, k):
        r, t = self.rate.get(k, (self.p0, self.sweep))
        return max(r * self.lam ** (self.sweep - t), 1e-4)

    def touch(self, pos: int, keys):
        if pos < self.at:
            self.sweep += 1
        self.at = pos
        for k in keys:
            self.rate[k] = (self._p(k) * self.lam + (1 - self.lam), self.sweep)

    def victim(self, protect, layer_of, incoming_layer):
        cands = [k for k in self.lru if k not in protect]
        if not cands:
            return None
        if self.policy == "lru":
            return cands[0]
        if self.policy == "lfu":
            return min(cands, key=self._p)
        if self.policy == "partition":
            held = defaultdict(int)
            for k in self.lru:
                held[k[0]] += 1
            if held[incoming_layer] >= self.quota:
                own = [k for k in cands if k[0] == incoming_layer]
                if own:
                    return own[0]
            over = [k for k in cands if held[k[0]] > self.quota]
            return (over or cands)[0]
        # cycle: largest expected next use, E = dist + n (1 - p) / p
        return max(cands, key=lambda k: ((layer_of[k[0]] - self.at) % self.n or self.n) + self.n * (1 - self._p(k)) / self._p(k))


def demand_stream(steps: dict, layers: list[int]):
    """Execution order of one stage: wave-steps in order, its layers in order within each."""
    for (w, k), per in steps.items():
        for L in layers:
            if L in per:
                yield (w, k), L, per[L][1].tolist()


def replay(files: list[str], cache_gb: float, policy: str, layers: list[int] | None = None) -> dict:
    meta, steps = merged_steps(files)
    present = sorted({L for per in steps.values() for L in per})
    layers = present if layers is None else [L for L in layers if L in present]
    groups = slab_groups(layers, cache_gb)
    pos = {L: i for i, L in enumerate(layers)}
    stream = list(demand_stream(steps, layers))
    hits = misses = 0
    read = 0.0
    for g_layers, slots, stride, _ in groups:
        gset = set(g_layers)
        sub = [(ws, L, ids) for ws, L, ids in stream if L in gset]
        if policy == "opt":
            h, m = _belady(sub, slots)
        else:
            c = Cache(slots, policy, len(layers), len(g_layers))
            h = m = 0
            for _, L, ids in sub:
                keys = [(L, e) for e in ids]
                protect = set(keys)
                for key in keys:
                    if key in c.lru:
                        h += 1
                        c.lru.move_to_end(key)
                        continue
                    m += 1
                    if len(c.lru) >= c.cap:
                        v = c.victim(protect, pos, L)
                        if v is None:
                            continue  # everything resident is needed now: stream it through
                        del c.lru[v]
                    c.lru[key] = True
                c.touch(pos[L], keys)
        hits += h
        misses += m
        read += m * stride
    n_steps = max(1, len(steps))
    return {"policy": policy, "cache_gb": cache_gb, "layers": [layers[0], layers[-1]] if layers else None,
            "hit_rate": hits / max(1, hits + misses), "gb_per_wave_step": read / 1e9 / n_steps,
            "slabs": [(len(gl), s) for gl, s, _, _ in groups]}


def _belady(sub, cap: int) -> tuple[int, int]:
    seq = [(L, e) for _, L, ids in sub for e in ids]
    bounds, i = [], 0
    for _, L, ids in sub:
        bounds.append((i, i + len(ids)))
        i += len(ids)
    nxt = [0] * len(seq)
    last: dict = {}
    for j in range(len(seq) - 1, -1, -1):
        nxt[j] = last.get(seq[j], 1 << 60)
        last[seq[j]] = j
    resident: dict = {}
    heap: list = []
    h = m = 0
    for a, b in bounds:
        protect = set(seq[a:b])
        for j in range(a, b):
            key = seq[j]
            if key in resident:
                h += 1
            else:
                m += 1
                if len(resident) >= cap:
                    stash = []
                    while heap:
                        nu, k = heapq.heappop(heap)
                        nu = -nu
                        if resident.get(k) != nu:
                            continue
                        if k in protect:
                            stash.append((-nu, k))
                            continue
                        del resident[k]
                        break
                    for item in stash:
                        heapq.heappush(heap, item)
                    if len(resident) >= cap:
                        continue
            resident[key] = nxt[j]
            heapq.heappush(heap, (-nxt[j], key))
    return h, m


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("stats")
    a.add_argument("runs", nargs="+")
    a.add_argument("--out", default="")
    b = sub.add_parser("replay")
    b.add_argument("runs", nargs="+")
    b.add_argument("--cache-gb", default="4")
    b.add_argument("--policies", default="lru,lfu,partition,cycle,opt")
    b.add_argument("--stages", default="", help="layer ranges to replay separately, e.g. 0-9,10-19,20-29,30-39")
    b.add_argument("--out", default="")
    args = ap.parse_args()

    res = {}
    for run in args.runs:
        for job, files in jobs_in(run).items():
            key = f"{Path(run).name}/{job}"
            if args.cmd == "stats":
                res[key] = stats(files)
                r = res[key]
                print(f"{key}: rows {r['rows']}  U {r['U_mean']:.1f}  reads/row {r['reads_per_row']:.2f}  "
                      f"ppl {r['perplexity_mean']:.1f}" + (f"  sibling discount {r['sibling']['discount_second_half']:.2f}"
                                                          if r.get("sibling") else ""))
            else:
                ranges = [tuple(int(x) for x in s.split("-")) for s in args.stages.split(",")] if args.stages else [None]
                res[key] = []
                for rg in ranges:
                    lay = list(range(rg[0], rg[1] + 1)) if rg else None
                    for gb in [float(x) for x in args.cache_gb.split(",")]:
                        for pol in args.policies.split(","):
                            r = replay(files, gb, pol, lay)
                            res[key].append(r)
                            print(f"{key} layers {r['layers']} {gb:.1f} GB {pol:9s} hit {r['hit_rate']:.3f}  "
                                  f"{r['gb_per_wave_step']:.2f} GB/wave-step")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
