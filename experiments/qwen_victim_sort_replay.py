"""Offline CPU replay benchmark for ExpertStore._cycle_victims (Issue #12 comment #14).

Uses `paper/logs/dec18-ssd-decode/routing-traces.jsonl` (4 cases, 8 warmup + 71 timed steps)
to verify 100% exact victim ordering against a naive full-score reference and measure
interleaved wall-clock speedup at configurable slab slot budgets (default: 202 and 1,618).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import heapq
import json
from pathlib import Path
import time

from deepinfer_mac.store import ExpertStore


def _make_dummy_store(layers: list[str]) -> ExpertStore:
    s = object.__new__(ExpertStore)
    s._pos = {k: i for i, k in enumerate(layers)}
    s._sweep, s._at = 0, -1
    s._rate = {}
    s._lam = 0.5 ** (1 / 4.0)
    s._p0 = 8 / 128
    s._cycle_term = {}
    s._cycle_sweep = -1
    s._cycle_n = -1
    s._cycle_lam = s._lam
    s._cycle_p0 = s._p0
    s._cycle_default_term = 0.0
    s._layer_dist = {}
    s._layer_dist_at = None
    s._layer_dist_n = -1
    return s


def _naive_cycle_victims(s: ExpertStore, candidates, limit: int):
    n = len(s._pos)

    def enu(item):
        k = item[0]
        p = s._p(k)
        return ((s._pos[k[0]] - s._at) % n or n) + n * (1 - p) / p

    return heapq.nlargest(limit, candidates, key=enu)


def _load_cases(trace_path: Path):
    cases = []
    with trace_path.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("case"):
                demand = [[(f"L{v['layer']:02d}", v["route"][0]) for v in step] for step in r["routes"]]
                cases.append((r["case"], demand))
    return cases


def run_replay(cases, slots: int, variant: str, *, warmup: int = 8, check_exact: bool = False):
    total_s = 0.0
    total_calls = 0
    for name, demand in cases:
        layers = [k for k, _ in demand[0]]
        s = _make_dummy_store(layers)
        lru: OrderedDict[tuple[str, int], int] = OrderedDict()
        pins: list[set[int]] = [set(), set()]
        free = list(range(slots))
        for step_idx, step in enumerate(demand):
            for key, ids in step:
                s._touch(key, ids)
                protect = pins[0] | pins[1] | {lru[(key, e)] for e in ids if (key, e) in lru}
                missing = [e for e in dict.fromkeys(ids) if (key, e) not in lru]
                if missing:
                    if free:
                        take = min(len(missing), len(free))
                        for e in missing[:take]:
                            sl = free.pop()
                            lru[(key, e)] = sl
                            protect.add(sl)
                        missing = missing[take:]
                    if missing:
                        cands = [(k, sl) for k, sl in lru.items() if sl not in protect]
                        lim = len(missing)
                        t0 = time.perf_counter()
                        if variant == "naive":
                            victims = _naive_cycle_victims(s, cands, lim)
                        else:
                            victims = s._cycle_victims(cands, lim)
                        dt = time.perf_counter() - t0
                        if check_exact:
                            ref = _naive_cycle_victims(s, cands, lim)
                            assert victims == ref, f"Mismatch on {name} step={step_idx} key={key}"
                        if step_idx >= warmup:
                            total_s += dt
                            total_calls += 1
                        for (vk, vslot), e in zip(victims, missing, strict=True):
                            del lru[vk]
                            lru[(key, e)] = vslot
                for e in ids:
                    lru.move_to_end((key, e))
                pins = [pins[1], {lru[(key, e)] for e in ids}]
    return total_calls, total_s * 1000.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trace",
        nargs="?",
        type=Path,
        default=Path("paper/logs/dec18-ssd-decode/routing-traces.jsonl"),
    )
    parser.add_argument("--slots", type=int, nargs="+", default=[202, 1618])
    parser.add_argument("--warmup", type=int, default=8)
    args = parser.parse_args()
    cases = _load_cases(args.trace)
    for slots in args.slots:
        run_replay(cases, slots, "cached", warmup=args.warmup, check_exact=True)
        r1_naive = run_replay(cases, slots, "naive", warmup=args.warmup)
        r1_cached = run_replay(cases, slots, "cached", warmup=args.warmup)
        r2_cached = run_replay(cases, slots, "cached", warmup=args.warmup)
        r2_naive = run_replay(cases, slots, "naive", warmup=args.warmup)
        print(
            json.dumps(
                {
                    "slots": slots,
                    "timed_calls": r1_naive[0],
                    "exact_match": True,
                    "round1_ms": {
                        "naive": round(r1_naive[1], 1),
                        "cached": round(r1_cached[1], 1),
                        "delta_pct": round((r1_cached[1] / r1_naive[1] - 1.0) * 100.0, 1),
                        "speedup": round(r1_naive[1] / r1_cached[1], 2),
                    },
                    "round2_ms": {
                        "naive": round(r2_naive[1], 1),
                        "cached": round(r2_cached[1], 1),
                        "delta_pct": round((r2_cached[1] / r2_naive[1] - 1.0) * 100.0, 1),
                        "speedup": round(r2_naive[1] / r2_cached[1], 2),
                    },
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
