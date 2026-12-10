"""Offline study: how far can two Macs push DeepInfer-Mac decode? Replays recorded routing
(scripts/expert_trace.py) under two questions.

A. Single-stream latency with two machines. Both Macs hold the full weights on their own SSD, so
   any expert can be read by either. Per decode step and layer, the critical path is the slower
   machine's read; the study compares
     single      one Mac, one cache of CAP bytes (the runtime's cycle policy)
     ep-home     expert e of layer l lives on node (e + l) % 2; each node caches its own half
     ep-dynamic  cached experts are served where cached; misses go to the node with less to
                 read in this layer (ties to the home node) and are cached there
   and reports critical-path bytes per token = sum over layers of max(node bytes).

B. Aggregate throughput with batching. B independent streams decoded in lockstep read each
   layer's union of experts once per step, so expert bytes per token fall as the union
   saturates. Streams are sampled from the recorded steps of different prompts (independence is
   a pessimistic assumption: real batches of similar requests share more experts).

Usage: cluster_study.py TRACE.json.gz [OUT.json]   env CAP_GB=4.5 SSD_GBS=2.9 NODES=2
"""

import gzip
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

d = json.load(gzip.open(sys.argv[1], "rt"))
OUT = sys.argv[2] if len(sys.argv) > 2 else None
CAP = float(os.environ.get("CAP_GB", "4.5")) * 1e9
SSD = float(os.environ.get("SSD_GBS", "2.9")) * 1e9
NL, NE = 40, 384
nbytes = {int(k): v for k, v in d["record_bytes"].items() if k.isdigit()}
LAYER_TOTAL = sum(nbytes[l] * NE for l in range(NL))


def steps(run):
    """-> list over decode steps of {layer: [experts]} (routed experts, all 40 layers)."""
    out = []
    for s in run["decode"]:
        out.append({int(l): v[0] for l, v in s["layers"].items() if l.isdigit() and int(l) < NL})
    return out


RUNS = {r["case"]: steps(r) for r in d["runs"]}


class Cycle:
    """Byte-capacity expected-next-use cache (same rule as the runtime's cycle policy)."""

    def __init__(self, cap, hl=8.0, p0=6 / 384):
        self.cap, self.used, self.c = cap, 0, set()
        self.lam, self.p0, self.rate = 0.5 ** (1 / hl), p0, {}

    def _p(self, k, step):
        r, t = self.rate.get(k, (self.p0, step))
        return max(r * self.lam ** (step - t), 1e-4)

    def enu(self, k, step, cur):
        return ((k[0] - cur) % NL or NL) + NL * (1 - self._p(k, step)) / self._p(k, step)

    def touch(self, k, step):
        self.rate[k] = (self._p(k, step) * self.lam + (1 - self.lam), step)

    def has(self, k):
        return k in self.c

    def insert(self, k, step, cur):
        b = nbytes[k[0]]
        while self.used + b > self.cap:
            victim = max(self.c, key=lambda v: self.enu(v, step, cur))
            if self.enu(k, step, cur) > self.enu(victim, step, cur):
                return
            self.c.remove(victim)
            self.used -= nbytes[victim[0]]
        self.c.add(k)
        self.used += b


def replay(run, mode, nodes=2, cap=CAP):
    caches = [Cycle(cap) for _ in range(nodes if mode != "single" else 1)]
    crit = tot = hits = acc = 0
    for step, layers in enumerate(run):
        for l in range(NL):
            load = [0] * len(caches)
            for e in layers[l]:
                k = (l, e)
                for c in caches:
                    c.touch(k, step)
                acc += 1
                if mode == "single":
                    n = 0
                elif mode == "ep-home":
                    n = (e + l) % nodes
                else:  # ep-dynamic
                    held = [i for i, c in enumerate(caches) if c.has(k)]
                    if held:
                        n = held[0]
                    else:
                        home = (e + l) % nodes
                        n = min(range(nodes), key=lambda i: (load[i], i != home))
                if caches[n].has(k):
                    hits += 1
                    continue
                load[n] += nbytes[l]
                caches[n].insert(k, step, l)
            crit += max(load)
            tot += sum(load)
    T = len(run)
    return {"crit_GB_per_tok": crit / T / 1e9, "total_GB_per_tok": tot / T / 1e9,
            "hit_rate": hits / acc}


def part_a():
    res = {}
    for mode, nodes in [("single", 1), ("ep-home", 2), ("ep-dynamic", 2), ("ep-home", 4),
                        ("ep-dynamic", 4)]:
        rows = [replay(r, mode, nodes) for r in RUNS.values()]
        key = f"{mode}x{nodes}"
        res[key] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        print(f"A {key:14s} crit {res[key]['crit_GB_per_tok']:.2f} GB/tok  total "
              f"{res[key]['total_GB_per_tok']:.2f}  hit {res[key]['hit_rate']:.1%}")
    # the same total cache on one machine, to separate "more cache" from "more SSDs"
    rows = [replay(r, "single", 1, cap=2 * CAP) for r in RUNS.values()]
    res["single-2xcache"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print(f"A single 2xcache  crit {res['single-2xcache']['crit_GB_per_tok']:.2f} GB/tok")
    return res


def part_b(rng=random.Random(0)):
    pool = [s for r in RUNS.values() for s in r]
    res = {}
    print(f"B whole-model expert bytes {LAYER_TOTAL/1e9:.0f} GB")
    for B in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        trials = []
        for _ in range(8 if B <= 256 else 3):
            batch = [rng.choice(pool) for _ in range(B)]
            step_bytes = sum(len({e for s in batch for e in s[l]}) * nbytes[l] for l in range(NL))
            trials.append(step_bytes)
        sb = float(np.mean(trials))
        res[B] = {"GB_per_step": sb / 1e9, "GB_per_tok": sb / B / 1e9,
                  "io_tok_s_per_ssd": B * SSD / sb}
        print(f"B batch {B:5d}: {sb/1e9:7.1f} GB/step  {sb/B/1e9:6.3f} GB/tok  "
              f"I/O ceiling {B*SSD/sb:7.2f} tok/s per SSD")
    return res


out = {"cap_GB": CAP / 1e9, "ssd_GBs": SSD / 1e9, "A": part_a(), "B": part_b()}
if OUT:
    json.dump(out, open(OUT, "w"), indent=1)
