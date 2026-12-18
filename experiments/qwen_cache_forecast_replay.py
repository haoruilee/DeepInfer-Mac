"""Demand-only cache replay of the held-out Qwen residual-forecast traces.

The two pinned groups, real layer order and observed routes are identical
across arms. Forecasts can change retention, never the demand stream. The
oracle uses future routes solely to bound the attainable hit rate.
"""

import argparse
import json
from pathlib import Path

import numpy as np


POP4 = np.array([i.bit_count() for i in range(16)])


def replay(routes, forecasts, capacity, policy, *, interval=4, horizon=24, warmup=8):
    steps, layers, k = routes.shape
    experts = 128
    prior, decay = k / experts, 0.5**0.25
    cache = np.zeros((layers, experts), bool)
    pinned = np.zeros_like(cache)
    anchors = np.zeros_like(cache)
    recent = np.zeros_like(cache, dtype=np.uint8)
    ema = np.zeros_like(cache, dtype=np.float32)
    rate = np.full(cache.shape, prior, np.float32)
    last = np.full(cache.shape, -1, np.int32)
    flat_l = np.arange(layers).repeat(experts)
    flat_e = np.tile(np.arange(experts), layers)
    pins = []
    anchor_count = max(0, (capacity-80)//layers)
    use_anchors = policy == "cycle-anchors"
    plan = np.full(cache.shape, -1, np.int16)
    distance = np.zeros(layers, np.int32)
    seen = np.zeros((horizon+1, 2))
    successes = np.zeros_like(seen)
    d = np.arange(horizon+1)
    rank_prior = np.stack([np.maximum(.55, .98-.01*d), np.maximum(.28, .78-.012*d)], axis=1)
    if policy == "oracle":
        beyond = steps*layers+layers
        next_use = np.full(cache.shape, beyond, np.int32)
        successors = np.empty((steps, layers, k), np.int32)
        for t in range(steps-1, -1, -1):
            for l in range(layers-1, -1, -1):
                ids = routes[t, l]
                successors[t, l] = next_use[l, ids]
                next_use[l, ids] = t*layers+l
    hits = np.zeros(steps, np.int32)
    for t in range(steps):
        for l in range(layers):
            ids = routes[t, l]
            active = np.zeros(experts, bool)
            active[ids] = True
            if policy == "oracle":
                next_use[l, ids] = successors[t, l]
            if distance[l]:
                rank, dist = plan[l], distance[l]
                successes[dist] += ((active & (rank >= 0) & (rank < 4)).sum(),
                                    (active & (rank >= 4)).sum())
                seen[dist] += 4
                distance[l], plan[l] = 0, -1
            if policy.startswith("forecast") and l % interval == 0:
                for ahead in range(1, min(horizon, layers-l-1)+1):
                    predicted = forecasts[f"d{ahead}-mix-0.5"][t, l]
                    plan[l+ahead] = -1
                    plan[l+ahead, predicted] = np.arange(k)
                    distance[l+ahead] = ahead
            if use_anchors and anchor_count:
                recent[l] = ((recent[l] << 1) | active) & 15
                ema[l] *= .85
                ema[l, ids] += .15
                candidates = np.flatnonzero(cache[l] | active)
                value = POP4[recent[l, candidates]]*10 + ema[l, candidates]*5 + anchors[l, candidates]*.5
                chosen = candidates[np.argsort(-value, kind="stable")[:anchor_count]]
                anchors[l] = False
                anchors[l, chosen] = True

            old = np.where(last[l, ids] < 0, prior, rate[l, ids]*decay**(t-last[l, ids]))
            rate[l, ids] = old*decay + 1-decay
            last[l, ids] = t
            hits[t] += cache[l, ids].sum()
            evict = int(cache.sum() + (~cache[l, ids]).sum() - capacity)
            if evict > 0:
                protect = pinned.copy()
                protect[l, ids] = True
                eligible = cache & ~protect
                if use_anchors and (eligible & ~anchors).sum() >= evict:
                    eligible &= ~anchors
                candidates = np.flatnonzero(eligible.ravel())
                cl, ce = flat_l[candidates], flat_e[candidates]
                until = (cl-l) % layers
                until[until == 0] = layers
                p = np.maximum(np.where(last[cl, ce] < 0, prior,
                                        rate[cl, ce]*decay**(t-last[cl, ce])), 1e-4)
                if policy == "oracle":
                    value = next_use[cl, ce]
                elif policy.startswith("cycle"):
                    value = until + layers*(1-p)/p
                else:
                    q = p.copy()
                    predicted = distance[cl] > 0
                    dist = distance[cl[predicted]]
                    rank = plan[cl[predicted], ce[predicted]]
                    precision = (successes[dist] + 16*rank_prior[dist]) / (seen[dist] + 16)
                    recall = precision.mean(axis=1)
                    q[predicted] = np.where(rank >= 0,
                                             precision[np.arange(len(dist)), (rank >= 4).astype(int)],
                                             p[predicted]*(1-recall)/(1-prior))
                    if policy == "forecast-blended":
                        q = .85*p + .15*q
                        value = until + layers*(1-q)/p
                    else:
                        gamma = .6
                        # Discounted first reuse, with one forecast-conditioned
                        # visit followed by a geometric recurrence process.
                        value = -gamma**(until/layers)*(q + (1-q)*gamma*p/(1-gamma*(1-p)))
                victims = candidates[np.argpartition(value, -evict)[-evict:]]
                cache.ravel()[victims] = False
            cache[l, ids] = True
            pins.append((l, ids))
            pinned[l, ids] = True
            if len(pins) > 2:
                ll, ii = pins.pop(0)
                pinned[ll, ii] = False
    return float(hits[warmup:].sum()/(k*layers*(steps-warmup)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with (args.directory / "horizon-traces.jsonl").open() as f:
        next(f)
        records = [json.loads(line) for line in f]
    for record in records:
        routes = np.asarray([[v["route"][0] for v in s] for s in record["routes"]])
        with np.load(args.directory/f'{record["case"]}-forecasts.npz') as data:
            forecasts = {name: data[name] for name in data.files if name.endswith("mix-0.5")}
        for capacity in (202, 404, 808):
            hit = {name: replay(routes, forecasts, capacity, name)
                   for name in ("cycle-anchors", "cycle", "forecast-blended", "forecast-utility", "oracle")}
            print(json.dumps(dict(case=record["case"], slots=capacity, hit_rate=hit)), flush=True)


if __name__ == "__main__":
    main()
