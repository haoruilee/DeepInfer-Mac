"""Offline replay of recorded expert routing (scripts/expert_trace.py) against cache policies.

Follows MFlashKV's planner study (Sec. 6) for experts instead of KV blocks:
  * reuse: how much of a layer's expert set the next decode step reselects;
  * scope: one LRU pool per slab layout shared by its layers (the runtime) vs. per-layer partitions;
  * policy: LRU vs. frequency-aware policies vs. Belady's optimum (an upper bound);
  * worst layer: per-layer decode hit rates;
  * warm-up: seeding the cache from the experts the last prompt rows chose;
  * lookahead: recall of layer l+d's experts predicted by layer l+d's router on layer l's input.
Each run starts from an empty cache, as recorded. Hit rates count decode accesses only (the
demand stream after the first sampled token); speculation and pins are not modelled.

Usage: expert_policies.py TRACE.json[.gz] [OUT.json]
  env SCALES=0.5,1,2  capacities relative to the recorded slabs; POLICIES=lru,opt  a subset;
  WARMUP=0  skip the warm-up study
"""

import gzip
import json
import sys
from collections import Counter, OrderedDict, defaultdict

import numpy as np

d = json.load((gzip.open if sys.argv[1].endswith(".gz") else open)(sys.argv[1], "rt"))
OUT = sys.argv[2] if len(sys.argv) > 2 else None
slab_of, cap_of, layers_of = {}, {}, {}
for s_i, s in enumerate(d["slabs"]):
    layers = [x for x in s["layers"] if isinstance(x, int)]
    for x in layers:
        slab_of[x] = s_i
    cap_of[s_i], layers_of[s_i] = s["slots"], layers
nbytes = {int(k): v for k, v in d["record_bytes"].items() if k.isdigit()}


def accesses(run):
    """-> list of (is_decode, layer, expert, step), one per demanded expert, in order. A step is
    one decode token; layer 0's first call opens a new step."""
    out, step = [], -1
    for ph, layer, ids in run["stream"]:
        if ph == "decode" and layer == 0 and (not out or out[-1][1] != 0):
            step += 1
        for e in ids:
            out.append((ph == "decode", layer, e, step))
    return out


class Policy:
    """A cache of `cap` entries; `access` returns hit/miss and updates state."""

    def __init__(self, cap):
        self.cap = cap


class LRU(Policy):
    def __init__(self, cap):
        super().__init__(cap)
        self.c = OrderedDict()

    def access(self, k, t):
        if k in self.c:
            self.c.move_to_end(k)
            return True
        if len(self.c) >= self.cap:
            self.c.popitem(last=False)
        self.c[k] = 1
        return False

    def seed(self, keys):
        """Warm-up: keep `keys` (in rank order, up to capacity) and fill the rest with the
        previous contents in recency order; seeded keys are most recent. -> entries loaded."""
        keys = list(dict.fromkeys(keys))[: self.cap]
        old = [k for k in self.c if k not in set(keys)]
        loaded = sum(k not in self.c for k in keys)
        keep = old[max(0, len(old) - (self.cap - len(keys))):]
        self.c = OrderedDict((k, 1) for k in keep + keys)
        return loaded


class LFUDecay(Policy):
    """Score = exponentially decayed access count (half-life `hl` accesses to this cache); the
    lowest score is evicted. Ties go to the least recent."""

    def __init__(self, cap, hl):
        super().__init__(cap)
        self.c, self.g, self.lam = {}, Counter(), 0.5 ** (1 / hl)

    def _score(self, k, t):
        s, t0 = self.g.get(k, (0.0, t))
        return s * self.lam ** (t - t0)

    def access(self, k, t):
        s = self._score(k, t) + 1.0
        self.g[k] = (s, t)
        if k in self.c:
            self.c[k] = t
            return True
        if len(self.c) >= self.cap:
            victim = min(self.c, key=lambda v: (self._score(v, t), self.c[v]))
            del self.c[victim]
        self.c[k] = t
        return False


class TwoQ(Policy):
    """Simplified 2Q: newcomers enter a FIFO probation queue (25%); a hit there promotes to the
    protected LRU. Ghost entries remember recent probation evictions."""

    def __init__(self, cap):
        super().__init__(cap)
        self.a1 = OrderedDict()
        self.am = OrderedDict()
        self.ghost = OrderedDict()
        self.kin = max(1, cap // 4)

    def access(self, k, t):
        if k in self.am:
            self.am.move_to_end(k)
            return True
        if k in self.a1:
            del self.a1[k]
            self.am[k] = 1
            self._trim()
            return True
        if k in self.ghost:
            del self.ghost[k]
            self.am[k] = 1
        else:
            self.a1[k] = 1
        self._trim()
        return False

    def _trim(self):
        while len(self.a1) + len(self.am) > self.cap:
            if len(self.a1) > self.kin or not self.am:
                v, _ = self.a1.popitem(last=False)
                self.ghost[v] = 1
                if len(self.ghost) > self.cap:
                    self.ghost.popitem(last=False)
            else:
                self.am.popitem(last=False)


class Cycle(Policy):
    """Expected-next-use eviction for the layer cycle. Decode visits layers 0..N-1 once per
    token, so an expert of layer l can next be used when l comes around again: in
    dist = (l - current) mod N layers (N for the current layer), and then only with the
    probability p that its layer routes to it. Its expected next use is dist + N (1 - p) / p
    layers; evict the largest. p is a decayed per-expert use rate (half-life `hl` steps) with a
    prior `p0` = top-k / experts. LRU instead evicts the layer visited longest ago -- the one
    about to be visited -- which is why LRU collapses once capacity is below one sweep."""

    N = 40
    clock = [0, 0]  # (step, layer) of the access being served; set by replay()
    hints: dict = {}  # key -> probability from lookahead predictions; set by replay() at decode

    def __init__(self, cap, hl=8.0, p0=6 / 384, use_hints=False):
        super().__init__(cap)
        self.use_hints = use_hints
        self.c, self.lam, self.p0 = {}, 0.5 ** (1 / hl), p0
        self.rate = {}  # key -> (ema, step)

    def _p(self, k, step):
        r, t = self.rate.get(k, (self.p0, step))
        return max(r * self.lam ** (step - t), 1e-4)

    def access(self, k, t):
        step, cur = self.clock
        r = self._p(k, step) * self.lam + (1 - self.lam)
        self.rate[k] = (r, step)
        if k in self.c:
            return True
        if len(self.c) >= self.cap:
            def enu(v):
                dist = (v[0] - cur) % self.N or self.N
                p = self._p(v, step)
                if self.use_hints:
                    p = max(p, Cycle.hints.get(v, 0.0))
                return dist + self.N * (1 - p) / p
            victim = max(self.c, key=enu)
            if enu(k) > enu(victim):  # bypass: insert cold, i.e. reuse the slot right after use
                return False
            del self.c[victim]
        self.c[k] = 1
        return False


class OPT(Policy):
    """Belady: evict the entry whose next use lies farthest in the future (needs `nxt`)."""

    def __init__(self, cap, nxt):
        super().__init__(cap)
        self.c, self.nxt = {}, nxt

    def access(self, k, t):
        n = self.nxt[t]
        if k in self.c:
            self.c[k] = n
            return True
        if len(self.c) >= self.cap:
            victim = max(self.c, key=self.c.get)
            if self.c[victim] < n:  # bypass: the newcomer is needed later than everything cached
                return False
            del self.c[victim]
        self.c[k] = n
        return False


RECALL = {1: 0.72, 2: 0.66, 3: 0.60}  # measured below; hints use the mean recall by distance


def next_use(seq):
    nxt, last = [0] * len(seq), {}
    for i in range(len(seq) - 1, -1, -1):
        nxt[i] = last.get(seq[i], 1 << 60)
        last[seq[i]] = i
    return nxt


def replay(run, make, scale=1.0, partition=False, warm=0):
    """Hit statistics of one run. `make(cap, seq)` builds a cache over one access sequence.
    partition: split each slab's capacity among its layers. warm: at the first decode access,
    insert (cold) the experts chosen by the last `warm` prompt rows of each layer, most-used
    first, round-robin over layers, up to the free capacity (LRU only)."""
    acc = accesses(run)
    if partition:
        scope = {x: ("L", x) for x in slab_of}
        cap = {("L", x): max(6, int(cap_of[slab_of[x]] * scale / len(layers_of[slab_of[x]]))) for x in slab_of}
    else:
        scope = {x: ("S", slab_of[x]) for x in slab_of}
        cap = {("S", s): int(cap_of[s] * scale) for s in cap_of}
    seqs = defaultdict(list)
    for i, (_, layer, e, _) in enumerate(acc):
        seqs[scope[layer]].append(i)
    caches, pos = {}, {}
    for sc, idx in seqs.items():
        caches[sc] = make(cap[sc], [(acc[i][1], acc[i][2]) for i in idx])
        for j, i in enumerate(idx):
            pos[i] = j
    hits = defaultdict(lambda: [0, 0])
    step_hits = defaultdict(lambda: [0, 0])
    warmed = not warm
    stats = {"warm_loaded": 0}
    pstep, prev, hint_at = 0, None, None
    Cycle.hints = {}
    dsteps = [x["layers"] for x in run["decode"] if x["phase"] == "decode"]
    preds = {(t, int(li)): v[1] for t, L in enumerate(dsteps) for li, v in L.items()}
    for i, (dec, layer, e, step) in enumerate(acc):
        if prev is not None and layer < prev:
            pstep += 1  # a new sweep over the layers (a decode token or a prefill chunk)
        prev = layer
        if dec and not warmed:
            warmed = True
            stats["warm_loaded"] = _warm(run, caches, scope, warm)
        Cycle.clock[:] = [pstep, layer]
        if dec and (step, layer) != hint_at:
            hint_at = (step, layer)
            Cycle.hints = {}
            for src in range(max(0, layer - 3), layer + 1):  # predictions made up to now
                for dd, pl in enumerate(preds.get((step, src), []), 1):
                    if src + dd > layer:
                        for e2 in pl:
                            Cycle.hints[(src + dd, e2)] = max(Cycle.hints.get((src + dd, e2), 0.0), RECALL[dd])
        h = caches[scope[layer]].access((layer, e), pos[i])
        if dec:
            hits[layer][0] += h
            hits[layer][1] += 1
            step_hits[step][0] += h
            step_hits[step][1] += 1
    return hits, step_hits, stats


def _warm(run, caches, scope, warm):
    """Rank each layer's experts by use in its last `warm` prompt rows; interleave layers by rank
    (MFlashKV caps preloads per layer by quota; here the slab capacity caps them)."""
    ranked = {}
    for layer, rows in run["tail"].items():
        c = Counter(e for r in rows[-warm:] for e in r)
        ranked[int(layer)] = [e for e, _ in c.most_common()]
    per_scope = defaultdict(list)
    for r in range(max(map(len, ranked.values()), default=0)):
        for layer in sorted(ranked):
            if r < len(ranked[layer]):
                per_scope[scope[layer]].append((layer, ranked[layer][r]))
    # seed() keeps the last keys most recent: reverse so the best-ranked survive longest
    return sum(caches[sc].seed(keys[::-1][-caches[sc].cap:]) for sc, keys in per_scope.items())


def total(h):
    a = sum(v[0] for v in h.values())
    n = sum(v[1] for v in h.values())
    return a / max(n, 1)


def per_layer(h):
    return {x: h[x][0] / h[x][1] for x in sorted(h) if h[x][1]}


POLICIES = {
    "lru": lambda cap, seq: LRU(cap),
    "2q": lambda cap, seq: TwoQ(cap),
    "lfu-decay-1k": lambda cap, seq: LFUDecay(cap, 1000),
    "lfu-decay-5k": lambda cap, seq: LFUDecay(cap, 5000),
    "cycle-hl2": lambda cap, seq: Cycle(cap, 2),
    "cycle-hl4": lambda cap, seq: Cycle(cap, 4),
    "cycle-hl16": lambda cap, seq: Cycle(cap, 16),
    "cycle-hl64": lambda cap, seq: Cycle(cap, 64),
    "cycle-hl4+lookahead": lambda cap, seq: Cycle(cap, 4, use_hints=True),
    "opt": lambda cap, seq: OPT(cap, next_use(seq)),
}

report = {"cases": [r["case"] for r in d["runs"]]}

# -- reuse (MFlashKV: "the next step reselects about two-thirds")
reuse = {w: [] for w in (1, 4, 16)}
distinct = []
for run in d["runs"]:
    steps = [s["layers"] for s in run["decode"] if s["phase"] == "decode"]
    for layer in range(len(slab_of)):
        seq = [set(s[str(layer)][0]) for s in steps if str(layer) in s]
        distinct.append(len(set().union(*seq)) / max(len(seq), 1))
        for w in reuse:
            for t in range(w, len(seq)):
                reuse[w].append(len(seq[t] & set().union(*seq[t - w : t])) / len(seq[t]))
report["reuse"] = {f"within_last_{w}": float(np.mean(v)) for w, v in reuse.items()}
report["distinct_per_step_per_layer"] = float(np.mean(distinct))
print("reuse of a layer's experts from the previous w steps:", {k: round(v, 3) for k, v in report["reuse"].items()})

# -- lookahead recall
rec = defaultdict(list)
rec_layer = defaultdict(lambda: defaultdict(list))
for run in d["runs"]:
    for s in run["decode"]:
        if s["phase"] != "decode":
            continue
        L = s["layers"]
        for i, (_, preds) in L.items():
            for dd, p in enumerate(preds, 1):
                tgt = L.get(str(int(i) + dd))
                if tgt:
                    r = len(set(p) & set(tgt[0])) / len(tgt[0])
                    rec[dd].append(r)
                    rec_layer[dd][int(i) + dd].append(r)
report["lookahead_recall"] = {d_: float(np.mean(v)) for d_, v in rec.items()}
report["lookahead_recall_per_target_layer"] = {d_: {x: float(np.mean(v)) for x, v in sorted(m.items())} for d_, m in rec_layer.items()}
print("lookahead recall by distance:", {k: round(v, 3) for k, v in report["lookahead_recall"].items()})

# -- policies, scope, capacity
import os  # noqa: E402

SCALES = tuple(float(x) for x in os.environ.get("SCALES", "0.5,1,2,4").split(","))
if os.environ.get("POLICIES"):
    POLICIES = {k: v for k, v in POLICIES.items() if k in os.environ["POLICIES"].split(",")}
report["policies"] = {}
for name, make in POLICIES.items():
    for part in (False, True):
        if part and name != "lru":
            continue
        tag = name + ("-per-layer" if part else "")
        row = {}
        for sc in SCALES:
            hs = [replay(run, make, sc, part)[0] for run in d["runs"]]
            merged = defaultdict(lambda: [0, 0])
            for h in hs:
                for x, (a, n) in h.items():
                    merged[x][0] += a
                    merged[x][1] += n
            pl = per_layer(merged)
            row[sc] = {"hit": total(merged), "worst_layer": min(pl.values()), "worst_layer_id": min(pl, key=pl.get),
                       "per_case": [total(h) for h in hs], "per_layer": pl}
        report["policies"][tag] = row
        print(f"{tag:22s}", "  ".join(f"{sc}x: hit {row[sc]['hit']:.3f} worst L{row[sc]['worst_layer_id']} {row[sc]['worst_layer']:.3f}" for sc in SCALES))

# -- warm-up from the prompt tail (LRU, 1x)
report["warmup"] = {}
for warm in ((0, 1, 16, 64, 140) if os.environ.get("WARMUP", "1") == "1" else ()):
    hs = [replay(run, POLICIES["lru"], 1.0, False, warm) for run in d["runs"]]
    first = defaultdict(lambda: [0, 0])
    loaded = sum(x[2]["warm_loaded"] for x in hs)
    for _, sh, _ in hs:
        for st, (a, n) in sh.items():
            if st < 8:
                first[st][0] += a
                first[st][1] += n
    tot = total({i: v for i, (h, _, _) in enumerate(hs) for v in [[sum(x[0] for x in h.values()), sum(x[1] for x in h.values())]]})
    report["warmup"][warm] = {"hit": tot, "loaded_per_run": loaded / len(hs), "first_steps": {s: first[s][0] / first[s][1] for s in sorted(first)}}
    print(f"warm-up last {warm:3d} rows: loads {loaded / len(hs):5.0f}/run, decode hit {tot:.3f}; steps 0-7:", " ".join(f"{first[s][0] / first[s][1]:.2f}" for s in sorted(first)))

if OUT:
    json.dump(report, open(OUT, "w"), indent=1)
    print("wrote", OUT)
