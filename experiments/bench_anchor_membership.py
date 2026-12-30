"""Offline anchor filtering benchmark. No weights, GPU, I/O workers or store import.

Run from the repository root with CPython, e.g.
    PYTHONHASHSEED=0 python3 -S experiments/bench_anchor_membership.py
"""
from collections import OrderedDict
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

DATA = Path("paper/logs/dec18-ssd-decode/routing-traces.jsonl")
SHA = "575a07986fe8ec064f3a84e6fa4c9585430cd79876cc8b27fe19c74c57fca35f"
KEYS = [f"L{i:02d}" for i in range(48)]
ARMS = ("needed-first", "anchor-first", "flat")
WARM = 8 * 48


def cases(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected routing trace")
    for line in raw.splitlines():
        row = json.loads(line)
        if "case" not in row:
            continue
        frames = []
        for step in row["routes"]:
            for i, rec in enumerate(step):
                ids = rec["route"][0]
                forecast = rec.get("next_rank", [])[:8]
                assert rec["layer"] == i and len(ids) == 8 and len(set(ids)) == 8
                assert all(type(e) is int and 0 <= e < 128 for e in ids + forecast)
                frames.append((i, tuple(ids), tuple(forecast)))
        assert len(frames) == 79 * 48
        yield row["case"], frames


def samples(frames, size, look):
    """Replay route IDs into a bounded LRU. Sample state at the start of each demand.

    A deterministic LRU stream with protected hot entries supplies the same
    work to each arm. The hot list is the most recent distinct IDs seen per
    layer, capped at the store's single-slab loop-cut budget. We deliberately
    do not simulate model ranking, read completion or cycle victim scoring.
    """
    cap = max(0, (size - 5 * 16) // len(KEYS))
    hot = {}
    history = [OrderedDict() for _ in KEYS]
    cache = OrderedDict()
    pins = [set(), set()]
    free = list(range(size))
    for i, ids, forecast in frames:
        name = KEYS[i]
        pair = [(name, e) for e in ids]
        ahead = [(KEYS[i+1], e) for e in forecast] if look else []
        seen = history[i]
        for e in ids:
            seen[e] = None
            seen.move_to_end(e)
        while len(seen) > cap:
            seen.popitem(last=False)
        target = list(seen)
        hot[name] = {(name, e) for e in target}
        needed = set(pair + ahead)
        pinned = pins[0] | pins[1]
        protected = pinned | {cache[k] for k in pair if k in cache}
        eligible = [it for it in cache.items() if it[1] not in protected]
        yield name, target, needed, set(), eligible
        for batch in (pair, ahead):
            missing = [k for k in batch if k not in cache]
            if missing and len(free) < len(missing):
                count = len(missing) - len(free)
                spare = []
                reserve = []
                for k, slot in cache.items():
                    if slot in protected or k in needed:
                        continue
                    if k in hot.get(k[0], ()):
                        reserve.append(k)
                    else:
                        spare.append(k)
                        if len(spare) == count:
                            break
                if batch is pair:
                    spare.extend(reserve)
                for victim in spare[:count]:
                    free.append(cache.pop(victim))
            for k in missing:
                if free:
                    cache[k] = free.pop()
                    protected.add(cache[k])
        for k in pair:
            cache.move_to_end(k)
        pins = [pins[1], {cache[k] for k in pair}]


class Filter:
    def __init__(self, name):
        self.name = name
        self.layers = {}
        self.index = set()

    def replace(self, name, new):
        old = self.layers.get(name)
        if old != new:
            if not self.layers:
                self.index = set()
            if old:
                self.index.difference_update(old)
            self.index.update(new)
        self.layers[name] = new

    def select(self, name, target, needed, shield, eligible):
        new = {(name, int(e)) for e in target}
        if self.name == 'flat':
            self.replace(name, new)
            index = self.index
            return [it for it in eligible if it[0] not in index
                    and it[0] not in needed and it[0] not in shield]
        self.layers[name] = new
        if self.name == 'anchor-first':
            by_layer = self.layers.get
            return [it for it in eligible if it[0] not in by_layer(it[0][0], ())
                    and it[0] not in needed and it[0] not in shield]
        return [it for it in eligible if it[0] not in needed
                and it[0] not in self.layers.get(it[0][0], ()) and it[0] not in shield]


def measure(frames, size, look, stride):
    # Retain only a small block to keep peak memory bounded. Each update and
    # scan is timed together. The candidate input is identical in every arm.
    states = [[Filter(name) for name in ARMS] for _ in range(6)]
    totals = [[0, 0, 0] for _ in states]
    orders = ((0,1,2),(2,1,0),(1,2,0),(0,2,1),(2,0,1),(1,0,2))
    count = neligible = matched = scans = size_max = 0
    block = []
    for i, frame in enumerate(samples(frames,size,look)):
        block.append(frame)
        if len(block) != stride and i+1 != len(frames):
            continue
        ref = None
        for trial, group in enumerate(states):
            for idx in orders[(trial + scans) % 6]:
                run = group[idx].select
                start = perf_counter_ns()
                result = [run(*x) for x in block]
                end = perf_counter_ns()
                if i >= WARM:
                    totals[trial][idx] += end-start
                if ref is None:
                    ref = result
                else:
                    assert ref == result, (i,trial,idx)
                del result
        if i >= WARM:
            count += len(block)
            neligible += sum(len(f[-1]) for f in block)
            matched += sum(map(len,ref))
        for group in states:
            assert group[2].index == set().union(*group[2].layers.values())
        size_max = max(size_max, sys.getsizeof(group[2].index))
        block.clear()
        scans += 1
    assert count == len(frames)-WARM
    return dict(slots=size, top=8 if look else 0, timed=count, eligible=neligible,
                spares=matched, sampled_index_bytes=size_max,
                raw_ms=[[round(t/1e6,4) for t in row] for row in totals],
                med_ms=[round(statistics.median(s)/1e6,4) for s in zip(*totals)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', type=Path, default=DATA)
    ap.add_argument('--cases', nargs='+')
    ap.add_argument('--slots', type=int,nargs='+', default=[202,404,1618])
    a = ap.parse_args()
    print(json.dumps(dict(python=platform.python_version(),machine=platform.machine(),arms=ARMS,trace=SHA)))
    for name, frames in cases(a.trace):
        if a.cases and name not in a.cases:
            continue
        for slots in a.slots:
            for look in [False, True]:
                print(json.dumps(dict(case=name,**measure(frames,slots,look,16))),flush=True)


if __name__ == '__main__':
    main()
