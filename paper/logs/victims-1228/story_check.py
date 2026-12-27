"""Compare both candidate filters on each identical 404-slot story snapshot."""
from time import perf_counter_ns
import json
from statistics import median

from replay import ExpertStore, baseline, frames, replay


def compare_snapshots():
    old = baseline()._evictable
    new = ExpertStore._evictable
    timings = [[], []]
    sizes = []

    class Probe(ExpertStore):
        def _evictable(self, slab, protect):
            j = len(sizes)
            sizes.append(len(self.inflight))
            if j % 4 in (0, 3):
                t0 = perf_counter_ns()
                a = list(old(self, slab, protect))
                t1 = perf_counter_ns()
                b = new(self, slab, protect)
                t2 = perf_counter_ns()
                first = 0
            else:
                t0 = perf_counter_ns()
                b = new(self, slab, protect)
                t1 = perf_counter_ns()
                a = list(old(self, slab, protect))
                t2 = perf_counter_ns()
                first = 1
            assert a == b
            timings[first].append(t1 - t0)
            timings[1 - first].append(t2 - t1)
            return b

    replay(Probe, 404, dict(frames())["story"], True)
    print(json.dumps(dict(case="story", slots=404, forecast=True, exact=True,
                          snapshots=len(sizes), median_inflight=median(sizes), max_inflight=max(sizes),
                          median_ns=list(map(median, timings)), total_ns=list(map(sum, timings)),
                          faster=sum(y < x for x, y in zip(*timings)))))


if __name__ == "__main__":
    compare_snapshots()
