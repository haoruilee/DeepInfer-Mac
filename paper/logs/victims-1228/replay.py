"""CPU-only ExpertStore replay; run from the repository root with PYTHONPATH=.

Exercise get_slots, demand leases, prefetch admission, pin rotation and eviction.
Use recorded routes and next-layer scores, with deterministic future completion
instead of I/O. There are no model weights, SSD transfers or GPU dispatches.
"""
from collections import Counter, OrderedDict
from concurrent.futures import Future
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import perf_counter_ns
from types import SimpleNamespace

from deepinfer_mac.store import ExpertStore
from experiments.qwen_victim_sort_replay import _make_dummy_store


def baseline():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "store.py"
        path.write_bytes(subprocess.check_output(["git", "show", "d76d7e3:deepinfer_mac/store.py"]))
        spec = spec_from_file_location("deepinfer_mac.baseline", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.ExpertStore


def frames():
    trace = Path("paper/logs/dec18-ssd-decode/routing-traces.jsonl")
    with trace.open() as src:
        for row in map(json.loads, src):
            if "case" not in row:
                continue
            calls = []
            for step in row["routes"]:
                for record in step:
                    i = record["layer"]
                    ahead = (f"L{i + 1:02}", record["next_rank"][:8]) if "next_rank" in record else None
                    calls.append((f"L{i:02}", record["route"][0], ahead))
            yield row["case"], calls


def replay(cls, slots, calls, forecast):
    s = cls.__new__(cls)
    vars(s).update(vars(_make_dummy_store([f"L{i:02}" for i in range(48)])))
    s.POLICY = "cycle"
    s._closed = s._adaptive_prefetch = s.COALESCE_IO = False
    s.stats, s.lock = Counter(), threading.RLock()
    s.inflight, s._inflight_priority, s._lifecycle, s._anchors = {}, {}, {}, {}
    s._shield, s._needed, s._prefetched = set(), set(), set()
    slab = SimpleNamespace(lru=OrderedDict(), pins=[set(), set()], busy=Counter(), slots=slots,
                           request_limit=16, free=list(range(slots)))
    s.slabs = dict.fromkeys(s._pos, slab)
    s.layouts = dict.fromkeys(s._pos, SimpleNamespace(nbytes=2_654_208))
    s._pair16 = {}
    s._disk_stride = dict.fromkeys(s._pos, 2_654_208)
    queued = {}

    def submit(layer, records, *, priority):
        # Synchronous demand. A forecast matching the next demand has just
        # completed; other forecasts finish after the next selection cycle.
        if priority != "demand":
            for expert, _ in records:
                key = layer, expert
                s.inflight[key] = queued[key] = Future()
                s._inflight_priority[key] = priority

    s._submit_records = submit
    chosen = []
    inflight = pending = 0
    for j, (layer, ids, ahead) in enumerate(calls):
        if j == 8 * 48:
            start = perf_counter_ns()
        if forecast:
            previous, queued = queued, {}
            for e in ids:
                key = layer, e
                ready = previous.pop(key, None)
                if ready is not None:
                    ready.set_result(None)
                    del s._inflight_priority[key]
            pending += bool(previous)
            inflight += bool(s.inflight)
        chosen.append(s.get_slots(layer, ids, lookahead=ahead if forecast else None)[1])
        if forecast:
            for key, future in previous.items():
                future.set_result(None)
                del s._inflight_priority[key]
    elapsed = (perf_counter_ns() - start) / 1e6
    assert not queued
    s.stats.pop("wait_s", None)  # future.result() timings are not semantic state
    return elapsed, (chosen, list(slab.lru.items()), slab.pins, s.stats, pending, inflight)


def compare(classes, slots, name, calls, forecast):
    times = [[], []]
    reference = None
    for order in ((0, 1), (1, 0), (1, 0), (0, 1)):
        for arm in order:
            ms, state = replay(classes[arm], slots, calls, forecast)
            if reference is None:
                reference = state
            assert state == reference, (slots, name, arm, forecast)
            times[arm].append(round(ms, 4))
    old, new = map(median, times)
    print(json.dumps(dict(slots=slots, case=name, forecast=forecast, calls=len(calls),
                          timed_calls=len(calls) - 384, exact=True, with_pending=state[-2],
                          with_inflight=state[-1], scheduled_bytes=state[3]["bytes"],
                          baseline_ms=times[0], candidate_ms=times[1],
                          delta_pct=round(100 * (new / old - 1), 2))), flush=True)


if __name__ == "__main__":
    arms = baseline(), ExpertStore
    for name, calls in frames():
        for size in (202, 404):
            for forecast in (True, False):
                compare(arms, size, name, calls, forecast)
