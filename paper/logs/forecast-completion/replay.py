"""Fixed-order CPU replay against two trusted checkouts of the same revision.

python3 paper/logs/forecast-completion/replay.py /path/to/13205ab .
python3 paper/logs/forecast-completion/replay.py /path/to/13205ab . --check

Uses the four captured routes in the first checkout. Demand completes immediately.
A matching forecast finishes before the next request, other forecasts just after it.
The replay omits model execution, MLX, worker scheduling, remote traffic and SSD reads.
"""
import argparse
import ast
from collections import Counter, OrderedDict, deque
from concurrent.futures import Future
import json
from pathlib import Path
from statistics import median
import sys
import threading
from time import perf_counter_ns
from types import SimpleNamespace


def definition(path, name, **namespace):
    """Load a definition with its stdlib imports only, avoiding the MLX package initializer."""
    tree = ast.parse(path.read_text())
    body = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            body.append(node)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module in sys.stdlib_module_names:
            body.append(node)
        elif isinstance(node, ast.Import) and all(m.name in sys.stdlib_module_names for m in node.names):
            body.append(node)
    tree.body = body
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace[name]


def replay(cls, dummy, calls, slots, mode, check):
    s = cls.__new__(cls)
    vars(s).update(vars(dummy([f"L{i:02}" for i in range(48)])))
    s.POLICY, s.IO_SPLIT = "cycle", 1
    s._closed = s.COALESCE_IO = False
    s._adaptive_prefetch = mode == "adaptive"
    s._inflight_byte_cap = 64 << 20
    s._queue_waits = deque(maxlen=64)
    # Exercise the adaptive bookkeeping without making admission depend on wall time.
    s._queue_high_water_s, s._queue_low_water_s = 1e6, 1e5
    s._min_lookahead_depth, s._max_lookahead_depth = 0, 4
    s._prefetch_throttled, s._inflight_low_ratio = False, 0.6
    s._layer_lead_times = {}
    s.stats, s.lock = Counter(), threading.RLock()
    s.inflight, s._inflight_priority, s._lifecycle, s._anchors = {}, {}, {}, {}
    s._shield, s._needed, s._prefetched = set(), set(), set()
    slab = SimpleNamespace(lru=OrderedDict(), pins=[set(), set()], busy=Counter(), slots=slots,
                           request_limit=16, free=list(range(slots)))
    s.slabs = dict.fromkeys(s._pos, slab)
    s.layouts = dict.fromkeys(s._pos, SimpleNamespace(nbytes=2_654_208))
    s._pair16 = {}
    s._disk_stride = dict.fromkeys(s._pos, 2_654_208)
    s._local_backlog_bytes = s._local_inflight_count = s._remote_inflight_count = 0
    s._remote_policy, s._remote_pool = "local_only", None
    queued = {}

    def submit_future(fn, layer, slab, layout, records):
        assert len(records) == 1
        future = Future()
        queued[layer, records[0][0]] = future
        return future

    def submit(layer, records, *, priority):
        s._submit_one_group(layer, records, target="local", priority=priority)
        if priority == "demand":
            for e, _ in records:
                queued.pop((layer, e)).set_result(None)

    s.pool = SimpleNamespace(submit=submit_future)
    s._submit_records = submit
    chosen, observed = [], []
    for j, (layer, ids, ahead) in enumerate(calls):
        if j == 8 * 48:
            start = perf_counter_ns()
        previous, queued = queued, {}
        for e in ids:
            ready = previous.pop((layer, e), None)
            if ready is not None:
                ready.set_result(None)
        chosen.append(s.get_slots(layer, ids, lookahead=ahead if mode != "off" else None)[1])
        for future in previous.values():
            future.set_result(None)
        if check:
            active = {k for k, future in s.inflight.items() if not future.done()}
            assert active == set(queued) == set(s._inflight_priority)
            assert s.inflight_bytes() == len(active) * 2_654_208
            assert s._local_inflight_count == len(active)
            observed.append((len(s.inflight), len(active)))
    elapsed = (perf_counter_ns() - start) / 1e6
    assert not queued and s._local_inflight_count == s._local_backlog_bytes == 0
    for key in ("wait_s", "prefetch_queue_wait_s"):
        s.stats.pop(key, None)
    state = (chosen, list(slab.lru.items()), slab.pins, s.stats, s._prefetched,
             {k: v["state"] for k, v in s._lifecycle.items()}, s._inflight_priority, slab.free, slab.busy)
    summary = {}
    if check:
        summary = dict(max_entries=max(i for i, n in observed), done_total=sum(i - n for i, n in observed),
                       active_total=sum(n for i, n in observed))
    return elapsed, state, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("patch", type=Path)
    parser.add_argument("--check", action="store_true", help="inspect active writers instead of timing")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1618, 404, 202])
    args = parser.parse_args()
    classes = [definition(path / "deepinfer_mac/store.py", "ExpertStore") for path in (args.base, args.patch)]
    dummy = definition(args.base / "experiments/qwen_victim_sort_replay.py", "_make_dummy_store", ExpertStore=classes[0])
    trace = args.base / "paper/logs/dec18-ssd-decode/routing-traces.jsonl"
    cases = {}
    with trace.open() as src:
        for row in map(json.loads, src):
            if "case" in row:
                cases[row["case"]] = [(f"L{z['layer']:02}", z["route"][0],
                                      (f"L{z['layer'] + 1:02}", z["next_rank"][:8]) if "next_rank" in z else None)
                                      for step in row["routes"] for z in step]
    assert len(cases) == 4 and all(len(calls) == 3792 for calls in cases.values())
    for size in args.sizes:
        for mode in ("on", "adaptive", "off"):
            for name, calls in cases.items():
                times, reports, reference = [[], []], [], None
                for arm in ([0, 1] if args.check else [0, 1, 1, 0, 1, 0, 0, 1]):
                    ms, state, report = replay(classes[arm], dummy, calls, size, mode, args.check)
                    if reference is None:
                        reference = state
                    assert reference == state, (size, mode, name, arm)
                    times[arm].append(round(ms, 4))
                    reports.append(report)
                line = dict(case=name, mode=mode, slots=size, calls=len(calls), exact=True,
                            scheduled_bytes=reference[3]["bytes"], speculative=reference[3]["lifecycle_queued"])
                if args.check:
                    assert reports[0]["active_total"] == reports[1]["active_total"]
                    assert reports[1]["done_total"] == 0
                    line.update(before=reports[0], after=reports[1])
                else:
                    change = 100 * (median(times[1]) / median(times[0]) - 1)
                    line.update(before_ms=times[0], after_ms=times[1], change_pct=round(change, 2))
                print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
