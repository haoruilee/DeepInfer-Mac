"""Replay actual Qwen expert demand against the real SSD slab, without GPU math."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from deepinfer_mac.store import ExpertStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slab", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--case", default="explain")
    parser.add_argument("--cache", type=float, default=.5)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--arm", action="append", help="threads:split:coalesce[:adaptive[:gap_kb]]")
    parser.add_argument("--lookahead", action="store_true", help="Issue next-layer oracle/forecast lookahead behind demand")
    parser.add_argument("--max-inflight-mb", type=float, default=64.0, help="Adaptive inflight byte cap in MiB")
    args = parser.parse_args()
    record = next(r for r in map(json.loads, args.trace.open()) if r.get("case") == args.case)
    demand = [[(f'L{v["layer"]:02d}', v["route"][0]) for v in step] for step in record["routes"]]
    arms = args.arm or ["8:1:0", "8:1:1", "8:2:0", "16:1:0", "8:1:0"]
    mx.set_cache_limit(128 << 20)
    for arm in arms:
        parts = arm.split(":")
        threads, split, coalesce = map(int, parts[:3])
        adaptive = bool(int(parts[3])) if len(parts) > 3 else False
        gap_kb = int(parts[4]) if len(parts) > 4 else 0
        store = ExpertStore(args.slab.expanduser(), int(args.cache * (1 << 30)), threads=threads,
                            max_request=8, pack_gate_up=True)
        store.IO_SPLIT, store.COALESCE_IO = split, bool(coalesce)
        if adaptive:
            store.set_adaptive_prefetch(True, max_inflight_bytes=int(args.max_inflight_mb * (1 << 20)))
        if hasattr(store, "GAP_DISCARD_BYTES"):
            store.GAP_DISCARD_BYTES = gap_kb * 1024
        try:
            for step in demand[:8]:
                for key, ids in step:
                    store.get_slots(key, ids)
                store.release_completed()
            before = store.stats.copy()
            start = perf_counter()
            for step in demand[8:8+args.steps]:
                for idx, (key, ids) in enumerate(step):
                    la = step[idx + 1] if (args.lookahead and idx + 1 < len(step)) else None
                    store.get_slots(key, ids, lookahead=la)
                store.release_completed()
            elapsed = perf_counter()-start
            delta = {key: store.stats[key]-before[key] for key in before}
            print(json.dumps(dict(arm=arm, case=args.case, cache_gib=args.cache,
                                  adaptive=adaptive, gap_kb=gap_kb, lookahead=args.lookahead,
                                  steps=len(demand[8:8+args.steps]), seconds=elapsed,
                                  gb_s=delta["bytes"]/elapsed/1e9,
                                  lifecycle=store.prefetch_lifecycle_summary(), **delta)), flush=True)
        finally:
            store.close()


if __name__ == "__main__":
    main()
