"""Replay small real reads on a full slab. Set PYTHONPATH to the checkout under test."""
import json
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from deepinfer_mac.format import ExpertLayout
from deepinfer_mac.store import ExpertStore


def replay(root, width):
    layout = ExpertLayout(2, 2, 3, dim=128, inter=64)
    keys = [f"L{i:02d}" for i in range(16)]
    (root / "layout.json").write_text(json.dumps({"experts": {k: layout.to_json() for k in keys}}))
    rng = random.Random(42)
    for key in keys:
        (root / "experts" / f"{key}.bin").write_bytes(rng.randbytes(192 * layout.stride))
    store = ExpertStore(root, 1536 * layout.stride, max_request=8)
    try:
        # Populate every slot before timing. All reads complete before the next request.
        for key in keys:
            for start in range(0, 96, 16):
                store.get_slots(key, range(start, start + 16))
        rows = []
        for sweep in range(8):
            for key in keys:
                ids = rng.sample(range(192), width)
                store.reserve(key, ids)
                start = perf_counter_ns()
                slab, slots = store.get_slots(key, ids)
                elapsed = perf_counter_ns() - start
                rows.append((elapsed, slots))
        return dict(width=width, calls=len(rows), total_ms=sum(t for t, _ in rows) / 1e6,
                    slots=[slots for _, slots in rows], misses=store.stats["misses"] - 1536,
                    final_lru=list(slab.lru.items()))
    finally:
        store.close()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "experts").mkdir()
        data = [replay(root, width) for width in (1, 8, 16)]
        Path(sys.argv[1]).write_text(json.dumps(data))
        for r in data:
            print(r["width"], r["misses"], round(r["total_ms"], 2))
