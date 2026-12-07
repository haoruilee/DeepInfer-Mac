"""Audit old and new slab allocation on a layout manifest, without allocating GPU memory.

python scripts/cache_budget_study.py --layout ~/models/dsv41-mac/layout.json --out audit.json
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac.cache_plan import plan_cache  # noqa: E402
from deepinfer_mac.format import ExpertLayout, expert_layout_for  # noqa: E402


def audit(layouts, budgets):
    counts = Counter(layouts.values())
    total = sum(n * lay.stride for lay, n in counts.items())
    rows = []
    for gb in budgets:
        budget = int(gb * 2**30)
        plans = plan_cache(layouts, budget)
        legacy = {lay: max(96, int(budget * n * lay.stride / total) // lay.stride)
                  for lay, n in counts.items()}
        used = sum(p.reserved_bytes for p in plans.values())
        assert used <= budget
        rows.append({"requested_gib": gb, "requested_bytes": budget,
                     "legacy_reserved_bytes": sum(n * lay.stride for lay, n in legacy.items()),
                     "planned_reserved_bytes": used, "array_payload_bytes": sum(p.array_bytes for p in plans.values()),
                     "layouts": [{"layout": lay.to_json(), "layers": counts[lay], "legacy_slots": legacy[lay],
                                  "slots": p.slots, "request_limit": p.request_limit} for lay, p in plans.items()]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layout", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--budgets", type=float, nargs="+", default=[2, 2.5, 3.5, 4.5, 5, 5.5, 6.5])
    args = ap.parse_args()
    if args.layout:
        raw = args.layout.expanduser().read_bytes()
        layouts = {k: ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v.get("dim", 5120), v.get("inter", 2304))
                   for k, v in json.loads(raw)["experts"].items()}
    else:
        layouts = {**{f"L{i:02d}": expert_layout_for(i) for i in range(40)},
                   **{f"M{i}": expert_layout_for(i, is_mtp=True) for i in range(3)}}
        raw = json.dumps({k: v.to_json() for k, v in layouts.items()}, sort_keys=True).encode()
    data = {"protocol": "static-slab-allocation-audit-v1", "layout_sha256": hashlib.sha256(raw).hexdigest(),
            "note": "Computed allocation plans, not measured process RSS or throughput.", "rows": audit(layouts, args.budgets)}
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n")
    print("Requested GiB | Legacy reserved GiB | Planned reserved GiB | Request limits")
    for row in data["rows"]:
        print(f"{row['requested_gib']:13.1f} | {row['legacy_reserved_bytes'] / 2**30:19.3f} | "
              f"{row['planned_reserved_bytes'] / 2**30:20.3f} | "
              f"{[p['request_limit'] for p in row['layouts']]}")


if __name__ == "__main__":
    main()
