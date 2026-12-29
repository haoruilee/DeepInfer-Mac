"""Summarize the adjacent raw JSONL. Only Python's standard library is required."""
import argparse
import json
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--locked", action="store_true", help="summarize the MLX 0.32.4 run from uv.lock")
root = Path(__file__).parent
if parser.parse_args().locked:
    root = root / "mlx-0.32.4"


def rows(name):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


checks = rows("replay")
assert len(checks) == 4 and all(x["exact"] for x in checks)
print({key: sum(x[key] for x in checks) for key in ("rows", "scores", "ordered_ids_per_mode")})
cases = []
for direction in ("forward", "reverse"):
    seen, gains, memory, wins = [], [], [], []
    for r in rows(direction):
        key = (r["capture"], r["start"], r["width"])
        assert r["exact"] and key not in seen
        seen.append(key)
        a, b = (r["trials_ns"][m] for m in ("stock", "split"))
        assert len(a) == len(b) == r["pairs"] == 40
        sa, sb = median(a), median(b)
        assert r["median_ns"] == {"stock": sa, "split": sb}
        pa, pb = (r["peak_extra_bytes"][m] for m in ("stock", "split"))
        gains.append(100 * (1 - sb / sa))
        memory.append(100 * (1 - pb / pa))
        wins.append(sum(y < x for x, y in zip(a, b)))
        print(f"{key[0][10:-4]:18} {key[1]:3} {key[2]} {sa/1e3:7.1f} {sb/1e3:7.1f} "
              f"{gains[-1]:6.2f}% {wins[-1]:2}/40 {pa/2**20:5.2f} {pb/2**20:5.2f}")
    assert len(seen) == 12
    cases.append(seen)
    print(direction, f"median reduction {median(gains):.2f}%, range {min(gains):.2f}–{max(gains):.2f}%, "
          f"paired wins {sum(wins)}/480, median peak reduction {median(memory):.2f}%")
assert cases[0] == cases[1][::-1]
