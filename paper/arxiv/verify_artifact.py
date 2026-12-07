"""Verify the extracted ancillary snapshot without loading a model or using MLX."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LRU_DEFAULT = (b'"DEEPINFER_CACHE_POLICY", "cycle")', b'"DEEPINFER_CACHE_POLICY", "lru")')


def fingerprint(extra, base=ROOT, swap=None):
    """Path-and-content SHA-256 recorded by the measurement scripts."""
    h = hashlib.sha256()
    names = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "deepinfer_mac").rglob("*.py")) + extra
    for name in names:
        path = base / name if (base / name).exists() else ROOT / name
        data = path.read_bytes()
        if swap and name == swap[0]:
            data = data.replace(*swap[1])
        h.update(name.encode())
        h.update(data)
    return h.hexdigest()


def log(name):
    return json.loads((ROOT / "paper/logs" / name).read_text())


def check_matched(runs, configs, blocks, tokens):
    assert len(runs) == blocks * len(configs) and sum(len(r["ms"]) for r in runs) == tokens * len(configs)
    groups = {}
    for run in runs:
        key = (run["prompt"], run["round"])
        signature = (run["input_ids"], run["output_ids"], run["start_cache_sha256"])
        assert run["output_ids"] == run["expected_ids"]
        assert groups.setdefault(key, signature) == signature, key
    assert len(groups) == blocks


def main():
    count = 0
    for line in (ROOT / "MANIFEST.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
        count += 1

    bench = fingerprint(["scripts/spec_ablation.py", "scripts/paper_benchmark.py"])
    ablation = fingerprint(["scripts/spec_ablation.py"])
    lru_default = fingerprint(["scripts/spec_ablation.py"], swap=("deepinfer_mac/store.py", LRU_DEFAULT))
    v1 = fingerprint(["scripts/spec_ablation.py", "scripts/paper_benchmark.py"], base=ROOT / "provenance/v1")

    # M4 laptop, measured with the v1 runtime (LRU replacement only).
    generation, matched = log("laptop_generation.json"), log("laptop_matched.json")
    for entry in [generation, matched]:
        assert entry["completed"] and entry["source_sha256"] == v1
    assert len(generation["runs"]) == 5 and all(r["finished_eos"] for r in generation["runs"])
    check_matched(matched["matched"]["runs"], ["serial", "overlap", "idle-window"], 9, 108)

    # M3 laptop, measured with this snapshot.
    m3_generation, m3_matched = log("m3_generation.json"), log("m3_matched.json")
    for entry in [m3_generation, m3_matched]:
        assert entry["completed"] and entry["source_sha256"] == bench
    assert [r["output_ids"] for r in m3_generation["runs"]] == [r["output_ids"] for r in generation["runs"]]
    check_matched(m3_matched["matched"]["runs"], list(m3_matched["matched"]["configs"]), 9, 108)

    # Replacement comparisons: before the default changed, and the capacity sweep.
    for name in ["policy_ab_m3_4p5.json", "policy_ab_m3_3p0.json"]:
        assert log(name)["source_sha256"] == lru_default, name
    sweeps = sorted((ROOT / "paper/logs").glob("policy_sweep_m3_*.json"))
    assert sweeps and all(json.loads(p.read_text())["source_sha256"] == ablation for p in sweeps)

    print(f"Verified {count} files.")
    print(f"Current runtime SHA256 {bench}: M3 generation and four-schedule matched runs.")
    print(f"v1 runtime SHA256 {v1}: M4 generation and matched runs (differs only in deepinfer_mac/store.py).")
    print(f"Replacement comparisons: 2 runs at the earlier LRU default, {len(sweeps)} capacity sweeps.")
    print("M3 requests reproduce the M4 output tokens exactly.")
    print("This verifies file integrity and recorded protocol checks; it does not rerun inference.")


if __name__ == "__main__":
    main()
