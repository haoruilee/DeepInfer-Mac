"""Matched decode schedule ablation on the real model.

Every configuration restores the same prompt state, empties the expert cache, replays the same
serial warmup and teacher-forces the same continuation. Record generated tokens too: a mismatch
fails the experiment. Old advancing-stream logs are not matched-work comparisons.

Usage: spec_ablation.py OUT.json CACHE_GB [rounds] [tokens_per_round] [configs]
"""

import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import LLM  # noqa: E402
from deepinfer_mac.model import model as M  # noqa: E402
from deepinfer_mac.store import ExpertStore  # noqa: E402

# name: (OVERLAP, LOOKAHEAD_K, SPEC_K, SPEC_WAIT, SPEC_COLD[, POLICY="lru"])
ALL = {
    "serial": (False, 0, 0, True, True),
    "overlap": (True, 0, 0, True, True),
    "naive-prefetch": (True, 3, 0, True, True),
    "spec-neither": (True, 0, 3, False, False),
    "spec-wait-only": (True, 0, 3, True, False),
    "spec-cold-only": (True, 0, 3, False, True),
    "idle-window": (True, 0, 3, True, True),
    "overlap-cycle": (True, 0, 0, True, True, "cycle"),
    "idle-window-cycle": (True, 0, 3, True, True, "cycle"),
}
PROMPTS = [
    "Write a long essay about the history of tea in China, Japan and Britain.",
    "Explain step by step how a compiler turns C code into machine code, with examples.",
    "用中文详细介绍一下长江流域的地理、历史和经济。",
]


def setconf(name):
    ov, la, sk, wait, cold, policy = (*ALL[name], "lru")[:6]
    M.MoE.OVERLAP, M.MoE.LOOKAHEAD, M.MoE.LOOKAHEAD_K, M.MoE.SPEC_K = ov, la > 0, la, sk
    ExpertStore.SPEC_WAIT, ExpertStore.SPEC_COLD, ExpertStore.POLICY = wait, cold, policy


def fingerprint(store):
    content = [(key, list(slab.lru.items())) for key, slab in sorted(store.slabs.items())]
    content.append(sorted([list(k), list(v)] for k, v in store._rate.items()))  # replacement state
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()


def run_matched(llm, names, rounds=4, per=6, prompts=PROMPTS, warmup=4, out_path=None):
    if not names or any(n not in ALL for n in names) or min(rounds, per) < 1 or warmup < 0:
        raise ValueError("valid schedules, positive rounds/tokens and nonnegative warmup required")
    store = llm.weights.experts
    saved = (M.MoE.OVERLAP, M.MoE.LOOKAHEAD, M.MoE.LOOKAHEAD_K, M.MoE.SPEC_K,
             ExpertStore.SPEC_WAIT, ExpertStore.SPEC_COLD, ExpertStore.POLICY)
    source = hashlib.sha256()
    root = Path(__file__).resolve().parent.parent
    for path in sorted((root / "deepinfer_mac").rglob("*.py")) + [Path(__file__).resolve()]:
        source.update(str(path.relative_to(root)).encode())
        source.update(path.read_bytes())
    data = {"protocol": "matched-prefix-cold-slab-serial-warmup-v1", "source_sha256": source.hexdigest(),
            "platform": platform.platform(), "mlx": version("mlx"), "cache_bytes_requested": store.budget,
            "cache_bytes_reserved": store.used, "cache_array_bytes": store.array_bytes,
            "page_cache": store.PAGE_CACHE, "warmup": warmup,
            "configs": {n: ALL[n] for n in names}, "runs": []}
    try:
        for pi, prompt in enumerate(prompts):
            setconf("serial")
            llm.reset()
            store.clear_cache()
            ids, _ = llm.chat_prompt([{"role": "user", "content": prompt}])
            st, logits, _, _ = llm._prefill(ids, False)
            tok = int(np.argmax(np.array(logits[-1])))
            snapshot = st.snapshot()
            inputs, expected = [], []
            for _ in range(warmup + per):
                inputs.append(tok)
                tok = int(np.argmax(np.array(llm.model.forward(st, [tok])[-1])))
                expected.append(tok)
            baseline_cache = None
            for r in range(rounds):
                order = names[r % len(names):] + names[:r % len(names)]
                for name in order:
                    st.restore(snapshot)
                    store.clear_cache()
                    setconf("serial")
                    for token in inputs[:warmup]:
                        np.array(llm.model.forward(st, [token])[-1])
                    start_cache = fingerprint(store)
                    if baseline_cache is None:
                        baseline_cache = start_cache
                    if start_cache != baseline_cache:
                        raise AssertionError("cache warmup differs between matched runs")
                    setconf(name)
                    s0 = dict(store.stats)
                    ts, outputs = [], []
                    for token in inputs[warmup:]:
                        t = time.perf_counter()
                        outputs.append(int(np.argmax(np.array(llm.model.forward(st, [token])[-1]))))
                        ts.append(1e3 * (time.perf_counter() - t))
                    store.spec_pool.submit(lambda: None).result()  # attribute trailing submissions
                    row = {"prompt": pi, "round": r, "config": name, "ms": ts,
                           "prompt_ids": ids, "input_ids": inputs[warmup:], "output_ids": outputs,
                           "expected_ids": expected[warmup:], "start_cache_sha256": start_cache,
                           **{k: store.stats[k] - s0[k] for k in store.stats}}
                    data["runs"].append(row)
                    if out_path is not None:
                        Path(out_path).write_text(json.dumps(data, indent=2) + "\n")
                    if outputs != expected[warmup:]:
                        raise AssertionError(f"{name} output tokens differ from the shared serial continuation")
                print(f"prompt {pi} round {r} done", flush=True)
    finally:
        (M.MoE.OVERLAP, M.MoE.LOOKAHEAD, M.MoE.LOOKAHEAD_K, M.MoE.SPEC_K,
         ExpertStore.SPEC_WAIT, ExpertStore.SPEC_COLD, ExpertStore.POLICY) = saved
    return data


def main():
    out_path, cache = sys.argv[1], float(sys.argv[2])
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    per = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    names = sys.argv[5].split(",") if len(sys.argv) > 5 else list(ALL)
    llm = LLM(expert_cache_gb=cache)
    try:
        data = run_matched(llm, names, rounds, per, out_path=out_path)
    finally:
        llm.close()
    for name in names:
        rs = [x for x in data["runs"] if x["config"] == name]
        med = [np.median(x["ms"]) for x in rs]
        print(f"{name:15s} tok/s mean {np.mean([1e3 / m for m in med]):.3f} "
              f"± {np.std([1e3 / m for m in med]):.3f} (n_blocks={len(rs)})")


if __name__ == "__main__":
    main()
