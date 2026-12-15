"""How fast sibling samples of one prompt drift apart: distinct contexts per prompt at each decode step.

  python experiments/analysis/divergence.py batch paper/logs/batch_cli_1024x32_m4.out.jsonl \
        --tokenizer ~/models/dsv41-mac/tokenizer.json --out paper/logs/batch_cli_1024x32_m4.contexts.json
  python experiments/analysis/divergence.py dumps experiments/results/e2_dp_s16_t1p0

Decode step t feeds each row its t-th generated token, so the rows of a prompt whose first t generated
tokens agree have the same context and route every token to the same experts. D(t), the number of distinct
t-token prefixes among a prompt's S samples, is the count of independent routings the working-set model
(experiments/model/working_set.py) needs. `batch` re-tokenizes `deepinfer-mac batch` answers; `dumps` reads
the token dumps batch_single.py / batch_pipe.py write (PIPE_TOKEN_DUMP). lam is the least-squares fit of
log_S D(t) = 1 - lam^t, the form the model uses when no tokens were recorded.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def contexts_per_step(groups: list[list[list[int]]], steps: int) -> list[float]:
    """groups: per prompt, its samples' generated token ids. -> mean distinct contexts per prompt at decode
    steps 1..steps (samples shorter than t, which stopped, are left out of step t)."""
    out = []
    for t in range(1, steps + 1):
        d = [len({tuple(s[:t]) for s in g if len(s) >= t}) for g in groups]
        d = [x for x in d if x]
        out.append(float(np.mean(d)) if d else 0.0)
    return out


def fit_lam(D: list[float], S: int) -> float | None:
    """lam with log_S D(t) ~ 1 - lam^t (least squares on log(1 - log_S D) = t log lam)."""
    pts = [(t, math.log(1 - math.log(d) / math.log(S))) for t, d in enumerate(D, 1) if 1 <= d < S]
    if S < 2 or not pts:
        return None
    return math.exp(sum(t * y for t, y in pts) / sum(t * t for t, _ in pts))


def subsampled(group: list[list[int]], steps: int, sizes=(4, 16, 64, 256), reps: int = 50, seed: int = 0) -> dict:
    """D(t) for random subsets of one prompt's samples: how the count grows with S at a fixed step."""
    rng = random.Random(seed)
    out = {}
    for s in sizes:
        if s < len(group):
            subs = [rng.sample(group, s) for _ in range(reps)]
            out[str(s)] = [float(np.mean([len({tuple(x[:t]) for x in sub}) for sub in subs])) for t in range(1, steps + 1)]
    return out


def summarize(groups: list[list[list[int]]], meta: dict) -> dict:
    S = int(np.median([len(g) for g in groups]))
    steps = int(np.median([len(s) for g in groups for s in g]))
    D = contexts_per_step(groups, steps)
    out = {**meta, "prompts": len(groups), "samples_per_prompt": S, "steps": steps, "contexts": D,
           "log_S_contexts": [math.log(d) / math.log(S) if S > 1 and d > 0 else None for d in D], "lam": fit_lam(D, S)}
    if len(groups) == 1:
        out["subsampled"] = subsampled(groups[0], steps)
    return out


def from_batch(path: Path, tokenizer: Path) -> dict:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    by = defaultdict(list)
    n_tok = []
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            ids = tok.encode(r["text"], add_special_tokens=False).ids
            by[r["id"]].append(ids)
            n_tok.append((len(ids), r.get("n_tokens")))
    mismatch = sum(1 for a, b in n_tok if b is not None and a != b)
    return summarize(list(by.values()), {"source": str(path), "retokenized_length_mismatch": mismatch})


def from_dumps(run_dir: Path) -> dict:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import load_dumps

    by = defaultdict(list)
    for i, dump in enumerate(load_dumps(run_dir)):
        for w, r, pid, ids, _ in dump.sequences():
            by[i, w, pid].append(ids)
    return summarize(list(by.values()), {"source": str(run_dir)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch")
    b.add_argument("answers")
    b.add_argument("--tokenizer", default=str(Path("~/models/dsv41-mac/tokenizer.json").expanduser()))
    b.add_argument("--out", default="")
    d = sub.add_parser("dumps")
    d.add_argument("run_dir")
    d.add_argument("--out", default="")
    a = ap.parse_args()
    res = from_batch(Path(a.answers), Path(a.tokenizer)) if a.cmd == "batch" else from_dumps(Path(a.run_dir))
    print(f"{res['prompts']} prompts x {res['samples_per_prompt']} samples, {res['steps']} steps; lam = "
          + (f"{res['lam']:.3f}" if res["lam"] else "-"))
    for t in sorted({1, 2, 4, 8, 16, 32, 64, 128, 256, res["steps"]}):
        if t <= res["steps"]:
            print(f"  step {t:4d}: {res['contexts'][t - 1]:8.1f} distinct contexts per prompt")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
