"""Loaders for what experiments/lib.sh pulls into results/<tag>/h<i>/: run logs (the last JSON line
of each batch_single / batch_pipe log), token dumps (PIPE_TOKEN_DUMP) and routing traces
(PIPE_ROUTE_TRACE, scripts/routing_trace.py)."""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EOS_ID = 1  # deepinfer_mac.engine.EOS_ID


def last_json(path: str | Path) -> dict | None:
    out = None
    with open(path, encoding="utf-8", errors="replace") as fp:
        for line in fp:
            if line.startswith("{"):
                try:
                    out = json.loads(line)
                except json.JSONDecodeError:
                    pass
    return out


@dataclass
class Run:
    tag: str
    dir: Path
    manifest: dict
    outputs: list[dict] = field(default_factory=list)  # one per log with a JSON line, with "_log"
    errors: list[str] = field(default_factory=list)


def load_run(d: str | Path) -> Run:
    d = Path(d)
    man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    run = Run(d.name, d, man)
    for log in sorted(d.glob("h*/*.log")):
        js = last_json(log)
        text = log.read_text(errors="replace")
        if "Traceback" in text:
            run.errors.append(str(log))
        if js is not None:
            js["_log"] = str(log.relative_to(d))
            run.outputs.append(js)
    return run


def load_runs(results: str | Path, pattern: str = "*") -> list[Run]:
    return [load_run(p) for p in sorted(Path(results).glob(pattern)) if (p / "manifest.json").exists()]


# ------------------------------------------------------------------------------ token dumps


@dataclass
class Dump:
    """One job's generations: rows of wave w were seeded with first[w] and then decoded tokens[w]."""

    meta: dict
    first: np.ndarray  # [W, R]
    tokens: np.ndarray  # [W, S, R]

    def sequences(self):
        """-> (wave, row, prompt index into meta["record_ids"], ids up to and including EOS, hit_eos)."""
        W, S, R = self.tokens.shape
        g = self.meta["group_rows"]
        for w in range(W):
            seq = np.concatenate([self.first[w][None, :], self.tokens[w]], axis=0)  # [S + 1, R]
            for r in range(R):
                ids = seq[:, r].tolist()
                hit = EOS_ID in ids
                if hit:
                    ids = ids[: ids.index(EOS_ID) + 1]
                yield w, r, self.meta["wave_prompt_ids"][w][r // g], ids, hit


def load_dumps(d: str | Path) -> list[Dump]:
    """Every token dump under a results dir: batch_single writes one file per replica (tokens_h<i>.r0),
    a pipeline writes rank 0's first tokens and the last rank's decoded tokens (tokens_o<off>.r*)."""
    files = sorted(glob.glob(os.path.join(str(d), "h*", "tokens_*.r*.npz")))
    by_job: dict[str, dict[int, str]] = {}
    for f in files:
        m = re.match(r"(.*)\.r(\d+)\.npz$", os.path.basename(f))
        by_job.setdefault(m.group(1), {})[int(m.group(2))] = f
    out = []
    for job, ranks in sorted(by_job.items()):
        z0 = np.load(ranks[min(ranks)])
        meta = json.loads(str(z0["meta"]))
        first = z0["first"]
        if "tokens" in z0.files:
            tokens = z0["tokens"]
        else:
            zl = np.load(ranks[max(ranks)])
            tokens = zl["tokens"]
        out.append(Dump(meta, first, tokens))
    return out


def load_records(prompt_file: str | Path, repo: str | Path | None = None) -> dict[str, dict]:
    p = Path(prompt_file)
    if not p.is_absolute() and repo is not None:
        p = Path(repo) / p
    recs = {}
    with p.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                r = json.loads(line)
                recs[r["id"]] = r
    return recs


# ------------------------------------------------------------------------------ routing traces


@dataclass
class Trace:
    meta: dict
    topk: int
    calls: np.ndarray  # [n, 7]: phase, wave, step, layer, rows, kind, n
    full: list  # per call: [rows, topk] array (kind 0) or None
    uniq: list  # per call: distinct ids (both kinds)


def load_trace(path: str | Path) -> Trace:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    topk = int(z["topk"])
    calls = z["calls"]
    full_flat, uniq_flat = z["full"], z["uniq"]
    full, uniq = [], []
    fo = uo = 0
    for c in calls:
        rows, kind, n = int(c[4]), int(c[5]), int(c[6])
        if kind == 0:
            a = full_flat[fo : fo + n].reshape(rows, -1)
            fo += n
            full.append(a)
            uniq.append(np.unique(a[a < 65535]))  # -1 padding wraps to 65535 in uint16
        else:
            full.append(None)
            uniq.append(uniq_flat[uo : uo + n])
            uo += n
    return Trace(meta, topk, calls, full, uniq)


def trace_files(d: str | Path) -> list[str]:
    return sorted(glob.glob(os.path.join(str(d), "h*", "route_*.r*.npz")))
