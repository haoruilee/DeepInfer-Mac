"""Compile the multi-Mac pipeline, expert-parallel, thermal-telemetry and affinity-replay
measurements into paper/logs/cluster_scaling.json for paper/figures/make_scaling.py.

Usage: .venv/bin/python scripts/archive_cluster_runs.py [~/runs] [paper/logs/cluster_scaling.json]
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import gzip
import json
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deepinfer_mac import scaling as SC  # noqa: E402

RUNS_DIR = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "runs"
OUT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "paper" / "logs" / "cluster_scaling.json"
SINGLE_BASELINE_TOKS = 1.27  # MacBook Air single-stream decode reference (tok/s)


def load_rank_json(tag: str) -> list[dict]:
    out = []
    for r in range(4):
        p = RUNS_DIR / f"{tag}_r{r}.log"
        if not p.exists():
            continue
        js = [json.loads(ln) for ln in p.read_text().splitlines() if ln.startswith("{")]
        if js:
            out.append(js[-1])
    return out


def load_step_trace(tag: str, rank: int) -> list[dict]:
    p = RUNS_DIR / f"{tag}_r{rank}.log"
    if not p.exists():
        return []
    pat = re.compile(
        r"rank (\d+) wave (\d+) tok\s+(\d+): layers (\d+-\d+)\s+stage\s+([\d.]+)s\s+idle\s+([\d.]+)s\s+"
        r"experts\s+([\d.]+) GB\s+SSD wait\s+([\d.]+)s\s+peak\s+([\d.]+) GB"
    )
    rows = []
    for ln in p.read_text().splitlines():
        m = pat.search(ln)
        if m:
            rows.append({
                "wave": int(m.group(2)), "tok": int(m.group(3)), "layers": m.group(4),
                "stage_s": float(m.group(5)), "idle_s": float(m.group(6)),
                "experts_gb": float(m.group(7)), "ssd_wait_s": float(m.group(8)),
                "peak_gb": float(m.group(9)),
            })
    return rows


def parse_therm(path: Path) -> list[tuple[int, str, int, float]]:
    if not path.exists():
        return []
    out = []
    ts = p = mhz = mw = None
    for ln in path.read_text().splitlines():
        m = re.search(r"\((.*? [+-]\d{4})\)", ln)
        if m:
            if ts is not None and p is not None:
                out.append((ts, p, mhz or 0, (mw or 0) / 1000.0))
            ts = int(datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp())
            p = mhz = mw = None
        elif ln.startswith("Current pressure level:"):
            p = ln.split(":", 1)[1].strip()
        elif ln.startswith("GPU HW active frequency:"):
            mhz = int(ln.split(":", 1)[1].strip().split()[0])
        elif ln.startswith("GPU Power:"):
            mw = int(ln.split(":", 1)[1].strip().split()[0])
    if ts is not None and p is not None:
        out.append((ts, p, mhz or 0, (mw or 0) / 1000.0))
    return out


def summarize_therm() -> dict:
    idx = []
    idx_file = RUNS_DIR / "cold_index.txt"
    if idx_file.exists():
        for ln in idx_file.read_text().splitlines():
            t, a, b = ln.split()
            idx.append((t, int(a), int(b)))
    res = {"per_run": {}, "dvfs_bins": {}}
    for host, fn in (("M4", RUNS_DIR / "m4_therm.log"), ("M3", RUNS_DIR / "m3_therm.log")):
        rows = parse_therm(fn)
        res["per_run"][host] = {}
        for tag, t0, t1 in idx:
            mid = t0 + (t1 - t0) // 2
            sub = [r for r in rows if mid <= r[0] <= t1]
            act = [r for r in sub if r[3] > 0.5]
            cnt = Counter(r[1] for r in sub)
            n = max(1, len(sub))
            res["per_run"][host][tag] = {
                "samples": len(sub),
                "nominal_pct": round(100.0 * cnt["Nominal"] / n, 1),
                "moderate_pct": round(100.0 * cnt["Moderate"] / n, 1),
                "heavy_pct": round(100.0 * cnt["Heavy"] / n, 1),
                "active_freq_mhz": round(sum(r[2] for r in act) / max(1, len(act)), 1),
                "active_power_w": round(sum(r[3] for r in act) / max(1, len(act)), 2),
                "mean_power_w": round(sum(r[3] for r in sub) / n, 2),
            }
        # Empirical DVFS power-frequency curve across active compute bursts (>1.5 W, >=600 MHz).
        act_all = [(r[2], r[3]) for r in rows if r[3] > 1.5 and r[2] >= 600]
        fs = np.array([x[0] for x in act_all], dtype=np.float64)
        ws = np.array([x[1] for x in act_all], dtype=np.float64)
        bins = []
        for lo, hi in ((600, 800), (800, 950), (950, 1100), (1100, 1250), (1250, 1450)):
            m = (fs >= lo) & (fs < hi)
            if int(m.sum()) >= 20:
                bins.append({
                    "range_mhz": [lo, hi],
                    "count": int(m.sum()),
                    "mean_mhz": round(float(fs[m].mean()), 1),
                    "p90_power_w": round(float(np.percentile(ws[m], 90)), 2),
                    "mean_power_w": round(float(ws[m].mean()), 2),
                })
        res["dvfs_bins"][host] = {"active_samples": len(act_all), "bins": bins}
    return res


def affinity_trace_study() -> dict:
    trace_path = ROOT / "paper" / "logs" / "expert_trace_m3.json.gz"
    d = json.loads(gzip.open(trace_path, "rt").read())
    rb = [d["record_bytes"][str(l)] for l in range(40)]
    segs_by_case: dict[str, list] = {}
    for r in d["runs"]:
        steps = [{int(l): set(s["layers"][l][0]) for l in s["layers"] if l.isdigit() and int(l) < 40} for s in r["decode"]]
        segs = []
        for s0 in range(0, len(steps), 10):
            chunk = steps[s0 : s0 + 10]
            if len(chunk) == 10:
                segs.append(([chunk[0][l] for l in range(40)], chunk[1:]))
        segs_by_case[r["case"]] = segs

    def eval_groups(pool, groups):
        t_len = len(pool[0][1])
        tot = 0.0
        for g in groups:
            for t in range(t_len):
                for l in range(40):
                    u = set()
                    for idx in g:
                        u |= pool[idx][1][t][l]
                    tot += len(u) * rb[l]
        return tot / (len(groups) * t_len) / 1e9

    rng = random.Random(42)
    configs = {}
    for w, p in ((4, 8), (4, 16), (8, 8)):
        per_dom = (w * p) // 4
        pool = []
        dom_indices: dict[str, list[int]] = {}
        for case in ("essay", "chinese", "code", "document"):
            dom_indices[case] = []
            for seg in segs_by_case[case][:per_dom]:
                dom_indices[case].append(len(pool))
                pool.append(seg)
        fifo_vals = []
        for _ in range(40):
            perm = list(range(len(pool)))
            rng.shuffle(perm)
            fifo_vals.append(eval_groups(pool, [perm[i * p : (i + 1) * p] for i in range(w)]))
        aff_groups = SC.group_waves_by_affinity([x[0] for x in pool], w, rb)
        aff_gb = eval_groups(pool, aff_groups)
        fifo_gb = float(np.mean(fifo_vals))
        entry = {
            "waves": w,
            "prompts_per_wave": p,
            "fifo_gb_per_step": round(fifo_gb, 3),
            "affinity_gb_per_step": round(aff_gb, 3),
            "reduction_pct": round(100.0 * (1.0 - aff_gb / fifo_gb), 2),
        }
        if w == 4:
            ora_gb = eval_groups(pool, list(dom_indices.values()))
            entry["domain_oracle_gb_per_step"] = round(ora_gb, 3)
            entry["oracle_gap_closed_pct"] = round(100.0 * (fifo_gb - aff_gb) / max(fifo_gb - ora_gb, 1e-9), 1)
        configs[f"W{w}_P{p}"] = entry
    return configs


def main():
    cold_tags = [
        ("cold_p3_same_bal", "pipe", "cold", 3, 1, "0-12,13-25,26-39"),
        ("cold_p3_same", "pipe", "cold", 3, 1, "0-11,12-22,23-39"),
        ("cold_ep3", "ep", "cold", 3, 1, "ep"),
        ("cold_p3_mixed_bal", "pipe", "cold", 3, 16, "0-13,14-27,28-39"),
        ("cold_p3_mixed", "pipe", "cold", 3, 16, "0-11,12-23,24-39"),
        ("cold_p2_same", "pipe", "cold", 2, 1, "0-20,21-39"),
        ("cold_p2_mixed", "pipe", "cold", 2, 16, "0-20,21-39"),
    ]
    warm_tags = [
        ("pipe2a", "pipe", "warm", 2, 1, "0-20,21-39"),
        ("pipe3b", "pipe", "warm", 3, 1, "0-11,12-22,23-39"),
        ("pipe3c", "pipe", "warm_dynamic_model", 3, 1, "0-12,13-25,26-39"),
        ("pipe3d", "pipe", "warm_dynamic_hill", 3, 1, "0-12,13-25,26-39"),
        ("warm_p3_mixed2", "pipe", "warm", 3, 16, "0-11,12-22,23-39"),
    ]
    runs_out = {}
    for tag, kind, env, n_macs, prompts, spec in cold_tags + warm_tags:
        ranks = load_rank_json(tag)
        if not ranks:
            continue
        if kind == "ep":
            tok_all = sum(r["tok_s_this_rank"] for r in ranks)
            tok_h2 = None
            tokens = sum(r["tokens_this_rank"] for r in ranks)
        else:
            last = ranks[-1]
            tok_all = last["tok_s_all"]
            tok_h2 = last["tok_s_second_half"]
            tokens = last["tokens"]
        runs_out[tag] = {
            "kind": kind,
            "ambient": env,
            "n_macs": n_macs,
            "prompts": prompts,
            "stages": spec,
            "tok_s_all": round(tok_all, 3),
            "tok_s_second_half": round(tok_h2, 3) if tok_h2 is not None else None,
            "speedup_all": round(tok_all / SINGLE_BASELINE_TOKS, 2),
            "speedup_second_half": round(tok_h2 / SINGLE_BASELINE_TOKS, 2) if tok_h2 is not None else None,
            "tokens": tokens,
            "ranks": ranks,
        }

    # Pre-fix cycle-eviction thrashing evidence from warm_p3_mixed (stopped at step 10 before reserve fix).
    pre_fix = load_step_trace("warm_p3_mixed", 2)
    post_fix = load_step_trace("warm_p3_mixed2", 2)
    reserve_ab = {
        "before_reserve_step5_r2": next((x for x in pre_fix if x["tok"] == 5), pre_fix[-1] if pre_fix else None),
        "before_reserve_step9_r2": pre_fix[-1] if pre_fix else None,
        "after_reserve_step5_r2": next((x for x in post_fix if x["tok"] == 5), post_fix[-1] if post_fix else None),
        "reads_per_use_before": 2.65,
        "reads_per_use_after": 0.99,
    }

    payload = {
        "created_date": "2026-12-11",
        "single_stream_baseline_tok_s": SINGLE_BASELINE_TOKS,
        "cluster_hardware": [
            {"rank": 0, "name": "M4-0", "model": "MacBook Air M4 (Mac16,12)", "ram_gb": 24},
            {"rank": 1, "name": "M3-1", "model": "MacBook Air M3 (Mac15,12)", "ram_gb": 24},
            {"rank": 2, "name": "M4-dev", "model": "MacBook Air M4 (Mac16,12)", "ram_gb": 24},
        ],
        "link_gb_s": {"dev_to_m3_direct": 4.70, "dev_to_m4_via_m3": 2.36},
        "runs": runs_out,
        "reserve_ab": reserve_ab,
        "thermal_telemetry": summarize_therm(),
        "affinity_replay": affinity_trace_study(),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT_PATH} ({len(runs_out)} runs)")


if __name__ == "__main__":
    main()
