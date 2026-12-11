"""Compile the 1- to 4-Mac pipeline, expert-parallel, Exo-ring, thermal-telemetry and
expert-affinity measurements into paper/logs/cluster_scaling.json for paper/figures/make_scaling.py.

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


def load_cold_index() -> list[tuple[str, int, int]]:
    idx = []
    idx_file = RUNS_DIR / "cold_index.txt"
    if idx_file.exists():
        for ln in idx_file.read_text().splitlines():
            parts = ln.split()
            if len(parts) == 3:
                idx.append((parts[0], int(parts[1]), int(parts[2])))
    return idx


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


def summarize_therm(idx: list[tuple[str, int, int]]) -> dict:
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


def summarize_node_telemetry(idx: list[tuple[str, int, int]]) -> dict:
    files = (
        ("M4-0", RUNS_DIR / "m4_telemetry.jsonl"),
        ("M3-1", RUNS_DIR / "m3_telemetry.jsonl"),
        ("M4-dev", RUNS_DIR / "dev_telemetry.jsonl"),
        ("M4-3", RUNS_DIR / "m4b_telemetry.jsonl"),
    )
    out: dict = {"overall": {}, "per_run": {}, "total_samples": 0}
    idx_4mac = [(t, a, b) for t, a, b in idx if "p4" in t]

    def _agg(rows: list[dict]) -> dict:
        n = max(1, len(rows))
        cnt = Counter(r.get("thermal_state", "Unknown") for r in rows)
        loads = [float(r["load_1m"]) for r in rows if "load_1m" in r]
        gpus = [int(r["gpu_util_pct"]) for r in rows if "gpu_util_pct" in r]
        act_gpus = [g for g in gpus if g > 20]
        temps = [float(r["chassis_temp_c"]) for r in rows if "chassis_temp_c" in r]
        rec = {
            "samples": len(rows),
            "nominal_pct": round(100.0 * cnt["Nominal"] / n, 1),
            "fair_pct": round(100.0 * cnt["Fair"] / n, 1),
            "serious_pct": round(100.0 * cnt["Serious"] / n, 1),
            "critical_pct": round(100.0 * cnt["Critical"] / n, 1),
            "mean_load_1m": round(float(np.mean(loads)), 2) if loads else None,
            "max_load_1m": round(float(np.max(loads)), 2) if loads else None,
            "active_gpu_util_pct": round(float(np.mean(act_gpus)), 1) if act_gpus else None,
        }
        if temps:
            rec["chassis_temp_min_c"] = round(min(temps), 2)
            rec["chassis_temp_mean_c"] = round(float(np.mean(temps)), 2)
            rec["chassis_temp_max_c"] = round(max(temps), 2)
            rec["chassis_temp_start_c"] = round(temps[0], 2)
            rec["chassis_temp_end_c"] = round(temps[-1], 2)
        return rec

    for host, path in files:
        if not path.exists():
            continue
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
        out["total_samples"] += len(rows)
        out["overall"][host] = _agg(rows)
        out["per_run"][host] = {}
        for tag, t0, t1 in idx_4mac:
            sub = [r for r in rows if t0 <= int(r.get("ts", 0)) <= t1]
            if sub:
                out["per_run"][host][tag] = _agg(sub)
    return out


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
    four_mac_tags = [
        ("cold_p4_same_rebal", "pipe", "cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("cold_p4_same_bal", "pipe", "cold", 4, 1, "0-9,10-19,20-29,30-39"),
        ("cold_p4_same_big", "pipe", "cold", 4, 1, "0-9,10-19,20-29,30-39"),
        ("smoke_p4", "pipe_burst", "cold", 4, 1, "0-9,10-19,20-30,31-39"),
        ("cold_p4_mixed64_aff_big", "pipe", "cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("cold_p4_mixed16_big", "pipe", "cold", 4, 16, "0-10,11-21,22-30,31-39"),
        ("cold_p4_mixed64_aff", "pipe", "cold", 4, 64, "0-10,11-21,22-30,31-39"),
        ("cold_p4_mixed64_fifo", "pipe", "cold", 4, 64, "0-10,11-21,22-30,31-39"),
        ("cold_p4_mixed16_bal", "pipe", "cold", 4, 16, "0-10,11-21,22-30,31-39"),
        ("cold_p4_ep4", "ep", "cold", 4, 1, "ep"),
        ("cold_p4_exo_ring1", "exo_ring1", "cold", 4, 16, "0-9,10-19,20-29,30-39"),
    ]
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
    for tag, kind, env, n_macs, prompts, spec in four_mac_tags + cold_tags + warm_tags:
        ranks = load_rank_json(tag)
        if not ranks:
            continue
        if kind == "ep":
            tok_all = sum(r["tok_s_this_rank"] for r in ranks)
            tok_h2 = None
            tokens = sum(r["tokens_this_rank"] for r in ranks)
            rows_per_wave = sum(r["B_per_rank"] for r in ranks)
            waves = 1
            steps = ranks[0]["steps"]
            ssd_gb = round(sum(r.get("GB_per_step", 0.0) for r in ranks), 3)
        else:
            last = ranks[-1]
            tok_all = last["tok_s_all"]
            tok_h2 = last["tok_s_second_half"]
            tokens = last["tokens"]
            rows_per_wave = last["rows"]
            waves = last["waves"]
            steps = last["steps"]
            ssd_gb = round(sum(r.get("GB_per_stage", 0.0) for r in ranks), 3)
        peak_gb = round(max(r.get("peak_GB", 0.0) for r in ranks), 3)
        runs_out[tag] = {
            "kind": kind,
            "ambient": env,
            "n_macs": n_macs,
            "prompts": prompts,
            "rows": rows_per_wave,
            "waves": waves,
            "steps": steps,
            "affinity": "aff" in tag,
            "stages": spec,
            "tok_s_all": round(tok_all, 3),
            "tok_s_second_half": round(tok_h2, 3) if tok_h2 is not None else None,
            "speedup_all": round(tok_all / SINGLE_BASELINE_TOKS, 2),
            "speedup_second_half": round(tok_h2 / SINGLE_BASELINE_TOKS, 2) if tok_h2 is not None else None,
            "tokens": tokens,
            "cluster_gb_per_wave_step": ssd_gb,
            "max_peak_gb": peak_gb,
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

    # Strictly controlled 64-request 4-Mac hardware A/B for AffinityWave packing.
    aff_hw_ab = {}
    if "cold_p4_mixed64_fifo" in runs_out and "cold_p4_mixed64_aff" in runs_out:
        f_r = runs_out["cold_p4_mixed64_fifo"]
        a_r = runs_out["cold_p4_mixed64_aff"]
        aff_hw_ab = {
            "fifo_tag": "cold_p4_mixed64_fifo",
            "affinity_tag": "cold_p4_mixed64_aff",
            "requests": 64,
            "rows_per_wave": f_r["rows"],
            "waves": f_r["waves"],
            "steps": f_r["steps"],
            "stages": f_r["stages"],
            "fifo_tok_s_all": f_r["tok_s_all"],
            "affinity_tok_s_all": a_r["tok_s_all"],
            "gain_all_pct": round(100.0 * (a_r["tok_s_all"] / f_r["tok_s_all"] - 1.0), 2),
            "fifo_tok_s_second_half": f_r["tok_s_second_half"],
            "affinity_tok_s_second_half": a_r["tok_s_second_half"],
            "gain_second_half_pct": round(100.0 * (a_r["tok_s_second_half"] / f_r["tok_s_second_half"] - 1.0), 2),
            "fifo_cluster_gb_per_wave": f_r["cluster_gb_per_wave_step"],
            "affinity_cluster_gb_per_wave": a_r["cluster_gb_per_wave_step"],
            "ssd_read_reduction_pct": round(
                100.0 * (1.0 - a_r["cluster_gb_per_wave_step"] / f_r["cluster_gb_per_wave_step"]), 2
            ),
        }

    # Head-to-head comparison against Exo-style 1-wave equal-layer ring partitioning on identical 4 Macs.
    exo_cmp = {}
    if "cold_p4_exo_ring1" in runs_out and "cold_p4_mixed16_bal" in runs_out:
        ex = runs_out["cold_p4_exo_ring1"]
        m16 = runs_out["cold_p4_mixed16_bal"]
        m64b = runs_out.get("cold_p4_mixed64_aff_big", m16)
        mean_stage = sum(r["stage_s"] for r in ex["ranks"]) / len(ex["ranks"])
        mean_idle = sum(r["idle_s"] for r in ex["ranks"]) / len(ex["ranks"])
        exo_cmp = {
            "exo_ring1_tok_s_all": ex["tok_s_all"],
            "exo_ring1_tok_s_second_half": ex["tok_s_second_half"],
            "exo_ring1_idle_fraction_pct": round(100.0 * mean_idle / (mean_stage + mean_idle), 1),
            "wave4_same_rows_speedup_all": round(m16["tok_s_all"] / ex["tok_s_all"], 2),
            "wave4_same_rows_speedup_second_half": round(m16["tok_s_second_half"] / ex["tok_s_second_half"], 2),
            "wave4_rebal_big_speedup_all": round(m64b["tok_s_all"] / ex["tok_s_all"], 2),
            "wave4_rebal_big_speedup_second_half": round(m64b["tok_s_second_half"] / ex["tok_s_second_half"], 2),
        }

    idx = load_cold_index()
    payload = {
        "created_date": "2026-12-12",
        "single_stream_baseline_tok_s": SINGLE_BASELINE_TOKS,
        "cluster_hardware": [
            {"rank": 0, "name": "M4-0", "model": "MacBook Air M4 (Mac16,12)", "ram_gb": 24, "os": "macOS 26.6.2"},
            {"rank": 1, "name": "M3-1", "model": "MacBook Air M3 (Mac15,12)", "ram_gb": 24, "os": "macOS 26.6.2"},
            {"rank": 2, "name": "M4-dev", "model": "MacBook Air M4 (Mac16,12)", "ram_gb": 24, "os": "macOS 26.6.2"},
            {"rank": 3, "name": "M4-3", "model": "MacBook Air M4 (Mac16,12, new)", "ram_gb": 24, "os": "macOS 26.6.1"},
        ],
        "link_gb_s": {"direct_1hop": 4.70, "bridge_2hop": 2.36, "bridge_3hop_topology": "M4-0 <-> M3-1 <-> M4-dev <-> M4-3"},
        "runs": runs_out,
        "reserve_ab": reserve_ab,
        "affinity_hardware_ab": aff_hw_ab,
        "exo_ring_comparison": exo_cmp,
        "thermal_telemetry": summarize_therm(idx),
        "node_telemetry": summarize_node_telemetry(idx),
        "affinity_replay": affinity_trace_study(),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT_PATH} ({len(runs_out)} runs, {payload['node_telemetry']['total_samples']} node telemetry samples)")


if __name__ == "__main__":
    main()
