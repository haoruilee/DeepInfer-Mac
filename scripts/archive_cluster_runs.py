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


def load_rank_json(tag: str) -> tuple[list[dict], float | None]:
    out = []
    prefills = []
    pat_pre = re.compile(r"prefilled in ([\d.]+)s")
    for r in range(4):
        p = RUNS_DIR / f"{tag}_r{r}.log"
        if not p.exists():
            continue
        lines = p.read_text().splitlines()
        rank_pre = None
        for ln in lines:
            m = pat_pre.search(ln)
            if m:
                rank_pre = float(m.group(1))
                prefills.append(rank_pre)
        js = [json.loads(ln) for ln in lines if ln.startswith("{")]
        if js:
            out.append(js[-1])
        else:
            tr = load_step_trace(tag, r)
            if tr:
                h2 = tr[len(tr) // 2 :]
                out.append({
                    "rank": r,
                    "layers": h2[-1]["layers"],
                    "prefill_s": rank_pre,
                    "stage_s": float(np.mean([x["stage_s"] for x in h2])),
                    "idle_s": float(np.mean([x["idle_s"] for x in h2])),
                    "GB_per_stage": float(np.mean([x["experts_gb"] for x in h2])),
                    "ssd_wait_s": float(np.mean([x["ssd_wait_s"] for x in h2])),
                    "peak_GB": max(x["peak_gb"] for x in tr),
                })
    return out, (round(max(prefills), 2) if prefills else None)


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


def loop_cut_replay() -> dict:
    """Deterministic cross-wave replay on stage 20-29 (S=270 3-bit slots, 120-slot streaming ring)."""
    trace_path = ROOT / "paper" / "logs" / "expert_trace_m3.json.gz"
    d = json.loads(gzip.open(trace_path, "rt").read())
    rb = [d["record_bytes"][str(l)] for l in range(40)]
    pool = []
    for case in ("essay", "chinese", "code", "document"):
        c_segs = []
        for r in d["runs"]:
            if r["case"] == case:
                steps = [{int(l): s["layers"][l][0] for l in s["layers"] if l.isdigit() and int(l) < 40} for s in r["decode"]]
                for s0 in range(0, len(steps), 10):
                    chunk = steps[s0 : s0 + 10]
                    if len(chunk) == 10:
                        c_segs.append(([set(chunk[0][l]) for l in range(40)], chunk[1:]))
        pool.extend(c_segs[:16])
    groups = SC.group_waves_by_affinity([x[0] for x in pool], 4, rb)
    l0, l1, slots, ring = 20, 30, 270, 120
    anc_per_layer = (slots - ring) // (l1 - l0)

    def _sim(mode: str) -> int:
        res: set[tuple[int, int]] = set()
        order: list[tuple[int, int]] = []
        anchors: dict[int, set[int]] = {l: set() for l in range(l0, l1)}
        cw_mask: dict[int, np.ndarray] = {l: np.zeros(384, dtype=np.uint8) for l in range(l0, l1)}
        cw_ema: dict[int, np.ndarray] = {l: np.zeros(384, dtype=np.float32) for l in range(l0, l1)}
        pop4 = np.array([bin(i).count("1") for i in range(16)], dtype=np.int32)
        misses = 0
        for t in range(len(pool[0][1])):
            for g in groups:
                for l in range(l0, l1):
                    cnt: Counter[int] = Counter()
                    for idx in g:
                        for e in pool[idx][1][t][l]:
                            cnt[e] += 1
                    active_ids = sorted(cnt)
                    for e in active_ids:
                        k = (l, e)
                        if k not in res:
                            misses += 1
                            if len(res) >= slots:
                                victim = next(
                                    (c for c in order if c[0] != l and not (mode != "none" and c[1] in anchors[c[0]])),
                                    None,
                                )
                                if victim is None:
                                    victim = next((c for c in order if c[0] != l), order[0])
                                res.remove(victim)
                                order.remove(victim)
                            res.add(k)
                            order.append(k)
                        else:
                            order.remove(k)
                            order.append(k)
                    if mode == "single_wave":
                        anchors[l] = {e for e, _ in cnt.most_common(anc_per_layer)}
                    elif mode == "crosswave_bitmask":
                        m = (cw_mask[l] << 1) & 0x0F
                        for e in active_ids:
                            m[e] |= 1
                        cw_mask[l] = m
                        ema = cw_ema[l] * 0.75
                        for e, c_val in cnt.items():
                            ema[e] += float(c_val)
                        cw_ema[l] = ema
                        cand = sorted({e for sl_l, e in res if sl_l == l} | set(active_ids))
                        cand.sort(key=lambda e: (int(pop4[m[e]]), float(ema[e])), reverse=True)
                        anchors[l] = set(cand[:anc_per_layer])
        return misses

    m_base = _sim("none")
    m_lc = _sim("single_wave")
    m_cw = _sim("crosswave_bitmask")
    hits_lc = m_base - m_lc
    hits_cw = m_base - m_cw
    return {
        "stage_layers": "20-29",
        "slab_slots": slots,
        "streaming_ring_slots": ring,
        "anchors_per_layer": anc_per_layer,
        "total_expert_demands": m_base,
        "unanchored_misses": m_base,
        "unanchored_hit_rate_pct": 0.0,
        "loop_cut_misses": m_lc,
        "loop_cut_hits": hits_lc,
        "loop_cut_hit_rate_pct": round(100.0 * (1.0 - m_lc / m_base), 2),
        "miss_reduction_pct": round(100.0 * (1.0 - m_lc / m_base), 2),
        "v7_crosswave_bitmask_misses": m_cw,
        "v7_crosswave_bitmask_hits": hits_cw,
        "v7_crosswave_bitmask_hit_rate_pct": round(100.0 * (1.0 - m_cw / m_base), 2),
        "v7_crosswave_hit_gain_pct": round(100.0 * (hits_cw / max(hits_lc, 1) - 1.0), 2),
    }


def main():
    four_mac_tags = [
        ("fan_p4_v5_same_b2560", "pipe_v5_fan", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_same_s42_b2560", "pipe_v5_fan", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_same_s101_b2560", "pipe_v5_fan", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_same_b3840", "pipe_v5_fan", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_mixed64_yoco_b3328", "pipe_v5_fan", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v5_mixed64_code64_b3328", "pipe_v5_fan", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v5_mixed64_stem64_b3328", "pipe_v5_fan", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v5_marathon100_mixed64_b2560", "pipe_v5_fan_marathon", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v5_pareto_same_b512", "pipe_v5_fan_pareto", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_pareto_same_b1024", "pipe_v5_fan_pareto", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_pareto_same_b1536", "pipe_v5_fan_pareto", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_pareto_same_b2048", "pipe_v5_fan_pareto", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_pareto_mixed64_b512", "pipe_v5_fan_pareto", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v5_pareto_mixed64_b1024", "pipe_v5_fan_pareto", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v5_pareto_mixed64_b1536", "pipe_v5_fan_pareto", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v5_longctx256_b512", "pipe_v5_fan_longctx", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_longctx512_b512", "pipe_v5_fan_longctx", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_longctx1024_b512", "pipe_v5_fan_longctx", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_longctx2048_b512", "pipe_v5_fan_longctx", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v5_mixed64_eq_b3328", "pipe_v5_fan", "fan_cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("fan_p4_exo_ring1_mixed64_b3328", "exo_ring1_v5", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_abl0_w1_lru_eq_b2560", "ablation_v6", "fan_cold", 4, 16, "0-9,10-19,20-29,30-39"),
        ("fan_p4_abl1_w4_lru_fifo_eq_b2560", "ablation_v6", "fan_cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("fan_p4_abl2_w4_cycle_res_fifo_eq_b2560", "ablation_v6", "fan_cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("fan_p4_abl3_w4_loopcut_hitfirst_fifo_eq_b2560", "ablation_v6", "fan_cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("fan_p4_abl4_w4_affinity_eq_b2560", "ablation_v6", "fan_cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("fan_p4_abl5_w4_active_attn_eq_b2560", "ablation_v6", "fan_cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("fan_p4_abl6_w4_full_v5_yoco_1hop_b2560", "ablation_v6", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_abl7_w4_full_v5_yoco_multihop_b2560", "ablation_v6_multihop", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_abl8a_w4_same_1hop_b2560", "ablation_v6_1hop", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_abl8b_w4_same_multihop_b2560", "ablation_v6_multihop", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v7_ab0_singlewave_anchors_b2560", "ablation_v7_anchors", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v7_ab1_crosswave_anchors_b2560", "ablation_v7_anchors", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v7_varlen_padded192_static_b1024", "ablation_v7_ragged", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v7_varlen_ragged_static_b1024", "ablation_v7_ragged", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v7_varlen_ragged_cont_eos_b1024", "ablation_v7_ragged", "fan_cold", 4, 112, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v7_energy_same_b2560", "energy_v7", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v8_same_b16", "scaling_v8", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v8_same_b64", "scaling_v8", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v8_same_b256", "scaling_v8", "fan_cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("fan_p4_v8_poisson_lam035_ragged_b1024", "poisson_v8_ragged", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("fan_p4_v8_poisson_lam065_ragged_b1024", "poisson_v8_ragged", "fan_cold", 4, 64, "0-8,9-17,18-28,29-39"),
        ("cold_p4_v4_same_b2560", "pipe_v4", "cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("cold_p4_v4_same_ultra", "pipe_v4", "cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("cold_p4_same_rebal", "pipe", "cold", 4, 1, "0-8,9-18,19-29,30-39"),
        ("cold_p4_same_bal", "pipe", "cold", 4, 1, "0-9,10-19,20-29,30-39"),
        ("cold_p4_same_big", "pipe", "cold", 4, 1, "0-9,10-19,20-29,30-39"),
        ("smoke_p4", "pipe_burst", "cold", 4, 1, "0-9,10-19,20-30,31-39"),
        ("smoke_p4_v4_b3840", "pipe_v4_burst", "cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("cold_p4_v4_mixed64_ultra", "pipe_v4", "cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("cold_p4_v4_mixed64_b2560", "pipe_v4", "cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("cold_p4_mixed64_aff_big", "pipe", "cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("cold_p4_mixed16_big", "pipe", "cold", 4, 16, "0-10,11-21,22-30,31-39"),
        ("cold_p4_mixed64_aff", "pipe", "cold", 4, 64, "0-10,11-21,22-30,31-39"),
        ("cold_p4_mixed64_fifo", "pipe", "cold", 4, 64, "0-10,11-21,22-30,31-39"),
        ("cold_p4_mixed16_bal", "pipe", "cold", 4, 16, "0-10,11-21,22-30,31-39"),
        ("cold_p4_lru_fifo64", "lru_fifo", "cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("cold_p4_flexgen64", "flexgen", "cold", 4, 64, "0-9,10-19,20-29,30-39"),
        ("cold_p4_ep4", "ep", "cold", 4, 1, "ep"),
        ("cold_p4_exo_ring1", "exo_ring1", "cold", 4, 16, "0-9,10-19,20-29,30-39"),
    ]
    cold_tags = [
        ("fan_p3_v8_same_b16", "scaling_v8", "fan_cold", 3, 1, "0-12,13-23,24-39"),
        ("fan_p3_v8_same_b64", "scaling_v8", "fan_cold", 3, 1, "0-12,13-23,24-39"),
        ("fan_p3_v8_same_b256", "scaling_v8", "fan_cold", 3, 1, "0-12,13-23,24-39"),
        ("fan_p3_v8_same_b2560", "scaling_v8", "fan_cold", 3, 1, "0-12,13-23,24-39"),
        ("fan_p3_v8_mixed48_b2560", "scaling_v8", "fan_cold", 3, 48, "0-12,13-23,24-39"),
        ("fan_p2_v8_same_b16", "scaling_v8", "fan_cold", 2, 1, "0-20,21-39"),
        ("fan_p2_v8_same_b64", "scaling_v8", "fan_cold", 2, 1, "0-20,21-39"),
        ("fan_p2_v8_same_b256", "scaling_v8", "fan_cold", 2, 1, "0-20,21-39"),
        ("fan_p2_v8_same_b2560", "scaling_v8", "fan_cold", 2, 1, "0-20,21-39"),
        ("fan_p2_v8_mixed32_b2560", "scaling_v8", "fan_cold", 2, 32, "0-20,21-39"),
        ("fan_p3_v5_hom3m4_same_b2560", "pipe_v5_fan_3m4", "fan_cold", 3, 1, "0-11,12-24,25-39"),
        ("fan_p3_v5_hom3m4_mixed48_b2560", "pipe_v5_fan_3m4", "fan_cold", 3, 48, "0-11,12-24,25-39"),
        ("fan_p3_v5_het_yoco_same_b2560", "pipe_v5_fan", "fan_cold", 3, 1, "0-12,13-23,24-39"),
        ("fan_p3_v5_same_b2560", "pipe_v5_fan", "fan_cold", 3, 1, "0-12,13-25,26-39"),
        ("fan_p3_v5_mixed48_b2560", "pipe_v5_fan", "fan_cold", 3, 48, "0-13,14-27,28-39"),
        ("fan_p2_v5_same_b2560", "pipe_v5_fan", "fan_cold", 2, 1, "0-20,21-39"),
        ("fan_p2_v5_mixed64_b2560", "pipe_v5_fan", "fan_cold", 2, 64, "0-20,21-39"),
        ("fan_p2_v5_mixed32_b2560", "pipe_v5_fan", "fan_cold", 2, 32, "0-20,21-39"),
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
        ranks, prefill_s = load_rank_json(tag)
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
            "affinity": bool(ranks[0].get("wave_groups")) or ("aff" in tag),
            "stages": spec,
            "prefill_s": prefill_s,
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

    # v4 lossless mechanism A/Bs (Loop-Cut anchors + Active-Key attention + Single-Pass Prefill + Deferred State).
    v4_ab = {}
    if {"cold_p4_mixed64_aff_big", "cold_p4_v4_mixed64_b2560", "cold_p4_v4_mixed64_ultra",
            "cold_p4_same_rebal", "cold_p4_v4_same_b2560", "smoke_p4_v4_b3840"} <= set(runs_out):
        v3_m = runs_out["cold_p4_mixed64_aff_big"]
        v4_m = runs_out["cold_p4_v4_mixed64_b2560"]
        v4_mu = runs_out["cold_p4_v4_mixed64_ultra"]
        v4_mb = runs_out["smoke_p4_v4_b3840"]
        v3_s = runs_out["cold_p4_same_rebal"]
        v4_s = runs_out["cold_p4_v4_same_b2560"]
        v4_su = runs_out["cold_p4_v4_same_ultra"]
        v4_ab = {
            "mixed64_matched_b2560": {
                "v3_tag": "cold_p4_mixed64_aff_big",
                "v4_tag": "cold_p4_v4_mixed64_b2560",
                "v3_tok_s_all": v3_m["tok_s_all"],
                "v4_tok_s_all": v4_m["tok_s_all"],
                "gain_all_pct": round(100.0 * (v4_m["tok_s_all"] / v3_m["tok_s_all"] - 1.0), 2),
                "v3_tok_s_second_half": v3_m["tok_s_second_half"],
                "v4_tok_s_second_half": v4_m["tok_s_second_half"],
                "gain_second_half_pct": round(100.0 * (v4_m["tok_s_second_half"] / v3_m["tok_s_second_half"] - 1.0), 2),
                "v3_cluster_gb_per_wave": v3_m["cluster_gb_per_wave_step"],
                "v4_cluster_gb_per_wave": v4_m["cluster_gb_per_wave_step"],
                "loop_cut_ssd_reduction_gb": round(
                    v3_m["cluster_gb_per_wave_step"] - v4_m["cluster_gb_per_wave_step"], 3
                ),
                "loop_cut_ssd_reduction_pct": round(
                    100.0 * (1.0 - v4_m["cluster_gb_per_wave_step"] / v3_m["cluster_gb_per_wave_step"]), 2
                ),
                "v3_peak_gb": v3_m["max_peak_gb"],
                "v4_peak_gb": v4_m["max_peak_gb"],
                "deferred_state_peak_saving_gb": round(v3_m["max_peak_gb"] - v4_m["max_peak_gb"], 3),
                "v3_prefill_s": v3_m["prefill_s"],
                "v4_prefill_s": v4_m["prefill_s"],
                "prefill_speedup_x": round(v3_m["prefill_s"] / v4_m["prefill_s"], 2),
            },
            "mixed64_ultra_b3328": {
                "v4_ultra_tag": "cold_p4_v4_mixed64_ultra",
                "tok_s_all": v4_mu["tok_s_all"],
                "speedup_all": v4_mu["speedup_all"],
                "tok_s_second_half": v4_mu["tok_s_second_half"],
                "speedup_second_half": v4_mu["speedup_second_half"],
                "gain_over_v3_all_pct": round(100.0 * (v4_mu["tok_s_all"] / v3_m["tok_s_all"] - 1.0), 2),
                "gain_over_v3_second_half_pct": round(
                    100.0 * (v4_mu["tok_s_second_half"] / v3_m["tok_s_second_half"] - 1.0), 2
                ),
                "burst_b3840_tok_s_all": v4_mb["tok_s_all"],
                "burst_b3840_speedup_all": v4_mb["speedup_all"],
                "burst_b3840_tok_s_second_half": v4_mb["tok_s_second_half"],
            },
            "same_matched_b2560": {
                "v3_tag": "cold_p4_same_rebal",
                "v4_tag": "cold_p4_v4_same_b2560",
                "v3_tok_s_all": v3_s["tok_s_all"],
                "v4_tok_s_all": v4_s["tok_s_all"],
                "gain_all_pct": round(100.0 * (v4_s["tok_s_all"] / v3_s["tok_s_all"] - 1.0), 2),
                "v3_tok_s_second_half": v3_s["tok_s_second_half"],
                "v4_tok_s_second_half": v4_s["tok_s_second_half"],
                "gain_second_half_pct": round(100.0 * (v4_s["tok_s_second_half"] / v3_s["tok_s_second_half"] - 1.0), 2),
                "v4_ultra_b3328_tok_s_all": v4_su["tok_s_all"],
                "v4_ultra_b3328_tok_s_second_half": v4_su["tok_s_second_half"],
            },
        }

    # Omnidirectional peer-algorithm comparison on the identical 4x 24 GB MacBook Air cluster.
    peer_cmp = {}
    if {"cold_p4_exo_ring1", "cold_p4_flexgen64", "cold_p4_lru_fifo64", "cold_p4_mixed64_fifo",
            "cold_p4_ep4", "cold_p4_v4_mixed64_b2560", "cold_p4_v4_mixed64_ultra",
            "smoke_p4_v4_b3840", "cold_p4_v4_same_b2560"} <= set(runs_out):
        ex = runs_out["cold_p4_exo_ring1"]
        fg = runs_out["cold_p4_flexgen64"]
        lf = runs_out["cold_p4_lru_fifo64"]
        pf = runs_out["cold_p4_mixed64_fifo"]
        ep = runs_out["cold_p4_ep4"]
        v4m25 = runs_out["cold_p4_v4_mixed64_b2560"]
        v4m33 = runs_out["cold_p4_v4_mixed64_ultra"]
        v4mb = runs_out["smoke_p4_v4_b3840"]
        v4s25 = runs_out["cold_p4_v4_same_b2560"]
        fg_stage = sum(r["stage_s"] for r in fg["ranks"]) / len(fg["ranks"])
        fg_idle = sum(r["idle_s"] for r in fg["ranks"]) / len(fg["ranks"])
        peer_cmp = {
            "exo_ring1_tok_s_all": ex["tok_s_all"],
            "exo_ring1_tok_s_second_half": ex["tok_s_second_half"],
            "flexgen_tok_s_all": fg["tok_s_all"],
            "flexgen_tok_s_second_half": fg["tok_s_second_half"],
            "flexgen_idle_fraction_pct": round(100.0 * fg_idle / (fg_stage + fg_idle), 1),
            "flexgen_cluster_gb_per_subbatch": fg["cluster_gb_per_wave_step"],
            "lru_fifo_tok_s_all": lf["tok_s_all"],
            "lru_fifo_tok_s_second_half": lf["tok_s_second_half"],
            "lru_fifo_cluster_gb_per_wave": lf["cluster_gb_per_wave_step"],
            "petals_fifo_tok_s_all": pf["tok_s_all"],
            "petals_fifo_tok_s_second_half": pf["tok_s_second_half"],
            "ep4_same_tok_s_all": ep["tok_s_all"],
            "v4_mixed64_sustained_over_exo_x": round(v4m33["tok_s_all"] / ex["tok_s_all"], 2),
            "v4_mixed64_burst_over_exo_x": round(v4mb["tok_s_all"] / ex["tok_s_all"], 2),
            "v4_mixed64_sustained_over_flexgen_x": round(v4m33["tok_s_all"] / fg["tok_s_all"], 2),
            "v4_mixed64_burst_over_flexgen_x": round(v4mb["tok_s_all"] / fg["tok_s_all"], 2),
            "v4_mixed64_sustained_over_lru_fifo_x": round(v4m33["tok_s_all"] / lf["tok_s_all"], 2),
            "v4_mixed64_steady_over_lru_fifo_pct": round(
                100.0 * (v4m33["tok_s_second_half"] / lf["tok_s_second_half"] - 1.0), 1
            ),
            "v4_b2560_ssd_saving_vs_lru_fifo_pct": round(
                100.0 * (1.0 - v4m25["cluster_gb_per_wave_step"] / lf["cluster_gb_per_wave_step"]), 1
            ),
            "v4_mixed64_steady_over_petals_fifo_pct": round(
                100.0 * (v4m33["tok_s_second_half"] / pf["tok_s_second_half"] - 1.0), 1
            ),
            "v4_same_over_ep4_pct": round(100.0 * (v4s25["tok_s_all"] / ep["tok_s_all"] - 1.0), 1),
            "v4_mixed64_over_ep4_same_pct": round(100.0 * (v4m33["tok_s_all"] / ep["tok_s_all"] - 1.0), 1),
        }

    # v5 fan-cooled + YOCO-rebalanced extreme sprint comparison.
    v5_ab = {}
    if "fan_p4_v5_same_b2560" in runs_out and "cold_p4_v4_same_b2560" in runs_out:
        f25 = runs_out["fan_p4_v5_same_b2560"]
        p25 = runs_out["cold_p4_v4_same_b2560"]
        v5_ab["same_matched_b2560_fan_vs_passive"] = {
            "passive_v4_tag": "cold_p4_v4_same_b2560",
            "fan_v5_tag": "fan_p4_v5_same_b2560",
            "passive_tok_s_all": p25["tok_s_all"],
            "fan_tok_s_all": f25["tok_s_all"],
            "gain_all_pct": round(100.0 * (f25["tok_s_all"] / p25["tok_s_all"] - 1.0), 2),
            "passive_tok_s_second_half": p25["tok_s_second_half"],
            "fan_tok_s_second_half": f25["tok_s_second_half"],
            "gain_second_half_pct": round(100.0 * (f25["tok_s_second_half"] / p25["tok_s_second_half"] - 1.0), 2),
            "fan_speedup_over_single_all": f25["speedup_all"],
            "fan_speedup_over_single_second_half": f25["speedup_second_half"],
        }
    if "fan_p4_v5_same_b3840" in runs_out:
        f38 = runs_out["fan_p4_v5_same_b3840"]
        v5_ab["same_ultra_b3840_15360seqs"] = {
            "tag": "fan_p4_v5_same_b3840",
            "concurrent_sequences": f38["rows"] * f38["waves"],
            "tok_s_all": f38["tok_s_all"],
            "tok_s_second_half": f38["tok_s_second_half"],
            "speedup_all": f38["speedup_all"],
            "speedup_second_half": f38["speedup_second_half"],
            "cluster_gb_per_wave_step": f38["cluster_gb_per_wave_step"],
            "max_peak_gb": f38["max_peak_gb"],
        }
    if "fan_p4_v5_mixed64_yoco_b3328" in runs_out and "cold_p4_v4_mixed64_ultra" in runs_out:
        fm = runs_out["fan_p4_v5_mixed64_yoco_b3328"]
        pm = runs_out["cold_p4_v4_mixed64_ultra"]
        v5_ab["mixed64_yoco_fan_vs_passive_v4"] = {
            "passive_v4_tag": "cold_p4_v4_mixed64_ultra",
            "fan_v5_yoco_tag": "fan_p4_v5_mixed64_yoco_b3328",
            "passive_stages": pm["stages"],
            "fan_yoco_stages": fm["stages"],
            "passive_tok_s_all": pm["tok_s_all"],
            "fan_yoco_tok_s_all": fm["tok_s_all"],
            "gain_all_pct": round(100.0 * (fm["tok_s_all"] / pm["tok_s_all"] - 1.0), 2),
            "passive_tok_s_second_half": pm["tok_s_second_half"],
            "fan_yoco_tok_s_second_half": fm["tok_s_second_half"],
            "gain_second_half_pct": round(100.0 * (fm["tok_s_second_half"] / pm["tok_s_second_half"] - 1.0), 2),
            "fan_yoco_speedup_all": fm["speedup_all"],
            "fan_yoco_speedup_second_half": fm["speedup_second_half"],
        }
    if "fan_p4_v5_mixed64_eq_b3328" in runs_out and "cold_p4_v4_mixed64_ultra" in runs_out:
        feq = runs_out["fan_p4_v5_mixed64_eq_b3328"]
        pm = runs_out["cold_p4_v4_mixed64_ultra"]
        v5_ab["mixed64_deconfounded_fan_only_eq_stages"] = {
            "passive_eq_tag": "cold_p4_v4_mixed64_ultra",
            "fan_eq_tag": "fan_p4_v5_mixed64_eq_b3328",
            "stages": "0-9,10-19,20-29,30-39",
            "passive_tok_s_all": pm["tok_s_all"],
            "fan_eq_tok_s_all": feq["tok_s_all"],
            "pure_fan_gain_all_pct": round(100.0 * (feq["tok_s_all"] / pm["tok_s_all"] - 1.0), 2),
            "passive_tok_s_second_half": pm["tok_s_second_half"],
            "fan_eq_tok_s_second_half": feq["tok_s_second_half"],
            "pure_fan_gain_second_half_pct": round(100.0 * (feq["tok_s_second_half"] / pm["tok_s_second_half"] - 1.0), 2),
        }
    if "fan_p4_v5_mixed64_eq_b3328" in runs_out and "fan_p4_v5_mixed64_yoco_b3328" in runs_out:
        feq = runs_out["fan_p4_v5_mixed64_eq_b3328"]
        fm = runs_out["fan_p4_v5_mixed64_yoco_b3328"]
        v5_ab["mixed64_deconfounded_yoco_rebal_only_under_fan"] = {
            "fan_eq_tag": "fan_p4_v5_mixed64_eq_b3328",
            "fan_yoco_tag": "fan_p4_v5_mixed64_yoco_b3328",
            "fan_eq_tok_s_all": feq["tok_s_all"],
            "fan_yoco_tok_s_all": fm["tok_s_all"],
            "pure_yoco_gain_all_pct": round(100.0 * (fm["tok_s_all"] / feq["tok_s_all"] - 1.0), 2),
            "fan_eq_tok_s_second_half": feq["tok_s_second_half"],
            "fan_yoco_tok_s_second_half": fm["tok_s_second_half"],
            "pure_yoco_gain_second_half_pct": round(100.0 * (fm["tok_s_second_half"] / feq["tok_s_second_half"] - 1.0), 2),
        }
    if "fan_p4_exo_ring1_mixed64_b3328" in runs_out and "fan_p4_v5_mixed64_yoco_b3328" in runs_out:
        fexo = runs_out["fan_p4_exo_ring1_mixed64_b3328"]
        fm = runs_out["fan_p4_v5_mixed64_yoco_b3328"]
        mean_stage = sum(r["stage_s"] for r in fexo["ranks"]) / len(fexo["ranks"])
        mean_idle = sum(r["idle_s"] for r in fexo["ranks"]) / len(fexo["ranks"])
        v5_ab["matched_b3328_64prompt_yoco_vs_exo_ring1"] = {
            "exo_matched_tag": "fan_p4_exo_ring1_mixed64_b3328",
            "wave4_v5_tag": "fan_p4_v5_mixed64_yoco_b3328",
            "exo_tok_s_all": fexo["tok_s_all"],
            "exo_tok_s_second_half": fexo["tok_s_second_half"],
            "exo_idle_fraction_pct": round(100.0 * mean_idle / (mean_stage + mean_idle), 1),
            "wave4_over_exo_matched_all_x": round(fm["tok_s_all"] / fexo["tok_s_all"], 2),
            "wave4_over_exo_matched_second_half_x": round(fm["tok_s_second_half"] / fexo["tok_s_second_half"], 2),
        }

    # n=3 workload / seed variance summaries
    same_n3_tags = [t for t in ("fan_p4_v5_same_b2560", "fan_p4_v5_same_s42_b2560", "fan_p4_v5_same_s101_b2560") if t in runs_out]
    if len(same_n3_tags) >= 2:
        alls = [runs_out[t]["tok_s_all"] for t in same_n3_tags]
        halfs = [runs_out[t]["tok_s_second_half"] for t in same_n3_tags]
        v5_ab["same_b2560_n3_variance"] = {
            "tags": same_n3_tags,
            "n": len(same_n3_tags),
            "tok_s_all_runs": alls,
            "tok_s_all_mean": round(float(np.mean(alls)), 2),
            "tok_s_all_std": round(float(np.std(alls, ddof=1)), 2),
            "tok_s_second_half_runs": halfs,
            "tok_s_second_half_mean": round(float(np.mean(halfs)), 2),
            "tok_s_second_half_std": round(float(np.std(halfs, ddof=1)), 2),
            "total_tokens_across_runs": sum(runs_out[t]["tokens"] for t in same_n3_tags),
        }

    mix_n3_tags = [t for t in ("fan_p4_v5_mixed64_yoco_b3328", "fan_p4_v5_mixed64_code64_b3328", "fan_p4_v5_mixed64_stem64_b3328") if t in runs_out]
    if len(mix_n3_tags) >= 2:
        alls = [runs_out[t]["tok_s_all"] for t in mix_n3_tags]
        halfs = [runs_out[t]["tok_s_second_half"] for t in mix_n3_tags]
        v5_ab["mixed64_b3328_n3_suite_variance"] = {
            "tags": mix_n3_tags,
            "suites": ["multilingual64", "code64", "stem64"][: len(mix_n3_tags)],
            "n": len(mix_n3_tags),
            "tok_s_all_runs": alls,
            "tok_s_all_mean": round(float(np.mean(alls)), 2),
            "tok_s_all_std": round(float(np.std(alls, ddof=1)), 2),
            "tok_s_second_half_runs": halfs,
            "tok_s_second_half_mean": round(float(np.mean(halfs)), 2),
            "tok_s_second_half_std": round(float(np.std(halfs, ddof=1)), 2),
            "total_tokens_across_runs": sum(runs_out[t]["tokens"] for t in mix_n3_tags),
        }

    if "fan_p3_v5_hom3m4_same_b2560" in runs_out and "fan_p3_v5_same_b2560" in runs_out:
        hom = runs_out["fan_p3_v5_hom3m4_same_b2560"]
        het = runs_out["fan_p3_v5_same_b2560"]
        het_rebal = runs_out.get("fan_p3_v5_het_yoco_same_b2560")
        v5_ab["three_mac_homogeneous_3m4_vs_heterogeneous_2m4_1m3"] = {
            "hom_3m4_same_tag": "fan_p3_v5_hom3m4_same_b2560",
            "het_2m4_1m3_eq_tag": "fan_p3_v5_same_b2560",
            "het_2m4_1m3_yoco_tag": "fan_p3_v5_het_yoco_same_b2560" if het_rebal else None,
            "hom_3m4_tok_s_all": hom["tok_s_all"],
            "hom_3m4_tok_s_second_half": hom["tok_s_second_half"],
            "het_eq_tok_s_all": het["tok_s_all"],
            "het_eq_tok_s_second_half": het["tok_s_second_half"],
            "het_yoco_tok_s_all": het_rebal["tok_s_all"] if het_rebal else None,
            "het_yoco_tok_s_second_half": het_rebal["tok_s_second_half"] if het_rebal else None,
            "hom_over_het_eq_pct": round(100.0 * (hom["tok_s_all"] / het["tok_s_all"] - 1.0), 2),
        }

    if "fan_p4_v5_marathon100_mixed64_b2560" in runs_out:
        mar = runs_out["fan_p4_v5_marathon100_mixed64_b2560"]
        r3_trace = load_step_trace("fan_p4_v5_marathon100_mixed64_b2560", 3)
        q_size = max(1, len(r3_trace) // 4)
        q_means = [
            round(float(np.mean([x["stage_s"] for x in r3_trace[i * q_size : (i + 1) * q_size]])), 3)
            for i in range(4)
            if r3_trace[i * q_size : (i + 1) * q_size]
        ]
        v5_ab["marathon_100step_1m_tokens"] = {
            "tag": "fan_p4_v5_marathon100_mixed64_b2560",
            "steps": mar["steps"],
            "total_waves": mar["steps"] * mar["waves"],
            "tokens_generated": mar["tokens"],
            "tok_s_all": mar["tok_s_all"],
            "tok_s_second_half": mar["tok_s_second_half"],
            "cluster_gb_per_wave_step": mar["cluster_gb_per_wave_step"],
            "total_nvme_tb_read": round(mar["cluster_gb_per_wave_step"] * mar["steps"] * mar["waves"] / 1000.0, 2),
            "max_peak_gb": mar["max_peak_gb"],
            "r3_quartile_mean_stage_s": q_means,
        }

    v7_summary: dict = {}
    if {"fan_p4_v7_ab0_singlewave_anchors_b2560", "fan_p4_v7_ab1_crosswave_anchors_b2560"} <= set(runs_out):
        r0 = runs_out["fan_p4_v7_ab0_singlewave_anchors_b2560"]
        r1 = runs_out["fan_p4_v7_ab1_crosswave_anchors_b2560"]
        v7_summary["crosswave_anchors_ab"] = {
            "singlewave_tag": "fan_p4_v7_ab0_singlewave_anchors_b2560",
            "crosswave_tag": "fan_p4_v7_ab1_crosswave_anchors_b2560",
            "singlewave_tok_s_all": r0["tok_s_all"],
            "crosswave_tok_s_all": r1["tok_s_all"],
            "singlewave_tok_s_second_half": r0["tok_s_second_half"],
            "crosswave_tok_s_second_half": r1["tok_s_second_half"],
            "singlewave_gb_per_wave": r0["cluster_gb_per_wave_step"],
            "crosswave_gb_per_wave": r1["cluster_gb_per_wave_step"],
            "nvme_saved_gb_per_wave": round(r0["cluster_gb_per_wave_step"] - r1["cluster_gb_per_wave_step"], 3),
            "nvme_reduction_pct": round(100.0 * (1.0 - r1["cluster_gb_per_wave_step"] / max(r0["cluster_gb_per_wave_step"], 1e-6)), 2),
            "throughput_gain_second_half_pct": round(100.0 * (r1["tok_s_second_half"] / r0["tok_s_second_half"] - 1.0), 2),
        }
    if {
        "fan_p4_v7_varlen_padded192_static_b1024",
        "fan_p4_v7_varlen_ragged_static_b1024",
        "fan_p4_v7_varlen_ragged_cont_eos_b1024",
    } <= set(runs_out):
        vp = runs_out["fan_p4_v7_varlen_padded192_static_b1024"]
        vr = runs_out["fan_p4_v7_varlen_ragged_static_b1024"]
        vc = runs_out["fan_p4_v7_varlen_ragged_cont_eos_b1024"]
        vp_last, vr_last, vc_last = vp["ranks"][-1], vr["ranks"][-1], vc["ranks"][-1]
        v7_summary["ragged_continuous_serving"] = {
            "padded_max192_static": {
                "prefill_s": vp_last.get("prefill_s", vp["prefill_s"]),
                "prefill_tokens": vp_last.get("prefill_tokens_total"),
                "raw_tok_s_all": vp["tok_s_all"],
                "raw_tok_s_second_half": vp["tok_s_second_half"],
                "useful_tok_s_all": vp_last.get("useful_tok_s_all"),
                "useful_tok_s_second_half": vp_last.get("useful_tok_s_second_half"),
                "max_peak_gb": vp["max_peak_gb"],
            },
            "ragged_zero_pad_static": {
                "prefill_s": vr_last.get("prefill_s", vr["prefill_s"]),
                "prefill_tokens": vr_last.get("prefill_tokens_total"),
                "raw_tok_s_all": vr["tok_s_all"],
                "raw_tok_s_second_half": vr["tok_s_second_half"],
                "useful_tok_s_all": vr_last.get("useful_tok_s_all"),
                "useful_tok_s_second_half": vr_last.get("useful_tok_s_second_half"),
                "max_peak_gb": vr["max_peak_gb"],
            },
            "ragged_continuous_eos_hotswap": {
                "init64_prefill_s": vc_last.get("prefill_s", vc["prefill_s"]),
                "swaps_executed": vc_last.get("swaps_executed"),
                "completed_request_groups": vc_last.get("completed_requests_groups"),
                "raw_tok_s_all": vc["tok_s_all"],
                "raw_tok_s_second_half": vc["tok_s_second_half"],
                "useful_tok_s_all": vc_last.get("useful_tok_s_all"),
                "useful_tok_s_second_half": vc_last.get("useful_tok_s_second_half"),
                "max_peak_gb": vc["max_peak_gb"],
            },
            "prefill_ttft_speedup_x": round(
                vp_last.get("prefill_s", vp["prefill_s"]) / max(vr_last.get("prefill_s", vr["prefill_s"]), 1e-6), 2
            ),
            "useful_goodput_gain_all_pct": round(
                100.0 * (vc_last.get("useful_tok_s_all", 0.0) / max(vp_last.get("useful_tok_s_all", 1e-6), 1e-6) - 1.0), 2
            ),
            "useful_goodput_gain_second_half_pct": round(
                100.0 * (vc_last.get("useful_tok_s_second_half", 0.0) / max(vp_last.get("useful_tok_s_second_half", 1e-6), 1e-6) - 1.0), 2
            ),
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
        "v4_breakthrough_ab": v4_ab,
        "v5_fan_breakthrough_ab": v5_ab,
        "v7_breakthrough_ab": v7_summary,
        "peer_algorithm_showdown": peer_cmp,
        "loop_cut_replay": loop_cut_replay(),
        "thermal_telemetry": summarize_therm(idx),
        "node_telemetry": summarize_node_telemetry(idx),
        "affinity_replay": affinity_trace_study(),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {OUT_PATH} ({len(runs_out)} runs, {payload['node_telemetry']['total_samples']} node telemetry samples)")


if __name__ == "__main__":
    main()
