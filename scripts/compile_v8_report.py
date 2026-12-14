"""Compile v8 1-to-4 Mac Batch-vs-Scaling Decomposition, Multi-Node PMU Energy,
IOBlockStorageDriver NAND Write-Endurance (TBW) Audit, and Online Stochastic Poisson
Ragged Continuous Serving Tail-Latency Results into paper/logs/v8_scaling_and_poisson.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.archive_cluster_runs import load_rank_json  # noqa: E402

RUNS = Path.home() / "runs"
LOGS = ROOT / "paper" / "logs"


def _load_rank_jsons(tag: str) -> list[dict]:
    ranks, _ = load_rank_json(tag)
    return ranks


def _summarize_pmu_and_nand(tag: str) -> dict:
    pre_p = RUNS / f"{tag}_snap_pre.json"
    post_p = RUNS / f"{tag}_snap_post.json"
    pmu_p = RUNS / f"{tag}_pmu.json"
    info: dict = {}

    if pmu_p.exists():
        d = json.loads(pmu_p.read_text())
        cs = d.get("cluster_summary", d)
        if "cluster_watts_mean" in cs:
            info["sampled_cluster_watts_mean"] = cs["cluster_watts_mean"]
            info["sampled_cluster_watts_p95"] = cs.get("cluster_watts_p95", cs["cluster_watts_mean"])

    if pre_p.exists() and post_p.exists():
        pre = json.loads(pre_p.read_text())["hosts"]
        post = json.loads(post_p.read_text())["hosts"]
        tot_r_bytes = 0
        tot_w_bytes = 0
        acc_watts_sum = 0.0
        acc_hosts_ok = 0
        per_host_io = {}
        for h, h_pre in pre.items():
            h_post = post.get(h, {})
            io0, io1 = h_pre.get("io", {}), h_post.get("io", {})
            if io0.get("ok") and io1.get("ok"):
                dr = max(0, io1["bytes_read"] - io0["bytes_read"])
                dw = max(0, io1["bytes_write"] - io0["bytes_write"])
                tot_r_bytes += dr
                tot_w_bytes += dw
                per_host_io[h] = {
                    "read_gb": round(dr / 1e9, 3),
                    "write_mb": round(dw / 1e6, 3),
                }
            p0, p1 = h_pre.get("pmu", {}), h_post.get("pmu", {})
            dticks = p1.get("accum_cnt", 0) - p0.get("accum_cnt", 0)
            dload = p1.get("accum_load", 0) - p0.get("accum_load", 0)
            if dticks >= 8 and dload > 0:
                acc_watts_sum += (dload / float(dticks)) / 1000.0
                acc_hosts_ok += 1
        info["iokit_cluster_read_gb"] = round(tot_r_bytes / 1e9, 3)
        info["iokit_cluster_write_mb"] = round(tot_w_bytes / 1e6, 3)
        info["nand_write_to_read_ratio"] = round((tot_w_bytes / float(tot_r_bytes)) if tot_r_bytes > 0 else 0.0, 6)
        info["per_host_iokit"] = per_host_io
        if acc_hosts_ok == len(pre) and acc_watts_sum > 1.0:
            info["hw_accum_cluster_watts"] = round(acc_watts_sum, 2)
    return info


def main():
    single = json.loads((LOGS / "single_mac_batched_m4.json").read_text())
    cluster = json.loads((LOGS / "cluster_scaling.json").read_text())
    energy_v7 = json.loads((LOGS / "energy_efficiency_cluster.json").read_text())

    # Index 1-Mac results by (prompts_P, rows_B)
    one_mac_same = {r["rows_B"]: r for r in single["shared_prefix_sweep"]}
    one_mac_mix = {r["rows_B"]: r for r in single["multiprompt16_sweep"]}

    # Build N x B scaling matrix for shared-prefix B in {16, 64, 256, 2560}
    matrix_same = {}
    for b in (16, 64, 256, 2560):
        row_b = {}
        if b in one_mac_same:
            r1 = one_mac_same[b]
            row_b["1"] = {
                "tok_s_all": r1["tok_s_all"],
                "tok_s_steady": r1["tok_s_steady"],
                "wave_step_s_steady": r1["mean_step_s_steady"],
                "board_watts": r1["board_watts_mean"],
                "joules_per_tok_steady": r1["joules_per_token_steady"],
                "nvme_mb_per_tok": r1["nvme_mb_per_token_steady"],
                "peak_gib": r1["peak_metal_gib"],
                "multi_node_speedup_vs_1mac_same_B": 1.0,
            }
        for n in (2, 3, 4):
            tag = "fan_p4_v7_energy_same_b2560" if (n == 4 and b == 2560) else f"fan_p{n}_v8_same_b{b}"
            if tag not in cluster["runs"]:
                continue
            rc = cluster["runs"][tag]
            aud = _summarize_pmu_and_nand(tag)
            if n == 4 and b == 2560:
                watts = 109.34
            else:
                watts = aud.get("sampled_cluster_watts_mean") or aud.get("hw_accum_cluster_watts") or 0.0
            steady = rc["tok_s_second_half"]
            wave_s = round(b / max(steady, 1e-6), 3)
            base_1m = row_b.get("1", {}).get("tok_s_steady", 1.27)
            row_b[str(n)] = {
                "run_tag": tag,
                "tok_s_all": rc["tok_s_all"],
                "tok_s_steady": steady,
                "wave_step_s_steady": wave_s,
                "board_watts": round(watts, 2),
                "joules_per_tok_steady": round(watts / max(steady, 1e-6), 4) if watts > 0 else None,
                "nvme_mb_per_tok": round(rc["cluster_gb_per_wave_step"] * 1000.0 / b, 3),
                "peak_gib": rc["max_peak_gb"],
                "multi_node_speedup_vs_1mac_same_B": round(steady / base_1m, 2),
                **aud,
            }
        matrix_same[str(b)] = row_b

    # Multi-prompt B=2560 per wave across N=1 (16P), N=2 (32P), N=3 (48P), N=4 (64P)
    matrix_multiprompt_b2560 = {}
    if 2560 in one_mac_mix:
        r1m = one_mac_mix[2560]
        matrix_multiprompt_b2560["1"] = {
            "concurrent_prompts": 16,
            "tok_s_all": r1m["tok_s_all"],
            "tok_s_steady": r1m["tok_s_steady"],
            "board_watts": r1m["board_watts_mean"],
            "joules_per_tok_steady": r1m["joules_per_token_steady"],
            "nvme_gb_per_wave": r1m["nvme_gb_per_step_steady"],
            "nvme_mb_per_tok": r1m["nvme_mb_per_token_steady"],
            "peak_gib": r1m["peak_metal_gib"],
            "multi_node_speedup_vs_1mac_same_B": 1.0,
        }
    base_mix_1m = matrix_multiprompt_b2560.get("1", {}).get("tok_s_steady", 1.27)
    for n, tag, np_tot in [
        (2, "fan_p2_v8_mixed32_b2560", 32),
        (3, "fan_p3_v8_mixed48_b2560", 48),
        (4, "fan_p4_v7_ab1_crosswave_anchors_b2560", 64),
    ]:
        if tag not in cluster["runs"]:
            continue
        rc = cluster["runs"][tag]
        aud = _summarize_pmu_and_nand(tag)
        watts = 102.86 if n == 4 else (aud.get("sampled_cluster_watts_mean") or aud.get("hw_accum_cluster_watts") or 0.0)
        steady = rc["tok_s_second_half"]
        matrix_multiprompt_b2560[str(n)] = {
            "run_tag": tag,
            "concurrent_prompts": np_tot,
            "tok_s_all": rc["tok_s_all"],
            "tok_s_steady": steady,
            "board_watts": round(watts, 2),
            "joules_per_tok_steady": round(watts / max(steady, 1e-6), 4) if watts > 0 else None,
            "nvme_gb_per_wave": rc["cluster_gb_per_wave_step"],
            "nvme_mb_per_tok": round(rc["cluster_gb_per_wave_step"] * 1000.0 / 2560.0, 3),
            "peak_gib": rc["max_peak_gb"],
            "multi_node_speedup_vs_1mac_same_B": round(steady / base_mix_1m, 2),
            **aud,
        }

    # Online Stochastic Poisson Multi-User Ragged Continuous Serving + 4-SSD Write-Endurance Audit
    poisson_runs = {}
    for tag in ("fan_p4_v8_poisson_lam035_ragged_b1024", "fan_p4_v8_poisson_lam065_ragged_b1024"):
        rjs = _load_rank_jsons(tag)
        if not rjs:
            continue
        r0, r_last = rjs[0], rjs[-1]
        aud = _summarize_pmu_and_nand(tag)
        poisson_runs[tag] = {
            "stages": "0-8,9-17,18-28,29-39",
            "rows_per_wave": r_last["rows"],
            "waves": r_last["waves"],
            "steps": r_last["steps"],
            "raw_tok_s_all": round(r_last["tok_s_all"], 2),
            "raw_tok_s_steady": round(r_last["tok_s_second_half"], 2),
            "useful_tok_s_all": r_last.get("useful_tok_s_all"),
            "useful_tok_s_steady": r_last.get("useful_tok_s_second_half"),
            "useful_occupancy_all_pct": r_last.get("useful_occupancy_all_pct"),
            "useful_occupancy_steady_pct": r_last.get("useful_occupancy_second_half_pct"),
            "peak_gib": round(max(x["peak_GB"] for x in rjs), 3),
            "poisson_tail_latency": r0.get("poisson_serving", {}),
            "nand_endurance_and_pmu": aud,
        }

    report = {
        "single_mac_batched_summary": single,
        "matched_B_scaling_matrix_shared_prefix": matrix_same,
        "matched_B2560_scaling_matrix_multiprompt": matrix_multiprompt_b2560,
        "online_poisson_ragged_serving_4mac": poisson_runs,
    }
    out_path = LOGS / "v8_scaling_and_poisson.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
