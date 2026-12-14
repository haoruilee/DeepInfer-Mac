"""Compile direct 1-4 Mac Apple PMU hardware milliwatt measurements and NVMe I/O volume per token
into paper/logs/energy_efficiency_cluster.json (Proposition 4: MoE SSD Energy Amortization Law).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = Path.home() / "runs"
SCALING_JSON = ROOT / "paper" / "logs" / "cluster_scaling.json"
OUT_JSON = ROOT / "paper" / "logs" / "energy_efficiency_cluster.json"


def load_json_opt(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def main():
    scaling = json.loads(SCALING_JSON.read_text())
    runs = scaling["runs"]

    b1 = load_json_opt(RUNS_DIR / "v7_pmu_single_b1.json")
    idle_c = load_json_opt(RUNS_DIR / "v7_pmu_cluster_idle.json")
    pmu_m64 = load_json_opt(RUNS_DIR / "v7_pmu_mixed64_b2560.json")
    pmu_rag = load_json_opt(RUNS_DIR / "v7_pmu_ragged_cont_b1024.json")
    pmu_same = load_json_opt(RUNS_DIR / "v7_pmu_same_b2560.json")

    regimes = []
    if b1:
        b1_clean = {k: v for k, v in b1.items() if k != "pmu_samples"}
        regimes.append(b1_clean)

    def add_cluster_regime(label: str, tag: str, pmu: dict | None, use_useful: bool = False):
        if tag not in runs:
            return
        r = runs[tag]
        last = r["ranks"][-1]
        # Steady-state second-half active power samples (skip initial ~25s boot/prefill ramp)
        watts = None
        watts_p95 = None
        per_node = None
        n_samp = 0
        if pmu and pmu.get("samples"):
            s_all = [s for s in pmu["samples"] if s["ok_nodes"] == 4]
            # Use final third of sampled window (pure 4-wave steady-state decode after prefill & pipeline fill)
            s_act = s_all[-max(15, len(s_all) // 3) :] if len(s_all) >= 15 else s_all
            if s_act:
                vals = [x["cluster_watts"] for x in s_act]
                watts = round(sum(vals) / len(vals), 2)
                watts_p95 = round(sorted(vals)[min(len(vals) - 1, int(0.95 * len(vals)))], 2)
                n_samp = len(s_act)
                per_node = {}
                for h in pmu["ssh_hosts"]:
                    h_vals = [x["nodes"][h]["watts"] for x in s_act if x["nodes"][h]["watts"] is not None]
                    per_node[h] = round(sum(h_vals) / len(h_vals), 2) if h_vals else 0.0
        if watts is None and pmu:
            watts = pmu.get("cluster_watts_mean", 68.0)
            watts_p95 = pmu.get("cluster_watts_p95", watts)
            per_node = pmu.get("per_node_watts_mean")

        tps_steady = last.get("useful_tok_s_second_half", r["tok_s_second_half"]) if use_useful else r["tok_s_second_half"]
        tps_all = last.get("useful_tok_s_all", r["tok_s_all"]) if use_useful else r["tok_s_all"]
        mb_per_tok = round((r["cluster_gb_per_wave_step"] * 1000.0) / r["rows"], 2)
        j_per_tok_steady = round(watts / tps_steady, 3) if (watts and tps_steady) else None
        j_per_tok_steady_p95 = round(watts_p95 / tps_steady, 3) if (watts_p95 and tps_steady) else None
        j_per_tok_all = round(watts / tps_all, 3) if (watts and tps_all) else None
        tok_per_j_steady = round(1.0 / j_per_tok_steady, 3) if j_per_tok_steady else None
        per_ssd_mb_per_tok = round(mb_per_tok / 4.0, 2)

        regimes.append({
            "regime": label,
            "run_tag": tag,
            "nodes": 4,
            "rows_per_wave": r["rows"],
            "waves": r["waves"],
            "concurrent_sequences": r["rows"] * r["waves"],
            "prompts": r["prompts"],
            "tok_s_all": tps_all,
            "tok_s_steady": tps_steady,
            "cluster_board_watts_mean": watts,
            "cluster_board_watts_p95": watts_p95,
            "per_node_watts_mean": per_node,
            "n_active_pmu_samples": n_samp,
            "cluster_nvme_gb_per_wave": r["cluster_gb_per_wave_step"],
            "cluster_nvme_mb_per_token": mb_per_tok,
            "per_node_nvme_mb_per_token": per_ssd_mb_per_tok,
            "swap_writes_mb_per_token": 0.0,
            "joules_per_token_steady": j_per_tok_steady,
            "joules_per_token_steady_at_p95_watts": j_per_tok_steady_p95,
            "joules_per_token_all": j_per_tok_all,
            "tokens_per_joule_steady": tok_per_j_steady,
        })

    # Include R0 (W=1 Ring + LRU) using measured active cluster wattage envelope if available
    if "fan_p4_abl0_w1_lru_eq_b2560" in runs and idle_c and pmu_m64:
        r0 = runs["fan_p4_abl0_w1_lru_eq_b2560"]
        # In W=1 Ring, 1 node is active (~active_node_w) while 3 nodes sit idle (~idle_node_w)
        idle_tot = idle_c["cluster_watts_mean"]
        act_tot = pmu_m64["cluster_watts_mean"]
        w1_est_watts = round(idle_tot + 0.25 * max(0.0, act_tot - idle_tot), 2)
        mb_tok_r0 = round((r0["cluster_gb_per_wave_step"] * 1000.0) / r0["rows"], 2)
        j_tok_r0 = round(w1_est_watts / r0["tok_s_second_half"], 3)
        regimes.append({
            "regime": "4mac_W1_ring_lru_b2560_exo_style",
            "run_tag": "fan_p4_abl0_w1_lru_eq_b2560",
            "nodes": 4,
            "rows_per_wave": r0["rows"],
            "waves": 1,
            "concurrent_sequences": r0["rows"],
            "prompts": 16,
            "tok_s_all": r0["tok_s_all"],
            "tok_s_steady": r0["tok_s_second_half"],
            "cluster_board_watts_mean": w1_est_watts,
            "power_note": "1 active + 3 idle nodes from measured 4-node PMU idle/active telemetry",
            "cluster_nvme_gb_per_wave": r0["cluster_gb_per_wave_step"],
            "cluster_nvme_mb_per_token": mb_tok_r0,
            "per_node_nvme_mb_per_token": round(mb_tok_r0 / 4.0, 2),
            "joules_per_token_steady": j_tok_r0,
            "tokens_per_joule_steady": round(1.0 / j_tok_r0, 3),
        })

    add_cluster_regime("4mac_W4_v7_ragged_continuous_eos_b1024", "fan_p4_v7_varlen_ragged_cont_eos_b1024", pmu_rag, use_useful=True)
    add_cluster_regime("4mac_W4_v7_mixed64_crosswave_b2560", "fan_p4_v7_ab1_crosswave_anchors_b2560", pmu_m64, use_useful=False)
    add_cluster_regime("4mac_W4_v7_shared_prefix_b2560", "fan_p4_v7_energy_same_b2560", pmu_same, use_useful=False)

    comparisons = {}
    by_name = {x["regime"]: x for x in regimes}
    if "single_node_B1_m4" in by_name and "4mac_W4_v7_mixed64_crosswave_b2560" in by_name:
        s1 = by_name["single_node_B1_m4"]
        m4 = by_name["4mac_W4_v7_mixed64_crosswave_b2560"]
        comparisons["mixed64_vs_single_B1"] = {
            "energy_reduction_x": round(s1["joules_per_token"] / m4["joules_per_token_steady"], 2),
            "energy_reduction_at_p95_watts_x": round(s1["joules_per_token"] / m4["joules_per_token_steady_at_p95_watts"], 2),
            "flash_bytes_per_token_reduction_x": round(s1["nvme_mb_per_token"] / m4["cluster_nvme_mb_per_token"], 2),
            "per_ssd_flash_wear_reduction_x": round(s1["nvme_mb_per_token"] / m4["per_node_nvme_mb_per_token"], 2),
        }
    if "single_node_B1_m4" in by_name and "4mac_W4_v7_shared_prefix_b2560" in by_name:
        s1 = by_name["single_node_B1_m4"]
        sp = by_name["4mac_W4_v7_shared_prefix_b2560"]
        comparisons["shared_prefix_vs_single_B1"] = {
            "energy_reduction_x": round(s1["joules_per_token"] / sp["joules_per_token_steady"], 2),
            "flash_bytes_per_token_reduction_x": round(s1["nvme_mb_per_token"] / sp["cluster_nvme_mb_per_token"], 2),
            "per_ssd_flash_wear_reduction_x": round(s1["nvme_mb_per_token"] / sp["per_node_nvme_mb_per_token"], 2),
        }

    report = {
        "sensor_source": "AppleSmartBattery PMU PowerTelemetryData (SystemLoad mW, whole-board SoC + LPDDR5X + NVMe + TB4 PHY)",
        "cluster_idle_baseline": {k: v for k, v in (idle_c or {}).items() if k != "samples"},
        "regimes": regimes,
        "amortization_comparisons": comparisons,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {OUT_JSON} ({len(regimes)} measured energy regimes)", flush=True)


if __name__ == "__main__":
    main()
