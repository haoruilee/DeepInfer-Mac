"""Verify the extracted ancillary snapshot without loading a model or using MLX."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LRU_DEFAULT = (b'"DEEPINFER_CACHE_POLICY", "cycle")', b'"DEEPINFER_CACHE_POLICY", "lru")')
CLUSTER_MODULES = {
    "deepinfer_mac/batch.py",
    "deepinfer_mac/pipeline.py",
    "deepinfer_mac/scaling.py",
    "deepinfer_mac/model/flash_indexer_mlx.py",
}


def fingerprint(extra, bases=(), swap=None, exclude=()):
    """Path-and-content SHA-256 recorded by the measurement scripts."""
    h = hashlib.sha256()
    names = [s for s in sorted(str(p.relative_to(ROOT)) for p in (ROOT / "deepinfer_mac").rglob("*.py")) if s not in exclude]
    for name in names + extra:
        path = next((b / name for b in bases if (b / name).exists()), ROOT / name)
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

    v2_base = (ROOT / "provenance/v2",)
    v1_bases = (ROOT / "provenance/v1", ROOT / "provenance/v2")
    bench = fingerprint(["scripts/spec_ablation.py", "scripts/paper_benchmark.py"], bases=v2_base, exclude=CLUSTER_MODULES)
    ablation = fingerprint(["scripts/spec_ablation.py"], bases=v2_base, exclude=CLUSTER_MODULES)
    lru_default = fingerprint(["scripts/spec_ablation.py"], bases=v2_base, swap=("deepinfer_mac/store.py", LRU_DEFAULT), exclude=CLUSTER_MODULES)
    v1 = fingerprint(["scripts/spec_ablation.py", "scripts/paper_benchmark.py"], bases=v1_bases, exclude=CLUSTER_MODULES)
    cluster_sha = fingerprint(["scripts/batch_pipe.py", "scripts/batch_ep.py"])

    # M4 laptop, measured with the v1 runtime (LRU replacement only).
    generation, matched = log("laptop_generation.json"), log("laptop_matched.json")
    for entry in [generation, matched]:
        assert entry["completed"] and entry["source_sha256"] == v1
    assert len(generation["runs"]) == 5 and all(r["finished_eos"] for r in generation["runs"])
    check_matched(matched["matched"]["runs"], ["serial", "overlap", "idle-window"], 9, 108)

    # M3 laptop, measured with the v2 single-machine snapshot.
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

    # Multi-laptop scaling archive, FlashIndexer-MLX exactness archive (16K-2M), 748.5B E2E long-prefill, NIAH/quality & Apple PMU energy archives.
    cluster = log("cluster_scaling.json")
    fidx = log("flash_indexer_m4.json")
    fidx_ext = log("flash_indexer_extreme_1m_2m_m4.json")
    energy = log("energy_efficiency_cluster.json")
    v8_rep = log("v8_scaling_and_poisson.json")
    s1_bat = log("single_mac_batched_m4.json")
    e2e = log("e2e_long_prefill_m4.json")
    e2e_k64 = log("e2e_long_prefill_64k_kernel_only_m4.json")
    qniah = log("quality_and_niah_m4.json")
    tb_abl = log("tb_topology_ablation.json")
    ll_abl = log("apple_silicon_lowlevel_ablation_m4.json")
    kw_abl = log("keepwarm_vs_slack_m4.json")
    cm_gen = log("cross_model_generality.json")
    cm_dp = log("cross_model_deep_profiling.json")
    assert (
        len(cluster["runs"]) >= 89
        and len(cm_gen["runs"]) >= 35
        and cm_gen["exact_parity_audits"]["Qwen3-14B-4bit"]["matched_greedy_tokens"] == 64
        and cm_gen["exact_parity_audits"]["Qwen3-14B-4bit"]["max_abs_prefill_logit_diff"] == 0.0
        and cm_gen["exact_parity_audits"]["Qwen3-30B-A3B-4bit"]["matched_greedy_tokens"] == 64
        and cm_gen["runs"]["q30b_4mac_w4_full_dp"]["tok_s_second_half"] > 185.0
        and cm_gen["runs"]["q30b_4mac_w4_full_dp"]["tok_s_all"] > 205.0
        and cm_gen["runs"]["q14b_4mac_w4_eq_b1024"]["tok_s_second_half"] > 310.0
        and cm_gen["runs"]["q14b_4mac_w4_dp_full_b1024"]["tok_s_second_half"] > 310.0
        and cm_gen["runs"]["s2_dense405b_w4_full_dp"]["tok_s_second_half"] > 110.0
        and cm_gen["derived_highlights"]["s2_nonyoco_full_vs_w1_ring_x"] > 3.2
        and cm_dp["Qwen3-30B-A3B-4bit"]["unified_memory_pressure_io_ablation"]["zerocopy_fnocache_slab"]["decode_tok_s"]
        > 3.5 * cm_dp["Qwen3-30B-A3B-4bit"]["unified_memory_pressure_io_ablation"]["os_mmap"]["decode_tok_s"]
        and cm_dp["Qwen3-14B-4bit"]["unified_memory_pressure_io_ablation"]["zerocopy_fnocache_slab"]["decode_tok_s"]
        > 3.0 * cm_dp["Qwen3-14B-4bit"]["unified_memory_pressure_io_ablation"]["os_mmap"]["decode_tok_s"]
        and len(s1_bat["shared_prefix_sweep"]) == 5
        and v8_rep["matched_B_scaling_matrix_shared_prefix"]["16"]["4"]["multi_node_speedup_vs_1mac_same_B"] > 8.5
        and v8_rep["matched_B_scaling_matrix_shared_prefix"]["64"]["4"]["multi_node_speedup_vs_1mac_same_B"] > 5.5
        and v8_rep["matched_B_scaling_matrix_shared_prefix"]["256"]["4"]["multi_node_speedup_vs_1mac_same_B"] > 4.1
        and v8_rep["matched_B_scaling_matrix_shared_prefix"]["2560"]["4"]["multi_node_speedup_vs_1mac_same_B"] > 3.2
        and v8_rep["online_poisson_ragged_serving_4mac"]["fan_p4_v8_poisson_lam035_ragged_b1024"]["poisson_tail_latency"]["swaps_admitted"] == 75
        and cluster["runs"]["fan_p4_v7_energy_same_b2560"]["tok_s_all"] > 180.0
        and cluster["runs"]["fan_p4_v7_energy_same_b2560"]["tok_s_second_half"] > 178.0
        and cluster["runs"]["fan_p4_v7_varlen_ragged_cont_eos_b1024"]["tok_s_second_half"] > 74.0
        and cluster["runs"]["fan_p4_v7_varlen_ragged_cont_eos_b1024"]["prompts"] == 112
        and cluster["loop_cut_replay"]["v7_crosswave_bitmask_hits"] == 2856
        and sum(v for c in fidx_ext["contexts"].values() for v in c["topk_mismatches_across_all_8_layers"].values()) == 0
        and fidx_ext["contexts"]["1048576"]["speedup_over_baseline"]["3b_production_quantile_dosa"] > 7.1
        and fidx_ext["contexts"]["2097152"]["speedup_over_baseline"]["3b_production_quantile_dosa"] > 7.8
        and fidx_ext["contexts"]["2097152"]["effective_mfu_pct_8layer"]["3b_production_quantile_dosa"] > 206.0
        and energy["amortization_comparisons"]["mixed64_vs_single_B1"]["energy_reduction_x"] > 21.0
        and energy["amortization_comparisons"]["mixed64_vs_single_B1"]["energy_reduction_at_p95_watts_x"] > 15.0
        and energy["amortization_comparisons"]["shared_prefix_vs_single_B1"]["energy_reduction_x"] > 18.0
        and cluster["runs"]["fan_p4_v5_same_b2560"]["tok_s_all"] > 170.0
        and cluster["runs"]["fan_p4_abl6_w4_full_v5_yoco_1hop_b2560"]["tok_s_second_half"] > 137.0
        and cluster["runs"]["fan_p4_abl0_w1_lru_eq_b2560"]["tok_s_second_half"] < 25.0
        and tb_abl["derived_step_comm_budget"]["comm_amplification_ep_over_wave_x"] > 45.0
        and ll_abl["unified_memory_storage_ablation"]["summary"]["fnocache_speedup_over_mmap_x"] > 5.0
        and ll_abl["attention_and_kv_ring"]["fp8_algebraic_roundtrip_max_abs_diff"] == 0.0
        and kw_abl["regime1_subms_microburst_governor"]["keep_warm_microburst_speedup_x"] > 2.5
        and kw_abl["regime2_sustained_fanless_stage"]["comparison"]["keep_warm_steady_slowdown_pct"] > 5.0
        and cluster["runs"]["fan_p4_v5_pareto_same_b512"]["tok_s_second_half"] > 168.0
        and cluster["runs"]["fan_p4_v5_mixed64_code64_b3328"]["tok_s_all"] > 148.0
        and cluster["runs"]["fan_p4_v5_mixed64_code64_b3328"]["tok_s_second_half"] > 141.0
        and cluster["runs"]["fan_p4_v5_marathon100_mixed64_b2560"]["tokens"] == 1024000
        and cluster["runs"]["fan_p4_v5_longctx2048_b512"]["tok_s_all"] > 102.0
        and cluster["runs"]["fan_p3_v5_hom3m4_same_b2560"]["tok_s_all"] > 125.0
        and cluster["runs"]["cold_p4_v4_same_b2560"]["tok_s_all"] > 165.0
        and cluster["runs"]["cold_p4_v4_mixed64_ultra"]["tok_s_all"] > 130.0
        and cluster["runs"]["cold_p4_flexgen64"]["tok_s_all"] > 48.0
        and cluster["runs"]["cold_p4_lru_fifo64"]["tok_s_all"] > 88.0
        and sum(x["topk_mismatches"] for c in fidx["contexts"].values() for x in c["layers"]) == 0
        and all(e2e["contexts"][k]["comparison"]["greedy_all_exact_match"] for k in ("16384", "32768", "131072"))
        and e2e_k64["contexts"]["65536"]["comparison"]["greedy_all_exact_match"]
        and e2e_k64["contexts"]["65536"]["comparison"]["max_abs_turn_full40_logit_diff"] == 0.0
        and qniah["niah_long_context"]["total_passed"] == 20
        and qniah["quality_suite"]["code_passed"] == 8
    )

    print(f"Verified {count} files.")
    print(f"Current cluster runtime SHA256 {cluster_sha}: {len(cluster['runs'])} archived multi-Mac runs.")
    print(f"v2 single-machine SHA256 {bench}: M3 generation and four-schedule matched runs.")
    print(f"v1 runtime SHA256 {v1}: M4 generation and matched runs.")
    print(f"Replacement comparisons: 2 runs at the earlier LRU default, {len(sweeps)} capacity sweeps.")
    print("M3 requests reproduce the M4 output tokens exactly.")
    print("This verifies file integrity and recorded protocol checks; it does not rerun inference.")


if __name__ == "__main__":
    main()
