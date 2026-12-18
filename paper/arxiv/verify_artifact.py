"""Verify the extracted ancillary snapshot without loading a model or using MLX."""

import hashlib
import gzip
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORICAL = ROOT / "provenance/51536c9"
NIGHT = ROOT / "paper/logs/night18"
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
    names = [s for s in sorted(str(p.relative_to(HISTORICAL))
                               for p in (HISTORICAL / "deepinfer_mac").rglob("*.py")) if s not in exclude]
    for name in names + extra:
        path = next((b / name for b in bases if (b / name).exists()), HISTORICAL / name)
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


def night(name):
    return [json.loads(line) for line in (NIGHT / (name + ".jsonl")).read_text().splitlines()]


def check_overnight():
    inventory = json.loads((NIGHT / "overnight-run-inventory.json").read_text())
    expected = {entry["file"]: entry["records"] for entry in inventory["files"] if entry["records"]}
    counts = Counter()
    with gzip.open(NIGHT / "overnight-run-records.jsonl.gz", "rt") as archive:
        for line in archive:
            observation = json.loads(line)
            counts[observation["file"]] += 1
            line_number = observation["line"]
            assert "record" in observation and (line_number is None or line_number >= 1)
    assert counts == expected and sum(counts.values()) == inventory["record_count"]
    assert len(counts) == inventory["files_with_records"]
    health = night("overnight-health")
    assert [row["hour"] for row in health] == list(range(9))
    assert all(len(row["hosts"]) == 4 and all(h["status"] == 0 for h in row["hosts"]) for row in health)

    frontier = night("deepseek-real-long-frontier")
    append = [row for row in frontier if row["stage"] == "append" and row["context"] == 524288]
    assert {row["mode"] for row in append} == {"tiled", "forced", "default"}
    assert all(row["input_tokens"] == 256 and row["max_logit_delta"] == 0 and
               len(row["layers"]) == 8 and all(layer["mismatch"] == 0 for layer in row["layers"])
               for row in append)
    assert len({row["greedy"] for row in append}) == 1
    assert frontier[-1]["stage"] == "exit" and frontier[-1]["code"] == 0
    assert round(max(row.get("peak_mlx_bytes", 0) for row in frontier) / 2**30, 2) == 16.52

    prefill = [row for row in night("deepseek-prefill-demand") if row["study"] == "db"]
    assert len(prefill) == 4 and all(r["ids"] == prefill[0]["ids"] for r in prefill)
    assert [round(sum(r["times_s"][0] for r in prefill if r["policy"] == policy) / 2, 2)
            for policy in ("sorted-grouped", "leased-double-buffer")] == [124.96, 71.54]

    wave, cohort = night("deepseek-four-live-refills")
    assert (wave["arm"], cohort["arm"]) == ("wave", "cohort")
    assert wave["ids"] == cohort["ids"] and sum(len(step) for w in wave["ids"] for step in w) == 1280
    assert all(r["exit_codes"] == [0] * 4 and all(s["swaps_executed"] == 24 for s in r["stages"])
               for r in (wave, cohort))
    assert [round(r["stages"][-1]["tok_s_second_half"], 2) for r in (wave, cohort)] == [8.95, 10.74]

    resident = {r["run"]: r for r in night("qwen30-resident-32")}
    a, b, native = (resident[k] for k in ("qwen-wide-resident-32", "qwen-product32r-fixed-32",
                                          "qwen-wide-mlx-lm-32"))
    assert a["input_ids"] == b["input_ids"] == native["input_ids"] and a["ids"] == b["ids"]
    assert all(len(r["ids"]) == 32 and all(len(ids) == 128 for ids in r["ids"]) and r["accuracy"] == 15
               for r in (a, b, native))
    assert [round(32 * 127 / (r["seconds"] - r["first_all_s"]), 2) for r in (b, native)] == [143.86, 130.07]

    burst = {r["sample"]: r for r in night("qwen30-streamed-128")}
    a, b = burst["short16"], burst["qwen-group-main128"]
    assert [round(r["seconds"], 2) for r in (a, b)] == [99.01, 17.15]
    assert all(len(r["results"]) == 128 and sum(v["correct"] for v in r["results"]) == 125 for r in (a, b))
    assert [v["text"] for v in a["results"]] == [v["text"] for v in b["results"]]
    wide = {r["sample"]: r for r in night("qwen30-streamed-512")}
    a, b = wide["qwen-streamed-512-long-256"], wide["qwen-streamed-512-long-512"]
    assert [round(r["seconds"], 2) for r in (a, b)] == [406.03, 231.02]
    assert all(len(r["results"]) == 512 and r["output_per_row"] == 32 and
               all(v["finish"] == "length" for v in r["results"]) for r in (a, b))
    assert sum(x["text"] == y["text"] for x, y in zip(a["results"], b["results"])) == 351

    http = {r["sample"]: r for r in night("qwen30-llamacpp-b32")}
    native = [http[k] for k in ("local-h2h-native-b32-q4_0-256-0", "local-h2h-native-b32-q4_0-256-repeat")]
    ours = [http[k] for k in ("local-h2h-qwen-b32-http-1", "local-h2h-qwen-b32-http-2")]
    assert all(r["generated_counts"] == [128] * 32 and r["correct"] == 16 for r in native)
    assert all(len(r["results"]) == 32 and all(v["limit"] == 128 and v["finish"] == "length"
               for v in r["results"]) for r in ours)
    assert [round(r["completed_s"], 2) for r in native] == [46.67, 50.21]
    assert [round(r["complete_s"], 2) for r in ours] == [30.05, 30.20]

    documents = {r.get("arm"): r for r in night("qwen30-borrowed-prefix")}
    a, b, c = (documents[k] for k in ("qwen-packed-fork-b25", "qwen-borrowed-b25", "qwen-borrowed-final-da25"))
    assert all(r["shared_prefix_tokens"] == 25776 and r["correct"] == 3 for r in (a, b, c))
    assert a["ids"] == b["ids"] == c["ids"]
    assert [round(r["complete_s"], 2) for r in (a, b, c)] == [12.94, 3.22, 3.05]
    long = {r["sample"]: r for r in night("qwen30-long-prefill")}
    a, b = long["yarn2-private-41k"], long["yarn2-experimental-lossless-bf16-41k"]
    assert a["correct"] == b["correct"] == 4 and [v["ids"] for v in a["results"]] == [v["ids"] for v in b["results"]]
    assert [round(r["complete_s"], 2) for r in (a, b)] == [83.44, 14.17]

    captures = NIGHT / "captures"
    manifest = json.loads((captures / "manifest.json").read_text())
    originals = set(manifest["standalone"])
    for name in originals:
        assert (captures / name).is_file()
    for entry in manifest["prefix_deltas"]:
        assert entry["base"] in originals and (captures / entry["delta"]).is_file()
        originals.add(entry["name"])
    for entry in manifest["query_subsets"]:
        assert entry["base"] in originals
        originals.add(entry["name"])
    assert len(originals) == 6
    print(f"Overnight archive: {sum(counts.values())} records from {len(counts)} run files; 8 hourly inspections after initialization.")
    print("Matched evidence: real 524,288-token prefix and exact append, demand-first prefill, 4-Mac live IDs, resident and SSD Qwen waves, HTTP and document comparisons.")
    print("Capture inventory: six reconstructable actual-model inputs.")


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
    print(f"Historical cluster runtime SHA256 {cluster_sha}: {len(cluster['runs'])} archived multi-Mac runs.")
    print(f"v2 single-machine SHA256 {bench}: M3 generation and four-schedule matched runs.")
    print(f"v1 runtime SHA256 {v1}: M4 generation and matched runs.")
    print(f"Replacement comparisons: 2 runs at the earlier LRU default, {len(sweeps)} capacity sweeps.")
    print("M3 requests reproduce the M4 output tokens exactly.")
    check_overnight()
    print("File integrity and saved protocol checks passed. Model inference replays use the accompanying scripts and checkpoints.")


if __name__ == "__main__":
    main()
