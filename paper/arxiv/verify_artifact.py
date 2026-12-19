"""Verify the extracted ancillary snapshot without loading a model or using MLX."""

import hashlib
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, mean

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


def check_ordinary_ssd():
    directory = ROOT / "paper/logs/dec18-ssd-decode"

    def runs(name, slots):
        rows = [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]
        assert (rows[0]["kind"], rows[0]["model"], rows[0]["layers"], rows[0]["slots"],
                rows[0]["record_bytes"]) == ("environment", "Qwen3-30B-A3B", 48, slots, 2654208)
        assert all(r["kind"] == "run" for r in rows[1:])
        return rows[1:]

    def rate(rows):
        return sum(len(r["tokens"]) - 1 for r in rows) / sum(r["decode_s"] for r in rows)

    def per_token(rows, key, scale):
        return scale * sum(r["decode"][key] for r in rows) / sum(len(r["tokens"]) - 1 for r in rows)

    cases = ("explain", "story", "code", "zh", "science", "history")
    pairs = runs("direct-final-ab", 202) + runs("direct-final-heldout", 202)
    groups = {(name, width): [r for r in pairs if r["case"] == name and r["activation"] == width]
              for name in cases for width in (0, 8)}
    assert len(pairs) == 16 and all(len(r["tokens"]) == 64 for r in pairs)
    gains, payload, waits, useful, precision = [], [[], []], [[], []], [[], []], []
    for name in cases:
        a, b = groups[name, 0], groups[name, 8]
        assert len(a) == len(b) == (2 if name in ("explain", "story") else 1)
        assert all(r["input_ids"] == a[0]["input_ids"] and r["tokens"] == a[0]["tokens"]
                   for r in a + b)
        gains.append(rate(b) / rate(a))
        for j, rows in enumerate((a, b)):
            payload[j].append(per_token(rows, "bytes", 1e-9))
            waits[j].append(per_token(rows, "wait_s", 1000))
            useful[j].append(sum(r["decode"]["spec_used_bytes"] for r in rows) /
                             sum(r["decode"]["spec_bytes"] for r in rows))
        precision.append(sum(r["forecast"]["matched"] for r in b) /
                         sum(r["forecast"]["predicted"] for r in b))
    assert round(geometric_mean(gains), 2) == 1.28
    assert [round(mean(values), 3) for values in payload] == [0.785, 0.728]
    assert [round(mean(values)) for values in waits] == [232, 162]
    assert [round(100 * mean(values), 1) for values in useful] == [37.0, 97.5]
    assert round(100 * mean(precision), 1) == 98.1

    early = runs("neural-commit-ab", 202)
    final = runs("neural-final", 202)
    larger = runs("memory-matched-direct", 404)
    assert len(early) == 16 and len(final) == 8 and len(larger) == 4
    expected_rates = [(4.66, 4.13), (4.15, 4.89), (4.31, 4.31), (3.92, 4.58)]
    for name, expected in zip(cases[:4], expected_rates, strict=True):
        a, b = ([r for r in early if r["case"] == name and r["draft_width"] == width] for width in (0, 8))
        f = sorted((r for r in final if r["case"] == name), key=lambda r: r["draft_width"])
        c = [r for r in larger if r["case"] == name]
        assert len(a) == len(b) == 2 and len(f) == 2 and len(c) == 1
        assert [r["draft_width"] for r in f + c] == [0, 8, 0]
        assert all(len(r["tokens"]) == 80 and r["tokens"] == a[0]["tokens"] and
                   r["input_ids"] == a[0]["input_ids"] for r in a + b + f + c)
        if name == "explain":
            assert [round(rate(rows), 2) for rows in (a, b)] == [3.80, 4.61]
            assert [round(per_token(rows, "bytes", 1e-9), 3) for rows in (a, b)] == [0.771, 0.620]
        assert (round(rate([f[1]]), 2), round(rate(c), 2)) == expected
        assert 1.79 < f[1]["peak_mlx_bytes"] / 2**30 < 1.83 and 1.82 < c[0]["peak_mlx_bytes"] / 2**30 < 1.83

    direct = json.loads((directory / "http-direct-real.json").read_text())
    a, b = direct["runs"]

    def content(r):
        return r["response"]["choices"][0]["message"]["content"]

    assert direct["same_text"] and content(a) == content(b)
    assert b["stats"]["route_forecast"] == {"predicted": 5959, "matched": 5828}
    draft = json.loads((directory / "http-real.json").read_text())
    assert draft["same_text"] and content(draft) == draft["expected_text"]
    assert (draft["stats"]["streamed_lookup"]["neural_accepted"],
            draft["stats"]["streamed_lookup"]["neural_verified"]) == (17, 21)
    print("Ordinary SSD evidence: six exact 64-token forecast comparisons, 1.28x geometric-mean decode gain; four exact 80-token draft and similar-allocation controls; two real chat-path checks.")


def check_fourmac_campaign():
    bundle = ROOT / "paper/logs/fourmac-20261219-ce9396d"
    r1 = json.loads((bundle / "round1-2daf7b9-summary.json").read_text())
    r2 = json.loads((bundle / "round2-ce9396d-summary.json").read_text())
    r3 = json.loads((bundle / "round3-ce9396d-cliff-free-summary.json").read_text())
    r4 = json.loads((bundle / "round4-c29fd8c-summary.json").read_text())
    p30 = json.loads((bundle / "policy-lru-cycle-3.0.json").read_text())
    p45 = json.loads((bundle / "policy-lru-cycle-4.5.json").read_text())
    p27 = json.loads((bundle / "paged-m4b-27k-summary.json").read_text())

    # 5/5 native & 5/5 HTTP wins across batch widths 1, 4, 8, 16, 32
    c1 = {c["group"]: c for c in r1["comparisons"] if "group" in c}
    c2 = {c["group"]: c for c in r2["comparisons"] if "group" in c}
    c3 = {c["group"]: c for c in r3["comparisons"] if "group" in c}
    for w in (1, 4, 8, 16, 32):
        nat = c2[f"native-{w}"]
        htp = c1[f"http-{w}"]
        assert nat["tok_s"] > nat["baseline_tok_s"] and nat["speedup"] > 1.03, w
        assert htp["tok_s"] > htp["baseline_tok_s"] and htp["speedup"] > 1.23, w

    # 24/24 exact-ID 4-Mac SSD lookahead pairs (1.355x geomean)
    ssd = [c for c in r1["comparisons"] if c.get("group") in ("ssd-ordinary-abba", "ssd-ordinary-heldout")]
    assert len(ssd) == 24 and all(c["exact_ids"] for c in ssd)
    assert round(geometric_mean(c["speedup"] for c in ssd), 3) == 1.355

    # Paged KV 6.1K (Round 4 streamed rebind) & 26.9K zero-swap survival
    by1 = {c["id"]: c for c in r1["cases"]}
    by4 = {c["id"]: c for c in r4["cases"]}
    p6_rows = by4["paged-continuous"]["nodes"]["m4a"]["rows"]
    assert max(r["peak_mlx_gib"] for r in p6_rows if r["mode"] == "contiguous") < 20.1
    assert max(r["peak_mlx_gib"] for r in p6_rows if r["mode"] == "paged") < 17.7
    assert p27["paged_exact_ids_across_all_4_runs"] and p27["contiguous_timed_out"]
    assert min(r["complete_s"] for r in p27["paged_runs"]) < 28.6

    # 4-Mac Qwen scaling (358.13 tok/s, 4.63x weak, 3.03x over FlexGen) & Dense 14B (311.14 tok/s)
    assert round(c1["qwen-stages"]["tok_s"], 2) == 358.13
    assert round(c1["qwen-stages"]["tok_s"] / c1["qwen-weak"]["baseline_tok_s"], 2) == 4.63
    assert round(c1["qwen-schedule"]["baseline_tok_s"] / c1["qwen-schedule"]["tok_s"], 2) == 3.03
    assert round(by1["qwen14-four-mac"]["nodes"]["m4b"]["rank"]["tok_s_second_half"], 2) == 311.14

    # 4-Mac DeepSeek cohorts, 8K packed KV Mesh (3.55x wire reduction) & 2.05M-token endurance
    assert c3["deepseek-cohort"]["exact_ids"] and round(c3["deepseek-live"]["tok_s"], 2) == 15.11
    assert c3["deepseek-live"]["exact_ids"] and c1["deepseek-wire"]["exact_ids"]
    mesh_str = by1["deepseek-mesh-striped"]["nodes"]
    mesh_pak = by1["deepseek-mesh-packed"]["nodes"]
    str_b = sum(n["kv_bytes"] for n in mesh_str.values())
    pak_b = sum(n["kv_bytes"] for n in mesh_pak.values())
    assert round(str_b / pak_b, 2) == 3.55
    mw_tb = sum(n["resources"]["run"]["host_nand_read_gb"] for n in by1["million-wave"]["nodes"].values()) / 1000.0
    mc_tb = sum(n["resources"]["run"]["host_nand_read_gb"] for n in by1["million-cohort"]["nodes"].values()) / 1000.0
    assert round(mw_tb - mc_tb, 1) == 30.0

    # Direct M3 3.0 & 4.5 GiB cycle vs LRU hit-rate retests
    check_matched(p30["runs"], ["idle-window", "idle-window-cycle"], 9, 144)
    check_matched(p45["runs"], ["idle-window", "idle-window-cycle"], 9, 144)
    print("Four-Mac Thunderbolt campaign: 5/5 native & HTTP sweeps, 24 exact SSD pairs (1.355x), 26.9K Paged KV, 4.63x Qwen scaling, 15.11 tok/s live-refill cohorts, 3.55x 8K KV Mesh, and -30.0 TB 2.05M-token endurance.")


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
    check_ordinary_ssd()
    check_fourmac_campaign()
    print("File integrity and saved protocol checks passed. Model inference replays use the accompanying scripts and checkpoints.")


if __name__ == "__main__":
    main()
