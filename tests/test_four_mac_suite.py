"""The saved campaign has matched workloads and reusable atomic rank results."""

import json
import subprocess
import sys
from statistics import geometric_mean

import pytest

from experiments.four_mac.__main__ import Runner, main, needs, select
from experiments.four_mac.plan import EXAMPLE, PROFILES, ROOT, build_plan, command, load_config
from experiments.four_mac.report import command_cache_gib, records, ssd_metrics, successes, write_report


def test_matrix_preserves_strong_and_weak_scaling_budgets():
    config = load_config(EXAMPLE)
    cases = build_plan(config, "core")
    planned = {c["id"]: c for c in cases}
    work = config["workload"]
    core = select(cases, PROFILES["core"], None, None)
    assert {c["phase"] for c in core} == set(PROFILES["core"])
    assert len([c for c in core if c["phase"] == "links"]) == 6
    assert sum(len(j["commands"]) for j in planned["paged-continuous"]["jobs"]) == 8
    assert "dosa-real-index" in planned
    for scale in (1, 2, 4):
        for group in ("strong", "weak"):
            case = planned[f"qwen-{group}-{scale}"]
            jobs = case["jobs"]
            assert len(jobs) == scale
            args = jobs[0]["commands"][0]["args"]
            if scale == 1:
                rows = int(args[args.index("--rows")+1])
                waves = 1
            else:
                rows, waves = int(args[5]), int(args[6])
            prompts = int(args[args.index("--prompts")+1])
            cache = float(args[args.index("--cache-gb")+1])
            if group == "strong":
                assert rows*waves == work["strong_rows"]
                assert prompts*waves == work["strong_prompts"]
                assert cache*scale == pytest.approx(work["strong_total_cache_gib"])
            else:
                assert rows == work["weak_rows_per_wave"]
                assert prompts == work["weak_prompts_per_wave"]
                assert cache == work["weak_cache_gib"]
    arms = [c for c in cases if c["phase"] == "endurance"]
    assert len(arms) == 2
    for arm in arms:
        argv = arm["jobs"][0]["commands"][0]["args"]
        assert int(argv[3])*int(argv[4])*int(argv[5]) == 1_024_000
    assert len([c for c in cases if c["phase"] == "peers"]) == 4*len(work["peer_widths"])
    assert not select(cases, ["qwen-pipe"], ["qwen-strong-4"], ["m4-local"])
    selected = select(cases, ["ssd"], ["ssd-ordinary-abba"], ["m4-local"])
    assert [j["node"] for j in selected[0]["jobs"]] == ["m4-local"]


def cluster_file(tmp_path, count, *, extra="", cache="8.5"):
    path = tmp_path / "cluster.toml"
    nodes = []
    for i in range(count):
        overrides = f"deepseek_cache_gib = {cache}\nqwen_cache_gib = 2.5" if i == 0 else ""
        nodes.append(f"""
[[nodes]]
name = "r{i}"
ssh = "mac-{i}"
mesh = "10.0.0.{i+1}"
{overrides}
""")
    path.write_text('[defaults]\npython = "python3"\nrun_root = "lab"\n' + "".join(nodes)
                    + f'\n[cluster]\nreference = "r{count-1}"\n{extra}\n'
                    + '[workload]\ndeepseek_cache_gib = 4.25\nweak_cache_gib = 0.75\n')
    return path


@pytest.mark.parametrize("count", [2, 3, 6])
@pytest.mark.parametrize("profile", ["core", "smoke"])
def test_mixed_cluster_scales_and_rank_budgets(tmp_path, count, profile):
    config = load_config(cluster_file(tmp_path, count))
    cases = build_plan(config, profile)
    matrix = {case["id"]: case for case in cases}
    assert len([c for c in cases if c["phase"] == "links"]) == count*(count-1)//2
    total = (16, 8) if profile == "smoke" else (256, 64)
    for n in range(1, count+1):
        for group in ("strong", "weak"):
            jobs = matrix[f"qwen-{group}-{n}"]["jobs"]
            assert len({job["node"] for job in jobs}) == n
            covered = []
            for job in jobs:
                cmd = job["commands"][0]
                args = cmd["args"]
                rows, waves = ((int(args[args.index("--rows")+1]), 1) if n == 1
                               else (int(args[5]), int(args[6])))
                prompts = int(args[args.index("--prompts")+1])
                cache = float(args[args.index("--cache-gb")+1])
                if group == "strong":
                    assert (rows*waves, prompts*waves) == total
                    fallback = 1.2/n
                else:
                    assert waves == n
                    fallback = .75
                assert cache == pytest.approx(2.5 if job["node"] == "r0" else fallback)
                lo, hi = cmd["need"][0]["layers"]
                covered.extend(range(lo, hi+1))
            assert covered == list(range(48))
    for case in cases:
        if case["kind"] not in ("deepseek-pipe", "mesh"):
            continue
        assert len(case["jobs"]) == count
        for job in case["jobs"]:
            cmd = job["commands"][0]
            args = cmd["args"]
            if case["kind"] == "mesh":
                value = args[args.index("--cache-gb")+1]
            else:
                assert len(args[2].split(",")) == count
                value = cmd["env"]["CACHE_GB"]
            assert float(value) == (8.5 if job["node"] == "r0" else 4.25)


def test_split_validation_and_overrides(tmp_path):
    for invalid in ("-1", "0", "inf", "nan", "true", '"3"'):
        with pytest.raises(ValueError, match="deepseek_cache_gib"):
            load_config(cluster_file(tmp_path, 2, cache=invalid))
    with pytest.raises(ValueError, match="node"):
        load_config(cluster_file(tmp_path, 1))
    for spec in ("0-19,20-39", "0-10,12-19,20-39"):
        with pytest.raises(ValueError, match="stage split"):
            load_config(cluster_file(tmp_path, 3, extra=f'deepseek_stages = "{spec}"'))
    config = load_config(cluster_file(tmp_path, 3, extra='deepseek_stages = "0-7,8-19,20-39"'))
    fixed = next(c for c in build_plan(config, "core") if c["id"] == "deepseek-fixed-wave")
    assert all(j["commands"][0]["args"][2] == "0-7,8-19,20-39" for j in fixed["jobs"])


def test_published_four_mac_rank_budgets():
    root = ROOT/"paper/logs/fourmac-20261219-ce9396d"
    published = json.loads((root/"round1-2daf7b9-summary.json").read_text(encoding="utf-8"))
    config = load_config(EXAMPLE)
    config["direct_links"] = [{"from": "m4b", "to": "m4a", "target": "test-only"}]
    cases = {case["id"]: case for case in build_plan(config, "overnight")}
    ranks = 0
    for result in published["cases"]:
        if not result["kind"].endswith("-pipe") or result["status"] != "ok":
            continue
        for job in cases[result["id"]]["jobs"]:
            recorded = result["nodes"][job["node"]]["rank"]["cache_gb"]
            assert command_cache_gib(job["commands"][0]) == recorded
            ranks += 1
    assert ranks == 82


def test_three_rank_override_and_preflight_only(tmp_path, monkeypatch):
    config = load_config(cluster_file(tmp_path, 3, extra='two_nodes = ["r2", "r0"]'))
    matrix = {c["id"]: c for c in build_plan(config, "core")}
    cases = [matrix[name] for name in ("qwen-strong-2", "qwen-strong-3")]
    manifest = dict(profile="core", revision="local", config=config, cases=cases)
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))

    def prepare(runner, names):
        paths = {}
        for n in names:
            info = dict(chip="M4", status="ready", memory_bytes=24*2**30,
                        models={"qwen": dict(ready=True, layers=list(range(48)), architecture={}, records={})})
            runner.inventory[n] = info
            paths[n] = f"preflight-{n}.json"
            (tmp_path/paths[n]).write_text(json.dumps(info))
        (tmp_path/"inventory-latest.json").write_text(json.dumps(paths))

    monkeypatch.setattr(Runner, "prepare", prepare)
    monkeypatch.setattr(sys, "argv", ["four_mac", "--out", str(tmp_path), "--prepare-only"])
    assert main() == 0
    two, three = json.loads((tmp_path/"summary.json").read_text(encoding="utf-8"))["cases"]
    assert two["nodes"]["r0"]["rank_index"] == 1
    assert two["nodes"]["r0"]["cache_gib"] == 2.5
    assert two["total_cache_gib"] == pytest.approx(3.1)
    assert three["total_cache_gib"] == pytest.approx(3.3)
    assert three["nodes"]["r0"]["memory_gib"] == 24
    assert three["nodes"]["r0"]["status"] == "pending"


def test_rank_preflight_and_saved_link_evidence(tmp_path):
    config = load_config(cluster_file(tmp_path, 2))
    matrix = {case["id"]: case for case in build_plan(config, "core")}
    cases = [matrix[k] for k in ("link-r0-r1", "qwen-weak-2", "deepseek-fixed-wave", "deepseek-mesh-packed")]
    manifest = dict(revision="test", profile="core", config=config, cases=cases)
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    paths = {}
    for name, chip, gib in (("r0", "Apple M4 Max", 64), ("r1", "Apple M3", 24)):
        paths[name] = f"{name}.json"
        (tmp_path/paths[name]).write_text(json.dumps(dict(chip=chip, memory_bytes=gib*2**30, hostname="private-host")))
    (tmp_path/"inventory-latest.json").write_text(json.dumps(paths))
    pending = write_report(tmp_path)["cases"]
    assert pending[1]["nodes"]["r0"]["cache_gib"] == 2.5
    assert pending[2]["nodes"]["r1"]["cache_gib"] == 4.25
    assert pending[3]["nodes"]["r0"]["cache_gib"] == 8.5
    assert pending[2]["nodes"]["r0"]["link_MB_s"] == {}
    assert pending[1]["nodes"]["r1"]["memory_gib"] == 24
    assert pending[1]["nodes"]["r0"]["chip"] == "Apple M4 Max"
    assert "private-host" not in (tmp_path/"summary.json").read_text(encoding="utf-8")
    md = (tmp_path/"summary.md").read_text(encoding="utf-8")
    assert "| deepseek-fixed-wave | 0 | r0 | Apple M4 Max | 64 | 8.5 |" in md
    job = cases[2]["jobs"][0]
    info = dict(status="ready", memory_bytes=8*2**30, models={"deepseek": dict(ready=True, layers=list(range(40)))})
    assert "no RAM" in needs(job, info)[0]

    attempt = tmp_path/"cases/link-r0-r1/attempt-001"
    snap = dict(swap="", vm={}, nand={"read_bytes": 0})
    cmd = dict(name="run", elapsed_s=1, before=snap, after=snap)
    nodes = {}
    for rank, n in enumerate(paths):
        dest = attempt/n
        dest.mkdir(parents=True)
        nodes[n] = dict(status="ok", dir=str(dest.relative_to(tmp_path)))
        (dest/"status.json").write_text(json.dumps(dict(status="ok", commands=[cmd])))
        rows = [dict(bytes_each_way=b, ms_per_exchange=.5, send_MB_s=100*rank+i+1)
                for i, b in enumerate((4096, 256 << 10, 2 << 20, 8 << 20))]
        rows.reverse()  # Match by payload size, not by arrival order.
        (dest/"run.stdout.log").write_text("".join(json.dumps(row)+"\n" for row in rows))
    (attempt/"attempt.json").write_text(json.dumps(dict(inventory=paths, nodes=nodes)))
    retry = attempt.parent/"attempt-002"
    retry.mkdir()
    (retry/"attempt.json").write_text(json.dumps(dict(inventory={"r1": paths["r0"]},
                                                     nodes={"r1": {"status": "failed"}})))
    (tmp_path/"inventory-latest.json").write_text("{}")
    saved = write_report(tmp_path)["cases"]
    assert saved[0]["nodes"]["r1"]["chip"] == "Apple M3"
    assert saved[1]["nodes"]["r0"]["link_MB_s"] == {"link-r0-r1": 4}
    assert saved[1]["nodes"]["r1"]["link_MB_s"] == {"link-r0-r1": 104}
    assert "| link-r0-r1 / r1 | 0.500 | 104.0 |" in (tmp_path/"summary.md").read_text(encoding="utf-8")


def test_inventory_accepts_the_installed_stage():
    job = {"commands": [{"name": "run", "need": [{"model": "qwen", "layers": [0, 11]}]}]}
    info = dict(status="ready", packages={}, models={"qwen": dict(ready=True, layers=list(range(12)))})
    assert not needs(job, info)
    job["commands"][0]["need"][0]["layers"] = [0, 12]
    assert needs(job, info) == ["qwen lacks layers [12] for run"]


def test_resume_selects_only_same_attempt_for_a_pipeline(tmp_path):
    nodes = ["a", "b"]
    case = {"id": "run", "coupled": True, "jobs": [{"node": n} for n in nodes]}

    def attempt(number, completed):
        directory = tmp_path / "cases/run" / f"attempt-{number:03}"
        status = {}
        for n in nodes:
            if n in completed:
                rank = directory / n
                rank.mkdir(parents=True)
                (rank/"status.json").write_text("{}")
                status[n] = dict(status="ok", dir=str(rank.relative_to(tmp_path)))
            else:
                status[n] = dict(status="failed")
        (directory/"attempt.json").write_text(json.dumps({"nodes": status}))

    attempt(1, ["a"])
    attempt(2, ["b"])
    assert not successes(tmp_path, case)
    separate = successes(tmp_path, case | {"coupled": False})
    assert set(separate) == set(nodes)
    attempt(3, nodes)
    assert all("attempt-003" in x["dir"] for x in successes(tmp_path, case).values())


def test_ssd_report_reproduces_published_matched_pairs():
    root = ROOT/"paper/logs/dec18-ssd-decode"
    ratios = []
    for filename in ("direct-final-ab.jsonl", "direct-final-heldout.jsonl"):
        rows = ssd_metrics({"real": {"rows": records(root/filename)}})
        groups = {}
        for row in rows:
            assert row["exact_ids"]
            groups.setdefault(row["prompt"], {})[row["activation"]] = row["decode_tok_s"]
        ratios.extend(v[8]/v[0] for v in groups.values())
    assert len(ratios) == 6
    assert geometric_mean(ratios) == pytest.approx(1.275540791, rel=1e-8)


def test_compare_pipeline_reports_first_step_full_and_first_divergence():
    import numpy as np
    from experiments.four_mac.report import compare_pipeline

    meta = {"input_ids": [1, 2], "reserve_input_ids": [], "temp": 0.0, "seed": 7}
    sa = {(0, 0): np.array([10, 20, 30]), (0, 1): np.array([11, 21, 31])}
    sb = {(0, 0): np.array([10, 99, 30]), (0, 1): np.array([11, 21, 88])}
    res = compare_pipeline((meta, sa), (meta, sb))
    assert res["matched"] is True
    assert res["exact_ids"] is False
    assert res["first_step_matching_ids"] == 2
    assert res["first_step_total_ids"] == 2
    assert res["first_step_exact"] is True
    assert res["matching_ids"] == 4
    assert res["total_ids"] == 6
    assert res["first_divergence"] == {"row_key": [0, 0], "step": 1, "a": 20, "b": 99}

    same = compare_pipeline((meta, sa), (meta, sa))
    assert same["exact_ids"] is True
    assert same["first_divergence"] is None


def test_round2_suite_dry_run_and_hetero_example(tmp_path):
    """Turnkey Round-2 suite covers regression, DoSA++ 0/4K/8K/12K matrix, NIAH, and PR #17 hetero plan."""
    from experiments.fourmac_round2 import DEFAULT_HETERO, build_round2_plan

    out = tmp_path / "r2"
    plan = build_round2_plan(suite="all", hetero_config_path=DEFAULT_HETERO, out_dir=out)
    ids = {c["id"] for c in plan["cases"]}
    assert {
        "r2-reg-wire-session",
        "r2-reg-scaling-hetero",
        "r2-reg-subexpert-gap-256k",
        "r2-reg-victim-cache",
        "r2-reg-batch-invariance",
        "r2-reg-radix-bands",
        "r2-reg-indexer-queue",
        "r2-reg-l20-block-first",
        "r2-reg-deepseek-exact-4mac",
        "r2-capture-l20-opt-in",
        "r2-dosapp-replay-128k-exact",
        "r2-dosapp-replay-262k-dosa_pp_12k",
        "r2-dosapp-ablation-262k-static_seed",
        "r2-dosapp-ablation-262k-dyn_seed",
        "r2-dosapp-ablation-262k-adapt_mix",
        "r2-dosapp-ablation-262k-fp8_scan",
        "r2-dosapp-e2e-128k-dosa_pp_4k",
        "r2-dosapp-e2e-262k-dosa_pp_8k",
        "r2-niah-exact",
        "r2-niah-dosa_pp_4k",
        "r2-niah-dosa_pp_8k",
        "r2-hetero-plan-export",
    } <= ids
    by_id = {c["id"]: c for c in plan["cases"]}
    assert by_id["r2-capture-l20-opt-in"]["opt_in"] is True
    assert by_id["r2-reg-l20-block-first"]["opt_in"] is True
    assert by_id["r2-reg-radix-bands"]["commands"][0]["env"]["DEEPINFER_RADIX_BANDS"] == "1"
    assert by_id["r2-reg-indexer-queue"]["commands"][0]["env"]["DEEPINFER_INDEXER_QUEUE"] == "1"
    assert by_id["r2-reg-indexer-queue"]["commands"][0]["env"]["DEEPINFER_DENSE_MODE"] == "auto"
    import ast
    assert by_id["r2-reg-indexer-queue"]["commands"][0]["env"]["DEEPINFER_DOSA_MIN_KEYS"] == str(1 << 30)
    assert "dm == ['queued']" in by_id["r2-reg-indexer-queue"]["commands"][0]["argv"][2]
    ast.parse(by_id["r2-reg-indexer-queue"]["commands"][0]["argv"][2])
    assert by_id["r2-reg-indexer-queue"]["meta"]["dense_mode"] == "auto"
    assert by_id["r2-reg-l20-block-first"]["commands"][0]["env"]["DEEPINFER_L20_BLOCK_FIRST"] == "1"
    assert by_id["r2-reg-l20-block-first"]["commands"][0]["env"]["DEEPINFER_DENSE_MODE"] == "auto"
    assert "DEEPINFER_DENSE_MODE='auto'" in by_id["r2-reg-l20-block-first"]["commands"][0]["argv"][2]
    assert "is_candidate_source=True" in by_id["r2-reg-l20-block-first"]["commands"][0]["argv"][2]
    assert "candidate_blocks" in by_id["r2-reg-l20-block-first"]["commands"][0]["argv"][2]
    ast.parse(by_id["r2-reg-l20-block-first"]["commands"][0]["argv"][2])
    assert by_id["r2-reg-radix-bands"]["meta"]["approximate"] is False
    assert by_id["r2-reg-indexer-queue"]["meta"]["approximate"] is False
    assert by_id["r2-reg-l20-block-first"]["meta"]["approximate"] is False
    assert by_id["r2-reg-subexpert-gap-256k"]["meta"]["default_max_gap_bytes"] == 256 * 1024
    # Verify exact B/S env vars for DoSA++ arms and exact=0 labeling.
    assert by_id["r2-dosapp-e2e-262k-dosa_pp_12k"]["commands"][0]["env"]["DEEPINFER_DOSA_PP_B"] == "12288"
    assert by_id["r2-dosapp-e2e-262k-dosa_pp_12k"]["commands"][0]["env"]["DEEPINFER_DOSA_PP_SEED_S"] == "12288"
    assert by_id["r2-dosapp-ablation-262k-static_seed"]["commands"][0]["env"]["DEEPINFER_DOSA_PP_DYN_SEED"] == "0"
    assert by_id["r2-dosapp-ablation-262k-dyn_seed"]["commands"][0]["env"]["DEEPINFER_DOSA_PP_DYN_SEED"] == "1"
    assert by_id["r2-dosapp-ablation-262k-adapt_mix"]["commands"][0]["env"]["DEEPINFER_DOSA_PP_ADAPT_MIX"] == "1"
    assert by_id["r2-dosapp-ablation-262k-fp8_scan"]["commands"][0]["env"]["DEEPINFER_DOSA_PP_FP8_SCAN"] == "1"
    assert by_id["r2-dosapp-e2e-128k-exact"]["meta"]["approximate"] is False
    assert by_id["r2-dosapp-e2e-128k-dosa_pp_4k"]["meta"]["approximate"] is True
    assert by_id["r2-dosapp-ablation-262k-fp8_scan"]["meta"]["approximate"] is True
    assert by_id["r2-dosapp-ablation-262k-fp8_scan"]["meta"]["ablation"] is True
    # PR #17 hetero example summary preserves per-node overrides.
    hs = plan["hetero_summary"]
    assert hs is not None and hs["core_case_count"] > 0
    ds_node = next(n for n in hs["nodes"] if n["name"] == "studio")
    assert ds_node["deepseek_cache_gib"] == 18.0

    # CLI --dry-run exits cleanly and writes round2-plan.json without SSH/GPU.
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments/fourmac_round2.py"), "--suite", "all", "--out", str(out), "--dry-run"],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    saved = json.loads((out / "round2-plan.json").read_text(encoding="utf-8"))
    assert saved["case_count"] == plan["case_count"]


def test_measured_stage_repartition_offline_next_start():
    """#28: offline second-half minimax planner matches exhaustive search, includes #09 remote
    traffic + activation wire in one shared link budget, and never migrates active KV."""
    import itertools
    from deepinfer_mac import scaling as SC

    # 3 ranks covering 12 layers where rank 1 is thermally throttled + carries heavy #09 remote traffic.
    samples = [
        SC.MeasuredStageSample(
            rank=0, lo=0, hi=4,
            layer_read_bytes=(2e8, 2e8, 2.2e8, 2.4e8),
            layer_wait_s=(0.05, 0.05, 0.06, 0.06),
            layer_compute_s=(0.12, 0.12, 0.13, 0.14),
            activation_wire_bytes=60e6, remote_traffic_bytes=0.0, link_gbs=2.0, fixed_s=0.02,
        ),
        SC.MeasuredStageSample(
            rank=1, lo=4, hi=8,
            layer_read_bytes=(2.5e8, 2.5e8, 2.6e8, 2.6e8),
            layer_wait_s=(0.18, 0.18, 0.20, 0.20),
            layer_compute_s=(0.30, 0.30, 0.32, 0.32),
            activation_wire_bytes=60e6, remote_traffic_bytes=180e6, link_gbs=1.8, fixed_s=0.02,
        ),
        SC.MeasuredStageSample(
            rank=2, lo=8, hi=12,
            layer_read_bytes=(2e8, 2e8, 2.1e8, 2.1e8),
            layer_wait_s=(0.04, 0.04, 0.05, 0.05),
            layer_compute_s=(0.10, 0.10, 0.11, 0.11),
            activation_wire_bytes=0.0, remote_traffic_bytes=0.0, link_gbs=2.0, fixed_s=0.02,
        ),
    ]
    plan = SC.plan_next_start_stages(samples)
    assert plan["apply_mode"] == "offline_next_start"
    assert plan["migrate_active_kv"] is False
    assert plan["predicted_slowest_s"] < plan["baseline_slowest_s"]
    assert plan["predicted_improvement_pct"] > 5.0
    # Verify exact reproduction of measured baseline per-rank compute, wait, and slowest stage.
    cal = plan["calibration"]
    profs = cal["node_profiles"]
    for s_idx, s in enumerate(samples):
        m_obs = SC.measured_stage_time(profs[s_idx], cal, s.lo, s.hi)
        assert m_obs["cmp_s"] == pytest.approx(sum(s.layer_compute_s))
        assert m_obs["io_wait_s"] == pytest.approx(sum(s.layer_wait_s))
        assert m_obs["total_s"] == pytest.approx(profs[s_idx]["measured_stage_s"])
    assert plan["baseline_slowest_s"] == pytest.approx(max(p["measured_stage_s"] for p in profs))

    # Verify global optimality against exhaustive search over all contiguous splits.
    cal = plan["calibration"]
    profs = cal["node_profiles"]
    brute = min(
        max(
            SC.measured_stage_time(profs[0], cal, 0, c1)["total_s"],
            SC.measured_stage_time(profs[1], cal, c1, c2)["total_s"],
            SC.measured_stage_time(profs[2], cal, c2, 12)["total_s"],
        )
        for c1, c2 in itertools.combinations(range(1, 12), 2)
    )
    assert abs(plan["predicted_slowest_s"] - brute) < 1e-6

    # Adding #09 remote traffic on rank 1 strictly increases its shared_link_s and total stage time.
    m_low = SC.measured_stage_time(profs[1], cal, 4, 6, remote_traffic_bytes=0.0)
    m_high = SC.measured_stage_time(profs[1], cal, 4, 6, remote_traffic_bytes=360e6)
    assert m_high["shared_link_s"] > m_low["shared_link_s"]
    assert m_high["total_s"] - m_low["total_s"] == pytest.approx(360e6 / (1.8 * 1e9))

    # Extract helper converts batch_pipe-style rank JSON + second-half logs cleanly.
    recs = [
        {"rank": 0, "layers": "0-5", "stage_s": 1.0, "ssd_wait_s": 0.2, "GB_per_stage": 1.2, "steps": 8, "waves": 2,
         "activation_wire_bytes": 120e6, "store_breakdown": {"remote_bytes": 40e6}},
        {"rank": 1, "layers": "6-11", "stage_s": 1.4, "ssd_wait_s": 0.5, "GB_per_stage": 1.5, "steps": 8, "waves": 2,
         "activation_wire_bytes": 0.0},
    ]
    extracted = SC.extract_second_half_samples(recs, link_gbs_by_rank={0: 2.2, 1: 1.8})
    assert len(extracted) == 2 and extracted[0].window == "second_half"
    assert extracted[0].activation_wire_bytes == 7.5e6
    assert extracted[0].remote_traffic_bytes == 2.5e6
    plan2 = SC.plan_next_start_stages(extracted)
    assert plan2["apply_mode"] == "offline_next_start" and plan2["migrate_active_kv"] is False


def test_next_start_uses_whole_decode_bytes_per_wave_step():
    from deepinfer_mac import scaling as SC

    # Two 10 ms layers per rank. Over 16 wave-steps rank 0 sends 96 MB
    # of activations and reads 32 MB remotely. At 1 GB/s that adds 8 ms.
    recs = [
        {"rank": 0, "layers": "0-1", "steps": 4, "waves": 4, "stage_s": 0.020,
         "activation_wire_bytes": 96e6, "store_breakdown": {"remote_bytes": 32e6}},
        {"rank": 1, "layers": "2-3", "steps": 4, "waves": 4, "stage_s": 0.020},
    ]
    for count in (0, 16, 8, 4):  # rank JSON only, wave, two-wave cohorts, FlexGen
        logs = {0: [{"s": 0.100}] * (count // 2) + [{"s": 0.020}] * (count // 2)}
        samples = SC.extract_second_half_samples(recs, logs, link_gbs_by_rank={0: 1.0})
        assert samples[0].sample_count == (count // 2 if count else 8)
        assert samples[0].layer_compute_s == pytest.approx((0.01, 0.01))
        plan = SC.plan_next_start_stages(samples)
        assert plan["baseline_slowest_s"] == pytest.approx(0.028)
        # Charging the full counters to half the steps would move one layer
        # to rank 1 and raise the modeled bottleneck from 28 to 30 ms.
        assert plan["spec"] == "0-1,2-3"


def test_next_start_log_fallback_and_per_wave_traffic_override():
    from deepinfer_mac import scaling as SC

    rec = {"rank": 0, "layers": "0-0", "activation_bytes": 35, "store_breakdown": {"remote_bytes": 25}}
    for summaries, logs in (([rec], {0: [{}] * 5}), ([dict(rec, steps=5, waves=1)], None)):
        sample, = SC.extract_second_half_samples(summaries, logs, remote_traffic_bytes_by_rank={0: 3.5})
        assert (sample.sample_count, sample.activation_wire_bytes, sample.remote_traffic_bytes) == (3, 7, 3.5)


def test_worker_exits_with_controller_channel_open(tmp_path):
    node = dict(name="local", models={}, pythonpath=[])
    dest = tmp_path/"attempt"
    spec = dict(runtime=str(ROOT), dest=str(dest), node=node, case="help", revision="test",
                commands=[command("help", "scripts/qwen_slab_engine.py", ["--help"], timeout=30)])
    proc = subprocess.Popen([sys.executable, str(ROOT/"experiments/four_mac/worker.py"), "run", json.dumps(spec)],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        code = proc.wait(timeout=60)
        assert code == 0, proc.stderr.read().decode()
        assert json.loads((dest/"status.json").read_text())["status"] == "ok"
    finally:
        if proc.poll() is None:
            proc.stdin.close()
            proc.wait(timeout=20)
        else:
            proc.stdin.close()
        proc.stderr.close()
