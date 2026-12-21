"""The saved campaign has matched workloads and reusable atomic rank results."""

import json
import subprocess
import sys
from statistics import geometric_mean

import pytest

from experiments.four_mac.__main__ import needs, select
from experiments.four_mac.plan import EXAMPLE, PROFILES, ROOT, build_plan, command, load_config
from experiments.four_mac.report import records, ssd_metrics, successes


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
    assert extracted[0].remote_traffic_bytes > 0.0
    plan2 = SC.plan_next_start_stages(extracted)
    assert plan2["apply_mode"] == "offline_next_start" and plan2["migrate_active_kv"] is False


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
