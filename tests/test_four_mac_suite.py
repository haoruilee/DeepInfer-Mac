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
