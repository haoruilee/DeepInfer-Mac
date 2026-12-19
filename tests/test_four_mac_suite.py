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
