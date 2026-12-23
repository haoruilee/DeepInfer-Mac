"""Turnkey 4-Mac Round-2 experiment matrix and dry-run plan generator.

Grounded in `paper/logs/fourmac-20261219-ce9396d/` conventions (cliff-free DeepSeek stages
`0-10,11-21,22-31,32-39`, `m4a/m3/m4-local/m4b` rank ordering, PR #17 per-rank cache budgets).
Supports `--dry-run` to validate plans and generated commands locally on a single M4 without
physical Thunderbolt nodes attached.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.four_mac.plan import EXAMPLE, build_plan, load_config  # noqa: E402

DEFAULT_HETERO = ROOT / "experiments/four_mac_hetero.example.toml"
SUITES = ("all", "regression", "dosa_pp", "niah", "hetero")

DOSA_PP_CONFIGS = (
    ("exact", {"DEEPINFER_DOSA_PP": "0"}),
    ("dosa_pp_4k", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "4096", "DEEPINFER_DOSA_PP_SEED_S": "4096"}),
    ("dosa_pp_8k", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "8192", "DEEPINFER_DOSA_PP_SEED_S": "8192"}),
    ("dosa_pp_12k", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "12288", "DEEPINFER_DOSA_PP_SEED_S": "12288"}),
)

NIAH_CONFIGS = (
    ("exact", {"DEEPINFER_DOSA_PP": "0"}),
    ("dosa_pp_4k", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "4096", "DEEPINFER_DOSA_PP_SEED_S": "4096"}),
    ("dosa_pp_8k", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "8192", "DEEPINFER_DOSA_PP_SEED_S": "8192"}),
)

# Lean DoSA++ Appendix A / Section 7 ablation arms (replay at 262K; exact vs approximate kept separate).
DOSA_PP_ABLATIONS = (
    ("static_seed", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "4096", "DEEPINFER_DOSA_PP_SEED_S": "4096", "DEEPINFER_DOSA_PP_DYN_SEED": "0"}),
    ("dyn_seed", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "4096", "DEEPINFER_DOSA_PP_SEED_S": "4096", "DEEPINFER_DOSA_PP_DYN_SEED": "1"}),
    ("adapt_mix", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "4096", "DEEPINFER_DOSA_PP_SEED_S": "4096", "DEEPINFER_DOSA_PP_DYN_SEED": "1", "DEEPINFER_DOSA_PP_ADAPT_MIX": "1"}),
    ("fp8_scan", {"DEEPINFER_DOSA_PP": "1", "DEEPINFER_DOSA_PP_B": "4096", "DEEPINFER_DOSA_PP_SEED_S": "4096", "DEEPINFER_DOSA_PP_DYN_SEED": "1", "DEEPINFER_DOSA_PP_FP8_SCAN": "1"}),
)


def _fmt_cmd(env: dict[str, str], argv: list[str]) -> str:
    env_str = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
    arg_str = " ".join(shlex.quote(str(a)) for a in argv)
    return f"{env_str} {arg_str}".strip()


def _case(
    case_id: str,
    suite: str,
    scope: str,
    description: str,
    *,
    env: dict[str, str] | None = None,
    argv: list[str] | None = None,
    commands: list[dict] | None = None,
    opt_in: bool = False,
    requires_four_mac: bool = False,
    meta: dict | None = None,
) -> dict:
    full_env = {"PYTHONPATH": ".", **(env or {})}
    if commands is None:
        assert argv is not None
        commands = [{"name": "run", "env": full_env, "argv": list(argv), "shell": _fmt_cmd(full_env, list(argv))}]
    else:
        norm = []
        for c in commands:
            ce = {"PYTHONPATH": ".", **c.get("env", {})}
            ca = list(c["argv"])
            norm.append({**c, "env": ce, "argv": ca, "shell": _fmt_cmd(ce, ca)})
        commands = norm
    return {
        "id": case_id,
        "suite": suite,
        "scope": scope,
        "description": description,
        "opt_in": opt_in,
        "requires_four_mac": requires_four_mac,
        "commands": commands,
        "meta": meta or {},
    }


def build_round2_plan(
    *,
    suite: str = "all",
    config_path: Path = EXAMPLE,
    hetero_config_path: Path = DEFAULT_HETERO,
    out_dir: Path | None = None,
    python_bin: str | None = None,
) -> dict:
    """Build the turnkey Round-2 verification matrix JSON dict (no SSH or GPU execution)."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; expected one of {SUITES}")
    py = python_bin or sys.executable
    out_root = out_dir or (ROOT / "experiments/results/fourmac-round2-dryrun")
    cfg = load_config(config_path)
    hosts = [n["name"] for n in cfg["nodes"]]
    ips = ",".join(n["mesh"] for n in cfg["nodes"])
    ds_split = cfg["cluster"]["deepseek_stages"]
    port_base = int(cfg["cluster"]["port_base"])

    cases: list[dict] = []
    want = set(SUITES[1:]) if suite == "all" else {suite}

    # 1. Default exact regression (DEEPINFER_DOSA_PP=0) + opt-in real L20 capture hook
    if "regression" in want:
        cases.append(_case(
            "r2-reg-wire-session",
            "regression",
            "local",
            "Exact #29 WireSession/BF16 bit-pattern gate and #26 Stage.wire_session/__new__ regression",
            env={"DEEPINFER_DOSA_PP": "0"},
            argv=[py, "-m", "pytest", "-q", "tests/test_activation_wire.py",
                  "tests/test_activation_wire_metal.py", "tests/test_shadow_cohort.py"],
        ))
        cases.append(_case(
            "r2-reg-scaling-hetero",
            "regression",
            "local",
            "Exact #28 scaling.py second-half planner, #05 report diff, and PR #17 heterogeneous suite tests",
            env={"DEEPINFER_DOSA_PP": "0"},
            argv=[py, "-m", "pytest", "-q", "tests/test_four_mac_suite.py"],
        ))
        cases.append(_case(
            "r2-reg-subexpert-gap-256k",
            "regression",
            "local",
            "Exact #30 subexpert max_gap_bytes=256 KiB default and lossless group permutation checks",
            env={"DEEPINFER_DOSA_PP": "0"},
            argv=[py, "-m", "pytest", "-q", "tests/test_subexpert.py"],
            meta={"default_max_gap_bytes": 256 * 1024},
        ))
        cases.append(_case(
            "r2-reg-victim-cache",
            "regression",
            "local",
            "Exact Issue #12 #14 victim-cache replay across 202/1618/3236 slots",
            env={"DEEPINFER_DOSA_PP": "0"},
            argv=[py, "experiments/qwen_victim_sort_replay.py", "--slots", "202", "1618", "3236"],
        ))
        cases.append(_case(
            "r2-reg-batch-invariance",
            "regression",
            "local",
            "Exact #05 slot/row/group-width/hit-first MoE permutation invariance check",
            env={"DEEPINFER_DOSA_PP": "0"},
            argv=[py, "experiments/four_mac/routing_replay.py", "verify-invariance",
                  "--n-rows", "16", "--n-experts", "16", "--topk", "6",
                  "--dim", "512", "--inter", "256", "--bits", "3,3,3"],
        ))
        cases.append(_case(
            "r2-reg-radix-bands",
            "regression",
            "local",
            "Exact PR #22 DEEPINFER_RADIX_BANDS=1 replay at 262K (-29%..-41.5% radix selection on M4)",
            env={"DEEPINFER_DOSA_PP": "0", "DEEPINFER_RADIX_BANDS": "1"},
            argv=[py, "experiments/dosa_captured_ab.py", "--capture", "m4-layer2-524288.npz", "--mode", "tiled", "--reps", "6"],
            meta={"approximate": False, "pr": "PR #22", "capture": "m4-layer2-524288.npz"},
        ))
        queue_code = (
            "import json, os, tempfile, time; "
            "from pathlib import Path; "
            "from types import SimpleNamespace; "
            "import mlx.core as mx, numpy as np; "
            "from deepinfer_mac.model import flash_indexer_mlx as ix; "
            "from experiments.unpack_frontier_captures import DEFAULT, unpack; "
            "os.environ.update(DEEPINFER_DENSE_MODE='auto', DEEPINFER_DOSA_MIN_KEYS=str(1<<30), "
            "DEEPINFER_INDEXER_QUEUE='1', DEEPINFER_DOSA_PP='0'); "
            "td = tempfile.TemporaryDirectory(); "
            "unpack(DEFAULT, Path(td.name)); "
            "raw = np.load(Path(td.name)/'m4-layer2-524288.npz', allow_pickle=False); "
            "q, w, k = [mx.array(raw[x]).view(mx.bfloat16) for x in ('q','w','keys')]; "
            "vis = mx.array(raw['visible'], mx.int32); truth = mx.array(raw['topk'], mx.int32); "
            "attn = SimpleNamespace(a=SimpleNamespace(index_topk=truth.shape[1], index_n_heads=32, "
            "index_head_dim=128, candidate_block_size=8, candidate_topk_blocks=2048), "
            "uses_candidates=False, is_candidate_source=False); "
            "mx.eval(q, w, k, vis, truth); "
            "prof = {}; mx.reset_peak_memory(); t0 = time.perf_counter(); "
            "out = ix.run_flash_indexer(attn, q, w, vis, k, len(k), None, profile=prof); "
            "mx.eval(out); dt = (time.perf_counter()-t0)*1e3; "
            "dm = prof.get('dense_mode'); ex = int(mx.sum(out != truth).item()) == 0; "
            "print(json.dumps({'case':'r2-reg-indexer-queue','dense_mode':dm,'ms':round(dt,2),"
            "'peak_mlx_bytes':int(mx.get_peak_memory()),'exact_truth':ex})); "
            "assert dm == ['queued'], f'expected queued, got {dm}'; "
            "assert ex, 'output diverged from exact truth'"
        )
        cases.append(_case(
            "r2-reg-indexer-queue",
            "regression",
            "local",
            "Exact PR #15 DEEPINFER_INDEXER_QUEUE=1 replay under auto with DOSA_MIN_KEYS disabled at 262K (-68% peak MLX mem on M4)",
            env={
                "DEEPINFER_DOSA_PP": "0",
                "DEEPINFER_DENSE_MODE": "auto",
                "DEEPINFER_DOSA_MIN_KEYS": str(1 << 30),
                "DEEPINFER_INDEXER_QUEUE": "1",
            },
            argv=[py, "-c", queue_code],
            meta={"approximate": False, "pr": "PR #15", "dense_mode": "auto", "capture": "m4-layer2-524288.npz"},
        ))
        l20_cap_path = out_root / "captures/l20-real-8192.npz"
        l20_code = (
            "import json, os, tempfile, time\n"
            "from pathlib import Path\n"
            "from types import SimpleNamespace\n"
            "import mlx.core as mx, numpy as np\n"
            "from deepinfer_mac.model import flash_indexer_mlx as ix\n"
            "from experiments.unpack_frontier_captures import DEFAULT, unpack\n"
            f"cap = Path({str(l20_cap_path)!r})\n"
            "td = None\n"
            "src_kind = 'real_l20' if cap.is_file() else 'layer2_proxy'\n"
            "if cap.is_file():\n"
            "    raw = np.load(cap, allow_pickle=False)\n"
            "    pfx = 'L1020_' if 'L1020_q' in raw.files else 'L20_'\n"
            "    q = mx.array(raw[pfx + 'q']).astype(mx.bfloat16)\n"
            "    w = mx.array(raw[pfx + 'w']).astype(mx.bfloat16)\n"
            "    k = mx.array(raw[pfx + 'k']).astype(mx.bfloat16)\n"
            "    vis = mx.array(raw[pfx + 'visible'], mx.int32)\n"
            "else:\n"
            "    td = tempfile.TemporaryDirectory()\n"
            "    unpack(DEFAULT, Path(td.name))\n"
            "    raw = np.load(Path(td.name) / 'm4-layer2-524288.npz', allow_pickle=False)\n"
            "    q, w, k = [mx.array(raw[x]).view(mx.bfloat16) for x in ('q', 'w', 'keys')]\n"
            "    vis = mx.array(raw['visible'], mx.int32)\n"
            "attn = SimpleNamespace(\n"
            "    a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,\n"
            "                      candidate_block_size=8, candidate_topk_blocks=2048),\n"
            "    uses_candidates=False, is_candidate_source=True,\n"
            ")\n"
            "mx.eval(q, w, k, vis)\n"
            "def run_arm(flag):\n"
            "    os.environ.update(DEEPINFER_DOSA_PP='0', DEEPINFER_DOSA_MIN_KEYS=str(1 << 30),\n"
            "                      DEEPINFER_DENSE_MODE='tiled', DEEPINFER_L20_BLOCK_FIRST=flag)\n"
            "    sh = SimpleNamespace()\n"
            "    prof = {}\n"
            "    mx.reset_peak_memory()\n"
            "    t0 = time.perf_counter()\n"
            "    idx = ix.run_flash_indexer(attn, q, w, vis, k, len(k), sh, profile=prof)\n"
            "    mx.eval(idx, sh.candidate_blocks)\n"
            "    return idx, sh.candidate_blocks, (time.perf_counter() - t0) * 1e3, int(mx.get_peak_memory()), prof\n"
            "try:\n"
            "    t0_id, b0_id, ms0, pk0, p0 = run_arm('0')\n"
            "    t1_id, b1_id, ms1, pk1, p1 = run_arm('1')\n"
            "    tok_ex = int(mx.sum(t0_id != t1_id).item()) == 0\n"
            "    blk_ex = int(mx.sum(b0_id != b1_id).item()) == 0\n"
            "    print(json.dumps({\n"
            "        'case': 'r2-reg-l20-block-first', 'source': src_kind,\n"
            "        'ms_base': round(ms0, 2), 'ms_bf': round(ms1, 2),\n"
            "        'peak_base_bytes': pk0, 'peak_bf_bytes': pk1,\n"
            "        'token_exact': tok_ex, 'block_exact': blk_ex, 'profile_bf': p1,\n"
            "    }))\n"
            "    assert tok_ex and blk_ex, f'mismatch tok_exact={tok_ex} blk_exact={blk_ex}'\n"
            "finally:\n"
            "    if td is not None:\n"
            "        td.cleanup()\n"
        )
        cases.append(_case(
            "r2-reg-l20-block-first",
            "regression",
            "single_node_opt_in",
            "Exact xieshubin2020 L20 block-first dual output (is_candidate_source=True; real L20 capture if present, else L2 proxy)",
            opt_in=True,
            env={
                "DEEPINFER_DOSA_PP": "0",
                "DEEPINFER_DOSA_MIN_KEYS": str(1 << 30),
                "DEEPINFER_DENSE_MODE": "tiled",
                "DEEPINFER_L20_BLOCK_FIRST": "1",
            },
            argv=[py, "-c", l20_code],
            meta={
                "approximate": False,
                "source": "xieshubin2020 (Issue #12)",
                "real_l20_capture": str(l20_cap_path),
                "note": "Exact when cand_topk_blocks >= topk + 1 (2048 >= 513). Uses is_candidate_source=True directly and compares token_topk + candidate_blocks parity vs DEEPINFER_L20_BLOCK_FIRST=0.",
            },
        ))
        cases.append(_case(
            "r2-reg-deepseek-exact-4mac",
            "regression",
            "four_mac",
            f"Exact 4-Mac DeepSeek baseline ({ds_split}, DEEPINFER_DOSA_PP=0, PIPE_INVARIANT_MOE=0)",
            requires_four_mac=True,
            commands=[
                {
                    "name": f"rank-{r}-{host}",
                    "host": host,
                    "env": {
                        "DEEPINFER_DOSA_PP": "0",
                        "DEEPINFER_HF_MODEL_DIR": cfg["nodes"][r]["models"]["deepseek"],
                        "CACHE_GB": str(cfg["nodes"][r].get("deepseek_cache_gib", cfg["workload"]["deepseek_cache_gib"])),
                        "PIPE_PORT": str(port_base + 40),
                        "PROMPTS": "4",
                        "PIPE_SEED": "7",
                        "PIPE_TEMP": "0",
                        "PIPE_DISTINCT_WAVES": "1",
                        "PIPE_SCHEDULE": "wave",
                        "PIPE_TOKEN_DUMP": str(out_root / "r2-reg-deepseek-exact-4mac" / f"tokens_r{r}"),
                    },
                    "argv": [py, "scripts/batch_pipe.py", str(r), ips, ds_split, "16", "8", "16"],
                }
                for r, host in enumerate(hosts)
            ],
            meta={"stages": ds_split, "baseline_ref": "paper/logs/fourmac-20261219-ce9396d/round3-ce9396d-cliff-free-summary.md"},
        ))
        cases.append(_case(
            "r2-capture-l20-opt-in",
            "regression",
            "single_node_opt_in",
            "Optional opt-in real L20 indexer input capture via scripts/capture_indexer.py (if missing)",
            opt_in=True,
            env={"DEEPINFER_DOSA_PP": "0"},
            argv=[py, "scripts/capture_indexer.py", str(out_root / "captures/l20-real-8192.npz"), "8192"],
            meta={
                "note": "Read-only capture via existing scripts/capture_indexer.py; saves q/w/visible/k/ratio/src/cand "
                        "without editing flash_indexer_mlx.py or dosa_plus_plus.py. Increase trailing token count for longer L20.",
            },
        ))

    # 2. DoSA++ end-to-end TTFT & peak-memory matrix (0 vs 1 with B/S = 4K/8K/12K on 128K/262K)
    if "dosa_pp" in want:
        for cap_label, cap_file in (("128k", "m4-layer2-262144.npz"), ("262k", "m4-layer2-524288.npz")):
            for arm_name, env_cfg in DOSA_PP_CONFIGS:
                mode_flag = "tiled" if arm_name == "exact" else "dosa_pp"
                cases.append(_case(
                    f"r2-dosapp-replay-{cap_label}-{arm_name}",
                    "dosa_pp",
                    "local",
                    f"Layer-2 captured replay ({cap_file}) under {arm_name}: latency, peak MLX bytes, recall vs dense",
                    env=env_cfg,
                    argv=[py, "experiments/dosa_captured_ab.py", "--capture", cap_file, "--mode", mode_flag, "--reps", "6"],
                    meta={"approximate": arm_name != "exact", "capture": cap_file, "arm": arm_name},
                ))
        for abl_name, abl_env in DOSA_PP_ABLATIONS:
            cases.append(_case(
                f"r2-dosapp-ablation-262k-{abl_name}",
                "dosa_pp",
                "local",
                f"DoSA++ Appendix A / Sec 7 ablation ({abl_name}) on 262K capture: recall, seed overlap, mix & FP8 scan diagnostics",
                env=abl_env,
                argv=[py, "experiments/dosa_captured_ab.py", "--capture", "m4-layer2-524288.npz", "--mode", "dosa_pp", "--reps", "6"],
                meta={"approximate": True, "ablation": True, "capture": "m4-layer2-524288.npz", "arm": abl_name},
            ))
        for ctx_label, ctx_tokens in (("128k", 131072), ("262k", 262144)):
            for arm_name, env_cfg in DOSA_PP_CONFIGS:
                cases.append(_case(
                    f"r2-dosapp-e2e-{ctx_label}-{arm_name}",
                    "dosa_pp",
                    "four_mac",
                    f"End-to-end DeepSeek TTFT & peak-memory mesh replay at {ctx_label} ({ctx_tokens} tokens) under {arm_name}",
                    requires_four_mac=True,
                    commands=[
                        {
                            "name": f"rank-{r}-{host}",
                            "host": host,
                            "env": dict(env_cfg),
                            "argv": [
                                py, "experiments/deepseek_mesh_replay.py",
                                "--model", cfg["nodes"][r]["models"]["deepseek"],
                                "--rank", str(r),
                                "--hosts", ips,
                                "--port", str(port_base + 120 + (0 if ctx_label == "128k" else 16)),
                                "--context", str(ctx_tokens),
                                "--tokens", "12",
                                "--cache-gb", str(cfg["nodes"][r].get("deepseek_cache_gib", cfg["workload"]["deepseek_cache_gib"])),
                                "--shard-kv", "--packed-kv",
                            ],
                        }
                        for r, host in enumerate(hosts)
                    ],
                    meta={
                        "approximate": arm_name != "exact",
                        "context_tokens": ctx_tokens,
                        "arm": arm_name,
                        "metrics": ["ttft_s", "peak_mlx_bytes", "ids", "swap"],
                    },
                ))

    # 3. Long-context quality check (NIAH / needle prompts: exact vs DoSA++ B=4K / B=8K)
    if "niah" in want:
        for arm_name, env_cfg in NIAH_CONFIGS:
            out_json = out_root / "niah" / f"{arm_name}.json"
            cases.append(_case(
                f"r2-niah-{arm_name}",
                "niah",
                "single_node_model",
                f"Long-context NIAH exact passkey retrieval (16K/32K/64K/128K) under {arm_name}",
                env=env_cfg,
                argv=[
                    py, "scripts/bench_quality_and_niah.py",
                    "--only-niah",
                    "--niah-contexts", "16384,32768,65536,131072",
                    "--chunk", "8192",
                    "--cache-gb", str(cfg["workload"]["deepseek_cache_gib"]),
                    "--out", str(out_json),
                ],
                meta={"approximate": arm_name != "exact", "arm": arm_name, "output_json": str(out_json)},
            ))

    # 4. Heterogeneous multi-Mac plan example using PR #17 schema
    hetero_summary: dict | None = None
    if "hetero" in want:
        hcfg = load_config(hetero_config_path)
        hplan = build_plan(hcfg, "core")
        hmap = {c["id"]: c for c in hplan}
        sample_ids = [cid for cid in ("qwen-strong-2", "qwen-strong-4", "qwen-weak-4", "deepseek-fixed-wave") if cid in hmap]
        samples = []
        for cid in sample_ids:
            c = hmap[cid]
            per_node = {
                j["node"]: j["commands"][0]["env"].get(
                    "CACHE_GB",
                    next(
                        (j["commands"][0]["args"][idx + 1]
                         for idx, a in enumerate(j["commands"][0]["args"]) if a == "--cache-gb"),
                        None,
                    ),
                )
                for j in c["jobs"]
            }
            tot_cache = c.get("total_cache_gib")
            if tot_cache is None and any(v is not None for v in per_node.values()):
                tot_cache = round(sum(float(v) for v in per_node.values() if v is not None), 4)
            samples.append({
                "id": cid,
                "ranks": len(c["jobs"]),
                "total_cache_gib": tot_cache,
                "per_node_cache_gib": per_node,
            })
        hetero_summary = {
            "config_path": str(hetero_config_path),
            "nodes": [
                {
                    "name": n["name"],
                    "deepseek_cache_gib": n.get("deepseek_cache_gib", hcfg["workload"]["deepseek_cache_gib"]),
                    "qwen_cache_gib": n.get("qwen_cache_gib", hcfg["workload"]["weak_cache_gib"]),
                }
                for n in hcfg["nodes"]
            ],
            "deepseek_stages": hcfg["cluster"]["deepseek_stages"],
            "qwen_balanced": hcfg["cluster"]["qwen_balanced"],
            "core_case_count": len(hplan),
            "sample_cases": samples,
        }
        cases.append(_case(
            "r2-hetero-plan-export",
            "hetero",
            "local",
            "Export PR #17 heterogeneous multi-Mac campaign matrix via experiments.four_mac",
            argv=[py, "-m", "experiments.four_mac", "--config", str(hetero_config_path), "--profile", "core", "--plan"],
            meta=hetero_summary,
        ))

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suite": suite,
        "config_path": str(config_path),
        "hetero_config_path": str(hetero_config_path),
        "out_dir": str(out_root),
        "baseline_ref": "paper/logs/fourmac-20261219-ce9396d/",
        "note": "Exact baseline (DEEPINFER_DOSA_PP=0) and approximate DoSA++ arms (DEEPINFER_DOSA_PP=1) are "
                "explicitly labeled; physical 4-Mac Thunderbolt links must be attached for four_mac cases.",
        "case_count": len(cases),
        "four_mac_case_count": sum(1 for c in cases if c["requires_four_mac"]),
        "opt_in_case_count": sum(1 for c in cases if c["opt_in"]),
        "hetero_summary": hetero_summary,
        "cases": cases,
    }


def _execute_local(plan: dict, *, allow_four_mac: bool = False) -> int:
    for case in plan["cases"]:
        if case["opt_in"]:
            print(f"[skip opt-in] {case['id']}", flush=True)
            continue
        if case["requires_four_mac"] and not allow_four_mac:
            print(f"[skip four_mac] {case['id']} (physical TB cluster required)", flush=True)
            continue
        if case["scope"] != "local":
            print(f"[skip {case['scope']}] {case['id']} (run directly on target node)", flush=True)
            continue
        for cmd in case["commands"]:
            print(f"[run] {case['id']}: {cmd['shell']}", flush=True)
            res = subprocess.run(cmd["argv"], cwd=ROOT, env={**subprocess.os.environ, **cmd["env"]})
            if res.returncode != 0:
                print(f"[fail] {case['id']} exited {res.returncode}", flush=True)
                return res.returncode
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=SUITES, default="all")
    p.add_argument("--config", type=Path, default=EXAMPLE)
    p.add_argument("--hetero-config", type=Path, default=DEFAULT_HETERO)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--only", action="append", default=None, help="Filter to specific case ID(s)")
    p.add_argument("--dry-run", action="store_true", help="Print plan & commands without running SSH/GPU jobs")
    p.add_argument("--execute-local", action="store_true", help="Execute non-opt-in local cases sequentially")
    args = p.parse_args()

    plan = build_round2_plan(
        suite=args.suite,
        config_path=args.config,
        hetero_config_path=args.hetero_config,
        out_dir=args.out,
    )
    if args.only:
        want = set(args.only)
        plan["cases"] = [c for c in plan["cases"] if c["id"] in want]
        plan["case_count"] = len(plan["cases"])
        plan["four_mac_case_count"] = sum(1 for c in plan["cases"] if c["requires_four_mac"])
        plan["opt_in_case_count"] = sum(1 for c in plan["cases"] if c["opt_in"])

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "round2-plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.dry_run or not args.execute_local:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    return _execute_local(plan)


if __name__ == "__main__":
    raise SystemExit(main())
