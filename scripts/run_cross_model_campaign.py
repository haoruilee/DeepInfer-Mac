"""End-to-end hardware benchmark orchestrator for Cross-Model Generality (Scheme 1 + Scheme 2)
across the 4-Mac Thunderbolt 4 + 1-hop `10.77.30.0/30` cluster (`192.168.2.1..4`).

Covers:
  - Scheme 1B: `Qwen3-14B-4bit` (100% Dense Standard GQA Transformer, 14.8B params, 40 layers, `dim=5120`)
  - Scheme 1A: `Qwen3-30B-A3B-4bit` (Non-DeepSeek Standard GQA 128-Expert Softmax Top-8 MoE, 30.5B params, 48 layers)
  - Scheme 2A: Non-YOCO 40-Layer Independent-KV 700B-Scale MoE (`dsv41-mac`, 338 GiB)
  - Scheme 2B: 405B-Scale Deterministic `9.48 GB/step` Out-of-Core Dense FFN Streaming (`dsv41-mac`, 338 GiB)
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = Path("/tmp/cross_model_campaign_state.json")
OUT_LOG = ROOT / "paper" / "logs" / "cross_model_generality.json"

NODE_MAP = {
    "192.168.2.1": ("test-ds-2@192.168.2.1", "/Users/test-ds-2"),
    "192.168.2.2": ("deepinfer@192.168.2.2", "/Users/deepinfer"),
    "192.168.2.3": (None, "/Users/harvey"),
    "192.168.2.4": ("deepinfer@192.168.2.4", "/Users/deepinfer"),
}


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"parity": {}, "runs": {}}


def save_state(st: dict) -> None:
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False))
    tmp.replace(STATE_PATH)


def aggregate_cluster_hardware_profile(rank_jsons: list[dict], tok_s_steady: float) -> dict:
    hws = [rj.get("hw_profile", {}) for rj in rank_jsons if rj.get("hw_profile")]
    if not hws:
        return {}
    watts_per_node = [h.get("power_and_thermal", {}).get("board_watts_mean", 0.0) for h in hws]
    watts_p95_per_node = [h.get("power_and_thermal", {}).get("board_watts_p95", 0.0) for h in hws]
    gpu_per_node = [h.get("gpu", {}).get("util_mean_pct", 0.0) for h in hws]
    nand_r = sum(h.get("nand_io", {}).get("physical_read_gb", 0.0) for h in hws)
    nand_w_mb = sum(h.get("nand_io", {}).get("physical_write_mb", 0.0) for h in hws)
    ubc_deltas = [h.get("unified_memory_vm", {}).get("file_backed_ubc_delta_gib", 0.0) for h in hws]
    swapouts = sum(int(h.get("unified_memory_vm", {}).get("swapouts_delta", 0)) for h in hws)
    tot_w = float(sum(watts_per_node))
    tot_w_p95 = float(sum(watts_p95_per_node))
    j_tok = round(tot_w / tok_s_steady, 4) if tot_w > 0 and tok_s_steady > 0 else None
    kwh_1m = round((j_tok * 1e6) / 3.6e6, 4) if j_tok is not None else None

    r_hits = sum(rj.get("store_breakdown", {}).get("resident_hits", 0) for rj in rank_jsons)
    p_hits = sum(rj.get("store_breakdown", {}).get("async_prefetch_hits", 0) for rj in rank_jsons)
    d_miss = sum(rj.get("store_breakdown", {}).get("blocking_misses", 0) for rj in rank_jsons)
    tot_req = max(1, r_hits + p_hits + d_miss)
    wire_mb_wave = sum(rj.get("tb4_network", {}).get("wire_mb_per_wave", 0.0) for rj in rank_jsons)

    out = {
        "cluster_board_watts_mean": round(tot_w, 2),
        "cluster_board_watts_p95": round(tot_w_p95, 2),
        "per_node_board_watts_mean": [round(x, 2) for x in watts_per_node],
        "joules_per_token": j_tok,
        "kwh_per_1m_tokens": kwh_1m,
        "per_node_gpu_util_mean_pct": [round(x, 1) for x in gpu_per_node],
        "cluster_gpu_util_mean_pct": round(float(np.mean(gpu_per_node)), 1) if gpu_per_node else 0.0,
        "cluster_physical_nand_read_gb": round(nand_r, 3),
        "cluster_physical_nand_write_mb": round(nand_w_mb, 3),
        "cluster_nand_write_to_read_pct": round(100.0 * (nand_w_mb / 1000.0) / nand_r, 5) if nand_r > 0 else 0.0,
        "per_node_ubc_delta_gib": [round(x, 3) for x in ubc_deltas],
        "cluster_swapouts_delta": int(swapouts),
        "cluster_tb4_wire_mb_per_wave": round(wire_mb_wave, 3),
        "cluster_store_breakdown": {
            "resident_hits": int(r_hits),
            "async_prefetch_hits": int(p_hits),
            "blocking_misses": int(d_miss),
            "resident_hit_pct": round(100.0 * r_hits / tot_req, 2),
            "async_prefetch_hit_pct": round(100.0 * p_hits / tot_req, 2),
            "blocking_miss_pct": round(100.0 * d_miss / tot_req, 2),
        },
    }
    moe_profs = [rj.get("moe_routing_profile", {}) for rj in rank_jsons if rj.get("moe_routing_profile")]
    if moe_profs:
        out["cluster_moe_routing"] = {
            "active_experts_per_layer_mean": round(float(np.mean([m["active_experts_per_layer_mean"] for m in moe_profs])), 2),
            "active_expert_fraction": round(float(np.mean([m["active_expert_fraction"] for m in moe_profs])), 4),
            "expert_load_imbalance_I_exp_mean": round(float(np.mean([m["expert_load_imbalance_I_exp_mean"] for m in moe_profs])), 3),
            "top10pct_experts_token_share_pct": round(float(np.mean([m["top10pct_experts_token_share_pct"] for m in moe_profs])), 2),
            "gini_skew_mean": round(float(np.mean([m["gini_skew_mean"] for m in moe_profs])), 4),
            "routing_entropy_bits_mean": round(float(np.mean([m["routing_entropy_bits_mean"] for m in moe_profs])), 3),
        }
    return out


def extract_last_json(stdout: str) -> dict:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:  # noqa: BLE001
                continue
    raise RuntimeError(f"no JSON summary found in output:\n{stdout[-1500:]}")


def run_node_cmd(host: str, cmd_args: list[str], env_vars: dict[str, str] | None = None) -> subprocess.Popen:
    ssh_target, home = NODE_MAP[host]
    repo = f"{home}/DeepInfer-Mac"
    py = f"{repo}/.venv/bin/python"
    resolved_args = [a.replace("@HOME@", home).replace("@REPO@", repo) for a in cmd_args]
    env_prefix = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in (env_vars or {}).items())
    remote_cmd = f"cd {shlex.quote(repo)} && {env_prefix} {shlex.quote(py)} " + " ".join(
        shlex.quote(a) for a in resolved_args
    )
    if ssh_target is None:
        full_env = os.environ.copy()
        if env_vars:
            full_env.update({k: str(v) for k, v in env_vars.items()})
        return subprocess.Popen(
            [f"{repo}/.venv/bin/python", *resolved_args],
            cwd=repo,
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", ssh_target, remote_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def execute_single(
    state: dict,
    run_key: str,
    host: str,
    model_rel: str,
    extra_args: list[str],
    force: bool = False,
) -> dict:
    if not force and run_key in state["runs"]:
        print(f"[skip] {run_key} already recorded ({state['runs'][run_key].get('tok_s_second_half')} tok/s)", flush=True)
        return state["runs"][run_key]
    print(f"\n>>> RUNNING SINGLE [{run_key}] on {host}: {' '.join(extra_args)}", flush=True)
    t0 = time.perf_counter()
    p = run_node_cmd(host, ["scripts/qwen_slab_engine.py", "single", f"@HOME@/models/{model_rel}", *extra_args])
    out, _ = p.communicate()
    if p.returncode != 0:
        raise RuntimeError(f"{run_key} failed on {host} (rc={p.returncode}):\n{out[-2000:]}")
    rec = extract_last_json(out)
    rec["wall_s"] = round(time.perf_counter() - t0, 2)
    rec["host"] = host
    state["runs"][run_key] = rec
    save_state(state)
    print(
        f"<<< DONE [{run_key}]: steady={rec['tok_s_second_half']:.2f} tok/s (all={rec['tok_s_all']:.2f}), "
        f"TTFT={rec['ttft_s']:.2f}s, SSD={rec['ssd_gb_per_step']:.2f} GB/step, peak={rec['peak_gb']:.2f} GiB",
        flush=True,
    )
    return rec


def execute_qwen_pipe(
    state: dict,
    run_key: str,
    hosts: list[str],
    model_rel: str,
    stages: str,
    rows: int,
    waves: int,
    steps: int,
    extra_args: list[str],
    use_1hop: bool = True,
    port: int = 5640,
    force: bool = False,
) -> dict:
    if not force and run_key in state["runs"]:
        print(f"[skip] {run_key} already recorded ({state['runs'][run_key].get('tok_s_second_half')} tok/s)", flush=True)
        return state["runs"][run_key]

    env_vars = {}
    if use_1hop and hosts[0] == "192.168.2.1" and hosts[-1] == "192.168.2.4":
        env_vars["MESH_DIRECT"] = f"{len(hosts) - 1}-0:10.77.30.1"

    hosts_csv = ",".join(hosts)
    print(
        f"\n>>> RUNNING PIPE [{run_key}] hosts={hosts_csv} stages={stages} rows={rows} waves={waves} steps={steps} "
        f"args={' '.join(extra_args)} env={env_vars}",
        flush=True,
    )
    t0 = time.perf_counter()
    procs = []
    for r, h in enumerate(hosts):
        cmd = [
            "scripts/qwen_slab_engine.py",
            "pipe",
            f"@HOME@/models/{model_rel}",
            str(r),
            hosts_csv,
            stages,
            str(rows),
            str(waves),
            str(steps),
            "--port",
            str(port),
            *extra_args,
        ]
        procs.append((r, h, run_node_cmd(h, cmd, env_vars)))

    rank_jsons = []
    raw_outs = []
    failed = False
    for r, h, p in procs:
        out, _ = p.communicate()
        raw_outs.append((r, h, p.returncode, out))
        if p.returncode != 0:
            failed = True
    if failed:
        msg = "\n".join(f"--- rank {r} ({h}) rc={rc} ---\n{o[-1500:]}" for r, h, rc, o in raw_outs)
        raise RuntimeError(f"{run_key} failed:\n{msg}")

    for r, h, _, out in raw_outs:
        rank_jsons.append(extract_last_json(out))

    last_r = rank_jsons[-1]
    first_r = rank_jsons[0]
    st_times = [rj["stage_s"] for rj in rank_jsons]
    i_load = float(max(st_times) / max(1e-9, np.mean(st_times)))

    summary = {
        "mode": "multi_mac_qwen",
        "world_size": len(hosts),
        "hosts": hosts,
        "direct_1hop": bool(env_vars.get("MESH_DIRECT")),
        "model_type": first_r["model_type"],
        "n_layers_total": first_r["n_layers_total"],
        "stages_spec": first_r["stages_spec"],
        "schedule": first_r["schedule"],
        "io_mode": first_r["io_mode"],
        "policy": first_r["policy"],
        "page_cache": first_r["page_cache"],
        "anchors": first_r["anchors"],
        "anchor_cap_per_layer_rank0": first_r["anchor_cap_per_layer"],
        "affinity": first_r["affinity"],
        "cache_gb_per_node": first_r["cache_gb"],
        "rows_per_wave": rows,
        "waves": waves,
        "total_concurrent_sequences": rows * waves,
        "prompts_per_wave": first_r["prompts_per_wave"],
        "steps": steps,
        "ttft_s": last_r["ttft_s"],
        "tok_s_all": last_r["tok_s_all"],
        "tok_s_second_half": last_r["tok_s_second_half"],
        "tpot_p50_s": last_r["tpot_p50_s"],
        "tpot_p95_s": last_r["tpot_p95_s"],
        "tpot_p99_s": last_r["tpot_p99_s"],
        "itl_p50_s": last_r["itl_p50_s"],
        "itl_p95_s": last_r["itl_p95_s"],
        "itl_p99_s": last_r["itl_p99_s"],
        "stage_times_s": [round(x, 4) for x in st_times],
        "load_imbalance_I_load": round(i_load, 4),
        "cluster_ssd_gb_per_wave": round(sum(rj["ssd_gb_per_wave"] for rj in rank_jsons), 3),
        "mean_slab_hit_rate": round(float(np.mean([rj["slab_hit_rate"] for rj in rank_jsons])), 4),
        "max_peak_gb": round(max(rj["peak_gb"] for rj in rank_jsons), 3),
        "max_compressor_gb": round(max(rj["compressor_gb"] for rj in rank_jsons), 3),
        "cluster_telemetry": aggregate_cluster_hardware_profile(rank_jsons, last_r["tok_s_second_half"]),
        "wall_s": round(time.perf_counter() - t0, 2),
        "per_rank": rank_jsons,
    }
    for k_opt in ("ragged_mode", "swaps_executed", "useful_occupancy_second_half_pct", "useful_tok_s_all", "useful_tok_s_second_half"):
        if k_opt in last_r:
            summary[k_opt] = last_r[k_opt]
    if "swaps_executed" in first_r:
        summary["swaps_executed"] = first_r["swaps_executed"]

    state["runs"][run_key] = summary
    save_state(state)
    print(
        f"<<< DONE [{run_key}]: steady={summary['tok_s_second_half']:.2f} tok/s (all={summary['tok_s_all']:.2f}) | "
        f"stages={summary['stages_spec']} ({summary['stage_times_s']}) I_load={summary['load_imbalance_I_load']:.3f} | "
        f"SSD={summary['cluster_ssd_gb_per_wave']:.2f} GB/wave hit={summary['mean_slab_hit_rate']*100:.1f}%",
        flush=True,
    )
    return summary


def execute_scheme2_pipe(
    state: dict,
    run_key: str,
    hosts: list[str],
    stages: str,
    rows: int,
    waves: int,
    steps: int,
    env_cfg: dict[str, str],
    use_1hop: bool = True,
    port: int = 5625,
    force: bool = False,
) -> dict:
    if not force and run_key in state["runs"]:
        print(f"[skip] {run_key} already recorded ({state['runs'][run_key].get('tok_s_second_half')} tok/s)", flush=True)
        return state["runs"][run_key]

    env_vars = dict(env_cfg)
    env_vars["PIPE_PORT"] = str(port)
    if use_1hop and hosts[0] == "192.168.2.1" and hosts[-1] == "192.168.2.4":
        env_vars["MESH_DIRECT"] = f"{len(hosts) - 1}-0:10.77.30.1"

    hosts_csv = ",".join(hosts)
    print(
        f"\n>>> RUNNING SCHEME2 [{run_key}] hosts={hosts_csv} stages={stages} rows={rows} waves={waves} steps={steps} env={env_vars}",
        flush=True,
    )
    t0 = time.perf_counter()
    procs = []
    for r, h in enumerate(hosts):
        cmd = ["scripts/scheme2_pipe.py", str(r), hosts_csv, stages, str(rows), str(waves), str(steps)]
        procs.append((r, h, run_node_cmd(h, cmd, env_vars)))

    raw_outs = []
    failed = False
    for r, h, p in procs:
        out, _ = p.communicate()
        raw_outs.append((r, h, p.returncode, out))
        if p.returncode != 0:
            failed = True
    if failed:
        msg = "\n".join(f"--- rank {r} ({h}) rc={rc} ---\n{o[-1500:]}" for r, h, rc, o in raw_outs)
        raise RuntimeError(f"{run_key} failed:\n{msg}")

    rank_jsons = [extract_last_json(out) for _, _, _, out in raw_outs]
    first_r, last_r = rank_jsons[0], rank_jsons[-1]
    st_times = [rj["stage_s"] for rj in rank_jsons]
    i_load = float(max(st_times) / max(1e-9, np.mean(st_times)))

    summary = {
        "mode": "scheme2_dsv41_structural_ablation",
        "scheme2_mode": first_r["scheme2_mode"],
        "k_dense": first_r["k_dense"],
        "hosts": hosts,
        "direct_1hop": bool(env_vars.get("MESH_DIRECT")),
        "stages_spec": first_r["stages_spec"],
        "schedule": first_r["schedule"],
        "rows_per_wave": rows,
        "waves": waves,
        "total_concurrent_sequences": rows * waves,
        "prompts_per_wave": first_r["prompts_per_wave"],
        "steps": steps,
        "cache_gb_per_node": first_r["cache_gb"],
        "prefill_s": last_r["prefill_s"],
        "tok_s_all": last_r["tok_s_all"],
        "tok_s_second_half": last_r["tok_s_second_half"],
        "stage_times_s": [round(x, 4) for x in st_times],
        "load_imbalance_I_load": round(i_load, 4),
        "cluster_ssd_gb_per_wave": round(sum(rj["GB_per_stage"] for rj in rank_jsons), 3),
        "mean_slab_hit_rate": round(float(np.mean([rj["slab_hit_rate"] for rj in rank_jsons])), 4),
        "max_peak_gb": round(max(rj["peak_GB"] for rj in rank_jsons), 3),
        "max_compressor_gb": round(max(rj["compressor_GB"] for rj in rank_jsons), 3),
        "cluster_telemetry": aggregate_cluster_hardware_profile(rank_jsons, last_r["tok_s_second_half"]),
        "wall_s": round(time.perf_counter() - t0, 2),
        "per_rank": rank_jsons,
    }
    state["runs"][run_key] = summary
    save_state(state)
    print(
        f"<<< DONE [{run_key}]: steady={summary['tok_s_second_half']:.2f} tok/s (all={summary['tok_s_all']:.2f}) | "
        f"stages={summary['stages_spec']} ({summary['stage_times_s']}) I_load={summary['load_imbalance_I_load']:.3f} | "
        f"SSD={summary['cluster_ssd_gb_per_wave']:.2f} GB/wave hit={summary['mean_slab_hit_rate']*100:.1f}%",
        flush=True,
    )
    return summary


def sync_q30b_stage_shards(slab_src: Path) -> None:
    """Sync full Qwen3-30B-A3B slabs to `.4` (76 GiB free, for 1-Mac baselines), and stage-covering
    layer subsets to `.1` (layers 0..23 -> ~6.3 GiB, keeping >20 GiB free!) and `.2` (layers 10..33)."""
    targets = [
        ("deepinfer@192.168.2.4", list(range(0, 48))),
        ("test-ds-2@192.168.2.1", list(range(0, 24))),
        ("deepinfer@192.168.2.2", list(range(10, 34))),
    ]
    for ssh_t, layer_ids in targets:
        print(f">>> Syncing Qwen3-30B-A3B layers {layer_ids[0]}..{layer_ids[-1]} to {ssh_t} ...", flush=True)
        subprocess.run(
            ["ssh", ssh_t, "mkdir -p ~/models/qwen3-30b-a3b-slab/dense ~/models/qwen3-30b-a3b-slab/experts"],
            check=True,
        )
        # Copy metadata + globals
        meta_files = [
            str(slab_src / f)
            for f in ("config.json", "layout.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
            if (slab_src / f).exists()
        ]
        subprocess.run(["rsync", "-a", *meta_files, f"{ssh_t}:~/models/qwen3-30b-a3b-slab/"], check=True)
        subprocess.run(
            ["rsync", "-a", str(slab_src / "dense" / "globals.safetensors"), f"{ssh_t}:~/models/qwen3-30b-a3b-slab/dense/"],
            check=True,
        )
        dense_files = [str(slab_src / "dense" / f"L{i:02d}.safetensors") for i in layer_ids]
        exp_files = [str(slab_src / "experts" / f"L{i:02d}.bin") for i in layer_ids]
        subprocess.run(["rsync", "-a", *dense_files, f"{ssh_t}:~/models/qwen3-30b-a3b-slab/dense/"], check=True)
        subprocess.run(["rsync", "-a", *exp_files, f"{ssh_t}:~/models/qwen3-30b-a3b-slab/experts/"], check=True)
        # Write exact layout.json matching present expert files when subsetted
        if len(layer_ids) < 48:
            lay_doc = json.loads((slab_src / "layout.json").read_text())
            sub_doc = dict(lay_doc)
            sub_doc["experts"] = {f"L{i:02d}": lay_doc["experts"][f"L{i:02d}"] for i in layer_ids}
            tmp_lay = Path(f"/tmp/layout_q30b_{ssh_t.split('@')[1]}.json")
            tmp_lay.write_text(json.dumps(sub_doc, indent=2))
            subprocess.run(["scp", "-q", str(tmp_lay), f"{ssh_t}:~/models/qwen3-30b-a3b-slab/layout.json"], check=True)
            tmp_lay.unlink()
        subprocess.run(["ssh", ssh_t, "df -h / | tail -1"], check=True)


def run_phase_q14b_idle_nodes(state: dict, force: bool = False) -> None:
    # Load parity result if present
    p14 = Path("/tmp/parity_qwen3_14b.json")
    if p14.exists():
        state["parity"]["Qwen3-14B-4bit"] = json.loads(p14.read_text())
        save_state(state)

    # 1-Mac unified-memory I/O & batch sweep on clean headless M4 (.4)
    execute_single(
        state,
        "q14b_1mac_mmap_b256",
        "192.168.2.4",
        "qwen3-14b-slab",
        ["--rows", "256", "--prompts", "16", "--steps", "10", "--cache-gb", "0.85", "--io-mode", "mmap"],
        force=force,
    )
    execute_single(
        state,
        "q14b_1mac_pagecache_lru_b256",
        "192.168.2.4",
        "qwen3-14b-slab",
        ["--rows", "256", "--prompts", "16", "--steps", "10", "--cache-gb", "0.85", "--io-mode", "fnocache", "--page-cache", "1", "--policy", "lru", "--anchors", "0"],
        force=force,
    )
    execute_single(
        state,
        "q14b_1mac_fnocache_b64",
        "192.168.2.4",
        "qwen3-14b-slab",
        ["--rows", "64", "--prompts", "16", "--steps", "10", "--cache-gb", "0.85", "--io-mode", "fnocache"],
        force=force,
    )
    execute_single(
        state,
        "q14b_1mac_fnocache_b256",
        "192.168.2.4",
        "qwen3-14b-slab",
        ["--rows", "256", "--prompts", "16", "--steps", "10", "--cache-gb", "0.85", "--io-mode", "fnocache"],
        force=force,
    )
    execute_single(
        state,
        "q14b_1mac_fnocache_b512",
        "192.168.2.4",
        "qwen3-14b-slab",
        ["--rows", "512", "--prompts", "16", "--steps", "10", "--cache-gb", "0.85", "--io-mode", "fnocache"],
        force=force,
    )

    # 2-Mac ([.1, .4]) and 3-Mac ([.1, .2, .4]) scaling on zero-contention nodes
    execute_qwen_pipe(
        state,
        "q14b_2mac_matched_b256",
        ["192.168.2.1", "192.168.2.4"],
        "qwen3-14b-slab",
        "0-19,20-39",
        rows=128,
        waves=2,
        steps=12,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--distinct-waves", "1"],
        port=5640,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q14b_2mac_weak_b512",
        ["192.168.2.1", "192.168.2.4"],
        "qwen3-14b-slab",
        "0-19,20-39",
        rows=256,
        waves=2,
        steps=12,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--distinct-waves", "1"],
        port=5642,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q14b_3mac_weak_b768",
        ["192.168.2.1", "192.168.2.2", "192.168.2.4"],
        "qwen3-14b-slab",
        "0-13,14-25,26-39",
        rows=256,
        waves=3,
        steps=12,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--distinct-waves", "1"],
        port=5644,
        force=force,
    )


def run_phase_q14b_4mac(state: dict, force: bool = False) -> None:
    hosts4 = ["192.168.2.1", "192.168.2.2", "192.168.2.3", "192.168.2.4"]

    # Matched B_total = 256 (4 waves x 64 rows) strong scaling point
    execute_qwen_pipe(
        state,
        "q14b_4mac_matched_b256",
        hosts4,
        "qwen3-14b-slab",
        "auto:warm",
        rows=64,
        waves=4,
        steps=12,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--distinct-waves", "1"],
        port=5648,
        force=force,
    )
    # W=1 Exo/Prima.cpp-style synchronous ring baseline (B_total = 256, equal split, page-cache LRU)
    execute_qwen_pipe(
        state,
        "q14b_4mac_w1_ring_eq_b256",
        hosts4,
        "qwen3-14b-slab",
        "0-9,10-19,20-29,30-39",
        rows=256,
        waves=1,
        steps=12,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--policy", "lru", "--page-cache", "1", "--anchors", "0"],
        use_1hop=False,
        port=5652,
        force=force,
    )
    # FlexGen weight-major 4-wave sweep baseline (B_total = 1024 = 4 x 256, equal split)
    execute_qwen_pipe(
        state,
        "q14b_4mac_flexgen_eq_b1024",
        hosts4,
        "qwen3-14b-slab",
        "0-9,10-19,20-29,30-39",
        rows=256,
        waves=4,
        steps=12,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--schedule", "flexgen", "--distinct-waves", "1"],
        use_1hop=False,
        port=5656,
        force=force,
    )
    # W=4 wave pipeline with static equal split (10,10,10,10 -> M3 Rank 1 straggler!)
    execute_qwen_pipe(
        state,
        "q14b_4mac_w4_eq_b1024",
        hosts4,
        "qwen3-14b-slab",
        "0-9,10-19,20-29,30-39",
        rows=256,
        waves=4,
        steps=12,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--distinct-waves", "1"],
        use_1hop=False,
        port=5660,
        force=force,
    )
    # Our Full Dense Engine: W=4 Zero-Copy F_NOCACHE Double-Buffered Wave Pipeline + Thermal-Storage DP + 1-Hop Ring
    execute_qwen_pipe(
        state,
        "q14b_4mac_w4_dp_full_b1024",
        hosts4,
        "qwen3-14b-slab",
        "auto:warm",
        rows=256,
        waves=4,
        steps=12,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--distinct-waves", "1"],
        use_1hop=True,
        port=5664,
        force=force,
    )
    # Ragged variable-length serving ablation on Standard GQA (Padded-to-Max Static vs Zero-Padding Ragged + 24B EOS Hot-Swap)
    execute_qwen_pipe(
        state,
        "q14b_4mac_varlen_padded_b512",
        hosts4,
        "qwen3-14b-slab",
        "auto:warm",
        rows=128,
        waves=4,
        steps=16,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--padded-max", "1"],
        use_1hop=True,
        port=5668,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q14b_4mac_varlen_ragged_cont_eos_b512",
        hosts4,
        "qwen3-14b-slab",
        "auto:warm",
        rows=128,
        waves=4,
        steps=16,
        extra_args=["--prompts", "16", "--cache-gb", "0.85", "--ragged", "1", "--continuous-eos", "1"],
        use_1hop=True,
        port=5672,
        force=force,
    )


def run_phase_q30b_all(state: dict, force: bool = False) -> None:
    p30 = Path("/tmp/parity_qwen3_30b_a3b.json")
    if p30.exists():
        state["parity"]["Qwen3-30B-A3B-4bit"] = json.loads(p30.read_text())
        save_state(state)

    hosts4 = ["192.168.2.1", "192.168.2.2", "192.168.2.3", "192.168.2.4"]

    # 1-Mac I/O & scaling baselines on clean M4 (.4), 1.20 GiB slab (7.9% of 15.19 GiB experts)
    execute_single(
        state,
        "q30b_1mac_mmap_b256",
        "192.168.2.4",
        "qwen3-30b-a3b-slab",
        ["--rows", "256", "--prompts", "16", "--steps", "12", "--cache-gb", "1.20", "--io-mode", "mmap"],
        force=force,
    )
    execute_single(
        state,
        "q30b_1mac_fnocache_b64",
        "192.168.2.4",
        "qwen3-30b-a3b-slab",
        ["--rows", "64", "--prompts", "16", "--steps", "12", "--cache-gb", "1.20", "--io-mode", "fnocache"],
        force=force,
    )
    execute_single(
        state,
        "q30b_1mac_fnocache_b256",
        "192.168.2.4",
        "qwen3-30b-a3b-slab",
        ["--rows", "256", "--prompts", "16", "--steps", "12", "--cache-gb", "1.20", "--io-mode", "fnocache"],
        force=force,
    )

    # 2-Mac ([.1, .4]) & 3-Mac ([.1, .2, .4]) scaling (0.60 GiB/node slab)
    execute_qwen_pipe(
        state,
        "q30b_2mac_matched_b256",
        ["192.168.2.1", "192.168.2.4"],
        "qwen3-30b-a3b-slab",
        "0-23,24-47",
        rows=128,
        waves=2,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--affinity", "1"],
        port=5676,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q30b_2mac_weak_b512",
        ["192.168.2.1", "192.168.2.4"],
        "qwen3-30b-a3b-slab",
        "0-23,24-47",
        rows=256,
        waves=2,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--affinity", "1"],
        port=5678,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q30b_3mac_weak_b768",
        ["192.168.2.1", "192.168.2.2", "192.168.2.4"],
        "qwen3-30b-a3b-slab",
        "0-16,17-31,32-47",
        rows=256,
        waves=3,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--affinity", "1"],
        port=5680,
        force=force,
    )

    # 4-Mac matched B_total = 256 (4 waves x 64 rows) strong scaling point
    execute_qwen_pipe(
        state,
        "q30b_4mac_matched_b256",
        hosts4,
        "qwen3-30b-a3b-slab",
        "auto:warm",
        rows=64,
        waves=4,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--affinity", "1"],
        port=5684,
        force=force,
    )

    # 4-Mac Paradigm & Proposition 1 Ablation Ladder (rows=256, 64 distinct prompts, 0.60 GiB/node = 242 slots vs 1536 stage experts)
    execute_qwen_pipe(
        state,
        "q30b_4mac_w1_ring_lru_eq",
        hosts4,
        "qwen3-30b-a3b-slab",
        "0-11,12-23,24-35,36-47",
        rows=256,
        waves=1,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--policy", "lru", "--page-cache", "1", "--anchors", "0"],
        use_1hop=False,
        port=5688,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q30b_4mac_flexgen_eq",
        hosts4,
        "qwen3-30b-a3b-slab",
        "0-11,12-23,24-35,36-47",
        rows=256,
        waves=4,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--schedule", "flexgen", "--distinct-waves", "1"],
        use_1hop=False,
        port=5692,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q30b_4mac_w4_lru_fifo_eq",
        hosts4,
        "qwen3-30b-a3b-slab",
        "0-11,12-23,24-35,36-47",
        rows=256,
        waves=4,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--policy", "lru", "--anchors", "0", "--distinct-waves", "1"],
        use_1hop=False,
        port=5696,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q30b_4mac_w4_anchors_aff_eq",
        hosts4,
        "qwen3-30b-a3b-slab",
        "0-11,12-23,24-35,36-47",
        rows=256,
        waves=4,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--policy", "cycle", "--anchors", "1", "--affinity", "1"],
        use_1hop=False,
        port=5700,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q30b_4mac_w4_full_dp",
        hosts4,
        "qwen3-30b-a3b-slab",
        "auto:warm",
        rows=256,
        waves=4,
        steps=14,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--policy", "cycle", "--anchors", "1", "--affinity", "1"],
        use_1hop=True,
        port=5704,
        force=force,
    )
    # Ragged variable-length serving ablation on 30.5B Standard GQA MoE
    execute_qwen_pipe(
        state,
        "q30b_4mac_varlen_padded_b512",
        hosts4,
        "qwen3-30b-a3b-slab",
        "auto:warm",
        rows=128,
        waves=4,
        steps=16,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--affinity", "1", "--padded-max", "1"],
        use_1hop=True,
        port=5708,
        force=force,
    )
    execute_qwen_pipe(
        state,
        "q30b_4mac_varlen_ragged_cont_eos_b512",
        hosts4,
        "qwen3-30b-a3b-slab",
        "auto:warm",
        rows=128,
        waves=4,
        steps=16,
        extra_args=["--prompts", "16", "--cache-gb", "0.60", "--affinity", "1", "--ragged", "1", "--continuous-eos", "1"],
        use_1hop=True,
        port=5712,
        force=force,
    )


def run_phase_scheme2(state: dict, force: bool = False) -> None:
    hosts4 = ["192.168.2.1", "192.168.2.2", "192.168.2.3", "192.168.2.4"]

    # Scheme 2A: Non-YOCO 40-Layer Independent-KV 700B-Scale MoE (rows=256, 4 waves = 1024 sequences, 64 prompts)
    execute_scheme2_pipe(
        state,
        "s2_nonyoco_w1_lru_eq",
        hosts4,
        "0-9,10-19,20-29,30-39",
        rows=256,
        waves=1,
        steps=12,
        env_cfg={
            "SCHEME2_MODE": "non_yoco_moe",
            "PROMPTS": "16",
            "CACHE_GB": "4.0",
            "DEEPINFER_CACHE_POLICY": "lru",
            "STORE_LOOP_CUT": "0",
            "BT_CROSSWAVE_ANCHORS": "0",
        },
        use_1hop=False,
        port=5720,
        force=force,
    )
    execute_scheme2_pipe(
        state,
        "s2_nonyoco_w4_lru_fifo_eq",
        hosts4,
        "0-9,10-19,20-29,30-39",
        rows=256,
        waves=4,
        steps=12,
        env_cfg={
            "SCHEME2_MODE": "non_yoco_moe",
            "PROMPTS": "16",
            "CACHE_GB": "4.0",
            "PIPE_DISTINCT_WAVES": "1",
            "DEEPINFER_CACHE_POLICY": "lru",
            "STORE_LOOP_CUT": "0",
            "BT_CROSSWAVE_ANCHORS": "0",
        },
        use_1hop=False,
        port=5724,
        force=force,
    )
    execute_scheme2_pipe(
        state,
        "s2_nonyoco_w4_uncal_dp",
        hosts4,
        "auto:warm",
        rows=256,
        waves=4,
        steps=12,
        env_cfg={
            "SCHEME2_MODE": "non_yoco_moe",
            "PROMPTS": "16",
            "CACHE_GB": "4.0",
            "PIPE_AFFINITY": "1",
            "DEEPINFER_CACHE_POLICY": "cycle",
            "STORE_LOOP_CUT": "1",
            "BT_CROSSWAVE_ANCHORS": "1",
        },
        use_1hop=True,
        port=5726,
        force=force,
    )
    execute_scheme2_pipe(
        state,
        "s2_nonyoco_w4_full_dp",
        hosts4,
        "auto:warm",
        rows=256,
        waves=4,
        steps=12,
        env_cfg={
            "SCHEME2_MODE": "non_yoco_moe",
            "SCHEME2_CAL_SSD": "1",
            "PROMPTS": "16",
            "CACHE_GB": "4.0",
            "PIPE_AFFINITY": "1",
            "DEEPINFER_CACHE_POLICY": "cycle",
            "STORE_LOOP_CUT": "1",
            "BT_CROSSWAVE_ANCHORS": "1",
        },
        use_1hop=True,
        port=5728,
        force=force,
    )

    # Scheme 2B: 405B-Scale Deterministic 9.48 GB/step Out-of-Core Dense FFN Streaming (K_DENSE=16, CACHE_GB=1.5/node)
    execute_scheme2_pipe(
        state,
        "s2_dense405b_w1_ring_eq",
        hosts4,
        "0-9,10-19,20-29,30-39",
        rows=256,
        waves=1,
        steps=10,
        env_cfg={
            "SCHEME2_MODE": "large_dense_ffn",
            "SCHEME2_K_DENSE": "16",
            "PROMPTS": "16",
            "CACHE_GB": "1.5",
            "DEEPINFER_CACHE_POLICY": "lru",
            "STORE_LOOP_CUT": "0",
        },
        use_1hop=False,
        port=5732,
        force=force,
    )
    execute_scheme2_pipe(
        state,
        "s2_dense405b_flexgen_eq",
        hosts4,
        "0-9,10-19,20-29,30-39",
        rows=256,
        waves=4,
        steps=10,
        env_cfg={
            "SCHEME2_MODE": "large_dense_ffn",
            "SCHEME2_K_DENSE": "16",
            "PROMPTS": "16",
            "CACHE_GB": "1.5",
            "PIPE_SCHEDULE": "flexgen",
            "PIPE_DISTINCT_WAVES": "1",
        },
        use_1hop=False,
        port=5736,
        force=force,
    )
    execute_scheme2_pipe(
        state,
        "s2_dense405b_w4_full_dp",
        hosts4,
        "auto:warm",
        rows=256,
        waves=4,
        steps=10,
        env_cfg={
            "SCHEME2_MODE": "large_dense_ffn",
            "SCHEME2_K_DENSE": "16",
            "PROMPTS": "16",
            "CACHE_GB": "1.5",
            "PIPE_DISTINCT_WAVES": "1",
            "DEEPINFER_CACHE_POLICY": "cycle",
            "STORE_LOOP_CUT": "1",
        },
        use_1hop=True,
        port=5740,
        force=force,
    )


def finalize_log(state: dict) -> None:
    runs = state["runs"]
    parity = state["parity"]

    # Build derived cross-model generality comparison table
    summary_doc = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_testbed": {
            "nodes": [
                {"rank": 0, "ip": "192.168.2.1", "chip": "Apple M4 (fanless MacBook Air)", "ram_gb": 24},
                {"rank": 1, "ip": "192.168.2.2", "chip": "Apple M3 (fanless MacBook Air)", "ram_gb": 24},
                {"rank": 2, "ip": "192.168.2.3", "chip": "Apple M4 (fanless MacBook Air, 1 TB)", "ram_gb": 24},
                {"rank": 3, "ip": "192.168.2.4", "chip": "Apple M4 (fanless MacBook Air)", "ram_gb": 24},
            ],
            "interconnect": "Thunderbolt 4 IP-over-TB chain (192.168.2.0/24) + dedicated 4th cable 1-hop ring closure (10.77.30.0/30)",
        },
        "models_evaluated": {
            "DeepSeek-V4.1-Flash": {
                "params_total": "748.5B",
                "attention": "MLA + YOCO (4 KV sources) + DSA Lightning Indexer",
                "ffn": "384 routed experts Top-6 + 1 shared expert + Engram",
                "disk_gib": 338.0,
            },
            "Qwen3-30B-A3B-4bit": {
                "repo": "mlx-community/Qwen3-30B-A3B-4bit",
                "params_total": "30.5B (3.3B active)",
                "attention": "Standard GQA (32 Q / 4 KV heads, head_dim=128, QK-Norm, RoPE 1e6, ZERO MLA/YOCO/DSA)",
                "ffn": "128 routed experts Softmax Top-8 (dim=2048, moe_inter=768, ZERO shared expert)",
                "layers": 48,
                "disk_gib": 16.00,
                "routed_experts_gib": 15.19,
            },
            "Qwen3-14B-4bit": {
                "repo": "mlx-community/Qwen3-14B-4bit",
                "params_total": "14.8B (100% active Dense)",
                "attention": "Standard GQA (40 Q / 8 KV heads, head_dim=128, QK-Norm, RoPE 1e6, ZERO MLA/YOCO/DSA)",
                "ffn": "100% Dense SwiGLU FFN (dim=5120, inter=17408, (E, k) = (1, 1) special case, ZERO MoE)",
                "layers": 40,
                "disk_gib": 7.74,
                "dense_ffn_slabs_gib": 5.60,
            },
        },
        "exact_parity_audits": parity,
        "derived_highlights": {},
        "runs": runs,
    }

    dh = summary_doc["derived_highlights"]
    if "q14b_1mac_fnocache_b256" in runs and "q14b_1mac_mmap_b256" in runs:
        dh["q14b_fnocache_vs_mmap_1mac_x"] = round(
            runs["q14b_1mac_fnocache_b256"]["tok_s_second_half"] / runs["q14b_1mac_mmap_b256"]["tok_s_second_half"], 3
        )
    if "q14b_4mac_matched_b256" in runs and "q14b_1mac_fnocache_b256" in runs:
        s4 = runs["q14b_4mac_matched_b256"]["tok_s_second_half"] / runs["q14b_1mac_fnocache_b256"]["tok_s_second_half"]
        dh["q14b_4mac_strong_scaling_b256_x"] = round(s4, 3)
        dh["q14b_4mac_strong_efficiency_b256_pct"] = round(s4 / 4.0 * 100.0, 2)
    if "q14b_4mac_w4_dp_full_b1024" in runs and "q14b_1mac_fnocache_b512" in runs:
        dh["q14b_4mac_b1024_vs_1mac_ceiling_x"] = round(
            runs["q14b_4mac_w4_dp_full_b1024"]["tok_s_second_half"] / runs["q14b_1mac_fnocache_b512"]["tok_s_second_half"], 3
        )
    if "q14b_4mac_w4_dp_full_b1024" in runs and "q14b_4mac_w1_ring_eq_b256" in runs:
        dh["q14b_full_vs_w1_ring_x"] = round(
            runs["q14b_4mac_w4_dp_full_b1024"]["tok_s_second_half"] / runs["q14b_4mac_w1_ring_eq_b256"]["tok_s_second_half"], 3
        )
    if "q14b_4mac_varlen_ragged_cont_eos_b512" in runs and "q14b_4mac_varlen_padded_b512" in runs:
        dh["q14b_ragged_ttft_speedup_x"] = round(
            runs["q14b_4mac_varlen_padded_b512"]["ttft_s"] / runs["q14b_4mac_varlen_ragged_cont_eos_b512"]["ttft_s"], 3
        )
        dh["q14b_ragged_useful_goodput_speedup_x"] = round(
            runs["q14b_4mac_varlen_ragged_cont_eos_b512"]["useful_tok_s_second_half"]
            / runs["q14b_4mac_varlen_padded_b512"]["useful_tok_s_second_half"],
            3,
        )

    if "q30b_1mac_fnocache_b256" in runs and "q30b_1mac_mmap_b256" in runs:
        dh["q30b_fnocache_vs_mmap_1mac_x"] = round(
            runs["q30b_1mac_fnocache_b256"]["tok_s_second_half"] / runs["q30b_1mac_mmap_b256"]["tok_s_second_half"], 3
        )
    if "q30b_4mac_matched_b256" in runs and "q30b_1mac_fnocache_b256" in runs:
        s4m = runs["q30b_4mac_matched_b256"]["tok_s_second_half"] / runs["q30b_1mac_fnocache_b256"]["tok_s_second_half"]
        dh["q30b_4mac_strong_scaling_b256_x"] = round(s4m, 3)
        dh["q30b_4mac_strong_efficiency_b256_pct"] = round(s4m / 4.0 * 100.0, 2)
    if "q30b_4mac_w4_full_dp" in runs and "q30b_4mac_w1_ring_lru_eq" in runs:
        dh["q30b_full_vs_w1_ring_x"] = round(
            runs["q30b_4mac_w4_full_dp"]["tok_s_second_half"] / runs["q30b_4mac_w1_ring_lru_eq"]["tok_s_second_half"], 3
        )
    if "q30b_4mac_w4_full_dp" in runs and "q30b_4mac_w4_lru_fifo_eq" in runs:
        dh["q30b_full_vs_w4_unanchored_lru_x"] = round(
            runs["q30b_4mac_w4_full_dp"]["tok_s_second_half"] / runs["q30b_4mac_w4_lru_fifo_eq"]["tok_s_second_half"], 3
        )
        dh["q30b_ssd_reduction_vs_w4_lru_pct"] = round(
            (1.0 - runs["q30b_4mac_w4_full_dp"]["cluster_ssd_gb_per_wave"] / runs["q30b_4mac_w4_lru_fifo_eq"]["cluster_ssd_gb_per_wave"])
            * 100.0,
            2,
        )
    if "q30b_4mac_varlen_ragged_cont_eos_b512" in runs and "q30b_4mac_varlen_padded_b512" in runs:
        dh["q30b_ragged_ttft_speedup_x"] = round(
            runs["q30b_4mac_varlen_padded_b512"]["ttft_s"] / runs["q30b_4mac_varlen_ragged_cont_eos_b512"]["ttft_s"], 3
        )
        dh["q30b_ragged_useful_goodput_speedup_x"] = round(
            runs["q30b_4mac_varlen_ragged_cont_eos_b512"]["useful_tok_s_second_half"]
            / runs["q30b_4mac_varlen_padded_b512"]["useful_tok_s_second_half"],
            3,
        )

    if "s2_nonyoco_w4_full_dp" in runs and "s2_nonyoco_w1_lru_eq" in runs:
        dh["s2_nonyoco_full_vs_w1_ring_x"] = round(
            runs["s2_nonyoco_w4_full_dp"]["tok_s_second_half"] / runs["s2_nonyoco_w1_lru_eq"]["tok_s_second_half"], 3
        )
        dh["s2_nonyoco_full_vs_w4_lru_x"] = round(
            runs["s2_nonyoco_w4_full_dp"]["tok_s_second_half"] / runs["s2_nonyoco_w4_lru_fifo_eq"]["tok_s_second_half"], 3
        )
    if "s2_dense405b_w4_full_dp" in runs and "s2_dense405b_w1_ring_eq" in runs:
        dh["s2_dense405b_full_vs_w1_ring_x"] = round(
            runs["s2_dense405b_w4_full_dp"]["tok_s_second_half"] / runs["s2_dense405b_w1_ring_eq"]["tok_s_second_half"], 3
        )
        dh["s2_dense405b_full_vs_flexgen_x"] = round(
            runs["s2_dense405b_w4_full_dp"]["tok_s_second_half"] / runs["s2_dense405b_flexgen_eq"]["tok_s_second_half"], 3
        )

    OUT_LOG.write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False))
    print(f"\n=== WROTE {OUT_LOG} ({len(runs)} hardware runs, highlights={json.dumps(dh)}) ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        choices=["q14b_idle_nodes", "q14b_4mac", "sync_q30b", "q30b_all", "scheme2", "finalize"],
        required=True,
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    state = load_state()
    if args.phase == "q14b_idle_nodes":
        run_phase_q14b_idle_nodes(state, force=args.force)
    elif args.phase == "q14b_4mac":
        run_phase_q14b_4mac(state, force=args.force)
    elif args.phase == "sync_q30b":
        sync_q30b_stage_shards(Path("/Users/harvey/models/qwen3-30b-a3b-slab"))
    elif args.phase == "q30b_all":
        run_phase_q30b_all(state, force=args.force)
    elif args.phase == "scheme2":
        run_phase_scheme2(state, force=args.force)
    elif args.phase == "finalize":
        finalize_log(state)


if __name__ == "__main__":
    main()
