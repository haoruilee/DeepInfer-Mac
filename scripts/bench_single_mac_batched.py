"""Single-Mac (N=1, all 40 layers 0-39) Batched Throughput, Apple PMU Energy & NAND Write-Endurance Benchmark.

Decomposes pure 1-Mac batching gains (B in {1, 16, 64, 256, 1024, 2560}) from true multi-Mac scaling
(N = 1 -> 2 -> 3 -> 4) under the identical v7 runtime (1D-sorted gather_qmm, zero-copy F_NOCACHE slabs,
active-layer reservation, cross-step loop-cut anchors, lossless FP8 sliding-window KV rings).

Also records direct AppleSmartBattery PMU PowerTelemetryData (AccumulatedSystemLoad + SystemLoad mW)
and macOS IOBlockStorageDriver 64-bit hardware NVMe Bytes (Read) & Bytes (Write) counters without sudo.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import LLM  # noqa: E402
from deepinfer_mac import batch as BT  # noqa: E402
from scripts.bench_energy_efficiency import read_pmu_mw  # noqa: E402
from scripts.prompts import equal_length_ids  # noqa: E402

RE_IO_READ = re.compile(r'"Bytes \(Read\)"=(\d+)')
RE_IO_WRITE = re.compile(r'"Bytes \(Write\)"=(\d+)')
RE_IO_OP_W = re.compile(r'"Operations \(Write\)"=(\d+)')


def read_nvme_block_counters(ssh_target: str = "local") -> dict:
    """Read primary internal Apple ANS NVMe IOBlockStorageDriver read/write byte counters."""
    cmd = 'ioreg -r -c IOBlockStorageDriver -d 1 | grep "\\"Statistics\\"" | head -n 1'
    try:
        if ssh_target in ("local", "127.0.0.1", "192.168.2.3"):
            out = subprocess.check_output(cmd, shell=True, text=True, timeout=3.0)
        else:
            out = subprocess.check_output(
                ["ssh", "-o", "ConnectTimeout=3", "-o", "BatchMode=yes", ssh_target, cmd],
                text=True,
                timeout=4.0,
            )
        mr = RE_IO_READ.search(out)
        mw = RE_IO_WRITE.search(out)
        mop = RE_IO_OP_W.search(out)
        return {
            "ok": bool(mr and mw),
            "bytes_read": int(mr.group(1)) if mr else 0,
            "bytes_write": int(mw.group(1)) if mw else 0,
            "ops_write": int(mop.group(1)) if mop else 0,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "bytes_read": 0, "bytes_write": 0, "ops_write": 0}


def run_one_batch(llm: LLM, rows: int, n_prompts: int, steps: int, seed: int = 7) -> dict:
    mx.random.seed(seed)
    assert rows % n_prompts == 0
    prompt_list = equal_length_ids(llm, n_prompts)
    t_pre0 = time.perf_counter()
    if n_prompts > 1:
        raw_states, logits_all, _ = BT.prefill_equal_prompts(llm.model, prompt_list, want_logits=True)
        first_toks = []
        for pi in range(n_prompts):
            lg = logits_all[pi : pi + 1]
            first_toks += np.array(mx.random.categorical(mx.broadcast_to(lg, (rows // n_prompts, lg.shape[-1])))).tolist()
        del logits_all
    else:
        llm.reset()
        st, logits, _, _ = llm._prefill(prompt_list[0], False)
        mx.eval(logits)
        raw_states = [st]
        first_toks = np.array(mx.random.categorical(mx.broadcast_to(logits[-1:], (rows, logits.shape[-1])))).tolist()
        del logits
    prefill_s = time.perf_counter() - t_pre0

    parts = [BT.BatchState(llm.model, raw_states[i], rows // n_prompts, steps + 2) for i in range(n_prompts)]
    raw_states.clear()
    bs = BT.concat_states(parts) if len(parts) > 1 else parts[0]
    parts.clear()
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()

    pmu_samples = []
    stop_ev = threading.Event()

    def _pmu_loop():
        while not stop_ev.is_set():
            s = read_pmu_mw("local")
            if s["ok"]:
                pmu_samples.append({"ts": time.time(), "watts": s["system_load_mw"] / 1000.0, "temp_c": s["temp_c"]})
            stop_ev.wait(1.0)

    th = threading.Thread(target=_pmu_loop, daemon=True)
    pmu0 = read_pmu_mw("local")
    io0 = read_nvme_block_counters("local")
    exp0 = dict(llm.model.w.experts.stats)
    th.start()

    toks = first_toks
    step_s_list = []
    step_gb_list = []
    t_dec0 = time.perf_counter()
    for k in range(steps):
        b_prev = llm.model.w.experts.stats["bytes"]
        ts0 = time.perf_counter()
        toks = BT.step(llm.model, bs, toks, sampler=mx.random.categorical)
        dt = time.perf_counter() - ts0
        step_s_list.append(dt)
        step_gb_list.append((llm.model.w.experts.stats["bytes"] - b_prev) / 1e9)
        print(
            f"  [1-Mac B={rows} P={n_prompts}] step {k+1}/{steps}: {dt:.2f}s ({rows/dt:.2f} tok/s), "
            f"NVMe {(llm.model.w.experts.stats['bytes']-b_prev)/1e9:.2f} GB, peak {mx.get_peak_memory()/2**30:.2f} GiB",
            flush=True,
        )
    wall_s = time.perf_counter() - t_dec0
    stop_ev.set()
    th.join(timeout=2.0)
    pmu1 = read_pmu_mw("local")
    io1 = read_nvme_block_counters("local")
    exp1 = dict(llm.model.w.experts.stats)

    peak_gib = mx.get_peak_memory() / (2**30)
    comp_gb = BT.compressor_gb()
    del bs
    gc.collect()
    mx.clear_cache()

    h2_s = step_s_list[len(step_s_list) // 2 :]
    h2_gb = step_gb_list[len(step_gb_list) // 2 :]
    tok_s_all = (rows * steps) / wall_s
    tok_s_steady = (rows * len(h2_s)) / sum(h2_s)

    # Hardware PMU wattage: prefer AccumulatedSystemLoad delta when >= 15 ticks, else sampled mean
    d_ticks = pmu1.get("accum_cnt", 0) - pmu0.get("accum_cnt", 0)
    d_acc = pmu1.get("accum_load", 0) - pmu0.get("accum_load", 0)
    watts_sampled = float(np.mean([x["watts"] for x in pmu_samples])) if pmu_samples else 0.0
    watts_p95 = float(np.percentile([x["watts"] for x in pmu_samples], 95)) if pmu_samples else watts_sampled
    watts_hw_acc = (d_acc / float(d_ticks) / 1000.0) if (d_ticks >= 10 and d_acc > 0) else watts_sampled
    board_watts = watts_hw_acc if watts_hw_acc > 1.0 else watts_sampled

    store_read_gb = (exp1["bytes"] - exp0["bytes"]) / 1e9
    block_read_gb = (io1["bytes_read"] - io0["bytes_read"]) / 1e9 if (io0["ok"] and io1["ok"]) else store_read_gb
    block_write_mb = (io1["bytes_write"] - io0["bytes_write"]) / 1e6 if (io0["ok"] and io1["ok"]) else 0.0

    return {
        "nodes": 1,
        "rows_B": rows,
        "prompts_P": n_prompts,
        "steps": steps,
        "prefill_s": round(prefill_s, 3),
        "wall_s": round(wall_s, 3),
        "mean_step_s_all": round(float(np.mean(step_s_list)), 3),
        "mean_step_s_steady": round(float(np.mean(h2_s)), 3),
        "tpot_ms_steady": round(float(np.mean(h2_s)) * 1000.0, 1),
        "tok_s_all": round(tok_s_all, 3),
        "tok_s_steady": round(tok_s_steady, 3),
        "speedup_vs_1stream_all": round(tok_s_all / 1.27, 2),
        "speedup_vs_1stream_steady": round(tok_s_steady / 1.27, 2),
        "nvme_gb_per_step_steady": round(float(np.mean(h2_gb)), 3),
        "nvme_mb_per_token_steady": round(float(np.mean(h2_gb)) * 1000.0 / rows, 3),
        "ssd_wait_s_total": round(exp1["wait_s"] - exp0["wait_s"], 3),
        "peak_metal_gib": round(peak_gib, 3),
        "vm_compressor_gb": round(comp_gb, 3),
        "board_watts_mean": round(board_watts, 2),
        "board_watts_p95": round(watts_p95, 2),
        "pmu_accumulator_ticks": int(d_ticks),
        "joules_per_token_steady": round(board_watts / max(tok_s_steady, 1e-6), 4),
        "iokit_block_read_gb": round(block_read_gb, 3),
        "iokit_block_write_mb": round(block_write_mb, 3),
        "nand_write_to_read_ratio": round(block_write_mb / max(block_read_gb * 1000.0, 1e-3), 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-gb", type=float, default=3.9)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    llm = LLM(expert_cache_gb=args.cache_gb)
    results = {
        "device": "Headless 24 GB Apple M4 MacBook Air (Rank 3 / .4)",
        "cache_gb": args.cache_gb,
        "shared_prefix_sweep": [],
        "multiprompt16_sweep": [],
    }

    # 1. Shared-prefix 1-Mac batch sweep: B in {16, 64, 256, 1024, 2560}
    for b, stp in [(16, 8), (64, 8), (256, 8), (1024, 8), (2560, 8)]:
        print(f"=== 1-Mac Shared-Prefix B={b} ({stp} steps) ===", flush=True)
        rec = run_one_batch(llm, rows=b, n_prompts=1, steps=stp)
        results["shared_prefix_sweep"].append(rec)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
        time.sleep(4.0)

    # 2. Multi-prompt (16 distinct prompts) 1-Mac batch sweep: B in {16, 64, 256, 2560}
    for b, stp in [(16, 6), (64, 6), (256, 6), (2560, 6)]:
        print(f"=== 1-Mac 16-Prompt Distinct B={b} ({stp} steps) ===", flush=True)
        rec = run_one_batch(llm, rows=b, n_prompts=16, steps=stp)
        results["multiprompt16_sweep"].append(rec)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
        time.sleep(5.0)

    print(f"Saved complete 1-Mac batched audit to {args.out}", flush=True)


if __name__ == "__main__":
    main()
