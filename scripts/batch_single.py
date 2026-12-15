"""One Mac, all layers: batched decode of intact prompts. The single-node arm of the deployment
matrix and one replica of the data-parallel arm (each Mac runs this on its own PROMPT_OFFSET).

Usage: batch_single.py ROWS STEPS
  env PROMPTS=ROWS (distinct requests; each decodes ROWS / PROMPTS sibling samples),
  PROMPT_FILE=x.jsonl (records PROMPT_OFFSET.. of experiments/datasets.py output; without it the
  built-in variable-length prompts), PROMPT_MAX_TOKENS=0, PIPE_TEMP=1.0 (0 = greedy), PIPE_SEED=7,
  CACHE_GB=4, PIPE_PREFILL_CHUNK=0 (prompts per prefill sweep, 0 = all), PIPE_TOKEN_DUMP=path,
  PIPE_ROUTE_TRACE=path, BATCH_TELEMETRY=1 (PMU board power and IOKit NVMe byte counters),
  BATCH_ALLOC_STEPS=0 (size the KV state for this many steps when larger than STEPS: the decode-time
  memory of a long run, measured in a short one, since the state is allocated up front)
Prints one JSON line. Dumps use batch_pipe.py's format with one wave: path.r0.npz holds
first [1, ROWS] and tokens [1, STEPS, ROWS].
"""

from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import LLM  # noqa: E402
from deepinfer_mac import batch as BT  # noqa: E402
from scripts.prompts import file_prompt_ids, variable_length_ids  # noqa: E402

ROWS, STEPS = int(sys.argv[1]), int(sys.argv[2])
NP = int(os.environ.get("PROMPTS", str(ROWS)))
PROMPT_FILE = os.environ.get("PROMPT_FILE", "").strip()
PROMPT_OFFSET = int(os.environ.get("PROMPT_OFFSET", "0"))
PROMPT_MAX_TOKENS = int(os.environ.get("PROMPT_MAX_TOKENS", "0"))
TEMP = float(os.environ.get("PIPE_TEMP", "1.0"))
SEED = int(os.environ.get("PIPE_SEED", "7"))
CACHE_GB = float(os.environ.get("CACHE_GB", "4"))
PREFILL_CHUNK = int(os.environ.get("PIPE_PREFILL_CHUNK", "0"))
TOKEN_DUMP = os.environ.get("PIPE_TOKEN_DUMP", "").strip()
ROUTE_TRACE = os.environ.get("PIPE_ROUTE_TRACE", "").strip()
TELEMETRY = os.environ.get("BATCH_TELEMETRY", "1") == "1"
ALLOC_STEPS = int(os.environ.get("BATCH_ALLOC_STEPS", "0"))
assert ROWS % NP == 0, "ROWS must be a multiple of PROMPTS"
SIB = ROWS // NP


def SAMPLE(logits):
    if TEMP <= 0.0:
        return mx.argmax(logits, axis=-1)
    return mx.random.categorical(logits if TEMP == 1.0 else logits * (1.0 / TEMP))


trace = None
if ROUTE_TRACE:
    from scripts.routing_trace import RoutingTrace

    trace = RoutingTrace(max_rows=int(os.environ.get("ROUTE_TRACE_MAX_ROWS", "1024"))).install()

t_boot = time.perf_counter()
llm = LLM(expert_cache_gb=CACHE_GB)
print(f"LLM loaded in {time.perf_counter() - t_boot:.1f}s", flush=True)
mx.random.seed(SEED)
store = llm.model.w.experts

records: list[dict] = []
if PROMPT_FILE:
    prompts, records = file_prompt_ids(llm, PROMPT_FILE, NP, PROMPT_OFFSET, PROMPT_MAX_TOKENS)
else:
    prompts = variable_length_ids(llm, PROMPT_OFFSET + NP)[PROMPT_OFFSET:]
p_lens = [len(p) for p in prompts]

t0 = time.perf_counter()
b_pre0 = store.stats["bytes"]
chunk = PREFILL_CHUNK if PREFILL_CHUNK > 0 else NP
states, first = [], []
for i in range(0, NP, chunk):
    sts, lg, _ = BT.prefill_ragged_prompts(llm.model, prompts[i : i + chunk], want_logits=True)
    states += sts
    for pi in range(lg.shape[0]):
        row = lg[pi : pi + 1]
        first += np.array(SAMPLE(mx.broadcast_to(row, (SIB, row.shape[-1])))).tolist()
    del lg
    gc.collect()
    mx.clear_cache()
    print(f"prefilled {min(i + chunk, NP)}/{NP} prompts at {time.perf_counter() - t0:.1f}s", flush=True)
prefill_s = time.perf_counter() - t0
prefill_gb = (store.stats["bytes"] - b_pre0) / 1e9
prefill_peak_gib = mx.get_peak_memory() / 2**30
prefill_compressor_gb = BT.compressor_gb()

bs = BT.RaggedBatchState(llm.model, states, max(STEPS, ALLOC_STEPS) + 4, repeats=[SIB] * NP)
states.clear()
gc.collect()
mx.clear_cache()
mx.reset_peak_memory()

pmu_samples: list[float] = []
stop = threading.Event()
read_pmu_mw = read_nvme = None
if TELEMETRY:
    from scripts.bench_energy_efficiency import read_pmu_mw
    from scripts.bench_single_mac_batched import read_nvme_block_counters as read_nvme

    def _pmu_loop():
        while not stop.is_set():
            s = read_pmu_mw("local")
            if s.get("ok"):
                pmu_samples.append(s["system_load_mw"] / 1000.0)
            stop.wait(1.0)

    pmu0, io0 = read_pmu_mw("local"), read_nvme("local")
    threading.Thread(target=_pmu_loop, daemon=True).start()

exp0 = dict(store.stats)
toks = first
out_tokens = []
step_s, step_gb, step_hits, step_miss, step_spec, step_waste, step_peak = [], [], [], [], [], [], []
t_dec, wall_dec = time.perf_counter(), time.time()
for k in range(STEPS):
    if trace is not None:
        trace.mark(0, k)
    s0 = dict(store.stats)
    ts = time.perf_counter()
    toks = np.array(BT.step(llm.model, bs, toks, sampler=SAMPLE)).astype(np.int32)
    dt = time.perf_counter() - ts
    out_tokens.append(toks)
    toks = toks.tolist()
    step_s.append(dt)
    step_gb.append((store.stats["bytes"] - s0["bytes"]) / 1e9)
    step_hits.append(store.stats["hits"] - s0["hits"])
    step_miss.append(store.stats["misses"] - s0["misses"])
    step_spec.append((store.stats["spec_bytes"] - s0["spec_bytes"]) / 1e9)
    step_waste.append((store.stats["spec_wasted_bytes"] - s0["spec_wasted_bytes"]) / 1e9)
    step_peak.append(mx.get_peak_memory() / 2**30)
    print(f"step {k + 1}/{STEPS}: {dt:.2f}s ({ROWS / dt:.1f} tok/s)  NVMe {step_gb[-1]:.2f} GB  "
          f"peak {step_peak[-1]:.1f} GiB", flush=True)
decode_s = time.perf_counter() - t_dec
stop.set()
exp1 = dict(store.stats)

h2 = slice(len(step_s) // 2, None)
tok_s_steady = ROWS * len(step_s[h2]) / sum(step_s[h2])
out = {
    "mode": "single", "host": os.uname().nodename, "rows": ROWS, "prompts": NP, "siblings": SIB, "steps": STEPS,
    "temp": TEMP, "seed": SEED, "cache_gb": CACHE_GB, "policy": store.POLICY, "prompt_file": PROMPT_FILE,
    "alloc_steps": max(STEPS, ALLOC_STEPS),
    "prompt_offset": PROMPT_OFFSET, "prefill_chunk": chunk,
    "prompt_len_min": int(min(p_lens)), "prompt_len_max": int(max(p_lens)), "prompt_len_mean": round(float(np.mean(p_lens)), 2),
    "prefill_tokens_total": int(sum(p_lens)), "prefill_s": round(prefill_s, 3), "prefill_read_gb": round(prefill_gb, 3),
    "decode_s": round(decode_s, 3), "wall_decode": [round(wall_dec, 3), round(wall_dec + decode_s, 3)], "step_s": [round(x, 4) for x in step_s], "step_read_gb": [round(x, 4) for x in step_gb],
    "tok_s_all": round(ROWS * STEPS / decode_s, 3), "tok_s_steady": round(tok_s_steady, 3),
    "tpot_s_steady": round(float(np.mean(step_s[h2])), 4),
    "read_gb_per_step_steady": round(float(np.mean(step_gb[h2])), 4),
    "hit_rate_steady": round(sum(step_hits[h2]) / max(1, sum(step_hits[h2]) + sum(step_miss[h2])), 4),
    "misses_per_step_steady": round(float(np.mean(step_miss[h2])), 1),
    "spec_gb_per_step_steady": round(float(np.mean(step_spec[h2])), 4),
    "spec_wasted_gb_per_step_steady": round(float(np.mean(step_waste[h2])), 4),
    "ssd_wait_s": round(exp1["wait_s"] - exp0["wait_s"], 3),
    "peak_gib": round(mx.get_peak_memory() / 2**30, 3), "compressor_gb": round(BT.compressor_gb(), 3),
    "step_peak_gib": [round(x, 3) for x in step_peak], "prefill_peak_gib": round(prefill_peak_gib, 3),
    "prefill_compressor_gb": round(prefill_compressor_gb, 3),
}
if TELEMETRY:
    pmu1, io1 = read_pmu_mw("local"), read_nvme("local")
    d_ticks = pmu1.get("accum_cnt", 0) - pmu0.get("accum_cnt", 0)
    d_acc = pmu1.get("accum_load", 0) - pmu0.get("accum_load", 0)
    watts = d_acc / d_ticks / 1000.0 if (d_ticks >= 10 and d_acc > 0) else (float(np.mean(pmu_samples)) if pmu_samples else 0.0)
    out["board_watts"] = round(watts, 2)
    out["joules_per_token"] = round(watts * decode_s / (ROWS * STEPS), 4) if watts > 0 else None
    if io0.get("ok") and io1.get("ok"):
        out["iokit_read_gb"] = round((io1["bytes_read"] - io0["bytes_read"]) / 1e9, 3)
        out["iokit_write_mb"] = round((io1["bytes_write"] - io0["bytes_write"]) / 1e6, 3)

meta = {"rank": 0, "hosts": [out["host"]], "rows": ROWS, "waves": 1, "prompts_per_wave": NP, "steps": STEPS,
        "group_rows": SIB, "wave_prompt_ids": [list(range(NP))], "prompt_offset": PROMPT_OFFSET,
        "prompt_file": PROMPT_FILE, "record_ids": [r.get("id") for r in records], "temp": TEMP, "seed": SEED,
        "layers": [0, len(llm.model.layers)], "schedule": "single"}
if TOKEN_DUMP:
    path = Path(f"{TOKEN_DUMP}.r0.npz").expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), first=np.array([first], dtype=np.int32),
                        tokens=np.array([out_tokens], dtype=np.int32))
    out["token_dump"] = str(path)
if trace is not None:
    path = Path(f"{ROUTE_TRACE}.r0.npz").expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    trace.save(path, meta)
    out["route_trace"] = str(path)
print(json.dumps(out), flush=True)
