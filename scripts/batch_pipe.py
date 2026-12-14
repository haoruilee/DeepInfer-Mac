"""Layer-pipeline batched decode across Macs (deepinfer_mac/pipeline.py): machine s runs the
layers of stage s; WAVES waves of ROWS rows circulate, so every machine always has a wave.

Usage: batch_pipe.py RANK HOST0,HOST1[,HOST2,...] STAGES ROWS WAVES STEPS
  STAGES e.g. 0-12,13-25,26-39, or "auto" / "auto:cold" / "auto:warm" (plan_thermal_io_stages)
  env PROMPTS=16 (distinct requests per wave; default 1), PIPE_AFFINITY=1 (pack WAVES*PROMPTS
  distinct requests into affinity-matched waves from prefill routing), CACHE_GB=4, PIPE_DYNAMIC=1,
  PIPE_SCHEDULE=wave|flexgen
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import LLM  # noqa: E402
from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac import pipeline as PL  # noqa: E402
from deepinfer_mac import scaling as SC  # noqa: E402

RANK, HOSTS, SPEC = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3]
ROWS, WAVES, STEPS = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
NP = int(os.environ.get("PROMPTS", "1"))  # distinct requests; each gets ROWS / NP rows of every wave
AFFINITY = os.environ.get("PIPE_AFFINITY", "0") == "1" and NP > 1 and WAVES > 1
DISTINCT_WAVES = AFFINITY or (os.environ.get("PIPE_DISTINCT_WAVES", "0") == "1" and NP > 1 and WAVES > 1)
SCHEDULE = os.environ.get("PIPE_SCHEDULE", "wave").lower()
BATCH_PREFILL = os.environ.get("PIPE_BATCH_PREFILL", "1") == "1"
SHOWCASE_FILE = os.environ.get("PIPE_SHOWCASE_FILE", "").strip()
UI_RANK = int(os.environ.get("PIPE_UI_RANK", str(min(2, len(HOSTS) - 1)))) if SHOWCASE_FILE else None
RAGGED = os.environ.get("PIPE_RAGGED", "0") == "1"
PADDED_MAX = os.environ.get("PIPE_PADDED_MAX", "0") == "1" and not RAGGED
CONTINUOUS_EOS = RAGGED and os.environ.get("PIPE_CONTINUOUS_EOS", "0") == "1"
POISSON_LAMBDA = float(os.environ.get("PIPE_POISSON_LAMBDA", "0.0")) if CONTINUOUS_EOS else 0.0
EOS_CYCLE = (4, 6, 8, 10, 12, 14, 18, 22)
assert ROWS % NP == 0 and SCHEDULE in ("wave", "flexgen")

from prompts import PROMPTS as PROMPT_TEXTS, equal_length_ids, pad_prompts_to_max, variable_length_ids  # noqa: E402

cache_gb = float(os.environ.get("CACHE_GB", "4"))
t_boot = time.perf_counter()
llm = LLM(expert_cache_gb=cache_gb)
print(f"rank {RANK}: LLM loaded in {time.perf_counter() - t_boot:.1f}s", flush=True)
if SPEC.startswith("auto"):
    amb = SPEC.split(":", 1)[1] if ":" in SPEC else os.environ.get("THERM_MODE", "cold")
    kinds = ["m3" if h.endswith(".2") else ("m4_dev" if h.endswith(".3") else "m4") for h in HOSTS]
    nodes = [SC.preset_node(k, amb, f"r{i}-{k}") for i, k in enumerate(kinds)]
    lay_specs = SC.layers_from_checkpoint(llm.root)
    planned = SC.plan_thermal_io_stages(nodes, lay_specs, ROWS, SC.effective_streams(NP, ROWS, STEPS * 0.7),
                                        cache_gb, 0.17 if AFFINITY else 0.0)
    SPEC = planned["spec"]
    if RANK == 0:
        print(f"auto stages ({amb}): {SPEC} -> predicted {planned['tok_s']:.1f} tok/s", flush=True)

nl = len(llm.model.layers)
stages = PL.parse_stages(SPEC, nl)
lo_r, hi_r = stages[RANK]
keep_rings = range(max(0, lo_r - PL.MARGIN), min(nl, hi_r + PL.MARGIN)) if (PL.DYNAMIC or PL.FORCE) else range(lo_r, hi_r)
PIPE_SEED = int(os.environ.get("PIPE_SEED", "7"))
PROMPT_SUITE = os.environ.get("PROMPT_SUITE", "default").strip().lower()
PROMPT_OFFSET = int(os.environ.get("PROMPT_OFFSET", "0"))
mx.random.seed(PIPE_SEED)
mesh = BT.Mesh(RANK, HOSTS)
print(f"rank {RANK}: mesh connected ({sorted(mesh.socks)}) at {time.perf_counter() - t_boot:.1f}s", flush=True)

n_total_prompts = WAVES * NP if DISTINCT_WAVES else NP
n_reserve_prompts = (
    (WAVES * NP * 2)
    if (CONTINUOUS_EOS and POISSON_LAMBDA > 0.0)
    else ((WAVES * sum(1 for b in (EOS_CYCLE[p % len(EOS_CYCLE)] for p in range(NP)) if b < STEPS)) if CONTINUOUS_EOS else 0)
)
if RAGGED:
    all_var_prompts = variable_length_ids(llm, n_total_prompts + n_reserve_prompts)
    prompt_list = all_var_prompts[:n_total_prompts]
    reserve_prompt_list = all_var_prompts[n_total_prompts:]
elif PADDED_MAX:
    raw_var_prompts = variable_length_ids(llm, n_total_prompts)
    prompt_list = pad_prompts_to_max(llm, raw_var_prompts)
    reserve_prompt_list = []
else:
    prompt_list = equal_length_ids(llm, n_total_prompts)
    reserve_prompt_list = []
t0 = time.perf_counter()
t0_decode_wall = t0

reserve_states = None
reserve_first_toks: list[int] = []
if RAGGED:
    raw_states, logits_all, signatures = BT.prefill_ragged_prompts(
        llm.model, prompt_list, keep_rings=keep_rings, want_logits=(RANK == 0)
    )
    prefill_init_s = time.perf_counter() - t0
    prefilled_first = []
    if RANK == 0:
        for pi in range(n_total_prompts):
            lg = logits_all[pi : pi + 1]
            if DISTINCT_WAVES:
                prefilled_first.append(np.array(mx.random.categorical(mx.broadcast_to(lg, (ROWS // NP, lg.shape[-1])))).tolist())
            else:
                if not prefilled_first:
                    prefilled_first = [[] for _ in range(WAVES)]
                for w in range(WAVES):
                    prefilled_first[w] += np.array(mx.random.categorical(mx.broadcast_to(lg, (ROWS // NP, lg.shape[-1])))).tolist()
    del logits_all
    if CONTINUOUS_EOS and reserve_prompt_list:
        reserve_states, res_logits, _ = BT.prefill_ragged_prompts(
            llm.model, reserve_prompt_list, keep_rings=keep_rings, want_logits=(RANK == 0)
        )
        if RANK == 0:
            for ri in range(len(reserve_prompt_list)):
                lg_r = res_logits[ri : ri + 1]
                reserve_first_toks.append(int(mx.random.categorical(lg_r)[0].item()))
        del res_logits
elif BATCH_PREFILL and n_total_prompts > 1:
    raw_states, logits_all, signatures = BT.prefill_equal_prompts(
        llm.model, prompt_list, keep_rings=keep_rings, want_logits=(RANK == 0)
    )
    prefill_init_s = time.perf_counter() - t0
    prefilled_first = []
    if RANK == 0:
        for pi in range(n_total_prompts):
            lg = logits_all[pi : pi + 1]
            if DISTINCT_WAVES:
                prefilled_first.append(np.array(mx.random.categorical(mx.broadcast_to(lg, (ROWS // NP, lg.shape[-1])))).tolist())
            else:
                if not prefilled_first:
                    prefilled_first = [[] for _ in range(WAVES)]
                for w in range(WAVES):
                    prefilled_first[w] += np.array(mx.random.categorical(mx.broadcast_to(lg, (ROWS // NP, lg.shape[-1])))).tolist()
    del logits_all
else:
    raw_states, prefilled_first, signatures = [], [], []
    for ids in prompt_list:
        llm.reset()
        sig: list[list[int]] = [[] for _ in range(nl)]
        orig_hooks = []
        if AFFINITY and RANK == 0:
            for li, blk in enumerate(llm.model.layers):
                orig = blk.ffn._slab_moe
                orig_hooks.append((blk.ffn, orig))
                blk.ffn._slab_moe = (lambda fn, idx_l: lambda x, xq, w, idx_np, y: (
                    sig.__setitem__(idx_l, np.asarray(idx_np)[-1].tolist()), fn(x, xq, w, idx_np, y))[1])(orig, li)
        try:
            st, logits, _, _ = llm._prefill(ids, False)
            mx.eval(logits)
        finally:
            for ffn, orig in orig_hooks:
                ffn._slab_moe = orig
        for li in range(nl):
            if li not in keep_rings:
                st.rings[li].kv = None
        raw_states.append(st)
        signatures.append(sig)
        if RANK == 0:
            if DISTINCT_WAVES:
                prefilled_first.append(np.array(mx.random.categorical(mx.broadcast_to(logits[-1:], (ROWS // NP, logits.shape[-1])))).tolist())
            else:
                if not prefilled_first:
                    prefilled_first = [[] for _ in range(WAVES)]
                for w in range(WAVES):
                    prefilled_first[w] += np.array(mx.random.categorical(mx.broadcast_to(logits[-1:], (ROWS // NP, logits.shape[-1])))).tolist()
        del logits
    llm.reset()
    prefill_init_s = time.perf_counter() - t0

groups = None
if DISTINCT_WAVES:
    if AFFINITY:
        if RANK == 0:
            rbytes = [lay.expert_bytes for lay in SC.layers_from_checkpoint(llm.root)]
            groups = SC.group_waves_by_affinity(signatures, WAVES, rbytes)
            for r in mesh.peers:
                mesh.send(r, [("groups", groups)])
        else:
            groups = mesh.recv(0)[0][1]
    else:
        groups = [list(range(w * NP, (w + 1) * NP)) for w in range(WAVES)]
    wave_prompt_idxs = list(groups)
    first = [[tok for i in g for tok in prefilled_first[i]] for g in groups] if RANK == 0 else None
else:
    wave_prompt_idxs = [list(range(NP)) for _ in range(WAVES)]
    first = prefilled_first if RANK == 0 else None

mode_tag = " (affinity-grouped)" if AFFINITY else (" (distinct-FIFO)" if DISTINCT_WAVES else "")
rag_tag = " [ragged+continuous-EOS]" if CONTINUOUS_EOS else (" [ragged]" if RAGGED else (" [padded-max]" if PADDED_MAX else ""))
sched_tag = f" [{SCHEDULE}]" if SCHEDULE != "wave" else ""
p_lens = [len(p) for p in prompt_list]
prefill_total_s = time.perf_counter() - t0
len_desc = f"{min(p_lens)}..{max(p_lens)} (mean {np.mean(p_lens):.1f}, sum {sum(p_lens)})" if RAGGED else f"{len(prompt_list[0])} (sum {sum(p_lens)})"
print(f"rank {RANK}: {n_total_prompts} prompts of {len_desc} tokens prefilled in {prefill_init_s:.1f}s (total {prefill_total_s:.1f}s){mode_tag}{rag_tag}{sched_tag}", flush=True)
gc.collect()
mx.clear_cache()


wave_prompt_ids_copy = [list(g) for g in wave_prompt_idxs]
n_ui = NP if NP >= 16 else min(16, ROWS)
ui_indices = [p * (ROWS // NP) for p in range(NP)] if NP >= 16 else [i * max(1, ROWS // n_ui) for i in range(n_ui)]

if UI_RANK is not None:
    if RANK == 0:
        ui_first = [[first[w][idx] for idx in ui_indices] for w in range(WAVES)]
        if UI_RANK != 0:
            mesh.send(UI_RANK, [("ui_init", ui_first)])
    elif RANK == UI_RANK:
        ui_first = mesh.recv(0)[0][1]


max_pos_cap = (max(max(len(x) for x in prompt_list), max((len(x) for x in reserve_prompt_list), default=0)) + STEPS + 8) if RAGGED else None


def _build_next_wave_state(layers):
    idxs = wave_prompt_idxs.pop(0)
    if RAGGED:
        sts_sub = [raw_states[i] for i in idxs]
        bs_out = BT.RaggedBatchState(
            llm.model, sts_sub, STEPS + 4, repeats=[ROWS // NP] * len(idxs), layers=layers, max_pos_cap=max_pos_cap
        )
        if DISTINCT_WAVES:
            for i in idxs:
                raw_states[i] = None
        return bs_out
    parts = [BT.BatchState(llm.model, raw_states[i], ROWS // NP, STEPS + 2, layers=layers) for i in idxs]
    if DISTINCT_WAVES:
        for i in idxs:
            raw_states[i] = None
    return BT.concat_states(parts)


swaps_executed = 0
reserve_cursor = 0
group_rows = ROWS // NP
t0_decode_wall = 0.0
poisson_rng = np.random.default_rng(PIPE_SEED + 2026)
n_res_total = len(reserve_prompt_list)
poisson_arrivals = (
    np.cumsum(poisson_rng.exponential(1.0 / POISSON_LAMBDA, size=max(1, n_res_total))).tolist()
    if POISSON_LAMBDA > 0.0 and n_res_total > 0
    else [0.0] * n_res_total
)
# Per-(wave, slot) live tracking for Poisson / continuous serving tail-latency audit
slot_active = [[True] * NP for _ in range(WAVES)]
slot_budget = [[EOS_CYCLE[(w * 3 + p) % len(EOS_CYCLE)] if POISSON_LAMBDA > 0.0 else EOS_CYCLE[p % len(EOS_CYCLE)] for p in range(NP)] for w in range(WAVES)]
slot_steps_done = [[0] * NP for _ in range(WAVES)]
slot_arrival_rel = [[0.0] * NP for _ in range(WAVES)]
slot_admit_rel = [[0.0] * NP for _ in range(WAVES)]
completed_req_records: list[dict] = []
active_slot_samples: list[float] = []


def _on_wave_step(w, k, toks):
    global swaps_executed, reserve_cursor
    if not CONTINUOUS_EOS or not reserve_states:
        return toks, ()
    now_rel = max(0.0, time.perf_counter() - t0_decode_wall)
    swaps = []
    out_toks = None
    if POISSON_LAMBDA <= 0.0:
        for slot_p in range(NP):
            budget = EOS_CYCLE[slot_p % len(EOS_CYCLE)]
            if k == budget and reserve_cursor < len(reserve_states):
                rid = reserve_cursor
                reserve_cursor += 1
                r0 = slot_p * group_rows
                swaps.append((r0, group_rows, rid))
                if out_toks is None:
                    out_toks = list(toks)
                ft = reserve_first_toks[rid]
                out_toks[r0 : r0 + group_rows] = [ft] * group_rows
                swaps_executed += 1
        return (toks if out_toks is None else out_toks), tuple(swaps)

    # Stochastic Poisson arrival serving: track active step budgets, retire finished requests, and admit arrived queue
    for slot_p in range(NP):
        if slot_active[w][slot_p]:
            slot_steps_done[w][slot_p] += 1
            if slot_steps_done[w][slot_p] >= slot_budget[w][slot_p]:
                gen_toks = slot_steps_done[w][slot_p]
                admit_t = slot_admit_rel[w][slot_p]
                arr_t = slot_arrival_rel[w][slot_p]
                exec_s = max(1e-3, now_rel - admit_t)
                completed_req_records.append({
                    "wave": int(w),
                    "slot": int(slot_p),
                    "output_tokens": int(gen_toks),
                    "queue_wait_s": round(max(0.0, admit_t - arr_t), 3),
                    "decode_s": round(exec_s, 3),
                    "e2e_s": round(max(1e-3, now_rel - arr_t), 3),
                    "tpot_s": round(exec_s / max(1, gen_toks), 3),
                })
                slot_active[w][slot_p] = False
        if not slot_active[w][slot_p] and reserve_cursor < len(reserve_states):
            if poisson_arrivals[reserve_cursor] <= now_rel:
                rid = reserve_cursor
                reserve_cursor += 1
                r0 = slot_p * group_rows
                swaps.append((r0, group_rows, rid))
                if out_toks is None:
                    out_toks = list(toks)
                ft = reserve_first_toks[rid]
                out_toks[r0 : r0 + group_rows] = [ft] * group_rows
                swaps_executed += 1
                slot_active[w][slot_p] = True
                slot_steps_done[w][slot_p] = 0
                slot_budget[w][slot_p] = EOS_CYCLE[(rid + slot_p) % len(EOS_CYCLE)]
                slot_arrival_rel[w][slot_p] = poisson_arrivals[rid]
                slot_admit_rel[w][slot_p] = now_rel
    active_slot_samples.append(sum(1 for flag in slot_active[w] if flag) / float(NP))
    return (toks if out_toks is None else out_toks), tuple(swaps)


stage = PL.Stage(llm.model, None, mesh, stages, ROWS, WAVES, STEPS + 2, mx.random.categorical,
                 make_state=_build_next_wave_state, ui_rank=UI_RANK, ui_indices=ui_indices if UI_RANK is not None else None,
                 reserve_states=reserve_states, on_wave_step=_on_wave_step if (CONTINUOUS_EOS and RANK == 0) else None)
raw_states.clear()
gc.collect()
mx.clear_cache()
print(f"rank {RANK}: layers {stages[RANK][0]}-{stages[RANK][1]-1}, {WAVES} waves x {ROWS} rows, state {sum(b.nbytes() for b in stage.states)/1e9:.1f} GB, "
      f"MLX active {mx.get_active_memory()/2**30:.1f} GB, peak so far {mx.get_peak_memory()/2**30:.1f} GB", flush=True)

seen: list = []


def on_step(r):
    while len(seen) < len(stage.plans):
        _, k, plan, t, now = stage.plans[len(seen)]
        seen.append(k)
        print(f"plan at tok {k}: {','.join(f'{a}-{b-1}' for a, b in plan)}  slowest stage {now:.1f}s -> {t:.1f}s predicted", flush=True)
    print(f"rank {RANK} wave {r['wave']} tok {r['k']:3d}: layers {r['range'][0]}-{r['range'][1]-1}  stage {r['s']:5.1f}s  idle {r['idle_s']:5.1f}s  experts {r['GB']:5.1f} GB  "
          f"SSD wait {r['ssd_wait_s']:4.1f}s  peak {mx.get_peak_memory()/2**30:.1f} GB  compressor {BT.compressor_gb():.1f} GB", flush=True)


t0 = time.perf_counter()
t0_decode_wall = t0
showcase_fp = None
ui_ts: list[float] = []
if UI_RANK is not None and RANK == UI_RANK:
    sc_path = Path(SHOWCASE_FILE).expanduser()
    sc_path.parent.mkdir(parents=True, exist_ok=True)
    showcase_fp = sc_path.open("w", encoding="utf-8")
    streams_meta = []
    for w in range(WAVES):
        p_idxs = wave_prompt_ids_copy[w]
        for slot_i, row_idx in enumerate(ui_indices):
            p_id = p_idxs[min(len(p_idxs) - 1, row_idx // (ROWS // NP))]
            t_id = int(ui_first[w][slot_i])
            streams_meta.append({
                "wave": w,
                "slot": slot_i,
                "prompt_id": p_id,
                "prompt": PROMPT_TEXTS[p_id % len(PROMPT_TEXTS)],
                "first_tok_id": t_id,
                "first_text": llm.tokenizer.decode([t_id], skip_special_tokens=False),
            })
    showcase_fp.write(json.dumps({
        "event": "init",
        "ts": time.time(),
        "stages": [f"{a}-{b-1}" for a, b in stages],
        "rows": ROWS,
        "waves": WAVES,
        "prompts_per_wave": NP,
        "steps": STEPS,
        "direct_links": {f"{a}-{b}": ip for (a, b), ip in mesh.direct.items()},
        "streams": streams_meta,
    }, ensure_ascii=False) + "\n")
    showcase_fp.flush()


def on_tokens(uw, uk, sub_toks, ustats):
    if showcase_fp is None:
        return
    now = time.time()
    ui_ts.append(now)
    inst_tok_s = ROWS / max(ui_ts[-1] - ui_ts[-2], 1e-3) if len(ui_ts) >= 2 else 0.0
    avg_tok_s = (ROWS * (len(ui_ts) - 1)) / max(ui_ts[-1] - ui_ts[0], 1e-3) if len(ui_ts) >= 2 else inst_tok_s
    pieces = [llm.tokenizer.decode([int(t)], skip_special_tokens=False) for t in np.asarray(sub_toks).tolist()]
    st_summary = [
        {"rank": s["rank"], "layers": f"{s['range'][0]}-{s['range'][1]-1}", "stage_s": round(float(sum(s["layer_s"]) + s["fixed_s"]), 2)}
        for s in ustats
    ]
    showcase_fp.write(json.dumps({
        "event": "wave_done",
        "ts": now,
        "wave": int(uw),
        "step": int(uk),
        "emitted_tokens": int(ROWS * len(ui_ts)),
        "batch_rows": ROWS,
        "inst_tok_s": round(inst_tok_s, 2),
        "avg_tok_s": round(avg_tok_s, 2),
        "pieces": pieces,
        "stages": st_summary,
    }, ensure_ascii=False) + "\n")
    showcase_fp.flush()


if SCHEDULE == "flexgen":
    stage.run_flexgen(STEPS, first, on_step)
else:
    stage.run(STEPS, first, on_step, on_tokens=on_tokens if showcase_fp is not None else None)
if showcase_fp is not None:
    showcase_fp.write(json.dumps({"event": "done", "ts": time.time()}) + "\n")
    showcase_fp.close()
occ_all_emp, occ_h2_emp, poisson_done_cnt = 1.0, 1.0, 0
if CONTINUOUS_EOS and POISSON_LAMBDA > 0.0:
    if RANK == 0:
        occ_all_emp = float(np.mean(active_slot_samples)) if active_slot_samples else 1.0
        h2_samp = active_slot_samples[len(active_slot_samples) // 2 :]
        occ_h2_emp = float(np.mean(h2_samp)) if h2_samp else occ_all_emp
        if not stage.last:
            mesh.send(mesh.world - 1, [("poisson_occ", (occ_all_emp, occ_h2_emp, int(swaps_executed), len(completed_req_records)))])
    elif stage.last:
        occ_all_emp, occ_h2_emp, swaps_executed, poisson_done_cnt = mesh.recv(0)[0][1]

half = stage.log[len(stage.log) // 2:]
out = {"rank": RANK, "host": HOSTS[RANK], "hosts": HOSTS, "seed": PIPE_SEED, "prompt_suite": PROMPT_SUITE,
       "prompt_offset": PROMPT_OFFSET, "schedule": SCHEDULE, "layers": f"{stages[RANK][0]}-{stages[RANK][1]-1}", "rows": ROWS,
       "prompts": NP, "waves": WAVES, "steps": STEPS,
       "crosswave_anchors": int(BT.CROSSWAVE_ANCHORS),
       "prefill_s": round(prefill_init_s, 3),
       "prefill_tokens_total": int(sum(p_lens)),
       "prompt_len_min": int(min(p_lens)),
       "prompt_len_max": int(max(p_lens)),
       "prompt_len_mean": round(float(np.mean(p_lens)), 2),
       "stage_s": float(np.mean([r["s"] for r in half])), "idle_s": float(np.mean([r["idle_s"] for r in half])),
       "GB_per_stage": float(np.mean([r["GB"] for r in half])), "ssd_wait_s": float(np.mean([r["ssd_wait_s"] for r in half])),
       "peak_GB": mx.get_peak_memory() / 2**30}
if RAGGED or PADDED_MAX:
    out["ragged_mode"] = "ragged_continuous_eos" if CONTINUOUS_EOS else ("ragged_static" if RAGGED else "padded_max_static")
    n_swaps_expected = WAVES * sum(1 for p in range(NP) if EOS_CYCLE[p % len(EOS_CYCLE)] < STEPS) if CONTINUOUS_EOS else 0
    out["swaps_executed"] = int(swaps_executed if (RANK == 0 or POISSON_LAMBDA > 0.0) else n_swaps_expected)
    out["completed_requests_groups"] = int(
        (len(completed_req_records) if RANK == 0 else poisson_done_cnt)
        if POISSON_LAMBDA > 0.0
        else (WAVES * NP + n_swaps_expected)
    )
if RANK == 0 and CONTINUOUS_EOS:
    out["swaps_executed_rank0"] = int(swaps_executed)
    if POISSON_LAMBDA > 0.0 and completed_req_records:
        qw = np.array([r["queue_wait_s"] for r in completed_req_records], dtype=np.float64)
        tp = np.array([r["tpot_s"] for r in completed_req_records], dtype=np.float64)
        e2 = np.array([r["e2e_s"] for r in completed_req_records], dtype=np.float64)
        occ_emp = float(np.mean(active_slot_samples)) if active_slot_samples else 1.0
        out["poisson_serving"] = {
            "lambda_req_groups_per_s": POISSON_LAMBDA,
            "completed_groups": len(completed_req_records),
            "completed_sequences": int(len(completed_req_records) * group_rows),
            "swaps_admitted": int(swaps_executed),
            "mean_active_slot_occupancy_pct": round(occ_emp * 100.0, 2),
            "queue_wait_p50_s": round(float(np.percentile(qw, 50)), 3),
            "queue_wait_p95_s": round(float(np.percentile(qw, 95)), 3),
            "queue_wait_p99_s": round(float(np.percentile(qw, 99)), 3),
            "tpot_p50_s": round(float(np.percentile(tp, 50)), 3),
            "tpot_p95_s": round(float(np.percentile(tp, 95)), 3),
            "tpot_p99_s": round(float(np.percentile(tp, 99)), 3),
            "e2e_p50_s": round(float(np.percentile(e2, 50)), 3),
            "e2e_p95_s": round(float(np.percentile(e2, 95)), 3),
            "e2e_p99_s": round(float(np.percentile(e2, 99)), 3),
        }
out["layers_end"] = [f"{a}-{b-1}" for a, b in stage.rng]
out["slabs"] = [(round(lay.stride / 1e6, 2), p.slots, p.request_limit) for lay, p in llm.model.w.experts.plan.items()]
if RANK == 0:
    out["plans"] = [(k, ",".join(f"{a}-{b-1}" for a, b in plan)) for _, k, plan, _, _ in stage.plans]
    if groups is not None:
        out["wave_groups"] = groups
if stage.last:
    if SCHEDULE == "flexgen":
        by_step = sorted({k: ts for ts, _, k in stage.done_at}.items())
        ts_list = [ts for _, ts in by_step]
        out["tok_s_all"] = (ROWS * WAVES) * (len(ts_list) - 1) / (ts_list[-1] - ts_list[0])
        h2_ts = ts_list[len(ts_list) // 2 :]
        out["tok_s_second_half"] = (ROWS * WAVES) * (len(h2_ts) - 1) / (h2_ts[-1] - h2_ts[0])
        out["tokens"] = ROWS * WAVES * len(ts_list)
    else:
        d = stage.done_at
        out["tok_s_all"] = ROWS * (len(d) - 1) / (d[-1][0] - d[0][0])
        h2 = d[len(d) // 2 :]
        out["tok_s_second_half"] = ROWS * (len(h2) - 1) / (h2[-1][0] - h2[0][0])
        out["tokens"] = ROWS * len(d)
        if RAGGED or PADDED_MAX:
            if CONTINUOUS_EOS:
                occ_all = occ_all_emp if POISSON_LAMBDA > 0.0 else 1.0
                occ_h2 = occ_h2_emp if POISSON_LAMBDA > 0.0 else 1.0
            else:
                budgets_np = [EOS_CYCLE[p % len(EOS_CYCLE)] for p in range(NP)]
                occ_all = sum(min(b, STEPS) for b in budgets_np) / float(NP * STEPS)
                k_mid = STEPS // 2
                occ_h2 = sum(max(0, min(b, STEPS) - k_mid) for b in budgets_np) / float(NP * (STEPS - k_mid))
            out["useful_occupancy_all_pct"] = round(occ_all * 100.0, 2)
            out["useful_occupancy_second_half_pct"] = round(occ_h2 * 100.0, 2)
            out["useful_tok_s_all"] = round(out["tok_s_all"] * occ_all, 2)
            out["useful_tok_s_second_half"] = round(out["tok_s_second_half"] * occ_h2, 2)
print(json.dumps(out), flush=True)
