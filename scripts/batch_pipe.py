"""Layer-pipeline batched decode across Macs (deepinfer_mac/pipeline.py): machine s runs the
layers of stage s; WAVES waves of ROWS rows circulate, so every machine always has a wave.

Usage: batch_pipe.py RANK HOST0,HOST1[,HOST2,...] STAGES ROWS WAVES STEPS
  STAGES e.g. 0-12,13-25,26-39, or "auto" / "auto:cold" / "auto:warm" (plan_thermal_io_stages)
  env PROMPTS=16 (distinct requests per wave; default 1), PIPE_AFFINITY=1 (pack WAVES*PROMPTS
  distinct requests into affinity-matched waves from prefill routing), CACHE_GB=4, PIPE_DYNAMIC=1
"""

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
assert ROWS % NP == 0

from prompts import equal_length_ids  # noqa: E402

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
stages = PL.parse_stages(SPEC, len(llm.model.layers))
own = range(*stages[RANK])
mx.random.seed(7)
mesh = BT.Mesh(RANK, HOSTS)
print(f"rank {RANK}: mesh connected ({sorted(mesh.socks)}) at {time.perf_counter() - t_boot:.1f}s", flush=True)
# one prefill per request on every machine (each needs the state of its own layers)
n_total_prompts = WAVES * NP if DISTINCT_WAVES else NP
prompt_list = equal_length_ids(llm, n_total_prompts)
prefilled_states, prefilled_first, signatures, t0 = [], [], [], time.perf_counter()
for ids in prompt_list:
    llm.reset()
    sig: list[list[int]] = [[] for _ in range(len(llm.model.layers))]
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
    signatures.append(sig)
    if DISTINCT_WAVES:
        prefilled_states.append(BT.BatchState(llm.model, st, ROWS // NP, STEPS + 2, layers=own))
        if RANK == 0:
            prefilled_first.append(np.array(mx.random.categorical(mx.broadcast_to(logits[-1:], (ROWS // NP, logits.shape[-1])))).tolist())
    else:
        if not prefilled_states:
            prefilled_states = [[] for _ in range(WAVES)]
            prefilled_first = [[] for _ in range(WAVES)]
        for w in range(WAVES):
            prefilled_states[w].append(BT.BatchState(llm.model, st, ROWS // NP, STEPS + 2, layers=own))
            if RANK == 0:
                prefilled_first[w] += np.array(mx.random.categorical(mx.broadcast_to(logits[-1:], (ROWS // NP, logits.shape[-1])))).tolist()
    del st, logits
llm.reset()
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
    parts = [[prefilled_states[i] for i in g] for g in groups]
    first = [[tok for i in g for tok in prefilled_first[i]] for g in groups] if RANK == 0 else None
else:
    parts, first = prefilled_states, (prefilled_first if RANK == 0 else None)
mode_tag = " (affinity-grouped)" if AFFINITY else (" (distinct-FIFO)" if DISTINCT_WAVES else "")
print(f"rank {RANK}: {n_total_prompts} prompts of {len(ids)} tokens prefilled in {time.perf_counter() - t0:.0f}s{mode_tag}", flush=True)
states = [BT.concat_states(p) for p in parts]
stage = PL.Stage(llm.model, None, mesh, stages, ROWS, WAVES, STEPS + 2, mx.random.categorical, make_state=lambda layers: states.pop(0))
print(f"rank {RANK}: layers {stages[RANK][0]}-{stages[RANK][1]-1}, {WAVES} waves x {ROWS} rows, state {sum(b.nbytes() for b in stage.states)/1e9:.1f} GB, "
      f"MLX active {mx.get_active_memory()/2**30:.1f} GB", flush=True)


seen: list = []


def on_step(r):
    while len(seen) < len(stage.plans):
        _, k, plan, t, now = stage.plans[len(seen)]
        seen.append(k)
        print(f"plan at tok {k}: {','.join(f'{a}-{b-1}' for a, b in plan)}  slowest stage {now:.1f}s -> {t:.1f}s predicted", flush=True)
    print(f"rank {RANK} wave {r['wave']} tok {r['k']:3d}: layers {r['range'][0]}-{r['range'][1]-1}  stage {r['s']:5.1f}s  idle {r['idle_s']:5.1f}s  experts {r['GB']:5.1f} GB  "
          f"SSD wait {r['ssd_wait_s']:4.1f}s  peak {mx.get_peak_memory()/2**30:.1f} GB  compressor {BT.compressor_gb():.1f} GB", flush=True)


t0 = time.perf_counter()
stage.run(STEPS, first, on_step)
half = stage.log[len(stage.log) // 2:]
out = {"rank": RANK, "layers": f"{stages[RANK][0]}-{stages[RANK][1]-1}", "rows": ROWS, "prompts": NP, "waves": WAVES, "steps": STEPS,
       "stage_s": float(np.mean([r["s"] for r in half])), "idle_s": float(np.mean([r["idle_s"] for r in half])),
       "GB_per_stage": float(np.mean([r["GB"] for r in half])), "ssd_wait_s": float(np.mean([r["ssd_wait_s"] for r in half])),
       "peak_GB": mx.get_peak_memory() / 2**30}
out["layers_end"] = [f"{a}-{b-1}" for a, b in stage.rng]
out["slabs"] = [(round(lay.stride / 1e6, 2), p.slots, p.request_limit) for lay, p in llm.model.w.experts.plan.items()]
if RANK == 0:
    out["plans"] = [(k, ",".join(f"{a}-{b-1}" for a, b in plan)) for _, k, plan, _, _ in stage.plans]
    if groups is not None:
        out["wave_groups"] = groups
if stage.last:
    d = stage.done_at
    out["tok_s_all"] = ROWS * (len(d) - 1) / (d[-1][0] - d[0][0])
    h2 = d[len(d) // 2:]
    out["tok_s_second_half"] = ROWS * (len(h2) - 1) / (h2[-1][0] - h2[0][0])
    out["tokens"] = ROWS * len(d)
print(json.dumps(out), flush=True)
