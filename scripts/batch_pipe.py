"""Layer-pipeline batched decode across Macs (deepinfer_mac/pipeline.py): machine s runs the
layers of stage s; WAVES waves of ROWS rows circulate, so every machine always has a wave.

Usage: batch_pipe.py RANK HOST0,HOST1[,HOST2] STAGES ROWS WAVES STEPS
  STAGES e.g. 0-13,14-26,27-39 (inclusive layer ranges, one per host in rank order)
  env PROMPTS=16 (distinct requests per wave; default 1), CACHE_GB=4, PIPE_DYNAMIC=1 (move the stage boundaries to the measured speeds), PIPE_MARGIN=4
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

RANK, HOSTS, SPEC = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3]
ROWS, WAVES, STEPS = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
NP = int(os.environ.get("PROMPTS", "1"))  # distinct requests; each gets ROWS / NP rows of every wave
assert ROWS % NP == 0

from prompts import equal_length_ids  # noqa: E402

llm = LLM(expert_cache_gb=float(os.environ.get("CACHE_GB", "4")))
stages = PL.parse_stages(SPEC, len(llm.model.layers))
own = range(*stages[RANK])
mx.random.seed(7)
# one prefill per request on every machine (each needs the state of its own layers)
parts, first, t0 = [[] for _ in range(WAVES)], [[] for _ in range(WAVES)], time.perf_counter()
for ids in equal_length_ids(llm, NP):
    llm.reset()
    st, logits, _, _ = llm._prefill(ids, False)
    mx.eval(logits)
    for w in range(WAVES):
        parts[w].append(BT.BatchState(llm.model, st, ROWS // NP, STEPS + 2, layers=own))
        if RANK == 0:
            first[w] += np.array(mx.random.categorical(mx.broadcast_to(logits[-1:], (ROWS // NP, logits.shape[-1])))).tolist()
    del st, logits
llm.reset()
print(f"rank {RANK}: {NP} prompts of {len(ids)} tokens prefilled in {time.perf_counter() - t0:.0f}s", flush=True)
states = [BT.concat_states(p) for p in parts]
mesh = BT.Mesh(RANK, HOSTS)
stage = PL.Stage(llm.model, None, mesh, stages, ROWS, WAVES, STEPS + 2, mx.random.categorical, make_state=lambda layers: states.pop(0))
if RANK != 0:
    first = None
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
if RANK == 0:
    out["plans"] = [(k, ",".join(f"{a}-{b-1}" for a, b in plan)) for _, k, plan, _, _ in stage.plans]
if stage.last:
    d = stage.done_at
    out["tok_s_all"] = ROWS * (len(d) - 1) / (d[-1][0] - d[0][0])
    h2 = d[len(d) // 2:]
    out["tok_s_second_half"] = ROWS * (len(h2) - 1) / (h2[-1][0] - h2[0][0])
    out["tokens"] = ROWS * len(d)
print(json.dumps(out), flush=True)
