"""One machine of a local layer-pipeline run on the tiny checkpoint (see test_batch.py)."""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac import pipeline as PL  # noqa: E402
from deepinfer_mac.engine import LLM  # noqa: E402

root, rank, port, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
job = json.loads(sys.argv[5])  # prompt, stages, first (one id list per wave), steps
llm = LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=16)
stages = PL.parse_stages(job["stages"], len(llm.model.layers))
mesh = BT.Mesh(rank, ["127.0.0.1"] * len(stages), port)
ui_rank = job.get("ui_rank")
ui_idx = job.get("ui_indices")
if "ragged_waves" in job:
    lo_r, hi_r = stages[rank]
    wave_sts = []
    for w_prompts in job["ragged_waves"]:
        sts_w, _, _ = BT.prefill_ragged_prompts(llm.model, w_prompts, keep_rings=range(lo_r, hi_r), want_logits=False)
        wave_sts.append(sts_w)
    res_sts = None
    on_wstep = None
    if "reserve_prompts" in job:
        res_sts, _, _ = BT.prefill_ragged_prompts(llm.model, job["reserve_prompts"], keep_rings=range(lo_r, hi_r), want_logits=False)
        swap_sched = {tuple(e[:2]): e[2:] for e in job.get("swap_schedule", [])}
        if rank == 0:
            def on_wstep(w, k, toks):
                ent = swap_sched.get((int(w), int(k)))
                if not ent:
                    return toks, ()
                swaps, new_toks = ent[0], ent[1]
                out_t = list(toks)
                for (r_idx, cnt, _), ft in zip(swaps, new_toks):
                    out_t[r_idx : r_idx + cnt] = [int(ft)] * cnt
                return out_t, [tuple(s) for s in swaps]
    max_pos_cap = job.get("max_pos_cap")
    stage = PL.Stage(
        llm.model, None, mesh, stages, len(job["first"][0]), len(job["first"]), job["steps"] + 2,
        lambda lg: mx.argmax(lg, axis=-1),
        make_state=lambda layers, _q=list(wave_sts): BT.RaggedBatchState(
            llm.model, _q.pop(0), job["steps"] + 2, layers=layers, max_pos_cap=max_pos_cap
        ),
        ui_rank=ui_rank, ui_indices=ui_idx,
        reserve_states=res_sts, on_wave_step=on_wstep,
    )
else:
    st, logits, _, _ = llm._prefill(job["prompt"], False)
    mx.eval(logits)
    stage = PL.Stage(llm.model, st, mesh, stages, len(job["first"][0]), len(job["first"]), job["steps"] + 2,
                     lambda lg: mx.argmax(lg, axis=-1), ui_rank=ui_rank, ui_indices=ui_idx)
ui_events = []
if job.get("schedule") in ("flexgen", "cohort"):
    stage.run_flexgen(job["steps"], job["first"] if rank == 0 else None,
                      cohort_size=job.get("cohort_size"))
else:
    stage.run(job["steps"], job["first"] if rank == 0 else None,
              on_tokens=(lambda w, k, sub, _: ui_events.append([int(w), int(k), np.asarray(sub).tolist()])) if rank == ui_rank else None)
if ui_rank is not None and rank == ui_rank:
    Path(out + ".ui.json").write_text(json.dumps(ui_events))
if stage.last:
    np.save(out, np.stack([[stage.tokens[(w, k)] for k in range(job["steps"])] for w in range(len(job["first"]))]))
