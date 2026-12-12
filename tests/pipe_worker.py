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
st, logits, _, _ = llm._prefill(job["prompt"], False)
mx.eval(logits)
stages = PL.parse_stages(job["stages"], len(llm.model.layers))
mesh = BT.Mesh(rank, ["127.0.0.1"] * len(stages), port)
ui_rank = job.get("ui_rank")
ui_idx = job.get("ui_indices")
stage = PL.Stage(llm.model, st, mesh, stages, len(job["first"][0]), len(job["first"]), job["steps"] + 2,
                 lambda lg: mx.argmax(lg, axis=-1), ui_rank=ui_rank, ui_indices=ui_idx)
ui_events = []
if job.get("schedule") == "flexgen":
    stage.run_flexgen(job["steps"], job["first"] if rank == 0 else None)
else:
    stage.run(job["steps"], job["first"] if rank == 0 else None,
              on_tokens=(lambda w, k, sub, _: ui_events.append([int(w), int(k), np.asarray(sub).tolist()])) if rank == ui_rank else None)
if ui_rank is not None and rank == ui_rank:
    Path(out + ".ui.json").write_text(json.dumps(ui_events))
if stage.last:
    np.save(out, np.stack([[stage.tokens[(w, k)] for k in range(job["steps"])] for w in range(len(job["first"]))]))
