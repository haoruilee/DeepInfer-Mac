"""One rank of a local expert-parallel run on the tiny checkpoint (see test_batch.py)."""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac.engine import LLM  # noqa: E402

root, rank, world, port, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
job = json.loads(sys.argv[6])  # {"prompt": [...], "steps": [[tokens of every row, all ranks]...], "rows": [per rank]}
llm = LLM(root, expert_cache_gb=0.01, bounded_replay=False, prefill_chunk=16)
st, logits, _, _ = llm._prefill(job["prompt"], False)
mx.eval(logits)
lo = sum(job["rows"][:rank])
B = job["rows"][rank]
bs = BT.BatchState(llm.model, st, B, len(job["steps"]) + 2)
mesh = BT.Mesh(rank, ["127.0.0.1"] * world, port)
outs = [np.array(BT.step_ep(llm.model, bs, toks[lo : lo + B], mesh)) for toks in job["steps"]]
np.save(out, np.stack(outs))
