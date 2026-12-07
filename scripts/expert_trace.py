"""Record real expert routing for offline cache-policy replay (scripts/expert_policies.py).

MFlashKV (MiniMax, 2026) replays production Top-k traces to choose its KV cache scope, warm-up and
lookahead distance. This is the same study for routed experts. For every prompt it records:
  * the store's demand stream: each `get_slots(layer, ids)` call in order, tagged prefill/decode;
  * per decode step and layer: the routed experts, and the experts that the routers of layers
    l+1..l+DMAX pick from layer l's MoE input (training-free lookahead at distance d);
  * per layer: the experts chosen by each of the last prompt rows the layer processed
    (warm-up candidates).
Greedy decoding, real Engram, default schedule (overlap + idle-window speculation).

Usage: expert_trace.py OUT.json [CACHE_GB=4.5] [TOKENS=160]
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import LLM, SamplingParams  # noqa: E402
from deepinfer_mac.model import model as M  # noqa: E402

DMAX = 3
OUT = sys.argv[1]
CACHE_GB = float(sys.argv[2]) if len(sys.argv) > 2 else 4.5
TOKENS = int(sys.argv[3]) if len(sys.argv) > 3 else 160
ROOT = Path(__file__).resolve().parent.parent

PROMPTS = {
    "essay": "Write a detailed essay on the history of tea in China, Japan and Britain.",
    "chinese": "详细介绍一下长江流域的地理、历史和经济，写成一篇长文。",
    "code": "Write a complete Python implementation of a B-tree with insert, delete and search, with comments.",
    "document": "Summarize the following document in detail, section by section.\n\n"
    + (ROOT / "docs" / "architecture.md").read_text()[:9000],
}

llm = LLM(expert_cache_gb=CACHE_GB)
store = llm.weights.experts
moes = [b.ffn for b in llm.model.layers]
lid = {m.key: i for i, m in enumerate(moes)}

phase = ["prefill"]
stream: list = []  # [phase, layer, ids]
decode: list = []  # per step: {phase, layers: {layer: [routed, [pred d=1..DMAX]]}}
tail: dict = {}  # layer -> per-row routed ids of its last multi-row call

orig_get = type(store).get_slots


def get_slots(self, key, ids):
    stream.append([phase[0], lid[key], [int(e) for e in ids]])
    return orig_get(self, key, ids)


type(store).get_slots = get_slots
orig_call = M.MoE.__call__


def call(self, x, image_mask=None):
    i = lid[self.key]
    _, idx = self.route(x, image_mask)
    if x.shape[0] == 1:
        preds = []
        for d in range(1, DMAX + 1):
            if i + d < len(moes):
                m = moes[i + d]
                sc = mx.sqrt(mx.logaddexp(x.astype(mx.float32) @ m.gate_w.T, 0.0)) + m.bias
                preds.append(mx.argpartition(-sc, kth=m.topk - 1, axis=-1)[:, : m.topk])
        mx.eval(idx, *preds)
        if i == 0:
            decode.append({"phase": phase[0], "layers": {}})
        decode[-1]["layers"][str(i)] = [np.array(idx)[0].tolist(), [np.array(p)[0].tolist() for p in preds]]
    else:
        tail[i] = np.array(idx)[-512:].tolist()
    return orig_call(self, x, image_mask)


M.MoE.__call__ = call
runs = []
for name, prompt in PROMPTS.items():
    llm.reset()
    store.clear_cache()
    stream.clear(), decode.clear(), tail.clear()
    phase[0] = "prefill"
    ids, _ = llm.chat_prompt([{"role": "user", "content": prompt}])
    sp = SamplingParams(temperature=0.0, max_tokens=TOKENS)
    out, t0 = [], time.perf_counter()
    for o in llm.stream(ids, sp):
        if not out:
            phase[0] = "decode"
        out.append(o.token_id)
    stats = dict(llm.last_stats)
    print(json.dumps({"case": name, **stats}), flush=True)
    runs.append({"case": name, "prompt_tokens": len(ids), "output_ids": out, "stats": stats,
                 "stream": list(stream), "decode": list(decode),
                 "tail": {str(k): v for k, v in tail.items()}})

slabs = {}
for key, slab in store.slabs.items():
    slabs.setdefault(id(slab), {"slots": slab.slots, "layers": []})["layers"].append(lid.get(key, key))
json.dump({"cache_gb": CACHE_GB, "tokens": TOKENS, "dmax": DMAX,
           "record_bytes": {str(lid.get(k, k)): store.layouts[k].nbytes for k in store.layouts},
           "slabs": list(slabs.values()), "runs": runs}, open(OUT, "w"))
print("wrote", OUT)
