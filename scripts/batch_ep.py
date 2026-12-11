"""Multi-machine batched decode: each Mac decodes its own B rows, and the routed experts are split
between the Macs (expert e of layer l lives on rank (e + l) % world, or by EP_SHARES), so each Mac
reads only its share of every layer's expert union from its SSD.

  nll:   teacher-force a fixed text; rank 0 also runs the single-sequence path and reports both
         mean NLLs (quality check of the distributed path)
  speed: rows sampled at temperature 1.0 (seeds differ per rank and row); per-step time, expert GB
         read on this Mac, link time

Usage: batch_ep.py RANK HOST0,HOST1[,HOST2] [nll|speed] [B] [STEPS]
  HOSTS: every rank's address in rank order (the same list on every machine); B: this rank's rows
  env CACHE_GB=3 BT_PROFILE=1 EP_SHARES=0.4,0.3,0.3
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

RANK, HOSTS = int(sys.argv[1]), sys.argv[2].split(",")
MODE = sys.argv[3] if len(sys.argv) > 3 else "speed"
B = int(sys.argv[4]) if len(sys.argv) > 4 else 64  # this rank's rows (ranks may differ)
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 8
PROMPT = "Write a detailed essay on the history of tea in China, Japan and Britain."

llm = LLM(expert_cache_gb=float(os.environ.get("CACHE_GB", "3")))
model, store = llm.model, llm.weights.experts
ids, _ = llm.chat_prompt([{"role": "user", "content": PROMPT}])
st, logits, _, _ = llm._prefill(ids, False)
mx.eval(logits)
peer = BT.Mesh(RANK, HOSTS)
print(f"rank {RANK}: connected", flush=True)
lp = lambda z: z - z.max(-1, keepdims=True) - np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True))  # noqa: E731

if MODE == "nll":
    ref = llm.encode((Path(__file__).resolve().parent.parent / "docs" / "architecture.md").read_text())[:STEPS]
    bs = BT.BatchState(model, st, B, len(ref) + 2)
    first = lp(np.array(logits[-1]))
    nll_s, nll_b = [-first[ref[0]]], [-first[ref[0]]]
    for i in range(len(ref) - 1):
        b1 = lp(np.array(BT.step_ep(model, bs, [ref[i]] * B, peer)))
        nll_b.append(-float(b1[:, ref[i + 1]].mean()))
        if RANK == 0:
            s1 = lp(np.array(model.forward(st, [ref[i]])[-1]))
            nll_s.append(-s1[ref[i + 1]])
    if RANK == 0:
        ds = np.array(nll_b) - np.array(nll_s)
        print(json.dumps({"check": "nll-ep", "B_per_rank": B, "tokens": len(ref), "nll_single": float(np.mean(nll_s)),
                          "nll_ep": float(np.mean(nll_b)), "diff_mean": float(ds.mean()), "diff_se": float(ds.std() / np.sqrt(len(ds))),
                          "per_token_single": [round(float(v), 3) for v in nll_s], "per_token_ep": [round(float(v), 3) for v in nll_b]}))
    sys.exit(0)

bs = BT.BatchState(model, st, B, STEPS + 2)
mx.random.seed(100000 * (RANK + 1))
toks = np.array(mx.random.categorical(mx.broadcast_to(logits[-1:], (B, logits.shape[-1])))).tolist()
rows = []
for i in range(STEPS):
    s0, t0, l0 = dict(store.stats), time.perf_counter(), peer.recv_s
    toks = np.array(BT.step_ep(model, bs, toks, peer, sampler=mx.random.categorical)).tolist()
    dt = time.perf_counter() - t0
    s = store.stats
    rows.append({"s": dt, "GB": (s["bytes"] - s0["bytes"]) / 1e9, "wait_s": s["wait_s"] - s0["wait_s"], "link_s": peer.recv_s - l0})
    print(f"rank {RANK} B={B} step {i}: {dt:6.1f}s  {B/dt:6.2f} tok/s (this Mac's rows)  experts {rows[-1]['GB']:6.1f} GB  "
          f"SSD wait {rows[-1]['wait_s']:5.1f}s  link wait {rows[-1]['link_s']:5.1f}s  peak {mx.get_peak_memory()/2**30:.1f} GB  "
          f"compressor {BT.compressor_gb():.1f} GB  own-experts {peer.expert_s:.1f}s  shares {BT.ep_shares(len(HOSTS))}", flush=True)
if BT.PROFILE:
    tot = sum(r["s"] for r in rows)
    print("  components: " + ", ".join(f"{k} {v:.1f}s ({100*v/tot:.0f}%)" for k, v in sorted(BT.TIMES.items(), key=lambda kv: -kv[1])))
print(json.dumps({"rank": RANK, "B_per_rank": B, "steps": STEPS, "s_per_step": float(np.mean([r["s"] for r in rows])),
                  "tok_s_this_rank": B / float(np.mean([r["s"] for r in rows])), "tokens_this_rank": B * STEPS, "world": len(HOSTS), "shares": BT.ep_shares(len(HOSTS)), "GB_per_step": float(np.mean([r["GB"] for r in rows])),
                  "link_s_per_step": float(np.mean([r["link_s"] for r in rows])), "MB_sent_per_step": peer.sent / STEPS / 1e6,
                  "peak_GB": mx.get_peak_memory() / 2**30}), flush=True)
