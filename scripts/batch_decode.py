"""Lockstep batched decode (deepinfer_mac/batch.py): correctness against single-sequence decode, then
aggregate throughput at several batch sizes.

  check: prefill one prompt, decode N greedy tokens with Transformer.forward, and feed the same
         tokens to a batch of identical rows; every row's logits must match the single path.
  speed: B rows sampled at temperature 1.0 (distinct seeds) diverge from the shared prompt; per
         step: wall time, expert GB read, SSD wait.

Usage: batch_decode.py [check|speed] [B,B,...] [STEPS]   env CACHE_GB=4.5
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

MODE = sys.argv[1] if len(sys.argv) > 1 else "check"
BS = [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else "4").split(",")]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
PROMPT = "Write a detailed essay on the history of tea in China, Japan and Britain."

llm = LLM(expert_cache_gb=float(os.environ.get("CACHE_GB", "4.5")))
model, store = llm.model, llm.weights.experts
ids, _ = llm.chat_prompt([{"role": "user", "content": PROMPT}])


def fresh():
    llm.reset()
    st, logits, _, _ = llm._prefill(ids, False)
    mx.eval(logits)
    return st, logits


if MODE == "check":
    st, logits = fresh()
    B = BS[0]
    bs = BT.BatchState(model, st, B, STEPS + 2)
    tok = int(np.argmax(np.array(logits[-1])))
    worst, agree = 0.0, 0
    for i in range(STEPS):
        single = np.array(model.forward(st, [tok])[-1])
        batched = np.array(BT.step(model, bs, [tok] * B))
        diff = float(np.abs(batched - single[None]).max())
        same = int((batched.argmax(-1) == single.argmax()).all())
        worst, agree = max(worst, diff), agree + same
        top2 = np.sort(single)[-2:]
        ls = single - single.max(); ls -= np.log(np.exp(ls).sum())
        lb = batched[0] - batched[0].max(); lb -= np.log(np.exp(lb).sum())
        kl = float((np.exp(ls) * (ls - lb)).sum())
        rows_same = float(np.abs(batched - batched[:1]).max())
        print(f"step {i}: token {tok:6d}  max|logit diff| {diff:.4f}  argmax agree {bool(same)}  "
              f"top1-top2 margin {top2[1]-top2[0]:.3f}  KL {kl:.5f}  row spread {rows_same:.4f}", flush=True)
        tok = int(single.argmax())
    print(json.dumps({"check": "batch-vs-single", "B": B, "steps": STEPS, "max_abs_logit_diff": worst, "argmax_agree": agree}))
    sys.exit(0 if agree == STEPS else 1)

if MODE == "nll":
    # teacher-force a fixed text through both paths; equal mean NLL = equal quality
    ref = llm.encode((Path(__file__).resolve().parent.parent / "docs" / "architecture.md").read_text())[:STEPS]
    lp = lambda z: z - z.max(-1, keepdims=True) - np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True))  # noqa: E731
    for B in BS:
        st, logits = fresh()
        bs = BT.BatchState(model, st, B, len(ref) + 2)
        first = lp(np.array(logits[-1]))
        nll_s, nll_b = [-first[ref[0]]], [-first[ref[0]]]
        for i in range(len(ref) - 1):
            s1 = lp(np.array(model.forward(st, [ref[i]])[-1]))
            b1 = lp(np.array(BT.step(model, bs, [ref[i]] * B)))
            nll_s.append(-s1[ref[i + 1]])
            nll_b.append(-float(b1[:, ref[i + 1]].mean()))
        ds = np.array(nll_b) - np.array(nll_s)
        print(json.dumps({"check": "nll", "B": B, "tokens": len(ref), "nll_single": float(np.mean(nll_s)),
                          "nll_batch": float(np.mean(nll_b)), "diff_mean": float(ds.mean()),
                          "diff_se": float(ds.std() / np.sqrt(len(ds))), "mean_abs_token_diff": float(np.abs(ds).mean()),
                          "per_token_batch": [round(float(v), 3) for v in nll_b[:16]]}), flush=True)
    sys.exit(0)

for B in BS:
    st, logits = fresh()
    bs = BT.BatchState(model, st, B, STEPS + 2)
    rngs = [np.random.default_rng(1000 + r) for r in range(B)]
    lg = np.array(logits[-1])
    toks = []
    for r in range(B):
        p = np.exp(lg - lg.max())
        toks.append(int(rngs[r].choice(len(p), p=p / p.sum())))
    rows = []
    for i in range(STEPS):
        s0, t0 = dict(store.stats), time.perf_counter()
        out = BT.step(model, bs, toks)
        lgb = np.array(out)
        dt = time.perf_counter() - t0
        s = store.stats
        z = np.exp(lgb - lgb.max(-1, keepdims=True))
        z /= z.sum(-1, keepdims=True)
        toks = [int(rngs[r].choice(z.shape[1], p=z[r])) for r in range(B)]
        rows.append({"step": i, "s": dt, "union": None, "GB": (s["bytes"] - s0["bytes"]) / 1e9, "wait_s": s["wait_s"] - s0["wait_s"]})
        print(f"B={B:5d} step {i}: {dt:6.1f}s  {B/dt:6.2f} tok/s  experts {rows[-1]['GB']:6.1f} GB  "
              f"SSD wait {rows[-1]['wait_s']:5.1f}s  peak {mx.get_peak_memory()/2**30:.1f} GB", flush=True)
    if BT.PROFILE:
        tot = sum(r["s"] for r in rows)
        print("  components over all steps: " + ", ".join(f"{k} {v:.1f}s ({100*v/tot:.0f}%)" for k, v in sorted(BT.TIMES.items(), key=lambda kv: -kv[1])), flush=True)
        BT.TIMES.clear()
    steady = rows[len(rows) // 2:]  # second half: the rows have diverged
    t = float(np.mean([r["s"] for r in steady]))
    print(json.dumps({"B": B, "steps": STEPS, "s_per_step": t, "tok_s": B / t,
                      "GB_per_step": float(np.mean([r["GB"] for r in steady])),
                      "wait_per_step": float(np.mean([r["wait_s"] for r in steady])),
                      "state_GB": bs.nbytes() / 1e9, "peak_GB": mx.get_peak_memory() / 2**30}), flush=True)
    del bs
