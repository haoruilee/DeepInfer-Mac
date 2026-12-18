"""E7: the long-context indexer on real activations instead of Gaussian keys.

  capture  prefill a real long document (data/long_docs.jsonl, from `datasets.py --long N`) to --tokens,
           timing the prefill (time to first token), and save every indexer layer's inputs from the last
           prefill chunk that reached it (queries, head weights, visible lengths, compressed keys):
             python experiments/e7_indexer_real.py capture --doc 0 --tokens 131072 --out results/e7/cap_128k_d0.npz
           DEEPINFER_FLASH_INDEXER=0 times the exhaustive indexer instead (nothing captured)
  bench    on each capture: the exhaustive indexer against FlashIndexer on the same inputs, layer by layer in
           model order (the candidate layer feeds the later ones), median of --reps; every selected index must
           match. Then the same queries against Gaussian keys with the captured keys' mean and covariance (the
           first 16 kept as sinks), the control the old benchmark used
             python experiments/e7_indexer_real.py bench results/e7/cap_*.npz --out results/e7/bench.json

Reported: milliseconds and exactness per layer, real vs Gaussian speedups at the same T. No FLOP-based
utilisation: pruning skips work, so dense-FLOPs-per-second figures above 100% would only restate the speedup.
This historical harness compares full captured layers with Gaussian-key controls. The later real
524,288-token bounded-prefix experiment uses deepseek_long_frontier.py and releases its Layer-2 inputs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def capture(args):
    import mlx.core as mx

    from deepinfer_mac import LLM
    from deepinfer_mac.model import flash_indexer_mlx as FI

    docs = [json.loads(x) for x in Path(args.docs).read_text(encoding="utf-8").splitlines() if x.strip()]
    rec = docs[args.doc]
    llm = LLM(expert_cache_gb=args.cache_gb)
    text = rec["messages"][-1]["content"]
    ids = llm.encode(text)
    if len(ids) < args.tokens:
        raise SystemExit(f"{rec['id']}: {len(ids)} tokens < --tokens {args.tokens}; pick a longer document")
    ids = ids[: args.tokens]
    flash = FI.flash_indexer_enabled()
    saved: dict[int, dict] = {}
    calls: dict[int, int] = {}
    orig = FI.run_flash_indexer

    def hook(attn, q, w, visible, index_k, T, sh):
        lid = attn.layer_id
        calls[lid] = calls.get(lid, 0) + 1
        if q.shape[0] >= args.min_rows:
            saved[lid] = {"q": q, "w": w, "visible": visible, "index_k": index_k, "T": T}
        return orig(attn, q, w, visible, index_k, T, sh)

    if flash:
        FI.run_flash_indexer = hook
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    llm._prefill(ids, False)
    ttft = time.perf_counter() - t0
    res = {"doc": rec["id"], "tokens": len(ids), "flash": flash, "prefill_s": round(ttft, 2),
           "peak_gib": round(mx.get_peak_memory() / 2**30, 3), "indexer_calls": calls,
           "prefill_chunk": llm.prefill_chunk, "keep_tokens": llm.keep_tokens, "host": os.uname().nodename}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if flash and saved:
        arrays = {}
        for lid, d in saved.items():
            arrays[f"L{lid}_q"] = np.array(d["q"].astype(mx.float32))
            arrays[f"L{lid}_w"] = np.array(d["w"].astype(mx.float32))
            arrays[f"L{lid}_visible"] = np.array(d["visible"]).astype(np.int32)
            arrays[f"L{lid}_k"] = np.array(d["index_k"].astype(mx.float32))
            arrays[f"L{lid}_T"] = np.array(d["T"])
        np.savez(out, meta=np.array(json.dumps(res)), **arrays)
        res["layers"] = {lid: [int(d["q"].shape[0]), int(d["T"])] for lid, d in saved.items()}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def gaussian_like(k: np.ndarray, rng: np.random.Generator):
    """Keys with the same mean and covariance as k (first 16 kept as attention sinks), fp4-quantized like
    the model's: the synthetic control of the earlier benchmark, fitted to this document's keys after RoPE,
    so position structure is what it loses."""
    import mlx.core as mx

    from deepinfer_mac.model.ops import fp4_act_quant

    body = k[16:].astype(np.float64)
    mu = body.mean(axis=0)
    L = np.linalg.cholesky(np.cov(body, rowvar=False) + 1e-6 * np.eye(k.shape[1]))
    parts = [mx.array(k[:16]).astype(mx.bfloat16)]
    for a in range(16, k.shape[0], 65536):
        n = min(65536, k.shape[0] - a)
        z = rng.standard_normal((n, k.shape[1]))
        parts.append(fp4_act_quant(mx.array((mu + z @ L.T).astype(np.float32))).astype(mx.bfloat16))
    out = mx.concatenate(parts, axis=0)
    mx.eval(out)
    return out


def bench(args):
    import mlx.core as mx

    from deepinfer_mac.model.flash_indexer_mlx import run_flash_indexer
    from deepinfer_mac.model.model import Args, Attention, Shared
    from scripts.bench_flash_indexer_extreme import run_baseline_indexer_exact

    root = Path(args.model).expanduser()
    margs = Args.from_dict(json.loads((root / "inference_config.json").read_text()))
    attns = {lid: Attention(margs, lid, mx.load(str(root / "dense" / f"L{lid:02d}.safetensors"))) for lid in margs.index_source_layers}
    rng = np.random.default_rng(0)
    report = {"model": str(root), "reps": args.reps, "captures": {}}
    for cap_path in args.captures:
        z = np.load(cap_path)
        meta = json.loads(str(z["meta"]))
        layers = [lid for lid in margs.index_source_layers if f"L{lid}_q" in z.files]
        inputs = {lid: (mx.array(z[f"L{lid}_q"]).astype(mx.bfloat16), mx.array(z[f"L{lid}_w"]).astype(mx.bfloat16),
                        mx.array(z[f"L{lid}_visible"]), mx.array(z[f"L{lid}_k"]).astype(mx.bfloat16), int(z[f"L{lid}_T"]))
                  for lid in layers}
        synth = {lid: gaussian_like(z[f"L{lid}_k"], rng) for lid in layers}

        def run_all(runner, keyset):
            sh = Shared()
            ms, idx = {}, {}
            for lid in layers:
                q, w, vis, k_real, T = inputs[lid]
                k = k_real if keyset == "real" else synth[lid]
                mx.eval(q, w, vis, k)
                t0 = time.perf_counter()
                out = runner(attns[lid], q, w, vis, k, T, sh)
                mx.eval(out)
                ms[lid] = (time.perf_counter() - t0) * 1000
                idx[lid] = np.sort(np.array(out), axis=-1)
            return ms, idx

        res = {"meta": meta, "layers": {lid: {"rows": int(inputs[lid][0].shape[0]), "T": inputs[lid][4]} for lid in layers}}
        for keyset in ("real", "gaussian"):
            run_all(run_baseline_indexer_exact, keyset)  # warm-up / JIT
            run_all(run_flash_indexer, keyset)
            times = {"baseline": [], "flash": []}
            mism = {}
            peak = {}
            for name, runner in (("baseline", run_baseline_indexer_exact), ("flash", run_flash_indexer)):
                gc.collect()
                mx.clear_cache()
                mx.reset_peak_memory()
                for _ in range(args.reps):
                    ms, idx = run_all(runner, keyset)
                    times[name].append(ms)
                    if name == "baseline":
                        ref = idx
                    else:
                        for lid in layers:
                            mism[lid] = mism.get(lid, 0) + int(np.sum(idx[lid] != ref[lid]))
                peak[name] = round(mx.get_peak_memory() / 2**20, 1)
            med = {name: {lid: float(np.median([t[lid] for t in ts])) for lid in layers} for name, ts in times.items()}
            tot = {name: sum(v.values()) for name, v in med.items()}
            res[keyset] = {"ms_per_layer": {n: {str(l): round(v, 2) for l, v in d.items()} for n, d in med.items()},
                           "total_ms": {n: round(v, 2) for n, v in tot.items()},
                           "speedup": round(tot["baseline"] / tot["flash"], 3),
                           "mismatched_indices": {str(l): v for l, v in mism.items()}, "exact": all(v == 0 for v in mism.values()),
                           "peak_mib": peak}
            print(f"{Path(cap_path).name} [{keyset}] baseline {tot['baseline']:.1f} ms  flash {tot['flash']:.1f} ms  "
                  f"x{tot['baseline'] / tot['flash']:.2f}  mismatches {sum(mism.values())}", flush=True)
        res["gaussian_overstates_speedup_by"] = round(res["gaussian"]["speedup"] / res["real"]["speedup"], 3)
        report["captures"][Path(cap_path).name] = res
        inputs = synth = None
        gc.collect()
        mx.clear_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    bad = [c for c, r in report["captures"].items() if not r.get("real", {}).get("exact", False)]
    print(f"-> {args.out}" + (f"; NOT EXACT on {bad}" if bad else "; every selected index matched"))
    if bad:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--docs", default=str(REPO / "experiments/data/long_docs.jsonl"))
    c.add_argument("--doc", type=int, default=0)
    c.add_argument("--tokens", type=int, default=65536)
    c.add_argument("--min-rows", type=int, default=64, help="ignore indexer calls with fewer query rows (decode)")
    c.add_argument("--cache-gb", type=float, default=float(os.environ.get("CACHE_GB", "4")))
    c.add_argument("--out", required=True)
    b = sub.add_parser("bench")
    b.add_argument("captures", nargs="+")
    b.add_argument("--model", default=os.environ.get("DEEPINFER_HF_MODEL_DIR", "~/models/dsv41-mac"))
    b.add_argument("--reps", type=int, default=3)
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    capture(args) if args.cmd == "capture" else bench(args)


if __name__ == "__main__":
    main()
