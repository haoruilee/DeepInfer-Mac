"""Replay L20 and its candidate consumers without downloading model weights.

PYTHONPATH=. python experiments/m5_candidates_ab.py --keys 131072 262144
Use --capture path/to/m4-layer2-262144.npz for a single-layer Layer 2 proxy.
Neither input mode replays a real L20 capture. Use --modes dense new split
to include a diagnostic pass that separates certificate submission, host
wait and the remaining indexer wall time. Timings are not GPU timestamps.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import _m5_candidates as m5
from deepinfer_mac.model.flash_indexer_mlx import run_flash_indexer
from deepinfer_mac.model.model import Args, Shared
from deepinfer_mac.model.ops import Rope, fp4_act_quant, rope_tail
from scripts.indexer_trace import synthesize_keys_chunked


def layer(lid):
    return SimpleNamespace(a=Args(), layer_id=lid, is_candidate_source=lid == 20, uses_candidates=lid > 20)


def trace(rows, n):
    """Repeat 64 measured query/weight rows before RoPE. Only the 16 sink keys are measured."""
    a = Args()
    rope = Rope(a.rope_head_dim, a.original_seq_len, a.compress_rope_theta, a.rope_factor, a.beta_fast, a.beta_slow)
    pos = mx.arange(n - rows, n)
    layers = []
    with np.load("paper/logs/real_indexer_subspace_compact.npz", allow_pickle=False) as data:
        keys = synthesize_keys_chunked(
            n, 1, *(data["L20_k_pre_" + t] for t in ("sinks", "mu", "chol")),
            SimpleNamespace(rope=rope), np.random.default_rng(42), dtype=np.float64,
        )
        for lid in (20, 24, 28, 32, 36):
            def repeat(name):
                x = data[f"L{lid}_{name}"]
                return mx.array(x[np.arange(rows) % len(x)])
            q = fp4_act_quant(rope_tail(repeat("q_raw"), rope.cos_sin(pos), 64)).astype(mx.bfloat16)
            layers.append((layer(lid), q, repeat("w").astype(mx.bfloat16)))
    return layers, keys, pos + 1, None


def capture(path):
    with np.load(path, allow_pickle=False) as data:
        q, w, keys = (mx.array(data[name]).view(mx.bfloat16) for name in ("q", "w", "keys"))
        return [(layer(20), q, w)], keys, mx.array(data["visible"], mx.int32), data["topk"]


def measure(case, inputs, reps, modes):
    layers, keys, visible, truth = inputs
    mx.eval(keys, visible, *[x for _, q, w in layers for x in (q, w)])
    runs = {mode: [] for mode in modes}
    reference = None
    paths = {}
    diagnostics = []
    checks = []

    def timed_status(q, keys):
        # Only the diagnostic pass forces an explicit async submission.
        # Include graph construction in submit. The host wait includes GPU
        # work still pending, so it cannot isolate pure API overhead.
        begin = perf_counter()
        status = m5.rejection_code(q, keys)
        mx.async_eval(status)
        queued = perf_counter()
        code = status.item()
        checks.append((queued - begin, perf_counter() - queued, code))
        return code

    for trial in range(-2, reps):
        for mode in (modes if trial % 2 == 0 else reversed(modes)):
            os.environ["DEEPINFER_M5_DENSE"] = "1" if mode in ("dense", "both") else "0"
            os.environ["DEEPINFER_M5_CANDIDATES"] = "1" if mode in ("new", "both", "split") else "0"
            os.environ["DEEPINFER_L20_BLOCK_FIRST"] = "1" if mode == "block_first" else "0"
            sh, profile, outputs = Shared(), {}, []
            mx.synchronize()
            base = mx.get_active_memory()
            mx.reset_peak_memory()
            checks.clear()
            with patch.object(m5, "_host_status", timed_status if mode == "split" else m5._host_status):
                start = perf_counter()
                for attn, q, w in layers:
                    idx = run_flash_indexer(attn, q, w, visible, keys, len(keys), sh, profile=profile)
                    outputs.append(idx)
                    if attn.is_candidate_source:
                        mx.eval(idx, sh.candidate_blocks)
                        l20 = perf_counter() - start
                        outputs.append(sh.candidate_blocks)
                    else:
                        mx.eval(idx)
                elapsed = perf_counter() - start
            peak = (mx.get_peak_memory() - base) / (1 << 20)
            if reference is None:
                reference = [np.array(x) for x in outputs]
            if truth is not None:
                np.testing.assert_array_equal(np.asarray(idx), truth)
            for x, ref in zip(outputs, reference):
                np.testing.assert_array_equal(np.asarray(x), ref)
            paths[mode] = profile.get("dense_mode", [])
            if trial >= 0:
                runs[mode].append([l20 * 1000, elapsed * 1000, peak])
                if mode == "split":
                    submit = sum(x[0] for x in checks)
                    wait = sum(x[1] for x in checks)
                    diagnostics.append([len(checks), sum(x[2] != 0 for x in checks),
                                        1000 * submit, 1000 * wait, 1000 * (elapsed - submit - wait)])
            del idx, outputs, sh
    for mode, samples in runs.items():
        detail = {}
        if mode == "split":
            detail["certificate_columns"] = ["calls", "rejections", "submit_ms", "wait_ms", "indexer_excl_cert_ms"]
            detail["certificate_samples"] = np.round(diagnostics, 4).tolist()
            detail["certificate_median"] = np.round(np.median(diagnostics, axis=0), 4).tolist()
        workload = "layer2_proxy_only" if truth is not None else "compact_trace_derived_five_calls"
        print(json.dumps(dict(case=case, workload=workload, rows=len(visible), keys=len(keys),
                              mode=mode, path=paths[mode], **detail,
                              dual_ms_total_ms_peak_mib=np.round(samples, 3).tolist(),
                              median=np.round(np.median(samples, axis=0), 3).tolist(),
                              max_peak_mib=round(max(x[2] for x in samples), 3))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--keys", nargs="+", type=int, default=[131072])
    parser.add_argument("--capture", type=Path, nargs="+")
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--modes", nargs="+", default=["auto", "dense", "new"],
                        choices=["auto", "dense", "block_first", "new", "both", "split"])
    args = parser.parse_args()
    if args.reps < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Use positive reps and distinct modes")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        parser.error("Run in a clean environment without DEEPINFER_* overrides")
    mx.set_cache_limit(192 << 20)
    if args.capture:
        for path in args.capture:
            measure(path.name, capture(path), args.reps, args.modes)
    else:
        for n in args.keys:
            measure("compact_trace", trace(args.rows, n), args.reps, args.modes)
