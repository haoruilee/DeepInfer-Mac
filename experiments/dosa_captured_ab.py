"""Replay the certified DoSA dispatcher on published real DeepSeek index inputs."""

import argparse
import json
import os
from statistics import median
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from unpack_frontier_captures import DEFAULT, unpack

MODES = {
    "tiled": {"DEEPINFER_DOSA_MIN_KEYS": str(1 << 30), "DEEPINFER_DENSE_MODE": "tiled"},
    "block": {"DEEPINFER_DOSA_MIN_KEYS": str(1 << 30), "DEEPINFER_DENSE_MODE": "block"},
    "chunked": {"DEEPINFER_DOSA_MIN_KEYS": str(1 << 30), "DEEPINFER_DENSE_MODE": "chunked"},
    "chunked_online": {"DEEPINFER_DOSA_MIN_KEYS": str(1 << 30), "DEEPINFER_DENSE_MODE": "chunked_online"},
    "default": {"DEEPINFER_DENSE_MODE": "auto", "DEEPINFER_DOSA_POLICY": "auto"},
    "m2_packed_q": {"DEEPINFER_DENSE_MODE": "auto", "DEEPINFER_DOSA_POLICY": "auto", "DEEPINFER_M2_PACKED_Q": "1"},
    "m2_max_packed_q": {"DEEPINFER_DENSE_MODE": "auto", "DEEPINFER_DOSA_POLICY": "auto", "DEEPINFER_M2_MAX_PACKED_Q": "1"},
    "legacy": {"DEEPINFER_DENSE_MODE": "tiled", "DEEPINFER_DOSA_POLICY": "legacy"},
    "early": {"DEEPINFER_DOSA_MIN_KEYS": "65536", "DEEPINFER_DENSE_MODE": "auto", "DEEPINFER_DOSA_POLICY": "auto"},
    "force": {"DEEPINFER_DOSA_MIN_KEYS": "1", "DEEPINFER_DOSA_POLICY": "force"},
    "dosa_pp": {"DEEPINFER_DOSA_PP": "1"},
    "dosa_pp_hybrid": {"DEEPINFER_DOSA_PP": "hybrid"},
    "block_recompute": {"DEEPINFER_DOSA_MIN_KEYS": str(1 << 30), "DEEPINFER_DENSE_MODE": "tiled", "DEEPINFER_BLOCK_PRESCREEN": "recompute"},
}
_MANAGED_ENV = (
    "DEEPINFER_M2_PACKED_Q",
    "DEEPINFER_M2_MAX_PACKED_Q",
    "DEEPINFER_DOSA_MIN_KEYS",
    "DEEPINFER_DENSE_MODE",
    "DEEPINFER_DENSE_CHUNK_KEYS",
    "DEEPINFER_DOSA_POLICY",
    "DEEPINFER_DOSA_ANCHORS",
    "DEEPINFER_DOSA_SEED_K",
    "DEEPINFER_DOSA_P",
    "DEEPINFER_DOSA_L20_P",
    "DEEPINFER_DOSA_CAP_FRAC",
    "DEEPINFER_DOSA_RECOVERY",
    "DEEPINFER_BLOCK_PRESCREEN",
    "DEEPINFER_DOSA_PP",
)
CAPTURES = (
    "m3-layer2-32768.npz", "m4-layer2-262144.npz", "m4-layer2-393216.npz",
    "m4-layer2-393216-coherent16.npz", "m4-layer2-524288.npz",
)


def _apply_env(overrides: dict[str, str]):
    for key in _MANAGED_ENV:
        os.environ.pop(key, None)
    for key, val in overrides.items():
        if val is not None:
            os.environ[key] = str(val)


def measure(path, reps, mode_specs, chunk_keys=None):
    with np.load(path, allow_pickle=False) as raw:
        q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        visible = mx.array(raw["visible"], mx.int32)
        truth = mx.array(raw["topk"], mx.int32)
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=truth.shape[1], index_n_heads=32,
                           index_head_dim=128, candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    mx.eval(q, w, keys, visible, truth)
    mode_names = list(mode_specs)
    rows = {mode: [] for mode in mode_names}
    reference = None
    for repeat in range(-1, reps):
        order = list(mode_names) if repeat % 2 else list(reversed(mode_names))
        if repeat == -1:
            order = list(mode_names)  # Establish the dense reference before dispatcher arms.
        for mode in order:
            env = dict(mode_specs[mode])
            if chunk_keys is not None and "DEEPINFER_DENSE_CHUNK_KEYS" not in env:
                env["DEEPINFER_DENSE_CHUNK_KEYS"] = str(chunk_keys)
            _apply_env(env)
            profile = {}
            mx.reset_peak_memory()
            start = perf_counter()
            selected = ix.run_flash_indexer(attn, q, w, visible, keys, len(keys), None, profile=profile)
            mx.eval(selected)
            elapsed = perf_counter() - start
            if reference is None:
                reference = selected
            if repeat >= 0:
                sel_np = np.asarray(selected)
                tru_np = np.asarray(truth)
                rec_vals = [
                    len(set(int(x) for x in sel_np[i] if x >= 0) & set(int(x) for x in tru_np[i] if x >= 0))
                    / max(1, int((tru_np[i] >= 0).sum()))
                    for i in range(sel_np.shape[0])
                ]
                rows[mode].append(dict(ms=elapsed * 1000, profile=profile, peak_mlx_bytes=mx.get_peak_memory(),
                    truth_mismatches=int(mx.sum(selected != truth).item()),
                    dense_mismatches=int(mx.sum(selected != reference).item()),
                    set_recall=float(np.mean(rec_vals))))
    for mode, trials in rows.items():
        print(json.dumps(dict(capture=path.name, mode=mode, queries=len(q), keys=len(keys), topk=truth.shape[1],
                              median_ms=median(r["ms"] for r in trials),
                              min_ms=min(r["ms"] for r in trials),
                              max_ms=max(r["ms"] for r in trials),
                              peak_mlx_bytes=max(r["peak_mlx_bytes"] for r in trials),
                              set_recall=float(np.mean([r["set_recall"] for r in trials])),
                              exact_dense=all(r["dense_mismatches"] == 0 for r in trials),
                              exact_capture=all(r["truth_mismatches"] == 0 for r in trials),
                              trials=trials)), flush=True)


def _build_policy_sweep_modes():
    specs = {"dense_tiled": MODES["tiled"], "dense_chunked": MODES["chunked"]}
    for anchors in (4, 8):
        for seed_k in (2048, 4096):
            for p_val in (18, 20, 22):
                name = f"force_a{anchors}_s{seed_k}_p{p_val}"
                specs[name] = {
                    "DEEPINFER_DOSA_MIN_KEYS": "1",
                    "DEEPINFER_DOSA_POLICY": "force",
                    "DEEPINFER_DOSA_ANCHORS": str(anchors),
                    "DEEPINFER_DOSA_SEED_K": str(seed_k),
                    "DEEPINFER_DOSA_P": str(p_val),
                }
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", action="append", choices=CAPTURES)
    p.add_argument("--mode", action="append", choices=tuple(MODES),
                   help="subset of modes to run (default: tiled, chunked, default, early)")
    p.add_argument("--chunk-keys", type=int, default=None,
                   help="override DEEPINFER_DENSE_CHUNK_KEYS for chunked dense modes")
    p.add_argument("--policy-sweep", action="store_true",
                   help="sweep anchors={4,8} x seed_k={2048,4096} x P={18,20,22} vs dense")
    p.add_argument("--reps", type=int, default=4)
    args = p.parse_args()
    if args.reps < 1:
        p.error("reps must be positive")
    if args.policy_sweep:
        mode_specs = _build_policy_sweep_modes()
    elif args.mode:
        mode_specs = {m: MODES[m] for m in args.mode}
    else:
        mode_specs = {m: MODES[m] for m in ("tiled", "chunked", "default", "early")}
    mx.set_cache_limit(512 << 20)
    with TemporaryDirectory(prefix="deepinfer-index-") as directory:
        out = Path(directory)
        unpack(DEFAULT, out)
        for capture in args.capture or CAPTURES:
            measure(out / capture, args.reps, mode_specs, chunk_keys=args.chunk_keys)


if __name__ == "__main__":
    main()
