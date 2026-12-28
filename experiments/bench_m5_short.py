"""Alternate M5 short decode off/on against the published Layer 2 captures.

Run from the repo root: python -m experiments.bench_m5_short
Inputs stay resident. Timings include dispatch, scoring, selection and synchronization.
"""
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix

ROOT = Path(__file__).resolve().parents[1] / "paper/logs/night18/captures"
FLAG = "DEEPINFER_M5_SHORT_MPP"


def replay():
    if not ix._on_m5_gpu() or mx.device_info()["device_name"] != "Apple M5":
        raise SystemExit("This replay requires a base M5 GPU.")
    if any(name.startswith("DEEPINFER_") for name in os.environ):
        raise SystemExit("Unset DEEPINFER_* overrides before replay.")
    print(f"Apple M5, MLX {mx.__version__}")
    attn = SimpleNamespace(
        a=SimpleNamespace(index_n_heads=32, index_head_dim=128, candidate_block_size=8, index_topk=512),
        is_candidate_source=False, uses_candidates=False,
    )
    with np.load(ROOT / "m4-layer2-524288.npz") as source:
        base = source["keys"]
    for prefix in (262144, 393216, 524288):
        extra = "-delta" if prefix < 524288 else ""
        with np.load(ROOT / f"m4-layer2-{prefix}{extra}.npz") as data:
            keys = np.concatenate([base[:prefix // 2], data["keys_tail"]]) if extra else base
            q, w, k = [mx.array(x).view(mx.bfloat16) for x in (data["q"], data["w"], keys)]
            v, truth = mx.array(data["visible"]), data["topk"]
        mx.eval(q, w, k, v)
        for rows in range(1, 9):
            # Check all batches, including the last partial batch. Compare
            # enabled scores to stock slabs before any masking or selection.
            checked = batches = 0
            for i in range(0, len(q), rows):
                s = slice(i, i + rows)
                active = len(q[s]) >= 4
                for enabled in ("0", "1"):
                    os.environ[FLAG] = enabled
                    profile = {}
                    out = ix.run_flash_indexer(attn, q[s], w[s], v[s], k, len(k), None, profile=profile)
                    accelerated = active and enabled == "1"
                    assert profile["dense_mode"] == ["short_m5_mpp" if accelerated else "short_query_fast"]
                    np.testing.assert_array_equal(np.asarray(out), truth[s])
                if active:
                    trimmed = k[:int(mx.max(v[s]).item())]
                    ref = ix._dense_slc_scores(q[s], w[s], trimmed)
                    fast = ix._mpp_dense_scores(q[s], w[s], trimmed)
                    assert mx.array_equal(ref.view(mx.uint16), fast.view(mx.uint16)).item()
                    checked += ref.size
                    batches += 1
            if not checked:
                print(f"{prefix=} {rows=} stock control, IDs match", flush=True)
                continue
            times = [[], []]
            args = (attn, q[:rows], w[:rows], v[:rows], k, len(k), None)
            mx.eval(*args[1:5])
            for j, mode in enumerate([0, 1, 1, 0] * 12):
                os.environ[FLAG] = str(mode)
                start = perf_counter_ns()
                mx.eval(ix.run_flash_indexer(*args))
                elapsed = perf_counter_ns() - start
                if j >= 8:
                    times[mode].append(elapsed / 1e6)
            off, on = map(median, times)
            print(f"{prefix=} {rows=} {checked=} {batches=} {off:.3f} -> {on:.3f} ms ({off / on:.2f}x)", flush=True)


if __name__ == "__main__":
    replay()
