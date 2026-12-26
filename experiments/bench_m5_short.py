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

from deepinfer_mac.model.flash_indexer_mlx import run_flash_indexer

ROOT = Path(__file__).resolve().parents[1] / "paper/logs/night18/captures"
FLAG = "DEEPINFER_M5_SHORT_MPP"


def replay():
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
        for rows in (1, 2, 4, 8):
            # Check the full capture in batches, then time a fixed batch with a partial last tile.
            for enabled in ("0", "1"):
                os.environ[FLAG] = enabled
                for i in range(0, len(q), rows):
                    s = slice(i, i + rows)
                    profile = {}
                    out = run_flash_indexer(attn, q[s], w[s], v[s], k, len(k), None, profile=profile)
                    assert profile.get("m5_short_mpp_rows", 0) == rows * int(enabled)
                    np.testing.assert_array_equal(np.asarray(out), truth[s])
            times = [[], []]
            args = (attn, q[:rows], w[:rows], v[:rows], k, len(k), None)
            mx.eval(*args[1:5])
            for j, mode in enumerate([0, 1, 1, 0] * 12):
                os.environ[FLAG] = str(mode)
                start = perf_counter_ns()
                mx.eval(run_flash_indexer(*args))
                elapsed = perf_counter_ns() - start
                if j >= 8:
                    times[mode].append(elapsed / 1e6)
            off, on = map(median, times)
            print(f"{prefix=} {rows=} {off:.3f} -> {on:.3f} ms ({off / on:.2f}x)", flush=True)


if __name__ == "__main__":
    replay()
