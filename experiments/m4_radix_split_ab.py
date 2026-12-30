"""M4, M1 Max, M2 Max and M5 Pro: paired selector and full indexer replays, no checkpoint required.

From the repo root: python experiments/m4_radix_split_ab.py --pairs 20
The full replay isolates short dense scoring (M4: 2–8 rows, M2 Max: 1–8)
and its interaction with packed selection. M1 Max and M5 Pro keep the stock scorer.
M1 Max opts into packed top-512 selection for 9–16 rows and 131072–262272 keys.
Selector timings share the same BF16 scores.
Run in a fresh process with PYTHONPATH=. or an editable install.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from unpack_frontier_captures import DEFAULT, unpack

CHIPS = {"Apple M4": "M4", "Apple M1 Max": "M1_MAX", "Apple M2 Max": "M2_MAX", "Apple M5 Pro": "M5_PRO"}
SHORT_DENSE_MIN_ROWS = {"Apple M4": 2, "Apple M2 Max": 1}


def switches(device, mode):
    chip = CHIPS[device]
    os.environ[f"DEEPINFER_{chip}_RADIX_SPLIT"] = "1" if mode in ("split", "combined") else "0"
    if device in SHORT_DENSE_MIN_ROWS:
        os.environ[f"DEEPINFER_{chip}_SHORT_DENSE"] = "1" if mode in ("short_dense", "combined") else "0"


def measure(fn, truth, pairs, **meta):
    modes = ("stock", "split")
    first = SHORT_DENSE_MIN_ROWS.get(meta["device"])
    if meta["part"] == "indexer" and first is not None and first <= meta["rows"] <= 8:
        modes += ("short_dense", "combined")
    times = {m: [] for m in modes}
    peaks = dict.fromkeys(modes, 0)
    for i in range(-4, pairs):
        for mode in modes if i % 2 == 0 else modes[::-1]:
            switches(meta["device"], mode)
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            ids = fn()
            mx.eval(ids)
            us = (perf_counter_ns() - start) / 1000
            extra = mx.get_peak_memory() - before
            np.testing.assert_array_equal(np.asarray(ids), truth)
            del ids
            if i >= 0:
                times[mode].append(round(us, 1))
                peaks[mode] = max(peaks[mode], extra)
    print(json.dumps(dict(**meta, pairs=pairs, median_us={m: round(median(t), 2) for m, t in times.items()},
                          peak_extra_bytes=peaks, exact=True, trials_us=times)), flush=True)


def replay(path, rows, pairs, *, trim=False):
    with np.load(path, allow_pickle=False) as data:
        q, w = [mx.array(data[name][-rows:]).view(mx.bfloat16) for name in ("q", "w")]
        keys = mx.array(data["keys"]).view(mx.bfloat16)
        vis = mx.array(data["visible"][-rows:], mx.int32)
        truth = data["topk"][-rows:]
        if trim:
            keys = keys[:int(data["visible"][-rows:].max())]
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                           candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    mx.eval(q, w, keys, vis)
    meta = dict(capture=path.name, rows=rows, keys=len(keys), mlx=mx.__version__,
                device=mx.device_info()["device_name"])
    # Each replay constructs its reference scores with both opt-ins off.
    switches(meta["device"], "stock")
    scores = ix._dense_slc_scores(q, w, keys)
    mx.eval(scores)
    # Compare with both the stock tiled path and the published ordered IDs, outside timing.
    baseline = np.asarray(ix.radix_topk_sorted(scores, vis, 512))
    np.testing.assert_array_equal(baseline, truth)
    del baseline
    measure(lambda x=scores: ix.radix_topk_sorted(x, vis, 512), truth, pairs, part="select", **meta)
    del scores
    measure(lambda: ix.run_flash_indexer(attn, q, w, vis, keys, len(keys), None), truth, pairs,
            part="indexer", **meta)


if __name__ == "__main__":
    device = mx.device_info().get("device_name")
    m1_max = device == "Apple M1 Max"
    m5_pro = device == "Apple M5 Pro"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--rows", type=int, nargs="+", choices=range(9, 17) if m1_max else range(1, 17 if m5_pro else 33),
                        default=[9, 12, 16] if m1_max else [1, 2, 4, 8, 9, 16] if m5_pro else [1, 8, 9, 16, 32],
                        help="M1 Max: 9–16 rows (default: 9, 12, 16)" if m1_max else None)
    args = parser.parse_args()
    if args.pairs <= 0 or args.pairs % 2:
        parser.error("use a positive even number of pairs for AB/BA")
    if device not in CHIPS or mx.default_device() != mx.gpu:
        parser.error("the opt-in paths require base M4, M1 Max, M2 Max or M5 Pro Metal")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        parser.error("unset DEEPINFER_* overrides before comparing")
    mx.set_cache_limit(96 << 20)
    with TemporaryDirectory() as tmp:
        unpack(DEFAULT, Path(tmp))
        for prefix in (262144, 393216, 524288):
            for count in args.rows:
                replay(Path(tmp) / f"m4-layer2-{prefix}.npz", count, args.pairs)
        # A non-multiple of eight, using the same visibility limit as the
        # coherent16 capture. Report separately from the full-width inputs.
        if 16 in args.rows:
            replay(Path(tmp) / "m4-layer2-393216-coherent16.npz", 16, args.pairs, trim=True)
