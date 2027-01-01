"""Time alternate partition counts on identical BF16 scores. Print one record per shape."""
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from unpack_frontier_captures import DEFAULT, unpack


def select(scores, vis, parts):
    if not parts:
        return ix.radix_topk_sorted(scores, vis, 512)
    if parts == 8:
        return ix._packed_radix_topk(scores, vis, 512)
    rows, keys = scores.shape
    width = (keys + parts - 1) // parts
    assert 512 <= width <= 65536  # positions within a partition are 16-bit
    params = mx.array([512, parts, width], mx.int32)
    packed = ix._radix_topk_kernel(True, "pack")(
        inputs=[scores, vis, params], grid=(rows * parts * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, parts * 512)], output_dtypes=[mx.uint32],
    )[0]
    return ix._radix_topk_kernel(True, "merge")(
        inputs=[packed, vis, params], grid=(rows * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, 512)], output_dtypes=[mx.int32],
    )[0]


def trial(inputs, rows, counts, repeats=18):
    q, w, keys, visible, truth = inputs
    vis = visible[-rows:]
    scores = ix._dense_slc_scores(q[-rows:], w[-rows:], keys)
    mx.eval(scores, vis)
    known = truth[-rows:]
    times = {p: [] for p in counts}
    peaks = {p: [] for p in counts}
    for i in range(-4, repeats):
        # Rotate every other trial and reverse within each adjacent pair.
        start = i // 2 % len(counts)
        order = counts[start:] + counts[:start]
        for p in (order[::-1] if i % 2 else order):
            mx.synchronize()
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            t = perf_counter_ns()
            ids = select(scores, vis, p)
            mx.eval(ids)
            delta = perf_counter_ns() - t
            peak = mx.get_peak_memory() - before
            np.testing.assert_array_equal(np.asarray(ids), known)
            if i >= 0:
                times[p].append(round(delta / 1e3, 2))
                peaks[p].append(peak)
            del ids
    return dict(rows=rows, keys=len(keys), med={p: round(median(t), 2) for p, t in times.items()},
                us=times, peaks=peaks, ids=rows * 512)


if __name__ == "__main__":
    assert mx.device_info()["device_name"] == "Apple M4 Pro" and mx.default_device() == mx.gpu
    assert not any(k.startswith("DEEPINFER_") for k in os.environ)
    mx.set_cache_limit(96 << 20)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        unpack(DEFAULT, root)
        for prefix in (262144, 393216, 524288):
            with np.load(root / f"m4-layer2-{prefix}.npz", allow_pickle=False) as data:
                inputs = (*(mx.array(data[k]).view(mx.bfloat16) for k in ("q", "w", "keys")),
                          mx.array(data["visible"]), data["topk"])
            mx.eval(*inputs[:-1])
            counts = [0, 5, 6, 8, 10, 12, 16, 24]
            if prefix != 524288:
                counts.insert(1, 4)
            for r in (9, 12, 16, 17, 24, 32):
                print(json.dumps(trial(inputs, r, counts)), flush=True)
