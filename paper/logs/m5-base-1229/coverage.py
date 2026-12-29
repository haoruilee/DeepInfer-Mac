"""Tile every Layer 2 query into batches of 1..16, including each short final batch."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from m5_pro_verify_dispatch import compare, observe


def check(path):
    with np.load(path, allow_pickle=False) as data:
        q, w, keys = [mx.array(data[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        visible = mx.array(data["visible"], mx.int32)
        truth = data["topk"]
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                           candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    for batch in range(1, 17):
        widths = []
        ids = scores = 0
        for start in range(0, len(q), batch):
            rows = slice(start, start + batch)

            def run():
                return ix.run_flash_indexer(attn, q[rows], w[rows], visible[rows], keys, len(keys), None)

            stock, (a,) = observe(run, False)
            split, (b,) = observe(run, True)
            stats = compare(a, b)
            assert stats["packed"] == 1
            for result in (stock, split):
                np.testing.assert_array_equal(np.asarray(result), truth[rows])
            widths.append(stats["width"])
            ids += stats["equal_ids"]
            scores += stats["equal_bf16"]
        assert ids == truth.size
        print(json.dumps(dict(capture=path.name, batch=batch, batches=len(widths), rows=len(q),
                              min_width=min(widths), max_width=max(widths), equal_ids=ids,
                              equal_bf16=scores)), flush=True)


if __name__ == "__main__":
    if mx.default_device() != mx.gpu or mx.device_info()["device_name"] != "Apple M5":
        raise SystemExit("Requires base M5 Metal")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        raise SystemExit("Unset DEEPINFER_* overrides")
    mx.set_cache_limit(96 << 20)
    for prefix in (262144, 393216, 524288):
        check(Path(sys.argv[1]) / f"m4-layer2-{prefix}.npz")
