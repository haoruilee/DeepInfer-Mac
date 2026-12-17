"""Isolate certified screening vs tiled dense scoring under controlled query overlap."""
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model.flash_indexer_mlx import _dense_slab, run_flash_indexer
from deepinfer_mac.model.ops import fp4_act_quant


def main(path):
    rows, keys = 256, 262144
    a = SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                        candidate_block_size=8, candidate_topk_blocks=2048)
    attn = SimpleNamespace(a=a, uses_candidates=False, is_candidate_source=False)
    rng = np.random.default_rng(73)

    def normal(n):
        return rng.standard_normal(n, dtype=np.float32)

    def quant(x):
        return fp4_act_quant(mx.array(x).astype(mx.bfloat16)).astype(mx.bfloat16)

    k = quant(normal((keys, 128)))
    vis = keys - (rows - 1 - mx.arange(rows)) // 2
    base = normal((1, 32, 128))
    noise = normal((rows, 32, 128))
    weights = normal((1, 32))
    records = []
    for rho in (0., .5, .7, .85, .95):
        q = quant(np.sqrt(rho) * base + np.sqrt(1 - rho) * noise)
        w = mx.broadcast_to(mx.array(weights).astype(mx.bfloat16), (rows, 32))
        mx.eval(q, w, k, vis)
        for trial in range(3):
            profile = {}
            times = {}
            for mode in (["dense", "adaptive"] if trial % 2 else ["adaptive", "dense"]):
                start = perf_counter()
                if mode == "dense":
                    ref, _ = _dense_slab(q, w, vis, k, 512, False, 2048, 8, False, None)
                    mx.eval(ref)
                else:
                    idx = run_flash_indexer(attn, q, w, vis, k, keys, None, profile=profile)
                    mx.eval(idx)
                times[mode] = perf_counter() - start
            assert mx.array_equal(idx, ref).item()
            if trial:
                records.append(dict(rho=rho, **times, profile=profile))
                print(records[-1], flush=True)
    path.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
