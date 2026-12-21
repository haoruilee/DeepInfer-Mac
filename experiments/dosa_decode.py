"""Time one local rank's long-context scoring, Top-K and winner packing (no network)."""
import argparse
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.batch import Mesh
from deepinfer_mac.model.flash_indexer_mlx import distributed_index_topk, run_flash_indexer
from deepinfer_mac.model.ops import fp4_act_quant


def sample(shape):
    return fp4_act_quant(mx.random.normal(shape).astype(mx.bfloat16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed", action="store_true", help="benchmark mixed short/long decode batches (#24)")
    parser.add_argument("--reps", type=int, default=8)
    args = parser.parse_args()
    mx.random.seed(634)
    mesh = Mesh(0, ["localhost"])
    a = SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                        candidate_block_size=8, candidate_topk_blocks=2048)
    attn = SimpleNamespace(a=a, uses_candidates=False, is_candidate_source=False)
    if args.mixed:
        for max_k in (65536, 262144):
            q, w, keys = sample((8, 32, 128)), sample((8, 32)), sample((max_k, 128))
            vis = mx.array([256, 511, 512, 513, 4096, 32768, max_k // 2, max_k], dtype=mx.int32)
            mx.eval(q, w, keys, vis)
            times = []
            for r in range(-1, args.reps):
                start = perf_counter()
                ids = run_flash_indexer(attn, q, w, vis, keys, max_k, None)
                mx.eval(ids)
                if r >= 0:
                    times.append((perf_counter() - start) * 1000)
            arr = np.sort(times)
            print(json.dumps(dict(mode="mixed_8", max_keys=max_k, p50_ms=float(np.median(arr)),
                                  p95_ms=float(np.percentile(arr, 95)), reps=args.reps)), flush=True)
        return
    for n in (131072, 524288):
        q, w, keys = sample((1, 32, 128)), sample((1, 32)), sample((n, 128))
        visible = mx.array([n])
        mx.eval(q, w, keys, visible)
        times = []
        for _ in range(args.reps + 1):
            start = perf_counter()
            ids = distributed_index_topk(attn, q, w, visible, keys, 0, mesh)
            mx.eval(ids)
            times.append((perf_counter() - start) * 1000)
        print(json.dumps(dict(keys=n, median_ms=median(times[1:]), ids=ids.tolist()[0])))


if __name__ == "__main__":
    main()
