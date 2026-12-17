"""Time one local rank's long-context scoring, Top-K and winner packing (no network)."""
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx

from deepinfer_mac.batch import Mesh
from deepinfer_mac.model.flash_indexer_mlx import distributed_index_topk
from deepinfer_mac.model.ops import fp4_act_quant


def sample(shape):
    return fp4_act_quant(mx.random.normal(shape).astype(mx.bfloat16))


def main():
    mx.random.seed(634)
    mesh = Mesh(0, ["localhost"])
    a = SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                        candidate_block_size=8, candidate_topk_blocks=2048)
    attn = SimpleNamespace(a=a, uses_candidates=False, is_candidate_source=False)
    for n in (131072, 524288):
        q, w, keys = sample((1, 32, 128)), sample((1, 32)), sample((n, 128))
        visible = mx.array([n])
        mx.eval(q, w, keys, visible)
        times = []
        for _ in range(9):
            start = perf_counter()
            ids = distributed_index_topk(attn, q, w, visible, keys, 0, mesh)
            mx.eval(ids)
            times.append((perf_counter() - start) * 1000)
        print(json.dumps(dict(keys=n, median_ms=median(times[1:]), ids=ids.tolist()[0])))


if __name__ == "__main__":
    main()
