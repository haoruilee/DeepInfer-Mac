"""Reproduce the Top-512 cancellation with post-RoPE inputs unchanged by FP4."""
import json
import os

import mlx.core as mx

from deepinfer_mac.model import flash_indexer_mlx as ix
from deepinfer_mac.model.ops import fp4_act_quant


def probe(rows, n, slot):
    # Inputs at the FP4 boundary, after RoPE. Put the three nonzero
    # products in different 32-element scale groups.
    q = mx.zeros((rows, 32, 128), mx.bfloat16)
    w = mx.zeros((rows, 32), mx.bfloat16)
    keys = mx.zeros((n, 128), mx.bfloat16)
    q[:, :, 0] = q[:, :, 32] = q[:, :, 64] = 1
    w[:, 0] = 1
    keys[:, 96] = 1
    keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    keys[slot, 0] = 1
    keys[slot, 32] = -1
    keys[slot, 64] = 2**-26
    q4, keys4 = fp4_act_quant(q), fp4_act_quant(keys)
    assert mx.array_equal(q.view(mx.uint16), q4.view(mx.uint16)).item()
    assert mx.array_equal(keys.view(mx.uint16), keys4.view(mx.uint16)).item()
    q, keys = q4, keys4
    vis = mx.full((rows,), n, mx.int32)
    stock = ix._dense_slc_scores(q, w, keys)
    variants = {"stock": stock, "block": ix._dense_block_scores(q, w, keys, vis)}
    if rows == 1:
        variants["tiled_tail"] = mx.concatenate([stock[:, :-1], ix._dense_slc_scores(q, w, keys[-1:])], axis=1)
    if rows <= 8:
        variants["packed_q"] = ix._m2_max_short_dense_scores(q, w, keys)
    else:
        variants["packed_q"] = ix._m2_max_dense_scores(q, w, keys, vis)
    if mx.device_info().get("device_name") == "Apple M5 Pro":
        variants["mpp"] = ix._mpp_dense_scores(q, w, keys)
    results = {}
    for name, scores in variants.items():
        ids = ix.radix_topk_sorted(scores, vis, 512)
        if rows <= 8 and n >= 32768:
            assert mx.array_equal(ids, ix._packed_radix_topk(scores, vis, 512)).item()
        results[name] = dict(score=scores[0, slot].item(), last_id=ids[0, -1].item())
    return results


if __name__ == "__main__":
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise SystemExit("Metal GPU required")
    if any(key.startswith("DEEPINFER_") for key in os.environ):
        raise SystemExit("Unset DEEPINFER_* overrides")
    mx.set_cache_limit(48 << 20)
    for r, n, slot in [(1, 65537, 65536), (2, 65537, 65536), (16, 16385, 16384),
                       (2, 131073, 131072), (2, 131200, 131071), (2, 131200, 131199)]:
        print(json.dumps(dict(device=mx.device_info()["device_name"], mlx=mx.__version__,
                              rows=r, keys=n, slot=slot, results=probe(r, n, slot))))
