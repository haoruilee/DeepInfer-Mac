"""Untimed M4 Pro replay. Reuse the project's observer without changing chip identity."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from fp4_index_cutoff import probe
import m4_radix_split_ab as ab
import m5_pro_verify_dispatch as observer

FLAG = "DEEPINFER_M4_PRO_RADIX_SPLIT"


def verify(fn, case, truth=None, **meta):
    stock, a = observer.observe(fn, False)
    split, b = observer.observe(fn, True)
    if truth is not None:
        np.testing.assert_array_equal(np.asarray(stock), truth)
    if case == "fp4":
        assert len(a) == len(stock) > 0
        assert stock == split
    else:
        assert len(a) == 1
        np.testing.assert_array_equal(np.asarray(stock), np.asarray(split))
    for i, (before, after) in enumerate(zip(a, b, strict=True)):
        scores, ids = after["scores"], after["ids"]
        rows, width = scores.shape
        assert before["calls"] == 0
        assert after["calls"] == int(9 <= rows <= 32 and 131072 <= width <= 262272)
        assert before["scores"].dtype == scores.dtype == mx.bfloat16
        assert mx.array_equal(before["scores"].view(mx.uint16), scores.view(mx.uint16)).item()
        assert mx.array_equal(before["ids"], ids).item()
        extra = {}
        if case == "fp4":
            slot = meta["slot"]
            left, right = scores[0, 511].item(), scores[0, slot].item()
            winner = ids[0, -1].item()
            assert left == 2**-27 and right in (0, 2**-26)
            assert winner == (511 if left > right else slot)
            extra = dict(scorer=list(stock)[i], left=left, right=right, winner=winner)
        if case == "visibility":
            assert ids[0, -1].item() == -1 and width == meta["limit"]
        print(json.dumps(dict(case=case, **meta, width=width, packed=after["calls"],
                              equal_ids=ids.size, equal_bf16=scores.size, **extra)), flush=True)


def replay(fn, truth, pairs, **meta):
    if meta["part"] == "indexer":
        verify(fn, "capture", truth, **meta)


def boundary(path):
    with np.load(path, allow_pickle=False) as data:
        q, w = [mx.array(data[k][-9:]).view(mx.bfloat16) for k in ("q", "w")]
        keys = mx.array(data["keys"]).view(mx.bfloat16)
    a = SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                        candidate_block_size=8, candidate_topk_blocks=2048)
    attn = SimpleNamespace(a=a, uses_candidates=False, is_candidate_source=False)
    for limit in (131071, 131072, 131073):
        vis = mx.array([511] + [limit] * 8, mx.int32)
        verify(lambda: ix.run_flash_indexer(attn, q, w, vis, keys, len(keys), None),
               "visibility", rows=9, keys=len(keys), limit=limit)


if __name__ == "__main__":
    assert mx.device_info()["device_name"] == "Apple M4 Pro" and mx.default_device() == mx.gpu
    assert not any(k.startswith("DEEPINFER_") for k in os.environ)
    mx.set_cache_limit(96 << 20)
    with TemporaryDirectory() as tmp, patch.object(ab, "measure", replay), patch.object(observer, "FLAG", FLAG):
        root = Path(tmp)
        ab.unpack(ab.DEFAULT, root)
        for prefix in (262144, 393216, 524288):
            for rows in range(8, 34):
                ab.replay(root / f"m4-layer2-{prefix}.npz", rows, 1)
        ab.replay(root / "m4-layer2-393216-coherent16.npz", 16, 1, trim=True)
        boundary(root / "m4-layer2-262144.npz")
        for rows, n, slot in [(1, 65537, 65536), (2, 65537, 65536), (16, 16385, 16384),
                              (2, 131073, 131072), (2, 131200, 131071), (2, 131200, 131199),
                              (12, 131072, 131071), (16, 131073, 131072), (32, 131200, 131199)]:
            verify(lambda: probe(rows, n, slot), "fp4", rows=rows, keys=n, slot=slot)
