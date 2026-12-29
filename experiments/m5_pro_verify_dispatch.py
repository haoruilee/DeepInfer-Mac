"""Untimed M5 Pro checks for #61 or the extended row range (--wide)."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from fp4_index_cutoff import probe
import m4_radix_split_ab as ab

FLAG = "DEEPINFER_M5_PRO_RADIX_SPLIT"


def observe(fn, enabled):
    """Keep only the outer score tensors. Stock recursion may select from smaller slices."""
    outer, packed = ix.radix_topk_sorted, ix._packed_radix_topk
    traces = []
    active = None

    def note_packed(*args, **kwargs):
        if active is not None:  # exclude direct selector controls in probe()
            active["calls"] += 1
        return packed(*args, **kwargs)

    def note_scores(scores, *args, **kwargs):
        nonlocal active
        if active is not None:
            return outer(scores, *args, **kwargs)
        active = {"scores": scores, "calls": 0}
        ids = outer(scores, *args, **kwargs)
        traces.append(dict(active, ids=ids))
        active = None
        return ids

    with patch.dict(os.environ, {FLAG: str(int(enabled))}), \
            patch.object(ix, "radix_topk_sorted", note_scores), \
            patch.object(ix, "_packed_radix_topk", note_packed):
        result = fn()
    return result, traces


def compare(a, b):
    scores, ids = b["scores"], b["ids"]
    rows, width = scores.shape
    assert scores.dtype == a["scores"].dtype == mx.bfloat16
    assert a["calls"] == 0
    assert b["calls"] == int(1 <= rows <= 32 and 131072 <= width <= 262272)
    assert mx.array_equal(scores.view(mx.uint16), a["scores"].view(mx.uint16)).item()
    assert mx.array_equal(ids, a["ids"]).item()
    return dict(width=width, packed=b["calls"], equal_bf16=scores.size, equal_ids=ids.size)


def check_capture(fn, truth, pairs, **meta):
    # Reuse the upstream loader and indexer invocation, replacing just its timing loop.
    stock, (a,) = observe(fn, False)
    split, (b,) = observe(fn, True)
    # An internal seed selection would not measure the requested Top-512 batch.
    assert b["scores"].shape[0] == meta["rows"] and b["ids"].shape == (meta["rows"], 512)
    np.testing.assert_array_equal(np.asarray(stock), truth)
    np.testing.assert_array_equal(np.asarray(split), truth)
    print(json.dumps(dict(**meta, **compare(a, b))), flush=True)


def check_cutoff(rows, n, slot):
    def run():
        return probe(rows, n, slot)

    stock, before = observe(run, False)
    split, after = observe(run, True)
    assert stock == split
    for name, a, b in zip(stock, before, after, strict=True):
        stats = compare(a, b)
        scores = b["scores"]
        winner = b["ids"][0, -1].item()
        left, right = scores[0, 511].item(), scores[0, slot].item()
        assert left == 2**-27 and right in (0, 2**-26)
        assert winner == (511 if left > right else slot)
        print(json.dumps(dict(part="fp4", rows=rows, slot=slot, scorer=name,
                              at_511=left, at_slot=right, last_id=winner, **stats)), flush=True)


def check_visibility(path):
    # The short query path trims by max(visible), not by the allocated width.
    with np.load(path, allow_pickle=False) as data:
        q, w = [mx.array(data[key][-2:]).view(mx.bfloat16) for key in ("q", "w")]
        keys = mx.array(data["keys"]).view(mx.bfloat16)
    for limit in (131071, 131072, 131073):
        def run():
            return ix._short_query_exact_topk(q, w, mx.array([511, limit], mx.int32), keys, 512)

        stock, (a,) = observe(run, False)
        split, (b,) = observe(run, True)
        assert b["scores"].shape == (2, limit)
        np.testing.assert_array_equal(np.asarray(stock), np.asarray(split))
        assert split[0, -1].item() == -1
        print(json.dumps(dict(part="visibility", rows=2, keys=len(keys),
                              limits=[511, limit], **compare(a, b))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide", action="store_true", help="check 17–32 rows and the 33-row fallback")
    wide = parser.parse_args().wide
    if mx.default_device() != mx.gpu or mx.device_info()["device_name"] != "Apple M5 Pro":
        raise SystemExit("Requires M5 Pro Metal")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        raise SystemExit("Unset DEEPINFER_* overrides")
    mx.set_cache_limit(96 << 20)
    with TemporaryDirectory() as tmp, patch.object(ab, "measure", check_capture):
        ab.unpack(ab.DEFAULT, Path(tmp))
        for prefix in (262144, 393216, 524288):
            for rows in (range(17, 34) if wide else (1, 2, 4, 8, 9, 16)):
                ab.replay(Path(tmp) / f"m4-layer2-{prefix}.npz", rows, 1)
        if not wide:
            ab.replay(Path(tmp) / "m4-layer2-393216-coherent16.npz", 16, 1, trim=True)
            check_visibility(Path(tmp) / "m4-layer2-262144.npz")
    # The packed-Q control in probe() requires multiples of four above eight rows.
    cases = [(20, 131073, 131072), (32, 131200, 131071)] if wide else [
        (1, 65537, 65536), (2, 65537, 65536), (16, 16385, 16384),
        (2, 131073, 131072), (2, 131200, 131071), (2, 131200, 131199),
    ]
    for case in cases:
        check_cutoff(*case)
