"""Replay M5 Pro short Top-512 queries. See docs/m5_pro_short_radix.md."""
import argparse
import json
import os
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

import m4_radix_split_ab as ab
from m5_pro_verify_dispatch import compare, observe
from deepinfer_mac.model import flash_indexer_mlx as ix


ATTN = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                                        candidate_block_size=8, candidate_topk_blocks=2048),
                       uses_candidates=False, is_candidate_source=False)


def replay(path, pairs, reverse, *, sweep=False, verify_all=False):
    with np.load(path, allow_pickle=False) as data:
        q, w, keys = [mx.array(data[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
        visible, topk = data["visible"], data["topk"]
    mx.eval(q, w, keys)
    if verify_all:
        cases = [(i, min(r, len(q) - i), None) for r in range(1, 9) for i in range(0, len(q), r)]
    elif sweep:
        # Reuse real Q/W/K but change visibility. Captured IDs no longer apply.
        widths = (16383, 16384, 16385, 24576, 24577, 32767, 32768, 65536, 65537, 131071)
        cases = [(len(q) - r, r, n) for r in (1, 2, 4, 8) for n in widths]
    else:
        cases = [(start, r, None) for r in (1, 2, 4, 8) for start in (0, 120, len(q) - r)]
    calls = ids_checked = scores_checked = 0
    for start, r, n in reversed(cases) if reverse else cases:
        sl = slice(start, start + r)
        limits = np.arange(n - r + 1, n + 1, dtype=np.int32) if sweep else visible[sl]
        qq, ww, vis = q[sl], w[sl], mx.array(limits, mx.int32)
        mx.eval(qq, ww, vis)

        def run():
            return ix.run_flash_indexer(ATTN, qq, ww, vis, keys, len(keys), None)

        stock, (a,) = observe(run, False)
        candidate, (b,) = observe(run, True)
        check = compare(a, b)
        assert check["width"] == int(max(limits))
        if sweep:
            scores = np.asarray(a["scores"].astype(mx.float32))
            assert np.isfinite(scores).all()
            truth = np.stack([np.sort(np.argsort(-row[:end], kind="stable")[:512])
                              for row, end in zip(scores, limits)])
            del scores
        else:
            truth = topk[sl]
        for ids in (stock, candidate):
            np.testing.assert_array_equal(np.asarray(ids), truth)
        del stock, candidate, a, b, ids
        if verify_all:
            calls += check["packed"]
            ids_checked += check["equal_ids"]
            scores_checked += check["equal_bf16"]
            continue
        ab.measure(run, truth, pairs, part="indexer", capture=path.name,
                   device=mx.device_info()["device_name"], mlx=mx.__version__,
                   rows=r, start=start, synthetic_visibility=sweep, **check)
    if verify_all:
        assert calls == len(cases) and ids_checked == 8 * topk.size
        print(json.dumps(dict(capture=path.name, packed=calls,
                              equal_ids=ids_checked, equal_bf16=scores_checked)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--verify-all", action="store_true",
                        help="check every captured row at batch widths 1 through 8, without timing")
    args = parser.parse_args()
    if args.pairs <= 0 or args.pairs % 2:
        parser.error("--pairs needs a positive even count")
    if mx.default_device() != mx.gpu or mx.device_info()["device_name"] != "Apple M5 Pro":
        parser.error("requires an Apple M5 Pro with Metal")
    if any(key.startswith("DEEPINFER_") for key in os.environ):
        parser.error("unset DEEPINFER_* overrides")
    mx.set_cache_limit(96 << 20)
    replay(ab.DEFAULT / "m3-layer2-32768.npz", args.pairs, args.reverse, verify_all=args.verify_all)
    if not args.verify_all:
        replay(ab.DEFAULT / "m4-layer2-524288.npz", args.pairs, args.reverse, sweep=True)
