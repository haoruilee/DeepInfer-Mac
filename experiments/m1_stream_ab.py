"""Replay the published layer-2 indexer captures on a base M1.

Run with PYTHONPATH=. in a clean environment. The largest ordinary tiled
trace alone nominally needs 4 GiB of BF16 dot products. Use tile-by-tile
stock scores for the bit check and bounded modes for the timing controls.
"""

import argparse
import gc
import hashlib
import json
import os
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import _m1_stream as stream
from deepinfer_mac.model import flash_indexer_mlx as ix
from dosa_captured_ab import CAPTURES
from unpack_frontier_captures import DEFAULT, unpack

ATTN = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                                        candidate_block_size=8, candidate_topk_blocks=2048),
                       uses_candidates=False, is_candidate_source=False)
ARMS = {
    "block": ("block", {}),
    "wide": ("block", {"BLOCK_WIDE_REDUCE": "1"}),
    "queued": ("auto", {"INDEXER_QUEUE": "1"}),
    "chunked": ("chunked", {}),
    "m1_stream": ("auto", {"M1_STREAM_TOPK": "1"}),
}


def emit(**record):
    print(json.dumps(record, separators=(",", ":")), flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(arm):
    for key in ("BLOCK_WIDE_REDUCE", "INDEXER_QUEUE", "M1_STREAM_TOPK"):
        os.environ.pop("DEEPINFER_" + key, None)
    mode, extra = ARMS[arm]
    os.environ["DEEPINFER_DENSE_MODE"] = mode
    os.environ["DEEPINFER_DOSA_MIN_KEYS"] = str(1 << 30)
    for k, v in extra.items():
        os.environ["DEEPINFER_" + k] = v


def check_scores(q, w, k, vis, truth):
    # Evaluate each original einsum independently. This preserves both
    # dimensions of every GEMM, including the final partial tile.
    width = ix.SLC_KEY_TILE
    packed = stream._pack(q, keys=False)
    weights = w.astype(mx.float32)
    words = 0
    refs = []
    old = None
    for start in range(0, len(k), width):
        panel = k[start:start + width]
        ref = ix._dense_slc_scores(q, w, panel)
        mx.eval(ref)
        refs.append(ref)
        if len(panel) == width:
            test = stream._panel(packed, weights, panel, old)
            if old is not None:
                assert mx.array_equal(test[:, :512].view(mx.uint16), old.view(mx.uint16)).item()
            actual = test[:, -width:]
            assert mx.array_equal(actual.view(mx.uint16), ref.view(mx.uint16)).item()
            words += ref.size
            # Supply real winner bits to exercise the prefix stores.
            old = ix._winner_scores(ref, ix.radix_topk_sorted(ref, mx.clip(vis - start, 0, width), 512))
            mx.eval(old)
            del actual, test
    ids = ix.radix_topk_sorted(mx.concatenate(refs, axis=1), vis, 512)
    assert mx.array_equal(ids, truth).item()
    return words


def orders(reverse):
    # Each arm occupies every position twice, with both orders of each
    # adjacent pair represented. Reverse the whole schedule on run two.
    names = list(ARMS)
    first = [[names[(i + offset) % 5] for offset in (0, 1, 4, 2, 3)] for i in range(5)]
    rows = first + [row[::-1] for row in first]
    return [row[::-1] for row in rows[::-1]] if reverse else rows


def replay(path, reverse):
    with np.load(path, allow_pickle=False) as d:
        q, w, k = [mx.array(d[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
        vis, truth = [mx.array(d[name], mx.int32) for name in ("visible", "topk")]
    mx.eval(q, w, k, vis, truth)
    eligible = len(q) == 256 and len(k) >= 65536
    if eligible:
        assert len(k) in (131200, 196736, 262272) and int(vis[-1].item()) == len(k)
        words = check_scores(q, w, k, vis, truth)
    else:
        words = 0
    emit(event="capture", name=path.name, rows=len(q), keys=len(k), checked_full_panel_words=words,
         shared_tail_keys=len(k) % ix.SLC_KEY_TILE if eligible else None)
    plan = orders(reverse) if eligible else [["m1_stream"]]
    measure(path.name, q, w, k, vis, truth, plan, eligible)


def measure(name, q, w, k, vis, truth, plan, eligible=True):
    rows = []
    for round_no, order in enumerate([plan[0], *plan], -1):
        for arm in order:
            select(arm)
            profile = {}
            # A previous arm may still own completed command buffers.
            # Retire these outside the timer, before the active snapshot.
            mx.synchronize()
            gc.collect()
            base = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            out = ix.run_flash_indexer(ATTN, q, w, vis, k, len(k), None, profile=profile)
            mx.eval(out)
            elapsed = perf_counter_ns() - start
            peak = mx.get_peak_memory()
            assert peak >= base, (name, arm, base, peak)
            target = {"wide": "block", "chunked": "chunked_flat"}.get(arm, arm) if eligible else "tiled"
            assert profile["dense_mode"] == [target], (name, arm, profile)
            wrong = int(mx.sum(out != truth).item())
            assert wrong == 0, (name, arm, wrong)
            row = dict(arm=arm, round=round_no, ns=elapsed, active_bytes=base, peak_bytes=peak,
                       extra_bytes=peak - base, profile=profile, checked_ids=truth.size, mismatches=wrong)
            if round_no >= 0:
                rows.append(row)
            del out
    summary = {}
    for arm in plan[0]:
        trials = [x for x in rows if x["arm"] == arm]
        summary[arm] = dict(median_ms=median(t["ns"] for t in trials) / 1e6,
                            peak_extra_mib=max(t["extra_bytes"] for t in trials) / 2**20)
    emit(event="result", name=name, summary=summary, trials=rows)


def tails(root, reverse):
    # Derived shapes, not new model captures. Crop the key prefix and shift
    # visibility by the removed length. Use stock SLC panels for new truth.
    path = root / "m4-layer2-524288.npz"
    with np.load(path, allow_pickle=False) as d:
        q, w, k = [mx.array(d[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
        vis = mx.array(d["visible"], mx.int32)
    mx.eval(q, w, k, vis)
    base = 65536
    width = ix.SLC_KEY_TILE
    refs = []
    for start in range(0, base, width):
        refs.append(ix._dense_slc_scores(q, w, k[start:start + width]))
        mx.eval(refs[-1])
    lengths = (0, 1, 7, 31, 32, 128, 511, 512, 513, 1024, 2048, 4096, 8191, 8192, 12289, 16383)
    pair = ["queued", "m1_stream"]
    if reverse:
        pair.reverse()
    plan = [pair, pair[::-1]] * 2
    for rem in reversed(lengths) if reverse else lengths:
        n = base + rem
        shifted = mx.clip(vis - (len(k) - n), 0, n)
        parts = refs + ([ix._dense_slc_scores(q, w, k[base:n])] if rem else [])
        truth = ix.radix_topk_sorted(mx.concatenate(parts, axis=1), shifted, 512)
        mx.eval(truth, shifted)
        del parts
        measure(f"prefix-{n}", q, w, k[:n], shifted, truth, plan)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so all parity checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture", choices=CAPTURES, action="append")
    group.add_argument("--tail-sweep", action="store_true")
    args = parser.parse_args()
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        raise SystemExit("Unset DEEPINFER_* before running.")
    info = mx.device_info()
    if info["device_name"] != "Apple M1" or mx.default_device() != mx.gpu:
        raise SystemExit("Requires a base Apple M1 with Metal.")
    mx.set_cache_limit(64 << 20)
    files = [__file__, ix.__file__, stream.__file__, DEFAULT / "manifest.json"]
    emit(event="config", device=info["device_name"], ram=info["memory_size"],
         macos=platform.mac_ver()[0], mlx=mx.__version__, numpy=np.__version__,
         python=platform.python_version(), reverse=args.reverse, tail_sweep=args.tail_sweep,
         sha256={Path(f).name: sha(f) for f in files})
    with TemporaryDirectory(prefix="m1-stream-") as temp:
        root = Path(temp)
        unpack(DEFAULT, root)
        if args.tail_sweep:
            tails(root, args.reverse)
            return
        names = args.capture or CAPTURES
        for name in reversed(names) if args.reverse else names:
            replay(root / name, args.reverse)


if __name__ == "__main__":
    main()
