"""Replay one visible layer-2 row at a time on an actual base M1.

The baseline file is git show 13205ab:deepinfer_mac/model/flash_indexer_mlx.py.
Use PYTHONPATH=. and see paper/logs/m1-short-dense/ for complete commands.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from unpack_frontier_captures import DEFAULT, unpack

BASE = "13205ab504733acaede645abb7767fc522b23395"
BASE_HASH = "cf5843b1ae821a52222306c8dd40f3ee7e8db0ceec0d0f587858e925bf029fdb"
M1 = "DEEPINFER_M1_SHORT_DENSE"
WIDE = "DEEPINFER_BLOCK_WIDE_REDUCE"
ATTN = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                                        candidate_block_size=8, candidate_topk_blocks=2048),
                       uses_candidates=False, is_candidate_source=False)


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False, separators=(",", ":")), flush=True)


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def original(path):
    # The unmodified block scorer is the reference, independent of the Q load fix.
    if sha(path) != BASE_HASH:
        raise SystemExit(f"Expected unmodified flash_indexer_mlx.py from {BASE}")
    spec = importlib.util.spec_from_file_location("deepinfer_mac.model._m1_reference", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def configure(arm):
    for key in (M1, WIDE):
        os.environ.pop(key, None)
    if arm == "m1":
        os.environ[M1] = "1"
    if arm == "wide":
        os.environ[WIDE] = "1"


def bits(x):
    assert x.dtype == mx.bfloat16
    return np.asarray(x.view(mx.uint16)).copy()


def measure(ref, args, info, q, w, keys, n, truth, timed):
    vis = mx.array([n], mx.int32)
    trimmed = keys[:n]
    mx.eval(q, w, keys, vis, trimmed)

    def run(mod, profile=None):
        return mod.run_flash_indexer(ATTN, q, w, vis, keys, len(keys), None, profile=profile)

    configure("stock")
    expected = bits(ref._dense_slc_scores(q, w, trimmed))
    ids = np.asarray(run(ref)).copy()
    if truth is not None:
        np.testing.assert_array_equal(ids, truth)
    # Profile outside timed regions. No patching or spoofing of device identity.
    for arm, mod in (("default", ix), ("m1", ix), ("wide", ref)):
        configure(arm)
        profile = {}
        np.testing.assert_array_equal(np.asarray(run(mod, profile)), ids)
        assert profile["dense_mode"] == ["short_m1_dense32" if arm == "m1" else "short_query_fast"]
        score = mod._m1_short_dense_scores if arm == "m1" else mod._dense_slc_scores
        np.testing.assert_array_equal(bits(score(q, w, trimmed)), expected)

    if not timed:
        return
    for part, a, b in (("score", "stock", "m1"), ("indexer", "stock", "m1"),
                       ("indexer", "wide", "m1"), ("indexer", "default", "m1"),
                       ("score", "stock", "default"), ("indexer", "stock", "default"),
                       ("score", "split_tail", "m1")):
        samples = {a: [], b: []}
        peaks = {a: [], b: []}
        for i in range(-args.warmup, args.pairs):
            order = (b, a) if bool(i % 2) != args.reverse else (a, b)
            for arm in order:
                configure(arm)
                mod = ref if arm in ("stock", "wide", "split_tail") else ix
                score = mod._m1_short_dense_scores if arm == "m1" else mod._dense_slc_scores
                if arm == "split_tail":
                    score = mod._m4_short_dense_scores  # helper only, no device dispatch
                mx.synchronize()
                before = mx.get_active_memory()
                mx.reset_peak_memory()
                start = perf_counter_ns()
                out = run(mod) if part == "indexer" else score(q, w, trimmed)
                mx.eval(out)
                us = (perf_counter_ns() - start) / 1e3
                extra = mx.get_peak_memory() - before
                assert extra >= 0
                if part == "indexer":
                    np.testing.assert_array_equal(np.asarray(out), ids)
                else:
                    np.testing.assert_array_equal(bits(out), expected)
                del out
                if i >= 0:
                    samples[arm].append(round(us, 3))
                    peaks[arm].append(extra)
        gains = [100 * (1 - y / x) for x, y in zip(samples[a], samples[b])]
        emit("pair", **info, part=part, a=a, b=b, exact=True, us=samples, peak_extra_bytes=peaks,
             wins=sum(g > 0 for g in gains), paired_gain_pct=round(median(gains), 3))


def offset_check(ref):
    # An exact one-hot control. Compare the same logical query at offsets 0 and 2.
    n = 65537
    buf = mx.zeros((4097,), mx.bfloat16)
    buf[1] = 1
    mx.eval(buf)
    q = buf[1:].reshape(1, 32, 128)
    aligned = mx.array(bits(q)).view(mx.bfloat16)
    w, keys = mx.zeros((1, 32), mx.bfloat16), mx.zeros((n, 128), mx.bfloat16)
    w[0, 0] = keys[-1, 0] = 1
    vis = mx.array([n], mx.int32)
    for arm, mod in (("stock", ref), ("default", ix), ("m1", ix)):
        configure(arm)
        score = mod._m1_short_dense_scores if arm == "m1" else mod._dense_slc_scores
        for label, query in (("aligned", aligned), ("view", q)):
            scores = score(query, w, keys)
            ids = mod.run_flash_indexer(ATTN, query, w, vis, keys, n, None)
            exact = mx.array_equal(scores[0], keys[:, 0]).item() and ids[0, -1].item() == n - 1
            emit("offset", arm=arm, layout=label, last_score=scores[0, -1].item(), last_id=ids[0, -1].item(),
                 exact=exact, address_mod_16=np.asarray(query.view(mx.uint16)).ctypes.data % 16)
            if arm != "stock" or label == "aligned":
                assert exact


def replay(ref, args, root, prefix):
    with np.load(root / f"m4-layer2-{prefix}.npz", allow_pickle=False) as cap:
        qs, ws, visible, truth = [cap[k] for k in ("q", "w", "visible", "topk")]
        keys = mx.array(cap["keys"]).view(mx.bfloat16)
    mx.eval(keys)
    assert len(qs) == 256 and truth.shape == (256, 512)
    samples = [255, 253, 238]
    rows = list(range(256)) if args.all_rows else samples
    if args.reverse:
        rows = rows[::-1]
    counts = []
    for r in rows:
        n = int(visible[r])
        q = mx.array(qs[r:r + 1]).view(mx.bfloat16)
        w = mx.array(ws[r:r + 1]).view(mx.bfloat16)
        info = dict(prefix=prefix, row=r, visible=n, allocated=len(keys), cropped=False)
        measure(ref, args, info, q, w, keys, n, truth[r:r + 1], r in samples and args.pairs > 0)
        counts.append(n)
        if prefix == 262144 and r == 255 and args.pairs:
            # Synthetic lower-bound and interior probes, with the same allocated keys.
            clipped = [65536, 65537, 81919, 98304, 114703]
            for smaller in clipped[::-1] if args.reverse else clipped:
                crop = dict(info, visible=smaller, cropped=True)
                measure(ref, args, crop, q, w, keys, smaller, None, True)
    emit("verified", prefix=prefix, exact=True, queries=len(rows), bf16_words=sum(counts),
         ordered_ids=512 * len(rows), residues=sorted({n % 32 for n in counts}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--all-rows", action="store_true")
    args = p.parse_args()
    if args.warmup < 0 or args.pairs < 0 or args.pairs % 2:
        p.error("use nonnegative warmup and an even number of pairs")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        p.error("clear all DEEPINFER_* overrides first")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu or mx.device_info()["device_name"] != "Apple M1":
        p.error("the production dispatch being timed requires an Apple M1")
    ref = original(args.baseline)
    mx.set_cache_limit(96 << 20)
    emit("config", device="Apple M1", memory=mx.device_info()["memory_size"], macos=platform.mac_ver()[0],
         python=platform.python_version(), mlx=mx.__version__, numpy=np.__version__, base=BASE,
         baseline_sha256=BASE_HASH, source_sha256=sha(ix.__file__), script_sha256=sha(__file__),
         warmup=args.warmup, pairs=args.pairs, reverse=args.reverse, all_rows=args.all_rows)
    offset_check(ref)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        unpack(DEFAULT, root)
        prefixes = [262144, 393216, 524288]
        for prefix in prefixes[::-1] if args.reverse else prefixes:
            replay(ref, args, root, prefix)


if __name__ == "__main__":
    main()
