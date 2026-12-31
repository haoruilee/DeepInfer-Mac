"""Dense-stage ablation. The M1 Pro scorer is used only as a local benchmark control."""

import argparse
import gc
import importlib.util
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from m1_stream_ab import CAPTURES, DEFAULT, emit, ix, sha, stream, unpack

# Only the reviewed, unmodified indexer module at WNDDD's PR #82 head.
SHA = "b1082c5c65d49c4d21bf69e734e48beb1f6713fd01906d2720715069b2909895"


def load_ref(path):
    if sha(path) != SHA:
        raise ValueError("Expected flash_indexer_mlx.py at 125c234fbd7740d1ec4c94156cede2bf55df9a6f")
    name = "deepinfer_mac.model._ref82"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module._m1_pro_fragment_scores


def one_shot(q, w, keys):
    """Use this PR's layout over the entire prefix, without a running Top-K."""
    n = len(keys) // ix.SLC_KEY_TILE * ix.SLC_KEY_TILE
    full = stream._panel(stream._pack(q, keys=False), w.astype(mx.float32), keys[:n], None)
    if n == len(keys):
        return full
    return mx.concatenate([full, ix._dense_slc_scores(q, w, keys[n:])], axis=1)


def stock(q, w, keys):
    """Stock tile dimensions. Materialize one tile at a time to avoid a multi-GiB graph."""
    parts = []
    width = ix.SLC_KEY_TILE
    for i in range(0, len(keys), width):
        parts.append(ix._dense_slc_scores(q, w, keys[i:i + width]))
        mx.eval(parts[-1])
    return mx.concatenate(parts, axis=1)


def replay(path, ref, reverse):
    with np.load(path, allow_pickle=False) as d:
        if len(d["q"]) != 256 or len(d["keys"]) < 65536:
            return
        q, w, k = (mx.array(d[key]).view(mx.bfloat16) for key in ("q", "w", "keys"))
        vis, target = (mx.array(d[key], mx.int32) for key in ("visible", "topk"))
    mx.eval(q, w, k, vis, target)
    scores = stock(q, w, k)
    mx.eval(scores)
    for score_fn in (ref, one_shot):
        assert mx.array_equal(score_fn(q, w, k).view(mx.uint16), scores.view(mx.uint16)).item()
    emit(event="bits", name=path.name, keys=len(k), words_per_control=scores.size)
    del scores

    def flat(fn):
        return ix.radix_topk_sorted(fn(q, w, k), vis, 512)

    arms = {"serial_tiles": lambda: flat(stock), "pro_direct": lambda: flat(ref),
            "mixed_flat": lambda: flat(one_shot), "mixed_stream": lambda: stream.run(q, w, vis, k)}
    plan = [[list(arms)[(i + j) % 4] for j in (0, 1, 3, 2)] for i in range(4)]
    plan += [row[::-1] for row in plan]
    if reverse:
        plan = [row[::-1] for row in plan[::-1]]
    trials = []
    for r, order in enumerate([plan[0]] + plan, -1):
        for name in order:
            mx.synchronize()
            gc.collect()
            base = mx.get_active_memory()
            mx.reset_peak_memory()
            t0 = perf_counter_ns()
            ids = arms[name]()
            mx.eval(ids)
            ns = perf_counter_ns() - t0
            peak = mx.get_peak_memory()
            wrong = int(mx.sum(ids != target).item())
            assert wrong == 0 and peak >= base
            if r >= 0:
                trials.append(dict(round=r, arm=name, ns=ns, peak_bytes=peak, active_bytes=base,
                                   extra_bytes=peak - base, checked_ids=target.size, mismatches=wrong))
            del ids
    summary = {}
    for arm in arms:
        records = [t for t in trials if t["arm"] == arm]
        summary[arm] = dict(median_ms=median(t["ns"] for t in records) / 1e6,
                            peak_extra_mib=max(t["extra_bytes"] for t in records) / 2**20)
    emit(event="result", name=path.name, summary=summary, trials=trials)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so all parity checks are active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        raise SystemExit("Unset DEEPINFER_* before running.")
    if mx.device_info()["device_name"] != "Apple M1" or mx.default_device() != mx.gpu:
        raise SystemExit("Requires a base M1 on Metal.")
    ref = load_ref(args.reference)
    mx.set_cache_limit(64 << 20)
    emit(event="config", reverse=args.reverse, reference=SHA, mlx=mx.__version__,
         script=sha(__file__), kernel=sha(stream.__file__), indexer=sha(ix.__file__))
    with TemporaryDirectory(prefix="m1-pack-") as d:
        unpack(DEFAULT, Path(d))
        for name in reversed(CAPTURES) if args.reverse else CAPTURES:
            replay(Path(d) / name, ref, args.reverse)


if __name__ == "__main__":
    main()
