"""Run an engine script with mx.gather_qmm wrapped.  GQ_MODE = off | count | slice | take
count: tally which kernel MLX's GatherQMM::eval_gpu picks (batched when M == 1, B >= 16, sorted, B // E >= 4).
slice: when the call would miss the batched kernel and its slots span <= B / 4, pass that span of the slab (a view).
take : as slice; otherwise gather the call's distinct slots into a compact array first."""
import atexit, json, os, runpy, sys
import numpy as np
import mlx.core as mx

MODE = os.environ.get("GQ_MODE", "count")
orig = mx.gather_qmm
stat = {k: 0 for k in ("calls", "pairs", "batched_calls", "batched_pairs", "span_ok_calls", "span_ok_pairs",
                       "uniq_ok_calls", "uniq_ok_pairs", "sliced_pairs", "taken_pairs", "other_calls")}
spans, uniqs, bs = [], [], []

def wrapped(x, w, scales, biases=None, *, lhs_indices=None, rhs_indices=None, **kw):
    if (MODE == "off" or rhs_indices is None or lhs_indices is not None or not kw.get("sorted_indices")
            or x.ndim < 2 or x.shape[-2] != 1 or rhs_indices.ndim != 1):
        stat["other_calls"] += 1
        return orig(x, w, scales, biases, lhs_indices=lhs_indices, rhs_indices=rhs_indices, **kw)
    B, E = rhs_indices.size, w.shape[0]
    stat["calls"] += 1; stat["pairs"] += B
    if B >= 16 and B // E >= 4:
        stat["batched_calls"] += 1; stat["batched_pairs"] += B
        return orig(x, w, scales, biases, rhs_indices=rhs_indices, **kw)
    idx = np.array(rhs_indices).astype(np.int64)
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    uniq, inv = np.unique(idx, return_inverse=True)
    spans.append(hi - lo); uniqs.append(len(uniq)); bs.append(B)
    if B >= 16 and B // (hi - lo) >= 4:
        stat["span_ok_calls"] += 1; stat["span_ok_pairs"] += B
        if MODE in ("slice", "take"):
            stat["sliced_pairs"] += B
            return orig(x, w[lo:hi], scales[lo:hi], biases[lo:hi], rhs_indices=mx.array((idx - lo).astype(np.uint32)), **kw)
    elif B >= 16 and B // len(uniq) >= 4:
        stat["uniq_ok_calls"] += 1; stat["uniq_ok_pairs"] += B
        if MODE == "take":
            stat["taken_pairs"] += B
            u = mx.array(uniq.astype(np.uint32))
            return orig(x, w[u], scales[u], biases[u], rhs_indices=mx.array(inv.astype(np.uint32)), **kw)
    return orig(x, w, scales, biases, rhs_indices=rhs_indices, **kw)

def report():
    q = lambda v: [int(np.percentile(v, p)) for p in (10, 50, 90)] if v else None
    print("GQ " + json.dumps({"mode": MODE, **stat, "missed_B_p10_50_90": q(bs), "missed_span_p10_50_90": q(spans),
                              "missed_uniq_p10_50_90": q(uniqs)}), flush=True)

mx.gather_qmm = wrapped
atexit.register(report)
engine = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(engine))
sys.argv = sys.argv[1:]
runpy.run_path(engine, run_name="__main__")
