"""Where the block scorer's time goes on this GPU, and what DEEPINFER_BLOCK_WIDE_REDUCE=1 changes for its three users.

    python block_stages.py REPO [--overlay DIR] [--capture m4-layer2-262144.npz] [--reps 6]

REPO is a checkout that has the option, or `--overlay` holds a `deepinfer_mac` package that has it. On one captured DeepSeek index input it times, interleaved:

- `block`, `block_wide`: `_dense_block_scores` without and with the option (256 queries, every key);
- `tiles`: `_dense_slc_scores`, the scorer of `tiled`;
- timing-only variants of the unmodified kernel with one stage removed or simplified (`no_rounding`: the head
  reduction without its two BF16 roundings per head; `no_reduction`: no head reduction; `no_products`: no matrix
  products; `half`: IEEE half inputs instead of BF16; `int_rounding`: the roundings done on the float's bits).
  Of these only `int_rounding` returns the scores, and `bits_equal` says so;
- `one_query`, `one_query_wide`: one query over every key, as in decode;
- `candidates`, `candidates_wide`: 2048 gathered candidate blocks per query.

Prints one JSON line per row. Run from the repo's virtualenv."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("repo")
p.add_argument("--capture", default="m4-layer2-262144.npz")
p.add_argument("--reps", type=int, default=6)
p.add_argument("--overlay", type=Path, help="a directory whose deepinfer_mac package (with the option) is used instead of REPO's")
a = p.parse_args()
repo = Path(a.repo).resolve()
sys.path[:0] = [str(repo), str(repo / "experiments")]
if a.overlay:
    sys.path.insert(0, str(a.overlay.resolve()))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from deepinfer_mac.model import flash_indexer_mlx as flash  # noqa: E402
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402

text = Path(flash.__file__).read_text()
src = re.search(r'def _score_blocks_kernel\(dense=False, aligned=False, wide=False\):\n    src = """(.*?)"""', text, re.S).group(1)
ROUND = """float d_bf = static_cast<float>(static_cast<bfloat>(dots_sh[sg][h * 8 + lane]));
                        sum_acc += static_cast<float>(static_cast<bfloat>(max(d_bf, 0.0f) * w_sh[h]));"""
LOOP = re.search(r"float sum_acc = 0\.0f;\n\s*for \(int h = 0; h < 32; h\+\+\) \{.*?\n\s*\}\n", src, re.S).group(0)
assert src.count(ROUND) == 1 and src.count("simdgroup_multiply_accumulate") == 8
RBF = """
inline float rbf(float x) {   // float -> BF16 -> float, round to nearest even, on the bits
    uint u = as_type<uint>(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xFFFF0000u);
}
"""


def half(s):
    s = s.replace("simdgroup_bfloat8x8", "simdgroup_half8x8").replace("as_type<bfloat>((ushort)0xFF80)", "as_type<half>((ushort)0xFC00)")
    return re.sub(r"\bbfloat\b", "half", s)


VARIANTS = {
    "no_rounding": (src.replace(ROUND, "sum_acc += max(dots_sh[sg][h * 8 + lane], 0.0f) * w_sh[h];"), mx.bfloat16),
    "no_reduction": (src.replace(LOOP, "float sum_acc = dots_sh[sg][lane];\n"), mx.bfloat16),
    "no_products": (re.sub(r"\n\s*simdgroup_multiply_accumulate\(acc\d, a\d, b_mat, acc\d\);", "", src), mx.bfloat16),
    "half": (half(src), mx.float16),
    "int_rounding": (src.replace(ROUND, "float d_bf = rbf(dots_sh[sg][h * 8 + lane]);\n"
                                 "                        sum_acc += rbf(max(d_bf, 0.0f) * w_sh[h]);"), mx.bfloat16),
}

with TemporaryDirectory(prefix="deepinfer-stages-") as directory:
    unpack(DEFAULT, Path(directory))
    with np.load(Path(directory) / a.capture, allow_pickle=False) as raw:
        q, w, k = [mx.array(raw[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
    mx.eval(q, w, k)
n = (k.shape[0] // 8) * 8
k = k[:n]
vis = mx.full((q.shape[0],), n, mx.int32)
blocks, groups = n // 8, (n // 8 + 31) // 32
cand = mx.array(np.random.default_rng(1226).integers(0, blocks, (q.shape[0], 2048)).astype(np.int32))
mx.eval(q, w, k, vis, cand)


def with_option(on, fn):
    def run():
        os.environ["DEEPINFER_BLOCK_WIDE_REDUCE"] = "1" if on else "0"
        return fn()
    return run


runs = {
    "block": with_option(False, lambda: flash._dense_block_scores(q, w, k, vis)),
    "block_wide": with_option(True, lambda: flash._dense_block_scores(q, w, k, vis)),
    "tiles": lambda: flash._dense_slc_scores(q, w, k),
}
for name, (source, dtype) in VARIANTS.items():
    kern = mx.fast.metal_kernel(name=f"stages_{name}", input_names=["q", "w", "k", "visible"], output_names=["out"],
                                header="#define DENSE 1\n#define ALIGNED 1\n#define WIDE 0\n" + flash._METAL_HEADER + RBF, source=source)
    ins = [x.astype(dtype) for x in (q, w, k)] + [vis]
    mx.eval(*ins)
    runs[name] = (lambda kern=kern, ins=ins, dtype=dtype: kern(
        inputs=ins, grid=(groups * len(q) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(len(q), blocks * 8)], output_dtypes=[dtype])[0])
runs.update({
    "one_query": with_option(False, lambda: flash._dense_slc_scores(q[:1], w[:1], k)),
    "one_query_wide": with_option(True, lambda: flash._dense_slc_scores(q[:1], w[:1], k)),
    "candidates": with_option(False, lambda: flash._gathered_scores(q, w, k, cand, vis)),
    "candidates_wide": with_option(True, lambda: flash._gathered_scores(q, w, k, cand, vis)),
})
REFERENCE = {"block_wide": "block", "tiles": "block", "int_rounding": "block", "one_query_wide": "one_query", "candidates_wide": "candidates",
             "no_rounding": "block", "no_reduction": "block", "no_products": "block", "half": "block"}
times = {name: [] for name in runs}
order = list(runs)
for rep in range(-1, a.reps):
    for name in (order if rep % 2 else order[::-1]):
        t0 = time.perf_counter()
        out = runs[name]()
        mx.eval(out)
        dt = (time.perf_counter() - t0) * 1e3
        if rep >= 0:
            times[name].append(dt)
        del out
print(json.dumps({"header": True, "capture": a.capture, "queries": q.shape[0], "keys": n, "candidate_blocks": cand.shape[1],
                  "device": mx.device_info().get("device_name"), "mlx": mx.__version__,
                  "indexer_sha1": hashlib.sha1(Path(flash.__file__).read_bytes()).hexdigest()[:12]}), flush=True)
for name in order:
    row = {"row": name, "median_ms": round(median(times[name]), 2)}
    if name in REFERENCE:
        got, ref = runs[name](), runs[REFERENCE[name]]()
        row["bits_equal"] = REFERENCE[name], bool(got.dtype == ref.dtype and got.shape == ref.shape
                                                  and mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item())
    row["trials_ms"] = [round(x, 2) for x in times[name]]
    print(json.dumps(row), flush=True)
