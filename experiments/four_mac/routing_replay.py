"""Standalone #05 batch-invariance & routing-replay harness and trace differ.

Local replay / permutation checks validate floating-point accumulation and gather_qmm tiling
invariance on a single Apple Silicon host. They do NOT substitute for physical 4-Mac Thunderbolt
acceptance across live wave / shadow / cohort pipelines.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac import batch as BT


class _PermutableSlab:
    """In-memory quantized slab supporting arbitrary physical slot permutation for #05 tests."""

    def __init__(self, w1, w3, w2, bits: tuple[int, int, int] = (4, 4, 4), slot_perm: np.ndarray | None = None):
        n_exp = w1.shape[0]
        self.slot_perm = np.arange(n_exp, dtype=np.int64) if slot_perm is None else np.asarray(slot_perm, dtype=np.int64)
        inv = np.argsort(self.slot_perm)
        self._projs = {}
        for name, w, b_bits in (("w1", w1, bits[0]), ("w3", w3, bits[1]), ("w2", w2, bits[2])):
            qw, s, b = mx.quantize(w, group_size=64, bits=b_bits)
            inv_mx = mx.array(inv.astype(np.int32))
            self._projs[name] = (qw[inv_mx], s[inv_mx], b[inv_mx], b_bits, "affine")

    def proj(self, name: str):
        return self._projs[name]


class _PermutableStore:
    """Minimal ExpertStore duck-type for #05 slot / group-width / hit-order permutation tests."""

    def __init__(self, slab: _PermutableSlab, *, batch_width: int = 24, resident_ids: set[int] | None = None):
        self._slab = slab
        self._batch_width = int(batch_width)
        self._resident = set() if resident_ids is None else set(resident_ids)
        self.stats = {"bytes": 0, "wait_s": 0.0}

    def resident(self, key: str, e: int) -> bool:
        return int(e) in self._resident

    def batch_size(self, key: str, default: int) -> int:
        return self._batch_width

    def demand(self, key: str, group):
        return nullcontext()

    def prefetch(self, key: str, group, optional: bool = False):
        return None

    def reserve(self, key: str, ids):
        return None

    def get_slots(self, key: str, group):
        slots = [int(self._slab.slot_perm[int(e)]) for e in group]
        return self._slab, slots


def run_moe_permutation_suite(
    *,
    n_experts: int = 16,
    n_rows: int = 12,
    topk: int = 4,
    dim: int = 256,
    inter: int = 128,
    bits: tuple[int, int, int] = (4, 4, 4),
    seed: int = 20261221,
    invariant: bool = True,
) -> dict:
    """Run slot, row, group-width, and hit-first permutation checks on `batch._moe_rows`.

    Returns exact max absolute float32 diffs and first divergence record across permutations.
    """
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    w1 = (mx.random.normal((n_experts, inter, dim)) * 0.05).astype(mx.bfloat16)
    w3 = (mx.random.normal((n_experts, inter, dim)) * 0.05).astype(mx.bfloat16)
    w2 = (mx.random.normal((n_experts, dim, inter)) * 0.05).astype(mx.bfloat16)
    x = (mx.random.normal((n_rows, dim)) * 0.1).astype(mx.bfloat16)
    xq = x
    y0 = (mx.random.normal((n_rows, dim)) * 0.05).astype(mx.float32)

    # Skewed routing so some experts receive multiple rows (triggers sorted_indices=True tiling in baseline).
    raw_logits = rng.normal(size=(n_rows, n_experts))
    raw_logits[:, :3] += 2.2
    idx_np = np.argsort(-raw_logits, axis=1)[:, :topk].astype(np.int64)
    raw_w = np.exp(np.take_along_axis(raw_logits, idx_np, axis=1))
    raw_w = (raw_w / raw_w.sum(axis=1, keepdims=True)).astype(np.float32)
    w_mx = mx.array(raw_w)
    scores_mx = mx.array(raw_logits.astype(np.float32))
    ffn_a = SimpleNamespace(swiglu_limit=10.0)

    def _run_case(slot_perm, row_perm, group_width, resident_ids, hit_first):
        slab = _PermutableSlab(w1, w3, w2, bits=bits, slot_perm=slot_perm)
        store = _PermutableStore(slab, batch_width=group_width, resident_ids=resident_ids)
        ffn = SimpleNamespace(key="L00", n_routed=n_experts, EXPERT_BATCH=group_width, a=ffn_a, experts=store)
        rp = np.asarray(row_perm, dtype=np.int64)
        rp_mx = mx.array(rp.astype(np.int32))
        rec = BT.RoutingRecorder(model_family="deepseek", mode="invariant" if invariant else "live")
        orig_hf = BT.HIT_FIRST
        BT.HIT_FIRST = hit_first
        try:
            t0 = time.perf_counter()
            with BT.routing_recorder_scope(rec):
                out = BT._moe_rows(
                    ffn,
                    x[rp_mx],
                    xq[rp_mx],
                    w_mx[rp_mx],
                    idx_np[rp],
                    y0[rp_mx],
                    invariant=invariant,
                    step_idx=0,
                    layer_idx=0,
                    router_scores=scores_mx[rp_mx],
                )
            mx.eval(out)
            dt_ms = (time.perf_counter() - t0) * 1e3
        finally:
            BT.HIT_FIRST = orig_hf
        inv_r = np.argsort(rp)
        # Re-index recorder rows back to original row indices for logical comparison
        for r in rec.records:
            r["row"] = int(rp[r["row"]])
        return np.asarray(out[mx.array(inv_r.astype(np.int32))]), rec.records, dt_ms

    ident_rows = np.arange(n_rows, dtype=np.int64)
    ident_slots = np.arange(n_experts, dtype=np.int64)
    ref_out, ref_rec, ref_ms = _run_case(ident_slots, ident_rows, 24, set(), False)

    cases = {
        "slot_perm": _run_case(rng.permutation(n_experts), ident_rows, 24, set(), False),
        "row_perm": _run_case(ident_slots, rng.permutation(n_rows), 24, set(), False),
        "group_width_1": _run_case(ident_slots, ident_rows, 1, set(), False),
        "group_width_3": _run_case(ident_slots, ident_rows, 3, set(), False),
        "hit_first_reverse": _run_case(ident_slots, ident_rows, 2, {1, 2, 5, 7}, True),
        "all_combined": _run_case(rng.permutation(n_experts), rng.permutation(n_rows), 3, {0, 2, 4, 6}, True),
    }

    report = {
        "scope": "local_synthetic_moe_permutation_check (does NOT substitute for physical 4-Mac TB link)",
        "invariant": invariant,
        "bits": list(bits),
        "n_experts": n_experts,
        "n_rows": n_rows,
        "topk": topk,
        "ref_ms": round(ref_ms, 3),
        "cases": {},
    }
    for name, (out, rec, dt_ms) in cases.items():
        diff = float(np.max(np.abs(out - ref_out)))
        div = BT.find_first_divergence(ref_rec, rec)
        report["cases"][name] = {
            "bit_exact": bool(np.array_equal(out, ref_out)),
            "max_abs_diff": diff,
            "ms": round(dt_ms, 3),
            "first_divergence": div,
        }
    report["all_bit_exact"] = all(c["bit_exact"] for c in report["cases"].values())
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_diff = sub.add_parser("diff", help="Find first divergence between two #05 routing-replay JSONL files")
    p_diff.add_argument("trace_a", type=Path)
    p_diff.add_argument("trace_b", type=Path)
    p_diff.add_argument("--weight-tol", type=float, default=0.0)

    p_perm = sub.add_parser("verify-invariance", help="Run slot/row/group-width/hit-first permutation checks")
    p_perm.add_argument("--n-rows", type=int, default=16)
    p_perm.add_argument("--n-experts", type=int, default=16)
    p_perm.add_argument("--topk", type=int, default=6)
    p_perm.add_argument("--dim", type=int, default=512)
    p_perm.add_argument("--inter", type=int, default=256)
    p_perm.add_argument("--bits", default="3,3,3")
    p_perm.add_argument("--seed", type=int, default=20261221)
    p_perm.add_argument("--json", action="store_true")

    args = p.parse_args()
    if args.cmd == "diff":
        ra = BT.RoutingRecorder.from_jsonl(args.trace_a)
        rb = BT.RoutingRecorder.from_jsonl(args.trace_b)
        div = BT.find_first_divergence(ra, rb, weight_tol=args.weight_tol)
        print(json.dumps({"exact": div is None, "records_a": len(ra), "records_b": len(rb), "first_divergence": div}, indent=2))
    else:
        bits = tuple(int(x) for x in args.bits.split(","))
        base = run_moe_permutation_suite(
            n_experts=args.n_experts, n_rows=args.n_rows, topk=args.topk,
            dim=args.dim, inter=args.inter, bits=bits, seed=args.seed, invariant=False,
        )
        inv = run_moe_permutation_suite(
            n_experts=args.n_experts, n_rows=args.n_rows, topk=args.topk,
            dim=args.dim, inter=args.inter, bits=bits, seed=args.seed, invariant=True,
        )
        print(json.dumps({"baseline": base, "invariant": inv}, indent=2))


if __name__ == "__main__":
    main()
