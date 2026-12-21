"""Acceptance tests for 16 KiB-aligned Sub-Expert Active-Tile SwiGLU streaming (Gate G2.1)."""
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from deepinfer_mac import format as F
from deepinfer_mac.subexpert import (
    SubExpertLayout,
    SubExpertStore,
    check_subexpert_acceptance,
    coalesce_tile_runs,
    coalesce_tile_runs_with_gaps,
    convert_layer_to_subexpert,
    default_tile_inter,
    moe_delta_cosine,
    permute_expert_group_lossless,
)


def _write_synthetic_experts(path: Path, layout: F.ExpertLayout, n_experts: int = 8, seed: int = 42):
    mx.random.seed(seed)
    records = []
    ref_weights = []
    for _ in range(n_experts):
        w1_f = (mx.random.normal((layout.inter, layout.dim)) * 0.04).astype(mx.bfloat16)
        w3_f = (mx.random.normal((layout.inter, layout.dim)) * 0.04).astype(mx.bfloat16)
        w2_f = (mx.random.normal((layout.dim, layout.inter)) * 0.04).astype(mx.bfloat16)
        w1 = mx.quantize(w1_f, group_size=F.GROUP, bits=layout.bits_w1)
        w3 = mx.quantize(w3_f, group_size=F.GROUP, bits=layout.bits_w3)
        w2 = mx.quantize(w2_f, group_size=F.GROUP, bits=layout.bits_w2)
        mx.eval(*w1, *w3, *w2)
        ref_weights.append((w1, w3, w2))

        buf = bytearray(layout.stride)
        cur = 0
        for q, s, b in (w1, w3, w2):
            for arr in (q, s.view(mx.uint16), b.view(mx.uint16)):
                raw = bytes(memoryview(arr).cast("B"))
                buf[cur : cur + len(raw)] = raw
                cur += len(raw)
        assert cur == layout.nbytes
        records.append(bytes(buf))
    path.write_bytes(b"".join(records))
    return ref_weights


def test_flagship_zero_padding_16kib_page_alignment():
    qwen_lay = F.ExpertLayout(4, 4, 4, dim=2048, inter=768)
    qwen_sub = SubExpertLayout(qwen_lay, default_tile_inter(qwen_lay))
    assert qwen_sub.tile_inter == 64 and qwen_sub.n_tiles == 12
    assert qwen_sub.gate_padding == 0 and qwen_sub.gate_stride == 54 * F.ALIGN
    assert qwen_sub.tile_padding == 0 and qwen_sub.tile_stride == 9 * F.ALIGN

    ds_lay = F.ExpertLayout(3, 3, 3, dim=5120, inter=2304)
    ds_sub = SubExpertLayout(ds_lay, default_tile_inter(ds_lay))
    assert ds_sub.tile_inter == 128 and ds_sub.n_tiles == 18
    assert ds_sub.gate_padding == 0 and ds_sub.gate_stride == 315 * F.ALIGN
    assert ds_sub.tile_padding == 0 and ds_sub.tile_stride == 35 * F.ALIGN

    assert coalesce_tile_runs([0, 1, 2, 5, 7, 8]) == [(0, 3), (5, 1), (7, 2)]


@pytest.mark.parametrize("bits", [(4, 4, 4), (3, 3, 3), (2, 2, 3)])
def test_subexpert_full_tile_algebraic_equivalence(tmp_path, bits):
    layout = F.ExpertLayout(*bits, dim=256, inter=256)
    src = tmp_path / "L00_orig.bin"
    dst = tmp_path / "L00_sub.bin"
    ref_weights = _write_synthetic_experts(src, layout, n_experts=6, seed=17)
    sub = convert_layer_to_subexpert(src, dst, layout, tile_inter=64)

    store = SubExpertStore({"L00": dst}, {"L00": sub}, gate_slots=8, tile_slots=32, nocache=False)
    try:
        mx.random.seed(99)
        x = mx.random.normal((3, 256)).astype(mx.bfloat16)
        eids = np.array([[0, 2, 5], [1, 2, 4], [0, 3, 5]], dtype=np.int32)
        raw_w = mx.abs(mx.random.normal((3, 3))).astype(mx.float32)
        weights = (raw_w / mx.sum(raw_w, axis=-1, keepdims=True)).astype(mx.bfloat16)

        got = store.forward_routed("L00", x, eids, weights, energy_keep=1.0)
        mx.eval(got)

        # Reference full-expert SwiGLU evaluation
        ref = mx.zeros((3, 256), dtype=mx.float32)
        for r in range(3):
            xr = x[r : r + 1]
            acc = mx.zeros((1, 256), dtype=mx.float32)
            for k in range(3):
                e = int(eids[r, k])
                w1, w3, w2 = ref_weights[e]
                g = nn.silu(mx.quantized_matmul(xr, *w1, transpose=True, group_size=F.GROUP, bits=bits[0]))
                u = mx.quantized_matmul(xr, *w3, transpose=True, group_size=F.GROUP, bits=bits[1])
                h = (g * u).astype(mx.bfloat16)
                y = mx.quantized_matmul(h, *w2, transpose=True, group_size=F.GROUP, bits=bits[2])
                acc = acc + y.astype(mx.float32) * weights[r, k].astype(mx.float32)
            ref[r] = acc[0]
        ref_bf16 = ref.astype(mx.bfloat16)
        mx.eval(ref_bf16)

        a = np.asarray(got.astype(mx.float32))
        b = np.asarray(ref_bf16.astype(mx.float32))
        diff = float(np.max(np.abs(a - b)))
        cos = float(np.dot(a.reshape(-1), b.reshape(-1)) / (np.linalg.norm(a) * np.linalg.norm(b)))
        # Summing T=4 BF16 tile outputs differs from monolithic FP32->BF16 qmm by at most 1-2 BF16 ULPs
        assert diff <= 0.004 and cos > 0.99999, f"diff={diff}, cos={cos}"
    finally:
        store.close()


def test_subexpert_selective_tile_io_reduction_and_fidelity(tmp_path):
    # Use a geometry with 0 padding so byte ratios directly reflect active tiles
    layout = F.ExpertLayout(4, 4, 4, dim=2048, inter=768)
    src = tmp_path / "L01_orig.bin"
    dst = tmp_path / "L01_sub.bin"
    mx.random.seed(123)
    # Create experts where 4 of 12 tiles carry strong positive gate projections
    records = []
    for _ in range(4):
        scale_mask = mx.concatenate([
            mx.full((256, 2048), 0.12, dtype=mx.bfloat16),
            mx.full((512, 2048), 0.005, dtype=mx.bfloat16),
        ], axis=0)
        w1_f = (mx.random.normal((768, 2048)).astype(mx.bfloat16) * scale_mask).astype(mx.bfloat16)
        w3_f = (mx.random.normal((768, 2048)) * 0.03).astype(mx.bfloat16)
        w2_f = (mx.random.normal((2048, 768)) * 0.03).astype(mx.bfloat16)
        w1 = mx.quantize(w1_f, group_size=F.GROUP, bits=4)
        w3 = mx.quantize(w3_f, group_size=F.GROUP, bits=4)
        w2 = mx.quantize(w2_f, group_size=F.GROUP, bits=4)
        mx.eval(*w1, *w3, *w2)
        buf = bytearray(layout.stride)
        cur = 0
        for q, s, b in (w1, w3, w2):
            for arr in (q, s.view(mx.uint16), b.view(mx.uint16)):
                raw = bytes(memoryview(arr).cast("B"))
                buf[cur : cur + len(raw)] = raw
                cur += len(raw)
        records.append(bytes(buf))
    src.write_bytes(b"".join(records))
    sub = convert_layer_to_subexpert(src, dst, layout, tile_inter=64)

    store_full = SubExpertStore({"L01": dst}, {"L01": sub}, gate_slots=8, tile_slots=64, nocache=False)
    store_sparse = SubExpertStore({"L01": dst}, {"L01": sub}, gate_slots=8, tile_slots=64, nocache=False)
    try:
        x = mx.random.normal((1, 2048)).astype(mx.bfloat16)
        eids = np.array([[0, 1, 2, 3]], dtype=np.int32)
        w = mx.full((1, 4), 0.25, dtype=mx.bfloat16)
        y_full = store_full.forward_routed("L01", x, eids, w, energy_keep=1.0)
        y_sparse = store_sparse.forward_routed("L01", x, eids, w, energy_keep=0.98)
        mx.eval(y_full, y_sparse)

        assert store_sparse.stats["total_bytes"] < 0.65 * store_full.stats["total_bytes"]
        vf = np.asarray(y_full.astype(mx.float32)).reshape(-1)
        vs = np.asarray(y_sparse.astype(mx.float32)).reshape(-1)
        cos = float(np.dot(vf, vs) / (np.linalg.norm(vf) * np.linalg.norm(vs)))
        assert cos > 0.992, f"cosine={cos}"
    finally:
        store_full.close()
        store_sparse.close()


def test_subexpert_gap_discard_and_lossless_group_permutation(tmp_path):
    """#30: gap-discard coalescing via separate discard buffer reduces pread calls with
    exact outputs, and offline GROUP=64 W1/W3-row & W2-col-group permutation preserves
    quant groups/scales/biases verbatim (full-tile relative error < 1e-4)."""
    assert coalesce_tile_runs_with_gaps([0, 2, 3, 6], max_gap_tiles=1) == [
        (0, 4, [0, 2, 3]),
        (6, 1, [0]),
    ]
    # Byte gate keeps small gaps (144 KiB <= 256 KiB, e.g. Qwen L12) and splits
    # large gaps (560 KiB > 256 KiB, e.g. DeepSeek L20) to avoid NVMe read amplification.
    assert coalesce_tile_runs_with_gaps(
        [0, 2, 3], max_gap_tiles=1, tile_stride_bytes=144 * 1024, max_gap_bytes=256 * 1024
    ) == [(0, 4, [0, 2, 3])]
    assert coalesce_tile_runs_with_gaps(
        [0, 2, 3], max_gap_tiles=1, tile_stride_bytes=560 * 1024, max_gap_bytes=256 * 1024
    ) == [(0, 1, [0]), (2, 2, [0, 1])]
    layout = F.ExpertLayout(4, 4, 4, dim=256, inter=256)
    src = tmp_path / "L12_orig.bin"
    dst_plain = tmp_path / "L12_plain.bin"
    dst_perm = tmp_path / "L12_perm.bin"
    _write_synthetic_experts(src, layout, n_experts=4, seed=31)
    sub = convert_layer_to_subexpert(src, dst_plain, layout, tile_inter=64)

    # Lossless GROUP=64 permutation preserves exact scales/biases/quantized words
    raw = src.read_bytes()
    out_perm = bytearray()
    for e in range(4):
        rec = raw[e * layout.stride : (e + 1) * layout.stride]
        repacked, perm = permute_expert_group_lossless(rec, sub)
        assert len(perm) == layout.inter // F.GROUP
        out_perm.extend(repacked)
    dst_perm.write_bytes(bytes(out_perm))

    s_plain = SubExpertStore({"L12": dst_plain}, {"L12": sub}, gate_slots=8, tile_slots=32, nocache=False)
    s_perm = SubExpertStore({"L12": dst_perm}, {"L12": sub}, gate_slots=8, tile_slots=32, nocache=False, max_gap_tiles=1)
    try:
        mx.random.seed(77)
        x = mx.random.normal((2, 256)).astype(mx.bfloat16)
        eids = np.array([[0, 2], [1, 3]], dtype=np.int32)
        w = mx.full((2, 2), 0.5, dtype=mx.bfloat16)

        y_plain = s_plain.forward_exact("L12", x, eids, w)
        y_perm = s_perm.forward_exact("L12", x, eids, w)
        mx.eval(y_plain, y_perm)
        a = np.asarray(y_plain.astype(mx.float32))
        b = np.asarray(y_perm.astype(mx.float32))
        rel_err = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-9))
        # Exact full-tile relative error across lossless GROUP=64 permutation must be < 1e-4 (#30)
        assert rel_err < 1e-4, f"rel_err={rel_err}"
        # Test exact/approx acceptance gates
        assert check_subexpert_acceptance({"rel_err": 1e-5, "is_approximate": False}, track="exact")["passed"] is True
        assert check_subexpert_acceptance({"rel_err": 1e-5, "is_approximate": True}, track="exact")["passed"] is False
        assert check_subexpert_acceptance({"rel_err": 2e-4, "is_approximate": False}, track="exact")["passed"] is False

        # Approximate experiment strictly requires explicit opt-in & never counts in exact leaderboard
        with pytest.raises(ValueError, match="allow_approximate"):
            s_perm.forward_approximate_experiment("L12", x, eids, w, energy_keep=0.95)
        y_approx, meta = s_perm.forward_approximate_experiment(
            "L12", x, eids, w, allow_approximate=True, energy_keep=0.95
        )
        mx.eval(y_approx)
        assert meta["is_approximate"] is True
        assert meta["counts_in_exact_leaderboard"] is False
        cos = moe_delta_cosine(y_approx, y_plain)
        approx_gate = check_subexpert_acceptance(
            {"ssd_saving": 0.35, "delta_cosine": cos, "ppl_rel_increase": 0.005, "task_drop_pp": 0.5},
            track="approximate",
        )
        assert approx_gate["counts_in_exact_leaderboard"] is False

        # Verify gap-discard actually coalesces a 1-tile gap and records gap_bytes
        s_gap = SubExpertStore({"L12": dst_plain}, {"L12": sub}, gate_slots=4, tile_slots=16, nocache=False, max_gap_tiles=1)
        try:
            before_pread = s_gap.stats["pread_calls"]
            s_gap._acquire_tiles("L12", [(0, [0, 2])])
            assert s_gap.stats["pread_calls"] - before_pread == 1
            assert s_gap.stats["gap_bytes"] == sub.tile_stride
            assert s_gap.stats["tile_bytes"] == 2 * sub.tile_stride
        finally:
            s_gap.close()
    finally:
        s_plain.close()
        s_perm.close()

