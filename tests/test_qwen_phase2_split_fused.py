"""Focused correctness tests for Qwen Phase 2: #11 adaptive ragged split-KV, #15 slot packing & QGROUP tuning."""
import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.paged_attention import (
    PAGE,
    PageCursor,
    _choose_qgroup_simds,
    _merge_parts_two_level,
    adaptive_row_parts,
    build_ragged_split_plan,
    dequantize_q8,
)
from deepinfer_mac.qwen_quantized_kv import assert_exclusive_writes, quantize_pair, quantize_pair_for_slots


def _rand(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


# ---------------------------------------------------------------------------
# #11: Adaptive split-KV & ragged valid (row, part) task table
# ---------------------------------------------------------------------------

def test_11_adaptive_row_parts_bounds_and_two_level_cap():
    # Power-of-two, never exceeds valid pages.
    for vp in (1, 2, 3, 4, 8, 16, 64, 256, 512, 1024):
        p = adaptive_row_parts(vp, n_rows=1, heads=32, chip="m4", allow_64=False)
        assert p in (1, 2, 4, 8, 16, 32)
        assert p <= vp
    # Opt-in two-level 64 only when small batch and long KV.
    assert adaptive_row_parts(1024, n_rows=1, heads=32, chip="m4", allow_64=True) == 64
    assert adaptive_row_parts(1024, n_rows=4, heads=32, chip="m4", allow_64=True) <= 32
    assert adaptive_row_parts(100, n_rows=1, heads=32, chip="m4", allow_64=True) <= 32


def test_11_build_ragged_split_plan_uniform_vs_skewed():
    # Equal-length rows stay on fast rectangular grid.
    uni = build_ragged_split_plan(np.array([4096, 4096, 4096, 4096], np.int32), heads=32)
    assert uni.is_ragged is False
    assert uni.task_rows is None

    # Skewed [64, 4K, 27K, 55K] uses compact (row, part) task table.
    skew = build_ragged_split_plan(np.array([63, 4095, 27000, 54909], np.int32), heads=32)
    assert skew.is_ragged is True
    assert skew.num_tasks < 4 * skew.max_parts
    assert skew.row_offsets.tolist()[-1] == skew.num_tasks
    assert skew.row_parts[0] == 1  # short row emits zero empty slices


@pytest.mark.parametrize("kv_bits", [8, 16])
@pytest.mark.parametrize("dim,heads,hkv", [(32, 8, 2), (64, 8, 2), (128, 32, 4)])
def test_11_ragged_split_matches_reference_mixed_lengths(kv_bits, dim, heads, hkv):
    mx.random.seed(1111)
    pos = np.array([63, 255, 2047, 8192], dtype=np.int32)
    rows = len(pos)
    width = int(pos.max()) // PAGE + 1
    ids = np.random.default_rng(21).permutation(rows * width).reshape(rows, width)
    table = mx.array(ids, mx.int32)
    q = _rand(rows, heads, 1, dim)
    k, v = _rand(rows, hkv, 1, dim), _rand(rows, hkv, 1, dim)
    raw_k = _rand(rows * width * PAGE, hkv, dim)
    raw_v = _rand(rows * width * PAGE, hkv, dim)
    if kv_bits == 8:
        qk, qv = quantize_pair(raw_k.transpose(1, 0, 2)[None], raw_v.transpose(1, 0, 2)[None])
        keys = mx.contiguous(qk[0].transpose(1, 0, 2))
        vals = mx.contiguous(qv[0].transpose(1, 0, 2))
    else:
        keys, vals = raw_k, raw_v

    ref_cur = PageCursor(pos, table, adaptive_split=False)
    rag_cur = PageCursor(pos, table, adaptive_split=True)
    assert rag_cur._get_split_plan(heads).is_ragged is True

    o_ref = ref_cur.attend(q, k, v, keys, vals)
    o_rag = rag_cur.attend(q, k, v, keys, vals)
    mx.eval(o_ref, o_rag)
    diff = float(np.max(np.abs(np.asarray(o_rag.astype(mx.float32)) - np.asarray(o_ref.astype(mx.float32)))))
    limit = 0.025 if kv_bits == 8 else 0.01
    assert diff < limit, f"kv_bits={kv_bits} dim={dim} max_diff={diff}"


def test_11_two_level_lse_merge_64_parts():
    mx.random.seed(1112)
    rows, heads, parts, dim = 2, 4, 64, 128
    partial = mx.random.normal((rows * heads, parts, dim), dtype=mx.float32)
    lse = mx.random.normal((rows * heads, parts), dtype=mx.float32)
    out = _merge_parts_two_level()(
        inputs=[partial, lse],
        template=[("PARTS", parts), ("DIM", dim), ("OUT", mx.bfloat16)],
        grid=(dim, rows * heads, 1),
        threadgroup=(dim, 1, 1),
        output_shapes=[(rows, heads, 1, dim)],
        output_dtypes=[mx.bfloat16],
    )[0]
    w = mx.softmax(lse, axis=-1)[..., None]
    ref = mx.sum(partial * w, axis=1).reshape(rows, heads, 1, dim)
    diff = float(np.max(np.abs(np.asarray(out.astype(mx.float32)) - np.asarray(ref))))
    assert diff < 0.02, f"two-level 64-part LSE merge diff={diff}"


# ---------------------------------------------------------------------------
# #15: Fused/compact Q8 slot packing & M3/M4 QGROUP=1/2/4 tuning (no QGROUP=8)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim,hkv,rows", [(32, 2, 1), (64, 2, 4), (128, 4, 1), (128, 4, 8)])
def test_15_quantize_pair_for_slots_byte_identical(dim, hkv, rows):
    mx.random.seed(1515)
    k, v = _rand(rows, hkv, 1, dim), _rand(rows, hkv, 1, dim)
    ref_k, ref_v = quantize_pair(k, v)
    got_k, got_v = quantize_pair_for_slots(k, v)
    mx.eval(ref_k, ref_v, got_k, got_v)
    assert got_k.shape == (rows, hkv, dim // 32 * 9)
    assert mx.array_equal(got_k, ref_k.squeeze(2)).item()
    assert mx.array_equal(got_v, ref_v.squeeze(2)).item()


def test_15_assert_exclusive_writes_and_qgroup8_guard():
    assert_exclusive_writes(mx.array([1, 5, 9, 12], mx.int32))
    with pytest.raises(ValueError, match="Non-exclusive"):
        assert_exclusive_writes(mx.array([1, 5, 5, 12], mx.int32))

    # Hard regression guard against QGROUP=8 register spill on M3/M4.
    with pytest.raises(ValueError, match="QGROUP=8"):
        _choose_qgroup_simds(32, 4, 128, qgroup_override=8)

    for chip in ("m3", "m4"):
        g, s = _choose_qgroup_simds(32, 4, 128, chip=chip)
        assert g in (1, 2, 4) and s in (4, 8)


@pytest.mark.parametrize("qgroup,simds", [(1, 4), (2, 4), (4, 4), (4, 8)])
def test_15_fused_slot_write_and_qgroup_tuning_parity(qgroup, simds):
    mx.random.seed(1516)
    rows, heads, hkv, dim = 4, 32, 4, 128
    pos = np.array([63, 127, 255, 513], dtype=np.int32)
    width = 10
    table = mx.array(np.random.default_rng(7).permutation(rows * width).reshape(rows, width), mx.int32)
    q = _rand(rows, heads, 1, dim)
    k, v = _rand(rows, hkv, 1, dim), _rand(rows, hkv, 1, dim)
    raw_k = _rand(rows * width * PAGE, hkv, dim)
    raw_v = _rand(rows * width * PAGE, hkv, dim)
    qk, qv = quantize_pair(raw_k.transpose(1, 0, 2)[None], raw_v.transpose(1, 0, 2)[None])
    keys_ref = mx.contiguous(qk[0].transpose(1, 0, 2))
    vals_ref = mx.contiguous(qv[0].transpose(1, 0, 2))
    keys_opt = mx.contiguous(qk[0].transpose(1, 0, 2))
    vals_opt = mx.contiguous(qv[0].transpose(1, 0, 2))

    c_ref = PageCursor(pos, table, fused_slot_write=False)
    c_opt = PageCursor(pos, table, fused_slot_write=True, qgroup_override=qgroup, simds_override=simds)
    o_ref = c_ref.attend(q, k, v, keys_ref, vals_ref)
    o_opt = c_opt.attend(q, k, v, keys_opt, vals_opt)
    mx.eval(o_ref, o_opt, keys_ref, keys_opt, vals_ref, vals_opt)

    assert mx.array_equal(keys_ref, keys_opt).item()
    assert mx.array_equal(vals_ref, vals_opt).item()
    diff = float(np.max(np.abs(np.asarray(o_opt.astype(mx.float32)) - np.asarray(o_ref.astype(mx.float32)))))
    assert diff < 0.01, f"qgroup={qgroup} simds={simds} max_diff={diff}"
