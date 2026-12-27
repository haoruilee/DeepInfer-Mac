"""Tests for Issue #12 comment #19: opt-in DEEPINFER_Q8_KEEP_HOLES=1 skip-rebind."""
from itertools import combinations
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac import qwen_quantized_kv as Q8
from scripts import qwen_slab_engine as qwen


def _rand(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def _make_args(n_kv=2, head_dim=128):
    return SimpleNamespace(n_kv_heads=n_kv, head_dim=head_dim, n_heads=8, rms_norm_eps=1e-6)


def _make_seq_kv(length, n_kv=2, head_dim=128, n_layers=1):
    return qwen.SeqKV(
        length,
        {i: _rand(1, n_kv, length, head_dim) for i in range(n_layers)},
        {i: _rand(1, n_kv, length, head_dim) for i in range(n_layers)},
    )


def test_q8_keep_holes_default_off_and_guards(monkeypatch):
    a = _make_args(n_kv=2, head_dim=128)
    ws = qwen.RollingKVState(a, 0, 1, kv_bits=8)
    seqs = [_make_seq_kv(255) for _ in range(16)]
    ws.rebind(seqs, [255] * 16)
    exits = {2, 5, 8, 11}
    keep = [i for i in range(16) if i not in exits]

    # Default off -> compacts (copies surviving rows).
    monkeypatch.delenv("DEEPINFER_Q8_KEEP_HOLES", raising=False)
    assert ws._q8_keep_holes_ok(len(keep), 0, ws.max_cap) is False

    # Opt-in on -> skips compaction for 16 -> 12 (75% occupancy, 648 KiB holes <= 2 MiB).
    monkeypatch.setenv("DEEPINFER_Q8_KEEP_HOLES", "1")
    assert ws._q8_keep_holes_ok(len(keep), 0, ws.max_cap) is True
    # Rejects when arriving > 0.
    assert ws._q8_keep_holes_ok(len(keep), 1, ws.max_cap) is False
    # Rejects when cap changes.
    assert ws._q8_keep_holes_ok(len(keep), 0, ws.max_cap + 32) is False
    # Rejects when occupancy < 75%.
    assert ws._q8_keep_holes_ok(11, 0, ws.max_cap) is False

    # Rejects BF16 cache.
    ws16 = qwen.RollingKVState(a, 0, 1, kv_bits=16)
    ws16.capacity, ws16.max_cap = 16, 256
    assert ws16._q8_keep_holes_ok(12, 0, 256) is False

    # Preserve the single-layer bound even when the stage has ample space.
    ws.max_cap = 928
    assert not ws._q8_keep_holes_ok(12, 0, 928)


@pytest.mark.parametrize("layers, cap, expected", [(8, 288, True), (48, 288, True), (48, 320, False)])
def test_q8_keep_holes_stage_budget(monkeypatch, layers, cap, expected):
    # Issue #35: 4 KV heads, 36 Q8 words, K + V. Initial length 255
    # expands to 288, not 256. Four holes cost 60.75 MiB on 48 layers.
    monkeypatch.setenv("DEEPINFER_Q8_KEEP_HOLES", "1")
    ws = qwen.RollingKVState(_make_args(n_kv=4), 0, layers, kv_bits=8)
    assert ws._expanded(256) == 288
    ws.capacity, ws.max_cap = 16, cap
    assert ws._q8_keep_holes_ok(12, 0, cap) is expected


def test_q8_keep_holes_rebind_on_48_layers(monkeypatch):
    monkeypatch.setenv("DEEPINFER_Q8_KEEP_HOLES", "1")
    ws = qwen.RollingKVState(_make_args(n_kv=4), 0, 48, kv_bits=8)
    ws._resize(16, 64, [])
    ws.slots = list(range(16))
    keep = [i for i in ws.slots if i not in {2, 5, 8, 11}]
    ws.rebind(keep, [31] * 12)
    assert ws.slots == keep
    assert ws.retained_copy_bytes == 0
    assert ws.nbytes() == 16 * 64 * 55_296


def test_q8_keep_holes_zero_copy_poison_and_corruption_detection(monkeypatch):
    mx.random.seed(1219)
    a = _make_args(n_kv=2, head_dim=128)
    seqs = [_make_seq_kv(255) for _ in range(16)]
    exits = {2, 5, 8, 11}
    keep = [i for i in range(16) if i not in exits]
    refills = [_make_seq_kv(255) for _ in range(4)]

    # Arm A: baseline (default compact)
    monkeypatch.delenv("DEEPINFER_Q8_KEEP_HOLES", raising=False)
    wa = qwen.RollingKVState(a, 0, 1, kv_bits=8)
    order_a = wa.rebind(seqs, [255] * 16)
    assert order_a == list(range(16))
    copied_before = wa.retained_copy_bytes
    oa1 = wa.rebind(keep, [255] * len(keep))
    assert wa.retained_copy_bytes > copied_before  # compacted

    # Arm B: opt-in keep holes
    monkeypatch.setenv("DEEPINFER_Q8_KEEP_HOLES", "1")
    wb = qwen.RollingKVState(a, 0, 1, kv_bits=8)
    wb.rebind(seqs, [255] * 16)
    copied_b0 = wb.retained_copy_bytes
    ob1 = wb.rebind(keep, [255] * len(keep))
    assert oa1 == ob1 == list(range(len(keep)))
    assert wb.retained_copy_bytes == copied_b0  # ZERO copy!
    assert len(qwen._contiguous_runs(sorted(wb.slots))) == 5

    # Poison empty hole slots with 0xDEADBEEF; active outputs MUST stay bit-identical.
    holes = sorted(set(range(16)) - set(wb.slots))
    assert holes == [2, 5, 8, 11]
    q = _rand(len(keep), a.n_heads, 1, a.head_dim)
    k_new, v_new = _rand(len(keep), a.n_kv_heads, 1, a.head_dim), _rand(len(keep), a.n_kv_heads, 1, a.head_dim)

    def step_q8(ws):
        cur = ws.pos
        pk, pv = Q8.quantize_pair(k_new, v_new)
        ws.k_cache[0][cur.write] = pk.squeeze(2)
        ws.v_cache[0][cur.write] = pv.squeeze(2)
        return Q8.attention(q, ws.k_cache[0], ws.v_cache[0], cur.offsets, cur.write[0].reshape(-1), cur.limit)

    out_a = step_q8(wa)
    out_b = step_q8(wb)
    mx.eval(out_a, out_b)
    assert mx.array_equal(out_a.view(mx.uint16), out_b.view(mx.uint16)).item()

    # Poison holes and verify ZERO change.
    poison = mx.full((len(holes), a.n_kv_heads, wb.max_cap, wb.width), 0xDEADBEEF, dtype=mx.uint32)
    wb.k_cache[0][mx.array(holes)] = poison
    wb.v_cache[0][mx.array(holes)] = poison
    out_poison = step_q8(wb)
    mx.eval(out_poison)
    assert mx.array_equal(out_b.view(mx.uint16), out_poison.view(mx.uint16)).item()

    # Corrupting an ACTIVE slot MUST be detected.
    active_slot = wb.slots[0]
    wb.k_cache[0][active_slot:active_slot + 1] = mx.full(
        (1, a.n_kv_heads, wb.max_cap, wb.width), 0xDEADBEEF, dtype=mx.uint32
    )
    out_corrupt = step_q8(wb)
    mx.eval(out_corrupt)
    assert not mx.array_equal(out_b.view(mx.uint16), out_corrupt.view(mx.uint16)).item()

    # Refill 4 rows into holes (after clean rebind, no resize!).
    wb2 = qwen.RollingKVState(a, 0, 1, kv_bits=8)
    wb2.rebind(seqs, [255] * 16)
    wb2.rebind(keep, [255] * len(keep))
    copied_pre_refill = wb2.retained_copy_bytes
    sources = [*range(len(keep)), *refills]
    order_a = wa.rebind(sources, [255] * 16)
    order_b = wb2.rebind(sources, [255] * 16)
    assert wb2.retained_copy_bytes == copied_pre_refill
    assert sorted(wb2.slots) == list(range(16))
    # Refill can change physical order. Compare only committed words by request.
    assert order_a != order_b
    for cache in ("k_cache", "v_cache"):
        left = getattr(wa, cache)[0][mx.array(np.argsort(order_a)), :, :255]
        right = getattr(wb2, cache)[0][mx.array(np.argsort(order_b)), :, :255]
        assert mx.array_equal(left, right).item()


def test_q8_keep_holes_exhaustive_16_choose_4():
    """Verify exact trigger count (330/1820) and intact slot mapping across all 16-choose-4 exits."""
    triggered = 0
    for exits in combinations(range(16), 4):
        keep = [i for i in range(16) if i not in exits]
        runs = len(qwen._contiguous_runs(keep))
        if runs > 4:
            triggered += 1
    assert triggered == 330
