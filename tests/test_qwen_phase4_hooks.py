"""Focused tests for Qwen Phase 4 engine hooks: #05 invariant/replay + #04/#17/#21 adapters."""
import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac import format as F
from deepinfer_mac.paged_attention import _choose_qgroup_simds
from scripts import qwen_slab_engine as qwen


def test_05_qwen_replay_schema_v1_and_invariant_slot_row_permutation():
    mx.random.seed(505)
    rows, hidden, inter, n_experts, topk = 6, 128, 64, 8, 4
    w_gate = mx.random.normal((n_experts, inter, hidden)).astype(mx.bfloat16)
    w_up = mx.random.normal((n_experts, inter, hidden)).astype(mx.bfloat16)
    w_down = mx.random.normal((n_experts, hidden, inter)).astype(mx.bfloat16)

    def pack(w):
        wq, ws, wb = mx.quantize(w, group_size=F.GROUP, bits=4)
        return (wq, ws, wb, 4)

    # Permute physical slot table and verify identical invariant MoE outputs.
    perm = np.array([5, 2, 7, 0, 4, 1, 6, 3], dtype=np.int32)
    inv_perm = np.argsort(perm)
    proj_id = (pack(w_gate), pack(w_up), pack(w_down))
    proj_pm = (
        pack(w_gate[mx.array(inv_perm)]),
        pack(w_up[mx.array(inv_perm)]),
        pack(w_down[mx.array(inv_perm)]),
    )
    slots_id = mx.arange(n_experts, dtype=mx.uint32)
    slots_pm = mx.array(perm, dtype=mx.uint32)

    h = mx.random.normal((rows, hidden)).astype(mx.bfloat16)
    logits = mx.random.normal((rows, n_experts)).astype(mx.float32)

    rec_id, rec_pm = [], []
    y_id = qwen._resident_ffn(
        h, logits, slots_id, topk, True, proj_id,
        invariant=True, recorder=rec_id.append, step=1, layer=3, layer_key="L03",
    )
    y_pm = qwen._resident_ffn(
        h, logits, slots_pm, topk, True, proj_pm,
        invariant=True, recorder=rec_pm.append, step=1, layer=3, layer_key="L03",
    )
    mx.eval(y_id, y_pm)
    assert mx.array_equal(y_id, y_pm).item(), "slot permutation must be bit-exact in invariant mode"

    # Schema-v1 fields match agreed #05 DeepSeek contract.
    assert len(rec_id) == rows
    rec = rec_id[0]
    for field in (
        "schema_version", "model_family", "mode", "step", "layer", "layer_key",
        "row", "wave", "logical_experts", "route_weights", "physical_slots",
        "gather_qmm_shape", "reduction_order", "top2_logit_margin", "boundary_logit_margin",
    ):
        assert field in rec
    assert rec["schema_version"] == 1
    assert rec["model_family"] == "qwen"
    assert rec["logical_experts"] == rec_pm[0]["logical_experts"]
    assert rec["reduction_order"] == rec_pm[0]["reduction_order"]


def test_04_17_21_hooks_default_off_and_chip_default_none():
    # Default-off behavior matches baseline.
    af = qwen._ActivationForecast()
    assert af.use_adaptive is False
    ids, ranked = af.propose(np.array([1.0, 0.8, 0.1, 0.0], np.float32), 2, 2)
    assert len(ids) == 2 and len(ranked) == 2
    af.observe([0, 1])
    assert af.predicted == 2 and af.matched == 2

    sc = qwen._SSDProposalCost(moe=True)
    assert sc.use_controller is False
    assert bool(sc.permits(0.95, [])) is True
    assert "alpha" in sc.summary()

    # Baseline chip=None keeps exact 2a4123d SIMDS=4 on dim=128.
    assert _choose_qgroup_simds(32, 4, 128, chip=None) == (4, 4)
    assert _choose_qgroup_simds(32, 4, 128, chip="m4") == (4, 8)
    assert _choose_qgroup_simds(32, 4, 128, chip="m3") == (4, 4)


def test_04_17_21_live_hooks_with_expert_control():
    ec = pytest.importorskip("deepinfer_mac.expert_control")

    # #04 AdaptiveForecastController hook
    af = qwen._ActivationForecast(use_adaptive=True, layer_key="L02")
    assert isinstance(af._controller, ec.AdaptiveForecastController)
    ids, ranked = af.propose(np.array([2.0, 1.5, 0.2, 0.1], np.float32), 2, 2)
    assert len(ids) == 2 and len(ranked) == 2
    af.observe([0, 1], wait_s=0.001, lead_s=0.002, absorbed_bytes=1024)
    assert af.predicted == 2 and af.matched == 2

    # #17 SpeculativeCostController hook
    sc = qwen._SSDProposalCost(moe=True, use_controller=True)
    assert isinstance(sc._controller, ec.SpeculativeCostController)
    assert isinstance(sc.permits(0.95, []), bool)
    sc.observe([0.9, 0.8], 2, 0.012, 0.002, 0.010)
    assert "modes" in sc.summary()

    # #21 resident_moe_grouped_ffn hook
    mx.random.seed(2121)
    rows, hidden, inter, n_experts, topk = 8, 128, 64, 4, 2
    wg = mx.random.normal((n_experts, inter, hidden)).astype(mx.bfloat16)
    wu = mx.random.normal((n_experts, inter, hidden)).astype(mx.bfloat16)
    wd = mx.random.normal((n_experts, hidden, inter)).astype(mx.bfloat16)
    wgu_q, wgu_s, wgu_b = ec.pack_gate_up_weights(
        *mx.quantize(wg, group_size=F.GROUP, bits=4),
        *mx.quantize(wu, group_size=F.GROUP, bits=4),
    )
    wd_q, wd_s, wd_b = mx.quantize(wd, group_size=F.GROUP, bits=4)
    projs = ((wgu_q, wgu_s, wgu_b, 4), None, (wd_q, wd_s, wd_b, 4))
    slots = mx.arange(n_experts, dtype=mx.uint32)
    h = mx.random.normal((rows, hidden)).astype(mx.bfloat16)
    logits = mx.random.normal((rows, n_experts)).astype(mx.float32)

    y_grp = qwen._resident_ffn(h, logits, slots, topk, True, projs, grouped_helper=True)
    y_inv = qwen._resident_ffn(h, logits, slots, topk, True, projs, invariant=True)
    mx.eval(y_grp, y_inv)
    max_abs = float(np.max(np.abs(np.asarray(y_inv.astype(mx.float32)))))
    diff = float(np.max(np.abs(np.asarray(y_grp.astype(mx.float32)) - np.asarray(y_inv.astype(mx.float32)))))
    rel_diff = diff / max(1.0, max_abs)
    assert rel_diff < 0.02, f"grouped_helper vs invariant rel_diff={rel_diff} (diff={diff}, max={max_abs})"
