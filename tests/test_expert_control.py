"""Unit tests for deepinfer_mac.expert_control (#04, #17, #21)."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from deepinfer_mac import format as F
from deepinfer_mac.expert_control import (
    AdaptiveForecastController,
    RoundAccounting,
    SpeculativeCostController,
    build_stable_expert_order,
    fused_silu_up,
    pack_gate_up_weights,
    rank_expert_union,
    resident_moe_grouped_ffn,
    should_group_experts,
)


class _DummyStore:
    def __init__(self, inflight=0, wait_p95=0.0, absorbed=1.0):
        self._inflight = inflight
        self._wait_p95 = wait_p95
        self._absorbed = absorbed
        self.recorded = []

    def inflight_bytes(self):
        return self._inflight

    def queue_wait_p95_s(self):
        return self._wait_p95

    def absorbed_byte_ratio(self):
        return self._absorbed

    def record_forecast(self, key, ids, *, ahead=1, confidence=1.0):
        self.recorded.append((key, list(ids), ahead, confidence))


def test_adaptive_forecast_controller_hysteresis_and_calibration():
    ctrl = AdaptiveForecastController(
        min_depth=0,
        max_depth=4,
        high_water_wait_s=0.010,
        low_water_wait_s=0.004,
        high_water_inflight_bytes=1000,
        low_water_inflight_ratio=0.5,
    )
    scores = np.linspace(1.0, 0.0, 32, dtype=np.float32)
    store = _DummyStore(inflight=0, wait_p95=0.001, absorbed=1.0)
    plan = ctrl.propose("L01", scores, topk=8, limit=8, store=store)
    assert not plan.throttled and plan.reason == "ok" and len(plan.ids) >= 4
    assert store.recorded

    # Cross high watermark -> enters throttled mode and suppresses low-conf forecasts
    store._inflight = 1200
    plan_t = ctrl.propose("L01", scores, topk=8, limit=8, store=store)
    assert plan_t.throttled and plan_t.ids == [] and plan_t.reason == "backlog_throttled"

    # Between low and high watermark -> stays throttled (hysteresis!)
    store._inflight = 700
    assert ctrl.recommended_depth("L01", store=store) == 0

    # Below low watermark -> recovers
    store._inflight = 400
    assert ctrl.recommended_depth("L01", store=store) >= 1
    ctrl.observe("L01", [0, 1, 2, 3, 4, 5, 6, 7], wait_s=0.002, absorbed_bytes=1024)
    snap = ctrl.snapshot()
    assert snap["throttle_events"] == 1 and snap["recover_events"] == 1

    # Multi-row union ranking
    mscores = np.zeros((3, 16), dtype=np.float32)
    mscores[:, [2, 5, 9]] = [10.0, 8.0, 6.0]
    ranked, uniq = rank_expert_union(mscores, topk=4, width=3, limit=4)
    assert ranked[:3] == [2, 5, 9]
    assert set(ranked).issubset(set(uniq))


def test_speculative_cost_controller_accounting_and_cooldown():
    ctrl = SpeculativeCostController(
        moe=True,
        min_accept_rate=0.3,
        cooldown_trigger=2,
        cooldown_rounds=2,
        max_draft_len=4,
    )
    # High-confidence draft permitted initially
    dec = ctrl.choose_mode({"neural": [0.95, 0.9, 0.85]}, lookup_match_len=0)
    assert dec.mode == "neural" and dec.draft_len >= 1
    assert ctrl.permits(0.95, [], mode="neural")

    # Two bad neural rounds trigger cooldown
    for _ in range(2):
        ctrl.observe_round(RoundAccounting(
            mode="neural",
            probabilities=(0.8, 0.7),
            accepted_tokens=0,
            draft_seconds=0.01,
            verify_seconds=0.08,
            direct_seconds=0.05,
            rollback_seconds=0.005,
            verify_expert_union_bytes=8 << 20,
            direct_expert_bytes=4 << 20,
        ))
    assert not ctrl.permits(0.99, [], mode="neural")
    # Direct rounds drain cooldown and enable a single-token probe
    for _ in range(2):
        ctrl.observe_round(RoundAccounting(
            mode="direct",
            probabilities=(),
            accepted_tokens=0,
            draft_seconds=0.0,
            verify_seconds=0.05,
            direct_seconds=0.05,
        ))
    probe = ctrl.choose_mode({"neural": [0.95, 0.9]}, lookup_match_len=0)
    assert probe.mode == "neural" and probe.is_probe and probe.draft_len == 1
    assert ctrl.rollback_plan(10, 2, 4) == (13, 2)
    summary = ctrl.summary()
    assert summary["modes"]["neural"]["cooldown_triggers"] == 1
    assert summary["modes"]["neural"]["rollback_events"] == 2
    assert summary["modes"]["neural"]["union_bytes"] == 16 << 20


def test_resident_moe_grouped_ffn_matches_direct_and_separate():
    mx.random.seed(7)
    E, D, I, R, K = 8, 128, 64, 16, 4
    w1_f = (mx.random.normal((E, I, D)) * 0.05).astype(mx.bfloat16)
    w3_f = (mx.random.normal((E, I, D)) * 0.05).astype(mx.bfloat16)
    w2_f = (mx.random.normal((E, D, I)) * 0.05).astype(mx.bfloat16)
    q1 = mx.quantize(w1_f, group_size=F.GROUP, bits=4)
    q3 = mx.quantize(w3_f, group_size=F.GROUP, bits=4)
    q2 = mx.quantize(w2_f, group_size=F.GROUP, bits=4)
    gu_q, gu_s, gu_b = pack_gate_up_weights(*q1, *q3)
    p_gu = (gu_q, gu_s, gu_b, 4)
    p1 = (*q1, 4)
    p3 = (*q3, 4)
    p2 = (*q2, 4)

    x = mx.random.normal((R, D)).astype(mx.bfloat16)
    # High reuse: only 4 unique experts across 16*4=64 pairs -> mean_reuse=16
    eids = mx.array(np.random.default_rng(0).integers(0, 4, size=(R, K)).astype(np.int32))
    raw_w = mx.abs(mx.random.normal((R, K))).astype(mx.float32)
    weights = (raw_w / mx.sum(raw_w, axis=-1, keepdims=True)).astype(mx.bfloat16)

    use_g, stats = should_group_experts(R, eids, min_rows=8, min_avg_rows_per_expert=1.5)
    assert use_g and stats["mean_reuse"] >= 1.5
    s_exp, s_rows, s_ranks, inv = build_stable_expert_order(eids)
    # Restoring order yields exact original flattened expert_ids
    assert np.array_equal(np.asarray(s_exp[inv]), np.asarray(eids.reshape(-1)))

    # Verify fused_silu_up matches explicit split
    gu_t = mx.random.normal((4, 2 * I)).astype(mx.bfloat16)
    diff_su = float(mx.max(mx.abs(fused_silu_up(gu_t) - (nn.silu(gu_t[..., :I]) * gu_t[..., I:]))).item())
    assert diff_su == 0.0

    y_grouped, info_g = resident_moe_grouped_ffn(x, eids, weights, p_gu, p2)
    y_sep, info_s = resident_moe_grouped_ffn(x, eids, weights, p1, p2, p_up=p3)
    y_direct, info_d = resident_moe_grouped_ffn(x, eids, weights, p_gu, p2, min_rows=999)
    mx.eval(y_grouped, y_sep, y_direct)

    assert info_g["path"] == "grouped" and info_g["packed_gate_up"] is True
    assert info_s["path"] == "grouped" and info_s["packed_gate_up"] is False
    assert info_d["path"] == "direct"

    max_err_sep = float(mx.max(mx.abs(y_grouped.astype(mx.float32) - y_sep.astype(mx.float32))).item())
    max_err_dir = float(mx.max(mx.abs(y_grouped.astype(mx.float32) - y_direct.astype(mx.float32))).item())
    assert max_err_sep <= 0.02, max_err_sep
    assert max_err_dir <= 0.02, max_err_dir

    # Small batch (1 row) stays direct
    y1, info1 = resident_moe_grouped_ffn(x[:1], eids[:1], weights[:1], p_gu, p2)
    mx.eval(y1)
    assert info1["path"] == "direct"
