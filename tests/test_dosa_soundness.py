"""Adversarial soundness tests for Certified DoSA-Metal upper bounds.

Every counterexample below uses FP4-exact BF16 inputs (satisfying Lemma 1) and verifies
that certified screening never false-prunes a true Top-K key relative to exact BF16 scoring.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model import flash_indexer_mlx as fx
from deepinfer_mac.model.ops import fp4_act_quant


def _require_metal():
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required")


def _make_attn(topk: int = 64):
    return SimpleNamespace(
        layer_id=2,
        is_candidate_source=False,
        uses_candidates=False,
        a=SimpleNamespace(
            index_n_heads=32,
            index_head_dim=128,
            index_topk=topk,
            candidate_topk_blocks=2048,
            candidate_block_size=8,
        ),
    )


def _assert_dosa_matches_dense(monkeypatch, q_np, w_np, k_np, t_adv, *, screen_p=20, topk=64, fused_screen="0"):
    _require_metal()
    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "8192")
    monkeypatch.setenv("DEEPINFER_DOSA_POLICY", "force")
    monkeypatch.setenv("DEEPINFER_DOSA_FUSED_SCREEN", fused_screen)
    monkeypatch.setattr(fx, "DOSA_SCREEN_P", screen_p)

    q = mx.array(q_np, dtype=mx.bfloat16)
    w = mx.array(w_np, dtype=mx.bfloat16)
    k = mx.array(k_np, dtype=mx.bfloat16)
    assert mx.array_equal(fp4_act_quant(q).view(mx.uint16), q.view(mx.uint16)).item()
    assert mx.array_equal(fp4_act_quant(k).view(mx.uint16), k.view(mx.uint16)).item()

    R, T = q.shape[0], k.shape[0]
    vis = mx.full((R,), T, dtype=mx.int32)
    ref_scores = fx._dense_slc_scores(q, w, k)
    ref_ids = fx.radix_topk_sorted(ref_scores, vis, topk)
    profile = {}
    got_ids = fx.run_flash_indexer(_make_attn(topk), q, w, vis, k, T, None, profile=profile)
    mx.eval(ref_ids, got_ids)

    assert profile.get("slabs"), "expected DoSA screening path to run"
    assert t_adv in np.asarray(ref_ids[1]).tolist(), "counterexample must place t_adv in exact Top-K"
    assert mx.array_equal(got_ids, ref_ids).item(), (
        f"DoSA false-pruned exact Top-K (P={screen_p}, fused={fused_screen}, "
        f"t_adv in got={t_adv in np.asarray(got_ids[1]).tolist()})"
    )


def test_key_l2_norm_scales_full_bf16_range():
    """_key_l2_norm_kernel must upper-bound ||k_t||_2 without FP32 squaring underflow or overflow."""
    _require_metal()
    rows = np.zeros((13, 128), dtype=np.float32)
    # 0: exact zero; 1..8: finite normal BF16 spans 2^-126..2^126; 9..12: inf/nan (alone and mixed)
    mags = [0.0, 2.0**-126, 2.0**-75, 2.0**-64, 1.0, 2.0**64, 2.0**120, 2.0**126]
    for i, val in enumerate(mags):
        rows[i, 0] = val
    rows[8, :4] = 2.0**-75  # norm = 2 * 2^-75 = 2^-74
    rows[9, 0] = np.inf
    rows[10, 0] = np.nan
    rows[11, 0], rows[11, 1] = 1.0, np.nan
    rows[12, 0], rows[12, 1] = 1.0, -np.inf

    k = mx.array(rows, dtype=mx.bfloat16)
    # Also include a BF16 subnormal row (0x0001) via uint16 view.
    sub_u16 = np.zeros((1, 128), dtype=np.uint16)
    sub_u16[0, 0] = 0x0001
    k = mx.concatenate([k, mx.array(sub_u16).view(mx.bfloat16)], axis=0)

    T = k.shape[0]
    rho = fx._key_l2_norm_kernel()(
        inputs=[k],
        grid=(T, 1, 1),
        threadgroup=(min(256, T), 1, 1),
        output_shapes=[(T,)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(rho)
    got = np.asarray(rho, dtype=np.float64)

    assert got[0] == 0.0
    for i in range(1, 9):
        true_norm = float(np.linalg.norm(rows[i].astype(np.float64)))
        assert np.isfinite(got[i]) and got[i] >= true_norm, f"row {i}: rho={got[i]} < true={true_norm}"
        assert got[i] <= true_norm * 1.001, f"row {i}: rho={got[i]} too loose vs true={true_norm}"
    assert np.isinf(got[9]) and got[9] > 0
    assert np.isinf(got[10]) or np.isnan(got[10])
    assert np.isinf(got[11]) or np.isnan(got[11])
    assert np.isinf(got[12]) and got[12] > 0
    assert np.isfinite(got[13]) and got[13] >= 2.0**-133


@pytest.mark.parametrize("fused_screen", ["0", "1"])
def test_dosa_no_false_prune_more_than_16_omitted_heads(monkeypatch, fused_screen):
    """P=17 with 32 positive heads omits 17 heads; head m=16 must not be under-bounded by 0.5x."""
    R, H, D, T, K, t_adv = 16, 32, 128, 8192, 64, 3000
    q = np.zeros((R, H, D), dtype=np.float32)
    w = np.ones((R, H), dtype=np.float32)
    k = np.zeros((T, D), dtype=np.float32)
    for h in range(15):
        q[:, h, h] = 2.0
    for h in range(15, 31):
        q[:, h, 32] = -1.5
    q[:, 31, 33] = 1.0
    q[1, 31, 33] = 0.0
    q[1, 31, 32] = 1.0
    k[:K, 0] = 48.0
    k[t_adv, 32] = 128.0
    _assert_dosa_matches_dense(monkeypatch, q, w, k, t_adv, screen_p=17, topk=K, fused_screen=fused_screen)


@pytest.mark.parametrize("fused_screen", ["0", "1"])
def test_dosa_no_false_prune_small_key_norm_underflow(monkeypatch, fused_screen):
    """Default P=20: normal BF16 keys with |k| < 2^-63 must not underflow k_rho to 0."""
    R, H, D, T, K, t_adv = 16, 32, 128, 8192, 64, 3000
    q = np.zeros((R, H, D), dtype=np.float32)
    w = np.zeros((R, H), dtype=np.float32)
    k = np.zeros((T, D), dtype=np.float32)
    for h in range(18):
        q[:, h, h] = 2.0**60
        w[:, h] = 8.0
    q[:, 18, 33] = 2.0**60
    q[1, 18, 33] = 0.0
    q[1, 18, 32] = 2.0**60
    w[:, 18] = 4.0
    k[:K, 0] = 1.5 * (2.0**-77)
    k[t_adv, 32] = 2.0**-75
    _assert_dosa_matches_dense(monkeypatch, q, w, k, t_adv, screen_p=20, topk=K, fused_screen=fused_screen)


@pytest.mark.parametrize("fused_screen", ["0", "1"])
def test_dosa_no_false_prune_negative_support_ftz(monkeypatch, fused_screen):
    """Default P=20: folded negative-support heads must account for inner bf16(q_h . k) FTZ."""
    R, H, D, T, K, t_adv = 16, 32, 128, 8192, 64, 3000
    q = np.zeros((R, H, D), dtype=np.float32)
    w = np.zeros((R, H), dtype=np.float32)
    k = np.zeros((T, D), dtype=np.float32)
    q[:, 0, 0] = 1.0
    w[:, 0] = 1.0
    for h in range(1, 18):
        q[:, h, h] = 2.0**-10
        w[:, h] = -(2.0**67)
    for h in range(18, 32):
        q[:, h, 64] = 2.0**-70
        q[1, h, 64] = 0.0
        q[1, h, 32] = 2.0**-70
        w[:, h] = -(2.0**126)
    k[:, 32] = 2.0**-56
    k[:, 64] = 2.0**-56
    k[:, 1] = 2.0**-50
    k[:K, 32] = 0.0
    k[:K, 64] = 0.0
    k[:K, 1] = 2.0**-64
    k[t_adv, 1] = 0.0
    k[t_adv, 64] = 2.0**-52
    k[t_adv, 32] = 2.0**-64
    _assert_dosa_matches_dense(monkeypatch, q, w, k, t_adv, screen_p=20, topk=K, fused_screen=fused_screen)


@pytest.mark.parametrize("fused_screen", ["0", "1"])
def test_dosa_no_false_prune_cone_projection_ftz(monkeypatch, fused_screen):
    """Default P=20: NNLS cone projection must account for anchor bf16(A_j . k) FTZ flush."""
    R, H, D, T, K, t_adv = 16, 32, 128, 8192, 64, 3000
    q = np.zeros((R, H, D), dtype=np.float32)
    w = np.zeros((R, H), dtype=np.float32)
    k = np.zeros((T, D), dtype=np.float32)
    for h in range(17):
        q[:, h, h] = 1.0
        w[:, h] = 2.0**90
    q[:, 17, 32] = 2.0**-40
    w[:, 17] = 2.0**126
    q[:, 18, 33] = 2.0**-30
    q[1, 18, 33] = 0.0
    q[1, 18, 32] = 2.0**-30
    w[:, 18] = 2.0**115
    k[:K, 0] = 2.0**-93
    k[t_adv, 32] = 2.0**-87
    _assert_dosa_matches_dense(monkeypatch, q, w, k, t_adv, screen_p=20, topk=K, fused_screen=fused_screen)


def test_plan_dosa_rejects_nonfinite_strength():
    """Finite BF16 q*w overflowing FP32 strength must set admit=0 rather than emit an inf certificate."""
    _require_metal()
    R, P = 4, 20
    q = mx.full((R, 32, 128), 2.0**80, dtype=mx.bfloat16)
    w = mx.full((R, 32), 2.0**80, dtype=mx.bfloat16)
    k_samp = mx.ones((64, 128), dtype=mx.bfloat16)
    seed_ok = mx.ones((R,), dtype=mx.uint8)
    _, _, _, _, _, g_rho, eps_f, admit = fx._plan_dosa_kernel()(
        inputs=[q, w, k_samp, seed_ok],
        template=[("P", P)],
        grid=(R * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(R, P, 128), (R, P - 2), (R, P - 2), (R,), (R,), (R,), (R,), (R,)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32, mx.uint8],
    )
    mx.eval(g_rho, eps_f, admit)
    assert np.asarray(admit).tolist() == [0] * R
