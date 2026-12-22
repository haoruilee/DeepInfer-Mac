"""Unit tests for DoSA++ (opt-in approximate sparse attention indexer)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model.dosa_plus_plus import (
    DoSAPPConfig,
    dosa_pp_decode_step,
    dosa_pp_l20_dual_topk,
    dosa_pp_topk,
    estimate_histogram_cutoff,
    fold_direction_numpy,
    global_probe_indices,
    local_stratified_probes,
    regular_interval_thin,
    shared_gather_rerank_bf16,
)
from deepinfer_mac.model.flash_indexer_mlx import radix_topk_sorted
from deepinfer_mac.model.model import CompressorState
from deepinfer_mac.model.ops import index_head_sum


def _exact_bf16_scores(q: mx.array, w: mx.array, k: mx.array, vis: mx.array) -> mx.array:
    sc = index_head_sum(mx.einsum("lhd,td->lht", q.astype(mx.bfloat16), k.astype(mx.bfloat16)), w.astype(mx.bfloat16))
    t = mx.arange(k.shape[0], dtype=mx.int32)[None, :]
    return mx.where(t < vis[:, None], sc, mx.array(-float("inf"), dtype=mx.bfloat16))


def test_fold_direction_prop1_mse_optimality():
    rng = np.random.default_rng(123)
    H, D, M = 32, 64, 512
    q = rng.standard_normal((H, D)).astype(np.float32) * 0.2
    w = rng.uniform(0.1, 1.0, size=(H,)).astype(np.float32)
    k = rng.standard_normal((M, D)).astype(np.float32)
    # Inject a strong correlated tail so active head probabilities vary across heads.
    k[:16] += q[:4].mean(axis=0, keepdims=True) * 4.0

    q_tilde, p_hat, recall = fold_direction_numpy(q, w, k, rho=0.05)
    assert q_tilde.shape == (D,)
    assert p_hat.shape == (H,)
    assert np.all((p_hat >= 0.0) & (p_hat <= 1.0))
    assert 0.0 <= recall <= 1.0

    # Verify Prop. 1: q_tilde = sum_h w_h p_hat_h q_h uniquely minimizes the empirical
    # squared error E_{j in T}[||v_j - u||^2] over active head directions v_j = sum_h w_h 1[x_hj > 0] q_h.
    x = q @ k.T
    scores = (w[:, None] * np.maximum(x, 0.0)).sum(axis=0)
    k_tail = max(1, int(np.ceil(0.05 * M)))
    thr = float(np.partition(scores, M - k_tail)[M - k_tail])
    tail = scores >= thr
    v_tail = (w[:, None] * (x[:, tail] > 0.0).astype(np.float32)).T @ q  # [|T|, D]
    expected_v = (w * p_hat) @ q
    np.testing.assert_allclose(q_tilde, expected_v, rtol=1e-5, atol=1e-6)
    folded_dir_mse = float(np.mean(np.sum((v_tail - q_tilde[None, :]) ** 2, axis=1)))
    naive_dir_mse = float(np.mean(np.sum((v_tail - (w @ q)[None, :]) ** 2, axis=1)))
    half_dir_mse = float(np.mean(np.sum((v_tail - (0.5 * (w @ q))[None, :]) ** 2, axis=1)))
    assert folded_dir_mse < naive_dir_mse
    assert folded_dir_mse < half_dir_mse


def test_deterministic_stratified_probes_and_thinning():
    g1 = global_probe_indices(10000, 8000, ma=512)
    g2 = global_probe_indices(10000, 8000, ma=512)
    np.testing.assert_array_equal(g1, g2)
    assert g1.min() == 0 and g1.max() < 8000

    segs1, p1 = local_stratified_probes(8192, n_segments=4, probes_per_seg=512, seed=2027)
    segs2, p2 = local_stratified_probes(8192, n_segments=4, probes_per_seg=512, seed=2027)
    assert segs1 == segs2
    for (lo, hi), a, b in zip(segs1, p1, p2):
        np.testing.assert_array_equal(a, b)
        assert a.shape[0] == 512
        assert a.min() >= lo and a.max() < hi

    ids = np.arange(1000, dtype=np.int32)
    thinned = regular_interval_thin(ids, 250)
    assert thinned.shape[0] == 250
    assert np.all(np.diff(thinned) > 0)
    # Deterministic and keeps exact count when P > c_max.
    np.testing.assert_array_equal(thinned, regular_interval_thin(ids, 250))
    np.testing.assert_array_equal(regular_interval_thin(ids[:100], 250), ids[:100])

    # Histogram cutoff sanity: uniform [0, 1) targeting 10% -> cutoff near 0.9.
    scores = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    theta = estimate_histogram_cutoff(scores, target_b=1000, n_total=10000)
    assert 0.88 <= theta <= 0.92


@pytest.mark.parametrize("G", [1, 2, 3, 4])
def test_shared_gather_rerank_bf16_matches_exact(G: int):
    rng = np.random.default_rng(42 + G)
    H, D, T = 32, 128, 256
    q = mx.array(rng.standard_normal((G, H, D)).astype(np.float32) * 0.25).astype(mx.bfloat16)
    w = mx.array(rng.uniform(0.0, 1.5, size=(G, H)).astype(np.float32)).astype(mx.bfloat16)
    keys = mx.array(rng.standard_normal((T, D)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    cand_ids = mx.array([0, 3, 17, 64, 127, 190, 250, 255, -1], dtype=mx.int32)
    vis = mx.array([120 + 40 * r for r in range(G)], dtype=mx.int32)

    got = shared_gather_rerank_bf16(q, w, keys, cand_ids, vis)
    safe_ids = mx.maximum(cand_ids, 0)
    ref_full = index_head_sum(mx.einsum("lhd,td->lht", q, keys[safe_ids]), w)
    mask = (cand_ids[None, :] >= 0) & (cand_ids[None, :] < vis[:, None])
    ref = mx.where(mask, ref_full, mx.array(-float("inf"), dtype=mx.bfloat16))
    mx.eval(got, ref)
    got_np = np.asarray(got.astype(mx.float32))
    ref_np = np.asarray(ref.astype(mx.float32))
    np.testing.assert_array_equal(got_np, ref_np)


def test_causal_visibility_and_private_tail():
    rng = np.random.default_rng(7)
    R, H, D, T, topk = 4, 32, 128, 1024, 32
    q = mx.array(rng.standard_normal((R, H, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    w = mx.array(rng.uniform(0.1, 1.0, size=(R, H)).astype(np.float32)).astype(mx.bfloat16)
    keys = mx.array(rng.standard_normal((T, D)).astype(np.float32) * 0.3).astype(mx.bfloat16)
    # Staggered visibility so rows 1..3 have private tails above common_vis=600.
    vis = mx.array([600, 720, 880, 1024], dtype=mx.int32)
    # Put huge keys inside the private tail [880, 1024) for row 3; row 0 must NEVER see them.
    k_np = np.asarray(keys.astype(mx.float32))
    q3_dir = (np.asarray(w[3].astype(mx.float32))[:, None] * np.asarray(q[3].astype(mx.float32))).sum(axis=0)
    k_np[950:960] = q3_dir * 50.0
    keys = mx.array(k_np).astype(mx.bfloat16)

    cfg = DoSAPPConfig(enabled=True, target_b=128, c_max=256, seed_s=128, ma=64, mr=256, scan_chunk_keys=256)
    prof: dict = {}
    out = dosa_pp_topk(q, w, vis, keys, topk, cfg=cfg, radix_fn=radix_topk_sorted, profile=prof)
    mx.eval(out)
    out_np = np.asarray(out)
    vis_np = np.asarray(vis)

    assert prof["approximate"] is True
    assert prof["exact_guarantee"] is False
    for r in range(R):
        assert np.all(out_np[r] >= 0)
        assert np.all(out_np[r] < vis_np[r])
        assert len(set(out_np[r].tolist())) == topk
    # All 10 planted tail winners MUST be recovered by row 3 verbatim.
    assert set(range(950, 960)).issubset(set(out_np[3].tolist()))


def test_neighbor_rescue_rate_positive():
    rng = np.random.default_rng(99)
    R, H, D, T, topk = 4, 32, 128, 1200, 16
    q = mx.array(rng.standard_normal((R, H, D)).astype(np.float32) * 0.1).astype(mx.bfloat16)
    w_np = np.zeros((R, H), dtype=np.float32)
    # Cancellation rescue: row 0 has head 0 = +needle*4 and head 1 = -needle*4 (both w=1).
    # Under ReLU exact scoring, needle scores +4.0 (huge winner!), while row 0's folded direction
    # nearly cancels (+needle*4 - needle*4 ~= 0) so row 0 misses needle in its own proposals.
    # Sibling local row 2 has head 0 = +needle*4 without the canceling head, so row 2 proposes
    # needle in segment 2 and rescues row 0's Top-16 via bitwise OR!
    decoy = rng.standard_normal((D,)).astype(np.float32)
    needle = rng.standard_normal((D,)).astype(np.float32)
    needle /= np.linalg.norm(needle)
    decoy -= (decoy @ needle) * needle
    decoy /= np.linalg.norm(decoy)

    w_np[:, 0] = 1.0
    w_np[0, 1] = 1.0
    w = mx.array(w_np).astype(mx.bfloat16)
    q_np = np.asarray(q.astype(mx.float32))
    q_np[0, 0] = needle * 4.0
    q_np[0, 1] = -needle * 4.0            # cancels in row 0's linear fold, NOT under ReLU!
    q_np[2, 0] = needle * 4.0             # sibling row 2 proposes needle cleanly
    q_np[1, 0] = decoy * 4.0
    q_np[3, 0] = decoy * 4.0
    k_np = rng.standard_normal((T, D)).astype(np.float32) * 0.1
    # Place competing medium-score decoy keys across segment 0..3 so row 0's budget fills with decoys.
    k_np[100:400] = decoy[None, :] * 0.4
    # Place needle keys in segment 2 with moderate count so cancellation hides them from row 0's fold.
    k_np[740:756] = needle[None, :] * 2.0
    keys = mx.array(k_np).astype(mx.bfloat16)
    q = mx.array(q_np).astype(mx.bfloat16)
    vis = mx.full((R,), T, dtype=mx.int32)

    cfg = DoSAPPConfig(enabled=True, target_b=24, c_max=32, seed_s=64, n_global=2, n_segments=4, ma=64, mr=256)
    prof: dict = {}
    out = dosa_pp_topk(q, w, vis, keys, topk, cfg=cfg, radix_fn=radix_topk_sorted, profile=prof)
    mx.eval(out)
    assert "neighbor_rescue_rate" in prof
    assert prof["neighbor_rescue_rate"] > 0.0


def test_hybrid_mode_escalates_low_recall_groups():
    rng = np.random.default_rng(11)
    R, H, D, T, topk = 4, 32, 128, 1024, 32
    q = mx.array(rng.standard_normal((R, H, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    w = mx.array(rng.uniform(0.1, 1.0, size=(R, H)).astype(np.float32)).astype(mx.bfloat16)
    keys = mx.array(rng.standard_normal((T, D)).astype(np.float32) * 0.3).astype(mx.bfloat16)
    vis = mx.full((R,), T, dtype=mx.int32)

    # Set min_probe_recall impossibly high (1.01) so hybrid MUST escalate to exact fallback.
    cfg = DoSAPPConfig(
        enabled=True, hybrid=True, target_b=64, c_max=128, seed_s=128,
        ma=64, mr=256, min_probe_recall=1.01,
    )
    prof: dict = {}
    got = dosa_pp_topk(q, w, vis, keys, topk, cfg=cfg, radix_fn=radix_topk_sorted, profile=prof)
    ref = radix_topk_sorted(_exact_bf16_scores(q, w, keys, vis), vis, topk)
    mx.eval(got, ref)
    assert prof["escalated_groups"] == 1
    assert prof["approximate"] is True
    assert prof["exact_guarantee"] is False
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def test_decode_step_history_and_state_lifecycle():
    rng = np.random.default_rng(5)
    H, D, T, topk = 32, 128, 1024, 32
    keys = mx.array(rng.standard_normal((T, D)).astype(np.float32) * 0.25).astype(mx.bfloat16)
    state = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    cfg = DoSAPPConfig(enabled=True, target_b=128, c_max=256, seed_s=128, ma=64, mr=256)

    for step in range(5):
        q = mx.array(rng.standard_normal((1, H, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
        w = mx.array(rng.uniform(0.1, 1.0, size=(1, H)).astype(np.float32)).astype(mx.bfloat16)
        vis_cur = 900 + step * 10
        out = dosa_pp_decode_step(q, w, vis_cur, keys, topk, comp_state=state, layer_id=2, cfg=cfg, radix_fn=radix_topk_sorted)
        mx.eval(out)
        assert out.shape == (1, topk)
        assert np.all((np.asarray(out) >= 0) & (np.asarray(out) < vis_cur))
        # History is capped at 3 recent tokens.
        assert len(state.get_dosa_pp_history(2, max_len=10)) == min(3, step + 1)

    # Rollback drops entries whose vis_end > new_len.
    state.truncate_indexer_cache(925)
    hist_after_trunc = state.get_dosa_pp_history(2, max_len=10)
    assert all(v <= 925 for _, _, v in hist_after_trunc)
    assert len(hist_after_trunc) == 1  # only vis_cur=920 survives (930, 940 dropped)

    # Fork isolation drops inherited decode history on attach.
    fork_snap = state.fork_indexer_cache()
    fork_state = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    fork_state.attach_forked_rho(fork_snap)
    assert fork_state.get_dosa_pp_history(2, max_len=10) == []

    # Clear drops all decode history and bumps version.
    old_ver = state.history_version
    state.clear_indexer_cache()
    assert state.get_dosa_pp_history(2, max_len=10) == []
    assert state.history_version == old_ver + 1


def test_l20_dual_topk_shapes_and_forced_last_blk():
    rng = np.random.default_rng(19)
    R, H, D, T = 4, 32, 128, 1024
    topk, cand_blocks, blk_sz = 32, 64, 8
    q = mx.array(rng.standard_normal((R, H, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    w = mx.array(rng.uniform(0.1, 1.0, size=(R, H)).astype(np.float32)).astype(mx.bfloat16)
    keys = mx.array(rng.standard_normal((T, D)).astype(np.float32) * 0.25).astype(mx.bfloat16)
    vis = mx.array([500, 650, 800, 1024], dtype=mx.int32)

    cfg = DoSAPPConfig(enabled=True, target_b=128, c_max=256, seed_s=128, ma=64, mr=256)
    prof: dict = {}
    tok_out, blk_out = dosa_pp_l20_dual_topk(
        q, w, vis, keys, topk=topk, cand_topk_blocks=cand_blocks, block_size=blk_sz,
        cfg=cfg, radix_fn=radix_topk_sorted, profile=prof,
    )
    mx.eval(tok_out, blk_out)
    assert tok_out.shape == (R, topk)
    assert blk_out.shape == (R, cand_blocks)
    assert prof["path"] == "dosa_pp_l20_dual"
    assert prof["approximate"] is True
    assert prof["exact_guarantee"] is False

    tok_np, blk_np, vis_np = np.asarray(tok_out), np.asarray(blk_out), np.asarray(vis)
    for r in range(R):
        assert np.all((tok_np[r] >= 0) & (tok_np[r] < vis_np[r]))
        last_blk = (int(vis_np[r]) - 1) // blk_sz
        valid_blks = blk_np[r][blk_np[r] >= 0]
        assert np.all(valid_blks <= last_blk)
        assert last_blk in set(valid_blks.tolist())


def test_l20_dual_topk_gpu_batched_invariants_and_recall():
    """Verify the single-pass GPU-batched L20 dual-output path matches visibility,
    independence, partial-last-block, forced `last_blk`, and recall vs exact BF16."""
    rng = np.random.default_rng(2026)
    R, H, D, T = 8, 32, 128, 2048
    topk, cand_blocks, blk_sz = 32, 64, 8
    q = mx.array(rng.standard_normal((R, H, D)).astype(np.float32) * 0.25).astype(mx.bfloat16)
    w = mx.array(rng.uniform(0.1, 1.0, size=(R, H)).astype(np.float32)).astype(mx.bfloat16)
    k_np = rng.standard_normal((T, D)).astype(np.float32) * 0.25
    # Inject strong winners past the seed set for row 0 and partial last block for row 7.
    q0_dir = (np.asarray(w[0].astype(mx.float32))[:, None] * np.asarray(q[0].astype(mx.float32))).sum(axis=0)
    k_np[1500:1512] = q0_dir * 4.0
    keys = mx.array(k_np).astype(mx.bfloat16)
    # Non-multiple-of-8 visibility boundaries within a tight spread -> triggers GPU-batched path!
    vis = mx.array([1901, 1923, 1957, 1980, 2001, 2019, 2033, 2045], dtype=mx.int32)

    cfg = DoSAPPConfig(enabled=True, target_b=256, c_max=512, seed_s=256, ma=64, mr=256, scan_chunk_keys=512)
    prof: dict = {}
    tok_out, blk_out = dosa_pp_l20_dual_topk(
        q, w, vis, keys, topk=topk, cand_topk_blocks=cand_blocks, block_size=blk_sz,
        cfg=cfg, radix_fn=radix_topk_sorted, profile=prof,
    )
    mx.eval(tok_out, blk_out)
    assert tok_out.shape == (R, topk)
    assert blk_out.shape == (R, cand_blocks)
    assert prof["path"] == "dosa_pp_l20_dual"
    assert prof["engine"] == "gpu_batched_bitpack_mma"
    assert prof["approximate"] is True
    assert prof["exact_guarantee"] is False

    tok_np, blk_np, vis_np = np.asarray(tok_out), np.asarray(blk_out), np.asarray(vis)
    exact_sc = _exact_bf16_scores(q, w, keys, vis)
    exact_tok = np.asarray(radix_topk_sorted(exact_sc, vis, topk))
    # Compute exact independent 8-key block-max winners per row.
    exact_sc_np = np.asarray(exact_sc.astype(mx.float32))
    nb = (T + blk_sz - 1) // blk_sz
    blk_max_ref = exact_sc_np.reshape(R, nb, blk_sz).max(axis=2)
    for r in range(R):
        vr = int(vis_np[r])
        last_blk = (vr - 1) // blk_sz
        assert np.all((tok_np[r] >= 0) & (tok_np[r] < vr))
        assert len(set(tok_np[r].tolist())) == topk
        valid_blks = blk_np[r][blk_np[r] >= 0]
        assert len(set(valid_blks.tolist())) == len(valid_blks)
        assert np.all(valid_blks <= last_blk)
        assert last_blk in set(valid_blks.tolist())
        # Force last_blk active in ref too for clean block recall comparison.
        blk_max_ref[r, last_blk] = np.inf
        blk_vis_r = mx.array([last_blk + 1], dtype=mx.int32)
        ref_blk_r = np.asarray(radix_topk_sorted(mx.array(blk_max_ref[r : r + 1], dtype=mx.bfloat16), blk_vis_r, cand_blocks))[0]
        tok_rec = len(set(tok_np[r].tolist()) & set(exact_tok[r].tolist())) / topk
        blk_rec = len(set(valid_blks.tolist()) & set(ref_blk_r.tolist())) / cand_blocks
        assert tok_rec >= 0.70, f"row={r} tok_rec={tok_rec}"
        assert blk_rec >= 0.60, f"row={r} blk_rec={blk_rec}"
    # Row 0's planted non-seed winners must all be found.
    assert set(range(1500, 1512)).issubset(set(tok_np[0].tolist()))


def test_l20_dual_topk_fallback_on_small_batch_and_wide_vis_spread():
    rng = np.random.default_rng(77)
    H, D, T, topk, cand_blocks, blk_sz = 32, 128, 1024, 16, 32, 8
    keys = mx.array(rng.standard_normal((T, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    cfg = DoSAPPConfig(enabled=True, target_b=128, c_max=256, seed_s=128, ma=64, mr=256)

    # Case 1: R < 4 triggers group_loop_fallback cleanly.
    q2 = mx.array(rng.standard_normal((2, H, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    w2 = mx.array(rng.uniform(0.1, 1.0, size=(2, H)).astype(np.float32)).astype(mx.bfloat16)
    p2: dict = {}
    t2, b2 = dosa_pp_l20_dual_topk(q2, w2, mx.array([500, 600], mx.int32), keys, topk, cand_blocks, blk_sz, cfg=cfg, radix_fn=radix_topk_sorted, profile=p2)
    mx.eval(t2, b2)
    assert p2["engine"] == "group_loop_fallback"
    assert t2.shape == (2, topk) and b2.shape == (2, cand_blocks)

    # Case 2: R=4 with min_vis <= seed_end (120 <= 128) triggers group_loop_fallback cleanly.
    q4 = mx.array(rng.standard_normal((4, H, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    w4 = mx.array(rng.uniform(0.1, 1.0, size=(4, H)).astype(np.float32)).astype(mx.bfloat16)
    p4: dict = {}
    t4, b4 = dosa_pp_l20_dual_topk(q4, w4, mx.array([120, 400, 700, 1024], mx.int32), keys, topk, cand_blocks, blk_sz, cfg=cfg, radix_fn=radix_topk_sorted, profile=p4)
    mx.eval(t4, b4)
    assert p4["engine"] == "group_loop_fallback"
    assert p4["approximate"] is True and p4["exact_guarantee"] is False
    for r, vr in enumerate((120, 400, 700, 1024)):
        lb = (vr - 1) // blk_sz
        assert lb in set(np.asarray(b4[r])[np.asarray(b4[r]) >= 0].tolist())
