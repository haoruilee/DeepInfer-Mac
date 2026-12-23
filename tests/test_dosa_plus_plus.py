"""Unit tests for DoSA++ (opt-in approximate sparse attention indexer)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model.dosa_plus_plus import (
    FP8_E4M3_MAX,
    DoSAPPConfig,
    _clear_ids_from_u32_bitset,
    _exact_topk_unsorted_global_ids,
    dosa_pp_decode_step,
    dosa_pp_l20_dual_topk,
    dosa_pp_topk,
    estimate_histogram_cutoff,
    fold_direction_numpy,
    global_probe_indices,
    local_stratified_probes,
    pool_seed_votes,
    quantize_fp8_e4m3_mlx,
    quantize_fp8_e4m3_np,
    regular_interval_thin,
    shared_gather_rerank_bf16,
    update_adapt_mix,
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


def test_dosa_pp_config_env_defaults(monkeypatch):
    for name in (
        "DEEPINFER_DOSA_PP",
        "DEEPINFER_DOSA_PP_DYN_SEED",
        "DEEPINFER_DOSA_PP_ADAPT_MIX",
        "DEEPINFER_DOSA_PP_FP8_SCAN",
        "DEEPINFER_DOSA_PP_VOTE_WINDOW",
        "DEEPINFER_DOSA_PP_ADAPT_MARGIN",
    ):
        monkeypatch.delenv(name, raising=False)
    cfg = DoSAPPConfig.from_env(topk=512)
    assert cfg.enabled is False
    assert cfg.dynamic_seed is True
    assert cfg.adapt_mix is False
    assert cfg.fp8_scan is False
    assert cfg.seed_vote_window == 1536
    assert cfg.adapt_mix_margin == pytest.approx(0.002)

    monkeypatch.setenv("DEEPINFER_DOSA_PP", "1")
    monkeypatch.setenv("DEEPINFER_DOSA_PP_DYN_SEED", "0")
    monkeypatch.setenv("DEEPINFER_DOSA_PP_ADAPT_MIX", "1")
    monkeypatch.setenv("DEEPINFER_DOSA_PP_FP8_SCAN", "1")
    monkeypatch.setenv("DEEPINFER_DOSA_PP_VOTE_WINDOW", "512")
    monkeypatch.setenv("DEEPINFER_DOSA_PP_ADAPT_MARGIN", "0.01")
    cfg2 = DoSAPPConfig.from_env(topk=512)
    assert cfg2.enabled is True
    assert cfg2.dynamic_seed is False
    assert cfg2.adapt_mix is True
    assert cfg2.fp8_scan is True
    assert cfg2.seed_vote_window == 512
    assert cfg2.adapt_mix_margin == pytest.approx(0.01)


def test_pool_seed_votes_ranking_tiebreak_tp_and_masking():
    # Empty / zero seed_s edge cases.
    assert pool_seed_votes([], seed_s=8, valid_len=100).size == 0 or np.array_equal(
        pool_seed_votes([], seed_s=8, valid_len=100), np.arange(8, dtype=np.int32)
    )
    assert pool_seed_votes([], seed_s=0, valid_len=100).size == 0
    assert pool_seed_votes([], seed_s=8, valid_len=0).size == 0

    # Combine TP rank vote dict + 2D winner array; key 999 >= valid_len must be dropped.
    rank0_dict = {500: 4, 200: 2, 100: 2, 999: 100, -1: 50}
    rank1_arr = np.array([[500, 300, 300, 200], [400, 100, 999, 300]], dtype=np.int32)
    # Totals: 500->5, 200->3, 100->3, 300->3, 400->1.
    # For seed_s=3: top is 500 (5), then smaller-ID tie-break picks 100 and 200 over 300!
    got = pool_seed_votes([rank0_dict, rank1_arr], seed_s=3, valid_len=600)
    np.testing.assert_array_equal(got, np.array([100, 200, 500], dtype=np.int32))

    # When fewer than seed_s distinct voted keys exist, fill with earliest remaining prefix keys.
    got_fill = pool_seed_votes([{0: 2, 50: 5}], seed_s=5, valid_len=100)
    np.testing.assert_array_equal(got_fill, np.array([0, 1, 2, 3, 50], dtype=np.int32))


def test_dynamic_seed_multichunk_promotion_tiebreak_and_lifecycle():
    rng = np.random.default_rng(314)
    R, H, D, T, topk = 4, 32, 128, 1200, 32
    q_base = rng.standard_normal((R, H, D)).astype(np.float32) * 0.15
    w = mx.array(rng.uniform(0.2, 1.0, size=(R, H)).astype(np.float32)).astype(mx.bfloat16)
    k_np = rng.standard_normal((T, D)).astype(np.float32) * 0.15
    # Plant 40 hot keys far past the initial prefix seed_s=128 (shared across rows 0..3).
    hot_start, hot_end = 700, 740
    shared_dir = (np.asarray(w[0].astype(mx.float32))[:, None] * q_base[0]).sum(axis=0)
    shared_dir /= np.linalg.norm(shared_dir) + 1e-6
    k_np[hot_start:hot_end] = shared_dir[None, :] * 3.0
    # Give all 40 hot keys identical vectors so exact global-ID tie-breaking is exercised!
    # For row 0..3 align head 0 with shared_dir so hot keys dominate chunk 0 AND chunk 1.
    q_base[:, 0] = shared_dir[None, :] * 2.5
    keys = mx.array(k_np).astype(mx.bfloat16)
    q = mx.array(q_base).astype(mx.bfloat16)
    vis = mx.full((R,), T, dtype=mx.int32)

    state = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    cfg = DoSAPPConfig(enabled=True, dynamic_seed=True, target_b=128, c_max=256, seed_s=128, ma=64, mr=256, scan_chunk_keys=512)

    p0: dict = {}
    out0 = dosa_pp_topk(q, w, vis, keys, topk, comp_state=state, layer_id=1, cfg=cfg, radix_fn=radix_topk_sorted, profile=p0)
    mx.eval(out0)
    assert p0["seed_mode"] == "static"
    assert p0["seed_vote_queries"] == 0
    assert p0["approximate"] is True and p0["exact_guarantee"] is False
    ov0 = p0["seed_overlap_frac"]

    # Chunk 1 promotes hot non-prefix keys [700..731] into the dynamic seed set!
    p1: dict = {}
    out1 = dosa_pp_topk(q, w, vis, keys, topk, comp_state=state, layer_id=1, cfg=cfg, radix_fn=radix_topk_sorted, profile=p1)
    mx.eval(out1)
    out1_np = np.asarray(out1)
    assert p1["seed_mode"] == "dynamic"
    assert p1["seed_vote_queries"] == R
    assert p1["seed_overlap_frac"] > ov0
    assert p1["seed_overlap_frac"] >= 0.85
    for r in range(R):
        assert len(set(out1_np[r].tolist())) == topk
        assert np.all((out1_np[r] >= 0) & (out1_np[r] < T))
    # Exact tie-break over identical hot vectors [700..739]: smallest 32 global IDs must win!
    np.testing.assert_array_equal(np.sort(out1_np[0]), np.arange(hot_start, hot_start + topk, dtype=np.int32))

    # Opt-out ablation flag keeps seed_mode == "static" even with populated votes.
    cfg_static = DoSAPPConfig(enabled=True, dynamic_seed=False, target_b=128, c_max=256, seed_s=128, ma=64, mr=256, scan_chunk_keys=512)
    p_st: dict = {}
    out_st = dosa_pp_topk(q, w, vis, keys, topk, comp_state=state, layer_id=1, cfg=cfg_static, radix_fn=radix_topk_sorted, profile=p_st)
    mx.eval(out_st)
    assert p_st["seed_mode"] == "static"
    assert p_st["seed_vote_queries"] == 0

    # State lifecycle: truncate drops vis_end > new_len (keeps per-layer mix preference);
    # fork/clear wipe both seed votes and adapt mix.
    state.set_dosa_pp_n_global(1, 3)
    state.truncate_indexer_cache(900)
    assert state.get_dosa_pp_seed_votes(1) == []
    assert state.get_dosa_pp_n_global(1, default=2) == 3

    state.append_dosa_pp_seed_votes(1, out1_np, vis_end=T)
    state.set_dosa_pp_n_global(1, 1)
    snap = state.fork_indexer_cache()
    fork_st = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    fork_st.attach_forked_rho(snap)
    assert fork_st.get_dosa_pp_seed_votes(1) == []
    assert fork_st.get_dosa_pp_n_global(1, default=2) == 2

    state.clear_indexer_cache()
    assert state.get_dosa_pp_seed_votes(1) == []
    assert state.get_dosa_pp_n_global(1, default=2) == 2


def test_dynamic_seed_fallback_and_l20_dual_topk():
    rng = np.random.default_rng(404)
    R, H, D, T, topk, cand_blocks, blk_sz = 4, 32, 128, 1200, 32, 64, 8
    k_np = rng.standard_normal((T, D)).astype(np.float32) * 0.15
    q_np = rng.standard_normal((R, H, D)).astype(np.float32) * 0.15
    w_np = rng.uniform(0.2, 1.0, size=(R, H)).astype(np.float32)
    hot_dir = q_np[0, 0].copy()
    hot_dir /= np.linalg.norm(hot_dir) + 1e-6
    q_np[:, 0] = hot_dir[None, :] * 3.0
    k_np[640:672] = hot_dir[None, :] * 3.0
    keys = mx.array(k_np).astype(mx.bfloat16)
    q = mx.array(q_np).astype(mx.bfloat16)
    w = mx.array(w_np).astype(mx.bfloat16)

    # Wide visibility spread forces group_loop_fallback on dosa_pp_topk.
    vis_wide = mx.array([200, 500, 900, 1200], dtype=mx.int32)
    st_fb = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    st_fb.append_dosa_pp_seed_votes(3, np.arange(640, 672, dtype=np.int32)[None, :], vis_end=1200)
    # Use seed_s=64 so non-prefix keys [640..671] are promoted only for rows with common_vis=200? No, use 800..1200!
    vis_wide = mx.array([800, 950, 1100, 1200], dtype=mx.int32)
    # Set seed_s=64 and spread 400 > max(2048, 32)? Spread must be > 2048; test R=3 for guaranteed fallback.
    cfg_fb = DoSAPPConfig(enabled=True, dynamic_seed=True, target_b=128, c_max=256, seed_s=128, ma=64, mr=256)
    p_fb: dict = {}
    out_fb = dosa_pp_topk(q[:3], w[:3], vis_wide[:3], keys, topk, comp_state=st_fb, layer_id=3, cfg=cfg_fb, radix_fn=radix_topk_sorted, profile=p_fb)
    mx.eval(out_fb)
    assert p_fb["seed_mode"] == "dynamic"
    assert p_fb["seed_vote_queries"] == 1
    assert p_fb["approximate"] is True and p_fb["exact_guarantee"] is False
    for r in range(3):
        row = np.asarray(out_fb[r])
        assert len(set(row.tolist())) == topk
        assert np.all((row >= 0) & (row < int(vis_wide[r])))

    # L20 dual-output batched path with dynamic seed (including hot non-prefix blocks).
    vis_l20 = mx.array([1101, 1133, 1165, 1197], dtype=mx.int32)
    st_l20 = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    p_l0: dict = {}
    t0, b0 = dosa_pp_l20_dual_topk(
        q, w, vis_l20, keys, topk=topk, cand_topk_blocks=cand_blocks, block_size=blk_sz,
        comp_state=st_l20, layer_id=24, cfg=cfg_fb, radix_fn=radix_topk_sorted, profile=p_l0,
    )
    mx.eval(t0, b0)
    assert p_l0["seed_mode"] == "static"
    p_l1: dict = {}
    t1, b1 = dosa_pp_l20_dual_topk(
        q, w, vis_l20, keys, topk=topk, cand_topk_blocks=cand_blocks, block_size=blk_sz,
        comp_state=st_l20, layer_id=24, cfg=cfg_fb, radix_fn=radix_topk_sorted, profile=p_l1,
    )
    mx.eval(t1, b1)
    assert p_l1["seed_mode"] == "dynamic"
    assert p_l1["seed_vote_queries"] == R
    assert p_l1["seed_overlap_frac"] >= p_l0["seed_overlap_frac"]
    t1_np, b1_np = np.asarray(t1), np.asarray(b1)
    for r in range(R):
        vr = int(vis_l20[r])
        lb = (vr - 1) // blk_sz
        assert len(set(t1_np[r].tolist())) == topk
        assert np.all((t1_np[r] >= 0) & (t1_np[r] < vr))
        valid_b = b1_np[r][b1_np[r] >= 0]
        assert len(set(valid_b.tolist())) == len(valid_b)
        assert np.all(valid_b <= lb)
        assert lb in set(valid_b.tolist())


def test_adapt_mix_controller_hysteresis_clamp_and_persistence():
    # Hysteresis band holds current value.
    assert update_adapt_mix(2, 0.010, 0.011, margin=0.002) == 2
    assert update_adapt_mix(2, 0.012, 0.010, margin=0.002) == 2
    # Local rescues higher -> reduce global count, clamped at 1.
    assert update_adapt_mix(2, 0.010, 0.020, margin=0.002) == 1
    assert update_adapt_mix(1, 0.010, 0.020, margin=0.002) == 1
    # Global rescues higher -> raise global count, clamped at 3.
    assert update_adapt_mix(2, 0.020, 0.010, margin=0.002) == 3
    assert update_adapt_mix(3, 0.020, 0.010, margin=0.002) == 3

    # End-to-end diagnostic + CompressorState persistence (mirrors rescue test).
    rng = np.random.default_rng(99)
    R, H, D, T, topk = 4, 32, 128, 1200, 16
    q = mx.array(rng.standard_normal((R, H, D)).astype(np.float32) * 0.1).astype(mx.bfloat16)
    decoy = rng.standard_normal((D,)).astype(np.float32)
    needle = rng.standard_normal((D,)).astype(np.float32)
    needle /= np.linalg.norm(needle)
    decoy -= (decoy @ needle) * needle
    decoy /= np.linalg.norm(decoy)

    w_np = np.zeros((R, H), dtype=np.float32)
    w_np[:, 0] = 1.0
    w_np[0, 1] = 1.0
    q_np = np.asarray(q.astype(mx.float32))
    q_np[0, 0] = needle * 4.0
    q_np[0, 1] = -needle * 4.0
    q_np[2, 0] = needle * 4.0
    q_np[1, 0] = decoy * 4.0
    q_np[3, 0] = decoy * 4.0
    k_np = rng.standard_normal((T, D)).astype(np.float32) * 0.1
    k_np[100:400] = decoy[None, :] * 0.4
    k_np[740:756] = needle[None, :] * 2.0
    keys = mx.array(k_np).astype(mx.bfloat16)
    q = mx.array(q_np).astype(mx.bfloat16)
    w = mx.array(w_np).astype(mx.bfloat16)
    vis = mx.full((R,), T, dtype=mx.int32)

    state = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    cfg = DoSAPPConfig(
        enabled=True, dynamic_seed=False, adapt_mix=True, adapt_mix_margin=0.002,
        target_b=24, c_max=32, seed_s=64, n_global=2, n_segments=4, ma=64, mr=256,
    )
    p0: dict = {}
    out0 = dosa_pp_topk(q, w, vis, keys, topk, comp_state=state, layer_id=5, cfg=cfg, radix_fn=radix_topk_sorted, profile=p0)
    mx.eval(out0)
    assert p0["n_global_used"] == 2
    assert p0["rescue_by_local_rate"] > p0["rescue_by_global_rate"] + 0.002
    assert p0["n_global_next"] == 1
    assert state.get_dosa_pp_n_global(5, default=2) == 1

    # Next call picks up persisted n_global=1 automatically.
    p1: dict = {}
    out1 = dosa_pp_topk(q, w, vis, keys, topk, comp_state=state, layer_id=5, cfg=cfg, radix_fn=radix_topk_sorted, profile=p1)
    mx.eval(out1)
    assert p1["n_global_used"] == 1
    assert p1["neighbor_rescue_rate"] >= p1["rescue_by_local_rate"] + p1["rescue_by_global_rate"] - 1e-6


def test_fp8_e4m3_quantization_and_scan_emulation():
    # All-zero input returns zeros and gamma == 1.0.
    z_np, g_np = quantize_fp8_e4m3_np(np.zeros((16,), dtype=np.float32))
    assert g_np == 1.0
    np.testing.assert_array_equal(z_np, np.zeros((16,), dtype=np.float32))
    z_mx, g_mx = quantize_fp8_e4m3_mlx(mx.zeros((2, 16), dtype=mx.bfloat16))
    mx.eval(z_mx, g_mx)
    np.testing.assert_array_equal(np.asarray(g_mx), np.ones((2, 1), dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(z_mx.astype(mx.float32)), np.zeros((2, 16), dtype=np.float32))

    # Exact E4M3 max finite bound and NumPy/MLX parity across subnormals + normals.
    rng = np.random.default_rng(1234)
    vec = np.concatenate([
        np.array([0.0, 1e-6, -1e-6, 1e-3, -1e-3, 1.0, -3.5, 448.0, -224.0], dtype=np.float32),
        rng.standard_normal((55,)).astype(np.float32) * 2.0,
    ])
    q_np, gamma = quantize_fp8_e4m3_np(vec)
    assert gamma == pytest.approx(448.0 / FP8_E4M3_MAX)
    assert float(np.max(np.abs(q_np))) == pytest.approx(FP8_E4M3_MAX)
    # Check relative accuracy on normals (<= 1/16 step for 3 mantissa bits).
    recon = gamma * q_np
    big = np.abs(vec) >= 1.0
    np.testing.assert_allclose(recon[big], vec[big], rtol=0.07, atol=0.0)

    q_mx, gamma_mx = quantize_fp8_e4m3_mlx(mx.array(vec[None, :], dtype=mx.float32))
    mx.eval(q_mx, gamma_mx)
    assert float(np.asarray(gamma_mx)[0, 0]) == pytest.approx(gamma, rel=1e-5)
    np.testing.assert_allclose(np.asarray(q_mx.astype(mx.float32))[0], q_np, rtol=1e-2, atol=1e-2)

    # Verify gamma folding identity: (gamma * q_fp8) . k >= theta  <=>  q_fp8 . k >= theta / gamma.
    k_test = rng.standard_normal((32, 64)).astype(np.float32)
    theta = 1.25
    lhs = (k_test @ (gamma * q_np)) >= theta
    rhs = (k_test @ q_np) >= (theta / gamma)
    np.testing.assert_array_equal(lhs, rhs)

    # End-to-end fp8_scan=True in batched dosa_pp_topk & L20 dual-topk.
    R, H, D, T, topk = 4, 32, 128, 1200, 32
    q = mx.array(rng.standard_normal((R, H, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
    w = mx.array(rng.uniform(0.1, 1.0, size=(R, H)).astype(np.float32)).astype(mx.bfloat16)
    k_arr = rng.standard_normal((T, D)).astype(np.float32) * 0.25
    q0_dir = (np.asarray(w[0].astype(mx.float32))[:, None] * np.asarray(q[0].astype(mx.float32))).sum(axis=0)
    k_arr[900:912] = q0_dir * 4.0
    keys = mx.array(k_arr).astype(mx.bfloat16)
    vis = mx.full((R,), T, dtype=mx.int32)
    cfg_fp8 = DoSAPPConfig(enabled=True, fp8_scan=True, dynamic_seed=False, target_b=128, c_max=256, seed_s=128, ma=64, mr=256)

    p_tok: dict = {}
    out_tok = dosa_pp_topk(q, w, vis, keys, topk, cfg=cfg_fp8, radix_fn=radix_topk_sorted, profile=p_tok)
    mx.eval(out_tok)
    assert p_tok["fp8_scan_emul"] is True
    assert p_tok["approximate"] is True and p_tok["exact_guarantee"] is False
    assert set(range(900, 912)).issubset(set(np.asarray(out_tok[0]).tolist()))

    p_l20: dict = {}
    t_l20, b_l20 = dosa_pp_l20_dual_topk(q, w, vis, keys, topk=topk, cand_topk_blocks=64, block_size=8, cfg=cfg_fp8, radix_fn=radix_topk_sorted, profile=p_l20)
    mx.eval(t_l20, b_l20)
    assert p_l20["fp8_scan_emul"] is True
    assert set(range(900, 912)).issubset(set(np.asarray(t_l20[0]).tolist()))


def test_decode_step_no_double_vote_counting():
    rng = np.random.default_rng(21)
    H, D, T, topk = 32, 128, 1024, 32
    keys = mx.array(rng.standard_normal((T, D)).astype(np.float32) * 0.25).astype(mx.bfloat16)
    state = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    cfg = DoSAPPConfig(enabled=True, dynamic_seed=True, target_b=128, c_max=256, seed_s=128, ma=64, mr=256)

    for step in range(4):
        q = mx.array(rng.standard_normal((1, H, D)).astype(np.float32) * 0.2).astype(mx.bfloat16)
        w = mx.array(rng.uniform(0.1, 1.0, size=(1, H)).astype(np.float32)).astype(mx.bfloat16)
        prof: dict = {}
        out = dosa_pp_decode_step(q, w, 900 + step * 5, keys, topk, comp_state=state, layer_id=7, cfg=cfg, radix_fn=radix_topk_sorted, profile=prof)
        mx.eval(out)
        assert prof["seed_vote_queries"] == step

    votes = state.get_dosa_pp_seed_votes(7)
    assert sum(int(v.shape[0]) for v in votes) == 4


def test_unsorted_exact_topk_global_id_tie_breaking_and_l20_seed_overlap():
    rng = np.random.default_rng(777)
    # Row 0: no boundary ties; Row 1: ~40 equal boundary scores; Row 2: >256 equal (fallback!); Row 3: eff < K.
    W, K = 512, 16
    seed_ids = np.array([10, 20, 30, 50, 100, 120, 200, 300] + list(range(400, 456)), dtype=np.int32)
    cand_pool = np.array([i for i in range(600) if i not in set(seed_ids.tolist())], dtype=np.int32)
    cand_ids = np.sort(cand_pool[: W - seed_ids.size]).astype(np.int32)
    col_ids = np.concatenate([seed_ids, cand_ids])

    sc_np = rng.standard_normal((4, W)).astype(np.float32) * 0.5
    # Row 0: distinct descending values (no ties at boundary).
    sc_np[0] = np.linspace(-2.0, 2.0, W, dtype=np.float32)
    # Row 1: 40 tied boundary scores scattered across BOTH seed and cand regions!
    tie_cols = np.concatenate([np.arange(0, 12), np.arange(80, 108)])
    sc_np[1, tie_cols] = 1.5
    sc_np[1, 3] = 5.0
    sc_np[1, 200] = 5.0
    # Row 2: 320 identical scores (> _DOSA_PP_TIE_MAX_EQ=256) to hit exact single-row fallback!
    sc_np[2, :320] = 1.0
    sc_np[2, 320:] = -1.0
    # Row 3: eff = 10 < K = 16.
    lvis = np.array([W, W, W, 10], dtype=np.int32)
    sc_bf = mx.array(sc_np, dtype=mx.bfloat16)
    sc_bf_f32 = np.asarray(sc_bf.astype(mx.float32))

    got = _exact_topk_unsorted_global_ids(
        sc_bf, mx.array(lvis, dtype=mx.int32), [col_ids], [(0, 4)], K, radix_topk_sorted
    )
    for r in range(4):
        eff = int(lvis[r])
        g_eff = col_ids[:eff]
        s_eff = sc_bf_f32[r, :eff]
        order = np.lexsort((g_eff, -s_eff))
        take = min(K, eff)
        ref = np.full((K,), -1, dtype=np.int32)
        ref[:take] = g_eff[order[:take]]
        np.testing.assert_array_equal(got[r], ref)

    # _clear_ids_from_u32_bitset clears multiple bits sharing the same uint32 word.
    rw = np.full((2, 4), np.uint32(0xFFFFFFFF), dtype=np.uint32)
    clr = np.array([0, 1, 5, 31, 32, 33, 127, 200, -1], dtype=np.int32)
    _clear_ids_from_u32_bitset(rw, clr, scan_n=128)
    for bit in (0, 1, 5, 31, 32, 33, 127):
        assert ((rw[:, bit >> 5] >> np.uint32(bit & 31)) & np.uint32(1) == 0).all()
    for bit in (2, 30, 34, 64, 126):
        assert ((rw[:, bit >> 5] >> np.uint32(bit & 31)) & np.uint32(1) == 1).all()

    # L20 dual-topk reports true seed_overlap_frac <= aligned seed_block_overlap_frac.
    R, H, D, T, topk, cand_blocks, blk_sz = 4, 32, 128, 1200, 32, 64, 8
    k_np = rng.standard_normal((T, D)).astype(np.float32) * 0.2
    q_np = rng.standard_normal((R, H, D)).astype(np.float32) * 0.2
    w_np = rng.uniform(0.2, 1.0, size=(R, H)).astype(np.float32)
    keys = mx.array(k_np).astype(mx.bfloat16)
    q = mx.array(q_np).astype(mx.bfloat16)
    w = mx.array(w_np).astype(mx.bfloat16)
    vis_l20 = mx.array([1101, 1133, 1165, 1197], dtype=mx.int32)
    st = CompressorState(ratio=1, kv=mx.zeros((0, D), dtype=mx.bfloat16), index_k=mx.zeros((0, D), dtype=mx.bfloat16))
    st.append_dosa_pp_seed_votes(24, np.arange(500, 900, 8, dtype=np.int32)[None, :], vis_end=1100)
    cfg = DoSAPPConfig(enabled=True, dynamic_seed=True, target_b=128, c_max=256, seed_s=128, ma=64, mr=256)
    prof: dict = {}
    t_out, b_out = dosa_pp_l20_dual_topk(
        q, w, vis_l20, keys, topk=topk, cand_topk_blocks=cand_blocks, block_size=blk_sz,
        comp_state=st, layer_id=24, cfg=cfg, radix_fn=radix_topk_sorted, profile=prof,
    )
    mx.eval(t_out, b_out)
    assert prof["seed_mode"] == "dynamic"
    assert "seed_overlap_frac" in prof and "seed_block_overlap_frac" in prof
    assert 0.0 <= prof["seed_overlap_frac"] <= prof["seed_block_overlap_frac"] + 1e-6
