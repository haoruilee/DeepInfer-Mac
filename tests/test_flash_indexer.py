"""Exactness and soundness tests for FlashIndexer-MLX / DoSA-Metal (`flash_indexer_mlx.py`) and YOCO L20 hoisting."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.model.flash_indexer_mlx import (
    _parallel_hot_keys,
    _plan_dosa_kernel,
    blocks_to_bool_mask,
    radix_topk_sorted,
    run_flash_indexer,
    score_candidate_blocks_topk,
    select_candidate_block_ids,
)
from deepinfer_mac.model.model import (
    Args,
    Attention,
    Shared,
    topk_positions,
)
from deepinfer_mac.model.ops import fp4_act_quant


def test_dosa_center_error_and_magnitude_use_distinct_reductions():
    queries = np.zeros((1, 32, 128), dtype=np.float32)
    queries[0, np.arange(16), np.arange(16)] = 8
    queries[0, 16, 32:] = np.tile([0.125, 0.2578125, 0.1875], 32)
    weights = np.zeros((1, 32), dtype=np.float32)
    weights[:, :17] = 1
    vectors, _, _, center_scale, _, rho, _, admit = _plan_dosa_kernel()(
        inputs=[mx.array(queries).astype(mx.bfloat16), mx.array(weights).astype(mx.bfloat16),
                mx.zeros((64, 128), mx.bfloat16), mx.ones((1,), mx.uint8)],
        template=[("P", 18)], grid=(128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 18, 128), (1, 16), (1, 16), *((1,),) * 5],
        output_dtypes=[mx.bfloat16, *[mx.float32] * 6, mx.uint8])
    assert admit.item() == 1
    omitted = queries[0, 16]
    residual = omitted.astype(np.float64) * 1.0078360
    center = np.array(vectors[0, 16].astype(mx.float32), dtype=np.float64) * center_scale.item()
    base = 2.26e-6 * (16 * 8 + np.linalg.norm(omitted))
    rounding = np.linalg.norm(center - residual / 2)
    rounding += (2**-8 + 7.748604e-6) * np.linalg.norm(center)
    expected = (base + 1.002 * rounding + 0.5001 * np.linalg.norm(residual)) * 1.0005 + 1e-7
    assert rho.item() == pytest.approx(expected, rel=5e-7)


@pytest.mark.parametrize("hot_count", [768, 2048])
def test_parallel_hot_keys_preserves_vote_priority_and_causal_cutoff(hot_count):
    visible, total = 8192, 8448
    rng = np.random.default_rng(4)
    ids = rng.integers(-24, total, (128, 64), dtype=np.int32)
    ids[:, :4] = [129, 140, 201, 1024]  # saturate to the pinned bucket
    valid = ids[(ids >= 0) & (ids < visible)]
    counts = np.minimum(np.bincount(valid, minlength=visible), 64)
    counts[:128] = counts[-896:] = 64
    expected = sorted(np.argsort(-counts, kind="stable")[:hot_count].tolist())
    hot, mask = _parallel_hot_keys(mx.array(ids), visible, hot_count, total)
    assert hot.tolist() == expected
    assert np.flatnonzero(np.asarray(mask)).tolist() == expected


def _tiny_indexer_args() -> Args:
    return Args(
        vocab_size=256,
        dim=64,
        n_layers=6,
        n_heads=4,
        head_dim=32,
        rope_head_dim=16,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=2,
        moe_inter_dim=32,
        n_routed_experts=8,
        n_activated_experts=2,
        route_scale=1.5,
        window_size=16,
        compress_ratios=(0, 2, 2, 1, 1, 1),
        kv_source_layers=(1, 3),
        index_source_layers=(1, 3, 5),
        candidate_source_layer=3,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=64,
        candidate_topk_blocks=128,
        candidate_block_size=8,
        engram_layer_ids=(),
        dspark_target_layer_ids=(4, 5),
    )


def _make_dummy_attn(a: Args, layer_id: int) -> Attention:
    rng = np.random.default_rng(100 + layer_id)

    def bf(shape):
        return mx.array(rng.standard_normal(shape).astype(np.float32) * 0.05).astype(mx.bfloat16)

    H, D, dim = a.n_heads, a.head_dim, a.dim
    d = {
        "attn.attn_sink": mx.zeros((H,), dtype=mx.float32),
        "attn.wq_a.weight": bf((a.q_lora_rank, dim)),
        "attn.q_norm.weight": mx.ones((a.q_lora_rank,), dtype=mx.bfloat16),
        "attn.wq_b.weight": bf((H * D, a.q_lora_rank)),
        "attn.wkv.weight": bf((D, dim)),
        "attn.kv_norm.weight": mx.ones((D,), dtype=mx.bfloat16),
        "attn.wo_a.weight": bf((a.o_lora_rank, H * D)),
        "attn.wo_b.weight": bf((dim, a.o_lora_rank)),
        "attn.compressor.wkv.weight": bf((D, dim)),
        "attn.compressor.wgate.weight": bf((1, dim)),
        "attn.compressor.norm.weight": mx.ones((D,), dtype=mx.bfloat16),
        "attn.indexer.wq_b.weight": bf((a.index_n_heads * a.index_head_dim, a.q_lora_rank)),
        "attn.indexer.weights_proj.weight": bf((a.index_n_heads, dim)),
        "attn.indexer.wk.weight": bf((a.index_head_dim, D)),
        "attn.indexer.k_norm.weight": mx.ones((a.index_head_dim,), dtype=mx.bfloat16),
    }
    return Attention(a, layer_id, d)


def test_radix_topk_exact_ties_nans_and_odd_widths():
    rng = np.random.default_rng(7)
    for T in (37, 513, 8195):
        R, K = 24, 64
        arr = rng.standard_normal((R, T)).astype(np.float32) * 8.0
        arr[:, 3:19] = arr[:, 3:4]  # exact 16-way tie
        arr[:, 0] = -0.0
        arr[:, 1] = +0.0
        arr[:, 2] = np.nan
        if T > 25:
            arr[:, 25] = -np.inf
        sc_bf = mx.array(arr).astype(mx.bfloat16)
        vis_np = rng.integers(0, T + 1, size=R, dtype=np.int32)
        vis_np[0] = 0
        vis_np[1] = min(12, T)
        vis = mx.array(vis_np)

        # Reference
        sc_f = sc_bf.astype(mx.float32)
        sc_m = mx.where(mx.arange(T)[None, :] < vis[:, None], sc_f, -mx.inf)
        k_eff = min(K, T)
        ref = topk_positions(sc_m, k_eff) if k_eff < T else mx.broadcast_to(mx.arange(T), (R, T))
        ref = mx.sort(ref.astype(mx.int32), axis=-1)
        ok = mx.take_along_axis(sc_m, ref, axis=-1) > -mx.inf
        ref = mx.where(ok & (ref < vis[:, None]), ref, -1).astype(mx.int32)
        if k_eff < K:
            ref = mx.concatenate([ref, mx.full((R, K - k_eff), -1, dtype=mx.int32)], axis=-1)

        got = radix_topk_sorted(sc_bf, vis, K, pad_to=K)
        mx.eval(ref, got)
        assert np.array_equal(np.array(ref), np.array(got)), f"Mismatch at T={T}"


def test_candidate_blocks_and_gathered_block_scorer_exact():
    rng = np.random.default_rng(19)
    a = _tiny_indexer_args()
    attn_src = _make_dummy_attn(a, 3)  # candidate source
    attn_use = _make_dummy_attn(a, 5)  # uses candidates

    R, T = 20, 4100  # non-multiple of 8!
    q = fp4_act_quant(mx.array(rng.standard_normal((R, 32, 128)).astype(np.float32)).astype(mx.bfloat16)).astype(mx.bfloat16)
    k = fp4_act_quant(mx.array(rng.standard_normal((T, 128)).astype(np.float32)).astype(mx.bfloat16)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((R, 32)).astype(np.float32) * 0.25).astype(mx.bfloat16)
    vis = mx.array(np.linspace(1500, T, R, dtype=np.int32))
    mx.eval(q, k, w, vis)

    # Reference L3 -> L5
    sh_ref = Shared()
    idx3_ref, cand_ref = attn_src._index_block(q, w, vis, k, T, sh_ref, 0, R)
    sh_ref.candidates = cand_ref
    idx5_ref, _ = attn_use._index_block(q, w, vis, k, T, sh_ref, 0, R)
    mx.eval(idx3_ref, cand_ref, idx5_ref)

    # Fast compact block IDs + gathered block scorer
    from deepinfer_mac.model.flash_indexer_mlx import _dense_slc_scores

    sc3 = _dense_slc_scores(q, w, k)
    cb = select_candidate_block_ids(sc3, vis, a.candidate_topk_blocks, a.candidate_block_size)
    mask_got = blocks_to_bool_mask(cb, T, a.candidate_block_size)
    idx5_got = score_candidate_blocks_topk(q, w, k, cb, vis, a.index_topk)
    mx.eval(mask_got, idx5_got)

    assert np.array_equal(np.array(cand_ref), np.array(mask_got)), "Candidate block mask mismatch!"
    assert np.array_equal(np.array(idx5_ref), np.array(idx5_got)), "Gathered candidate-block Top-K mismatch!"

    # Regression check: -1 padding in block_ids must never clobber block 0 in blocks_to_bool_mask!
    padded_ids = mx.array([[0, 2, -1, -1], [0, -1, -1, -1]], dtype=mx.int32)
    m_pad = np.array(blocks_to_bool_mask(padded_ids, 32, 8))
    assert m_pad[0, :8].all() and (not m_pad[0, 8:16].any()) and m_pad[0, 16:24].all()
    assert m_pad[1, :8].all() and (not m_pad[1, 8:].any())


def test_dosa_certified_exactness_and_bf16_rounding_counterexample(monkeypatch):
    """Verify DoSA-Metal matches exhaustive `_index_block` bit-for-bit on 32K+ keys INCLUDING
    the adversarial 64.75 * 0.31640625 BF16 double-rounding counterexample."""
    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "16384")
    monkeypatch.setenv("DEEPINFER_DOSA_CAP_FRAC", "0.45")
    rng = np.random.default_rng(2026)
    a = _tiny_indexer_args()
    a.index_topk = 512
    a.candidate_topk_blocks = 2048
    attn_unmasked = _make_dummy_attn(a, 1)  # unmasked DoSA path
    attn_l20 = _make_dummy_attn(a, 3)       # candidate source DoSA path

    R, T = 32, 33024  # >= DOSA_MIN_KEYS (32768) and non-power-of-two!
    q_np = rng.standard_normal((R, 32, 128)).astype(np.float32) * 1.2
    w_np = (rng.standard_normal((R, 32)).astype(np.float32) + 0.35) * 0.25  # ~22 positive heads per row!
    k_np = rng.standard_normal((T, 128)).astype(np.float32) * 1.2

    q = fp4_act_quant(mx.array(q_np).astype(mx.bfloat16)).astype(mx.bfloat16)
    k = fp4_act_quant(mx.array(k_np).astype(mx.bfloat16)).astype(mx.bfloat16)
    w = mx.array(w_np).astype(mx.bfloat16)

    # Inject the BF16 counterexample (3 omitted weak positive heads with dot=64.75, w=0.31640625 -> 62.0)
    # on row 0 and non-HOT key t_adv = 12345 so it sits right at the Top-512 boundary (tau == 62.0) and MUST survive!
    q_adv = np.array(q.astype(mx.float32))
    w_adv = np.array(w.astype(mx.float32))
    k_adv = np.array(k.astype(mx.float32))
    t_adv = 12345
    q_adv[0, :, :] = 0.0
    k_adv[t_adv, :] = 0.0
    k_adv[t_adv, 0] = 64.75
    # 19 stronger positive heads (strength = 0.5 > 0.3164) on distinct coordinates 1..19 so heads 19..21 are OMITTED at P=20!
    for h in range(19):
        q_adv[0, h, 1 + h] = 1.0
        w_adv[0, h] = 0.5
    for h in range(19, 22):
        q_adv[0, h, 0] = 1.0
        w_adv[0, h] = 0.31640625
    for h in range(22, 32):
        q_adv[0, h, 30] = 1.0
        w_adv[0, h] = -0.1
    # Pin 510 HOT keys (indices 10..519) to score > 62.0 so t_adv (score 62.0) is strictly inside Top-512!
    k_adv[10:520, :] = 0.0
    k_adv[10:520, 1:17] = 10.0  # 16 * 0.5 * 10.0 = 80.0 > 62.0

    q_mx = mx.array(q_adv).astype(mx.bfloat16)
    w_mx = mx.array(w_adv).astype(mx.bfloat16)
    k_mx = mx.array(k_adv).astype(mx.bfloat16)
    vis = mx.array(np.arange(T - R + 1, T + 1, dtype=np.int32))
    mx.eval(q_mx, w_mx, k_mx, vis)

    # 1. Check unmasked layer (DoSA active!)
    sh_ref = Shared()
    idx_ref, _ = attn_unmasked._index_block(q_mx, w_mx, vis, k_mx, T, sh_ref, 0, R)
    sh_got = Shared()
    idx_got = run_flash_indexer(attn_unmasked, q_mx, w_mx, vis, k_mx, T, sh_got)
    mx.eval(idx_ref, idx_got)
    assert t_adv in set(np.array(idx_ref[0]).tolist()), "Adversarial key should be in reference Top-512"
    assert np.array_equal(np.array(idx_ref), np.array(idx_got)), "DoSA-Metal Top-512 mismatch vs exhaustive reference!"

    # 2. Check candidate-source layer L20 (DoSA certifies BOTH Top-512 AND Top-2048 candidate blocks!)
    sh_ref20 = Shared()
    idx20_ref, cand20_ref = attn_l20._index_block(q_mx, w_mx, vis, k_mx, T, sh_ref20, 0, R)
    sh_got20 = Shared()
    idx20_got = run_flash_indexer(attn_l20, q_mx, w_mx, vis, k_mx, T, sh_got20)
    mask20_got = blocks_to_bool_mask(sh_got20.candidate_blocks, T, a.candidate_block_size)
    mx.eval(idx20_ref, cand20_ref, idx20_got, mask20_got)
    assert np.array_equal(np.array(idx20_ref), np.array(idx20_got)), "DoSA L20 Top-512 mismatch!"
    assert np.array_equal(np.array(cand20_ref), np.array(mask20_got)), "DoSA L20 Top-2048 candidate blocks mismatch!"


def test_yoco_skipped_source_preserves_cache_and_logits(tmp_path, monkeypatch):
    """Skip last-source queries only when the chunk has no replayed outputs."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_parity as T
    import tiny_ckpt
    from deepinfer_mac.engine import LLM

    rm, _ = T.build()
    root = tiny_ckpt.write(rm, T.tiny_args(), tmp_path / "tiny", T.TOKENIZER, bits=(8, 8, 8))
    llm = LLM(root, expert_cache_gb=0.02, bounded_replay=True, keep_tokens=22, prefill_chunk=32)
    model = llm.model
    a = llm.args

    rng = np.random.default_rng(314)
    ch0 = rng.integers(5, a.vocab_size - 5, size=32).tolist()
    ch1 = rng.integers(5, a.vocab_size - 5, size=32).tolist()
    last_tok = [42]

    def run_seq(enable_flash: str):
        monkeypatch.setenv("DEEPINFER_FLASH_INDEXER", enable_flash)
        monkeypatch.setenv("DEEPINFER_HOIST_YOCO_MIN_L", "16")
        st = model.new_state()
        out0 = model.forward(st, ch0, replay_from=len(ch0))  # non-final chunk
        assert out0 is None
        ring0 = [np.asarray(r.kv.view(mx.uint16)) for r in st.rings]
        out1 = model.forward(st, ch1, replay_from=len(ch1) - 22)  # final chunk with keep=22
        out2, hid2 = model.forward(st, last_tok, want_hidden=True)  # decode step reading rings & compressed KV
        mx.eval(out1, out2, hid2)
        return st, ring0, np.array(out1), np.array(out2), np.array(hid2)

    st_ref, r0_ref, o1_ref, o2_ref, h2_ref = run_seq("0")
    st_got, r0_got, o1_got, o2_got, h2_got = run_seq("1")

    for k in st_ref.comp:
        np.testing.assert_array_equal(
            np.array(st_ref.comp[k].kv.view().view(mx.uint16)),
            np.array(st_got.comp[k].kv.view().view(mx.uint16)),
        )
        if st_ref.comp[k].index_k is not None:
            np.testing.assert_array_equal(
                np.array(st_ref.comp[k].index_k.view().view(mx.uint16)),
                np.array(st_got.comp[k].index_k.view().view(mx.uint16)),
            )
    for lid in range(a.n_layers):
        np.testing.assert_array_equal(r0_ref[lid], r0_got[lid])
        np.testing.assert_array_equal(st_ref.rings[lid].pos, st_got.rings[lid].pos)
    np.testing.assert_array_equal(o1_ref, o1_got)
    np.testing.assert_array_equal(o2_ref, o2_got)
    np.testing.assert_array_equal(h2_ref, h2_got)
    llm.close()


def test_long_slab_dispatch_preserves_topk(monkeypatch):
    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "131072")
    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)
    rng = np.random.default_rng(73)

    def sample(shape):
        return fp4_act_quant(mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16))

    keys = sample((131072, 128))
    vis = mx.arange(131057, 131073)
    q = sample((16, 32, 128))
    w = mx.broadcast_to(sample((1, 32)), (16, 32))
    for coherent, pressure in [(False, False), (True, None), (True, False), (True, True)]:
        weights = mx.ones_like(w) if pressure is None else w
        if pressure:
            monkeypatch.setattr(mx, "get_active_memory", lambda: 1 << 50)
        queries = mx.broadcast_to(q[:1], q.shape) if coherent else q
        profile = {}
        got = run_flash_indexer(attn, queries, weights, vis, keys, len(keys), Shared(), profile=profile)
        expected, _ = attn._index_block(queries, weights, vis, keys, len(keys), Shared(), 0, 16)
        assert ("pilot_failed_rows" in profile) == coherent
        if coherent and pressure is not None:
            assert profile["slabs"][0]["fused"] == pressure
        np.testing.assert_array_equal(np.array(got), np.array(expected))


def test_dosa_plans_more_than_twenty_positive_anchors(monkeypatch):
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "8192")
    monkeypatch.setattr(flash, "DOSA_SCREEN_P", 28)
    a = _tiny_indexer_args()
    a.index_topk = 128
    q = fp4_act_quant(mx.random.normal((16, 32, 128), key=mx.random.key(17)).astype(mx.bfloat16))
    k = fp4_act_quant(mx.random.normal((8192, 128), key=mx.random.key(41)).astype(mx.bfloat16))
    w = mx.ones((16, 32), mx.bfloat16)
    v = mx.full((16,), 8192, mx.int32)
    attn = _make_dummy_attn(a, 1)
    want = radix_topk_sorted(flash._dense_slc_scores(q, w, k), v, a.index_topk)
    profile = {}
    got = run_flash_indexer(attn, q, w, v, k, len(k), Shared(), profile=profile)
    assert profile["slabs"] and mx.array_equal(got, want).item()


def test_million_key_reference_keeps_rows_independent():
    # The old multi-row int64 selection lost 96 of 128 rows on L20.
    width = 1 << 20
    scores = mx.zeros((4, width), dtype=mx.float32)
    locations = [1, width // 4, width // 2, width - 2]
    for i, pos in enumerate(locations):
        scores[i, pos:pos+2] = 1
    indices = mx.sort(topk_positions(scores, 2), axis=1)
    np.testing.assert_array_equal(np.array(indices), [[p, p+1] for p in locations])


def test_fused_refine_dense_empty_and_partial_tiles():
    from deepinfer_mac.model.flash_indexer_mlx import _compact_refine_kernel, _tile_counts
    from deepinfer_mac.model.ops import index_head_sum

    # Full 4096-key tile, empty middle tile, then two bits in the last word.
    words = mx.array([[0xffffffff] * 128 + [0] * 128 + [5]], mx.uint32)
    ends = mx.cumsum(_tile_counts(words), axis=1)
    assert ends.tolist() == [[4096, 4096, 4098]]
    q = mx.random.normal((1, 32, 128)).astype(mx.bfloat16)
    w = mx.random.normal((1, 32)).astype(mx.bfloat16)
    k = mx.random.normal((8195, 128)).astype(mx.bfloat16)
    scores, ids = _compact_refine_kernel()(
        inputs=[q, w, k, words, ends, mx.array([0], mx.uint8), mx.array([8195]), mx.array([4098])],
        grid=(3 * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 4098)] * 2, output_dtypes=[mx.bfloat16, mx.int32])
    assert ids.tolist() == [list(range(4096)) + [8192, 8194]]
    expected = index_head_sum(mx.einsum("lhd,td->lht", q, k), w)
    assert mx.array_equal(scores, expected[:, ids[0]]).item()


def test_distributed_index_topk():
    from concurrent.futures import ThreadPoolExecutor
    from deepinfer_mac.batch import Mesh
    from deepinfer_mac.model.flash_indexer_mlx import distributed_index_topk, index_span

    a = _tiny_indexer_args()
    a.index_topk = 64
    attn = _make_dummy_attn(a, 1)
    rng = np.random.default_rng(37)

    def sample(shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q, w, keys = sample((6, 32, 128)), sample((6, 32)), sample((8195, 128))
    w[-1] = 0  # all scores tied across shards
    vis = mx.array([0, 13, 2049, 5031, 8195, 8195])
    ref = run_flash_indexer(attn, q, w, vis, keys, len(keys), None)

    long_keys = sample((20003, 128))
    full = mx.array([len(long_keys)])
    expected = run_flash_indexer(attn, q[:1], w[:1], full, long_keys, len(long_keys), None)
    mx.eval(long_keys, expected)
    spans = [(4096, 6144), (0, 2048), (6144, 8195), (2048, 4096)]
    mx.eval(q, w, keys, ref)

    def rank(i):
        mesh = Mesh(i, ["127.0.0.1"] * 4, 19613)
        try:
            start, end = spans[i]
            got = distributed_index_topk(attn, q, w, vis, keys[start:end], start, mesh)
            assert mesh.sent == 3 * len(q) * a.index_topk * 4
            for _ in range(2):
                lo, hi = index_span(mesh, len(long_keys))
                chosen = distributed_index_topk(attn, q[:1], w[:1], full, long_keys[lo:hi], lo, mesh)
                np.testing.assert_array_equal(np.array(chosen), np.array(expected))
            return np.array(got), mesh.index_cuts
        finally:
            for sock in mesh.socks.values():
                sock.close()

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(rank, range(4)))
        for out, cuts in results:
            np.testing.assert_array_equal(out, np.array(ref))
            assert cuts == results[0][1]


def test_dosa_reenters_after_low_overlap(monkeypatch):
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.setattr(flash, "SLAB_QUERIES", 16)
    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "131072")
    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)
    rng = np.random.default_rng(73)

    def sample(shape):
        return fp4_act_quant(mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16))

    keys = sample((131072, 128))
    q0 = sample((16, 32, 128))
    w = mx.broadcast_to(sample((1, 32)), (48, 32))
    q = mx.concatenate([q0, mx.broadcast_to(q0[:1], q0.shape), q0])
    vis = mx.full((48,), len(keys), mx.int32)
    profile = {}
    got = run_flash_indexer(attn, q, w, vis, keys, len(keys), Shared(), profile=profile)
    assert [c > .6 for c in profile["query_cosine"]] == [False, True, False]
    assert len(profile["slabs"]) == 1
    expected = flash._dense_slab(q, w, vis, keys, 512, False, 2048, 8, False, None)[0]
    np.testing.assert_array_equal(np.array(got), np.array(expected))


def test_shard_id_exceeds_uint16():
    from deepinfer_mac.model.flash_indexer_mlx import distributed_index_topk

    class Local:
        peers = []

        def exchange(self, items):
            assert not items
            return {}

    a = _tiny_indexer_args()
    a.index_topk = 2
    attn = _make_dummy_attn(a, 1)
    keys = mx.zeros((65537, 128), mx.bfloat16)
    keys[-2:] = 1
    ids = distributed_index_topk(attn, mx.ones((1, 32, 128)), mx.ones((1, 32)),
                                 mx.array([165537]), keys, 100000, Local())
    assert ids.tolist() == [[165535, 165536]]


def test_index_balance_tracks_speed_without_gaps():
    from types import SimpleNamespace
    from deepinfer_mac.model.flash_indexer_mlx import _balance_index, index_span

    mesh = SimpleNamespace(world=4)
    for _ in range(20):
        _balance_index(mesh, [1, 3, 2, 2])
    for n in (4, 65537):
        spans = []
        for mesh.rank in range(4):
            spans.append(index_span(mesh, n))
        assert spans[0][0] == 0 and spans[-1][1] == n
        assert all(lo < hi for lo, hi in spans)
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    lengths = [hi - lo for lo, hi in spans]
    assert 2.9 < lengths[1] / lengths[0] < 3.1


@pytest.mark.parametrize("n", [1032, 1033])
def test_dense_block_scorer_preserves_half_open_visibility_and_score_bits(n):
    from deepinfer_mac.model.flash_indexer_mlx import _dense_block_scores, _dense_slc_scores

    q = fp4_act_quant(mx.random.normal((5, 32, 128), key=mx.random.key(55)).astype(mx.bfloat16))
    keys = fp4_act_quant(mx.random.normal((n, 128), key=mx.random.key(61)).astype(mx.bfloat16))
    w = mx.random.normal((5, 32), key=mx.random.key(38)).astype(mx.bfloat16)
    visible = mx.array([0, 7, 513, 1029, n], mx.int32)
    reach = mx.arange(len(keys))[None, :] < visible[:, None]
    expected = mx.where(reach, _dense_slc_scores(q, w, keys), mx.array(-mx.inf, mx.bfloat16))
    actual = _dense_block_scores(q, w, keys, visible)
    assert mx.array_equal(actual, expected).item()
    assert mx.array_equal(radix_topk_sorted(actual, visible, 64),
                          radix_topk_sorted(expected, visible, 64)).item()


def test_partitioned_decode_matches_dense_across_boundaries():
    from deepinfer_mac.model.flash_indexer_mlx import _dense_slc_scores
    from deepinfer_mac.model.ops import index_head_sum

    n = 65539
    mx.random.seed(201)
    q = fp4_act_quant(mx.random.normal((1, 32, 128)).astype(mx.bfloat16))
    k = fp4_act_quant(mx.random.normal((n, 128)).astype(mx.bfloat16))
    w = mx.random.normal((1, 32)).astype(mx.bfloat16)
    raw = index_head_sum(mx.einsum("lhd,td->lht", q, k), w)
    assert mx.array_equal(_dense_slc_scores(q, w, k), raw).item()
    scores = mx.concatenate([raw, raw, raw, mx.zeros_like(raw)])
    vis = mx.array([0, 37, n - 1, n + 5])
    winners = radix_topk_sorted(scores, vis, 512, pad_to=520)
    # Five rows force the unpartitioned reference, with identical scores.
    reference = radix_topk_sorted(mx.concatenate([scores, raw]), mx.concatenate([vis, vis[:1]]), 512, pad_to=520)
    assert mx.array_equal(winners, reference[:4]).item()


def test_parallel_merge_preserves_global_ties_and_tail():
    from deepinfer_mac.model.flash_indexer_mlx import _merge_hot_and_surv_topk_kernel

    # More than K equal scores on both sides of the merge, then strict
    # winners beyond the first 512 positions. Last row is mostly padding.
    width, k = 1031, 512
    ids = np.arange(2 * width, dtype=np.int32)
    scores = np.ones((3, len(ids)), dtype=np.float32)
    scores[1, -37:] = 2
    visible = [len(ids), len(ids) - 3, 129]
    hot = mx.array(scores[:, ::2]).astype(mx.bfloat16)
    surv = mx.array(scores[:, 1::2]).astype(mx.bfloat16)
    got = _merge_hot_and_surv_topk_kernel()(
        inputs=[hot, mx.array(ids[::2]), surv, mx.array(np.tile(ids[1::2], (3, 1))),
                mx.full((3,), width, mx.int32), mx.zeros((3,), mx.int32), mx.array(visible), mx.array([k])],
        grid=(3 * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(3, k)], output_dtypes=[mx.int32])[0]
    for row, limit in enumerate(visible):
        selected = np.argsort(-scores[row, :limit], kind="stable")[:k]
        assert got[row].tolist() == sorted(selected.tolist()) + [-1] * (k - len(selected))


@pytest.mark.parametrize("online_merge", [False, True])
def test_dense_chunked_topk_exact_ties_and_boundaries(online_merge):
    """#01: chunked dense scoring + local Top-512 fusion matches full scores bit-for-bit."""
    from deepinfer_mac.model.flash_indexer_mlx import _dense_chunked_topk, _dense_slc_scores

    rng = np.random.default_rng(101)
    R, T, K = 8, 9001, 512  # spans 3 non-even 4096-key chunks
    q = fp4_act_quant(mx.array(rng.standard_normal((R, 32, 128), dtype=np.float32)).astype(mx.bfloat16))
    k = fp4_act_quant(mx.array(rng.standard_normal((T, 128), dtype=np.float32)).astype(mx.bfloat16))
    w = mx.array(rng.standard_normal((R, 32), dtype=np.float32) * 0.25).astype(mx.bfloat16)

    # Force exact cross-chunk ties at positions 10, 4095, 4096, 8192
    k_np = np.array(k.astype(mx.float32))
    k_np[4095] = k_np[10]
    k_np[4096] = k_np[10]
    k_np[8192] = k_np[10]
    k = mx.array(k_np).astype(mx.bfloat16)

    # Cover 0, 1, 511, 512, 513, chunk-boundary, and full visibility
    vis = mx.array([0, 1, 511, 512, 513, 4096, 4097, T], dtype=mx.int32)
    ref_scores = _dense_slc_scores(q, w, k)
    ref = radix_topk_sorted(ref_scores, vis, K, pad_to=K)
    got = _dense_chunked_topk(q, w, vis, k, K, chunk_keys=4096, online_merge=online_merge)
    mx.eval(ref, got)
    np.testing.assert_array_equal(np.array(got), np.array(ref))


def test_dosa_policy_table_and_pilot_cost_estimator(tmp_path, monkeypatch):
    """#03: offline policy table routes r16 to dense, separates L20, and supports JSON overrides."""
    import json
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.delenv("DEEPINFER_DOSA_MIN_KEYS", raising=False)
    monkeypatch.delenv("DEEPINFER_DOSA_POLICY_FILE", raising=False)
    monkeypatch.setenv("DEEPINFER_DOSA_POLICY", "auto")

    p16 = flash._lookup_dosa_policy(16, 262144, False, arch="applegpu_g16g")
    assert not p16.use_dosa

    p256 = flash._lookup_dosa_policy(256, 524288, False, arch="applegpu_g16g")
    assert p256.use_dosa and p256.anchors == 8 and p256.seed_k == 4096 and p256.screen_p == 22

    pl20 = flash._lookup_dosa_policy(256, 262144, True, arch="applegpu_g16g")
    assert pl20.min_keys == (1 << 22)

    # Custom JSON policy override keyed by arch:layer:rows:keys
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({
        "applegpu_g16g:std:r64:k_128k": {
            "use_dosa": True, "anchors": 8, "seed_k": 4096, "screen_p": 18, "cap_frac": 0.2, "min_cosine": 0.4,
            "pilot_margin": 0.95, "min_keys": 65536
        }
    }))
    monkeypatch.setenv("DEEPINFER_DOSA_POLICY_FILE", str(policy_path))
    flash._load_policy_overrides.cache_clear()
    p_ovr = flash._lookup_dosa_policy(64, 150000, False, arch="applegpu_g16g")
    assert p_ovr.anchors == 8 and p_ovr.seed_k == 4096 and p_ovr.screen_p == 18 and p_ovr.min_keys == 65536

    # Cost model must strictly favor dense at high survivor rate and sparse at low survivor rate.
    sp_low, d_low = flash._estimate_dosa_remaining_vs_dense(256, 262144, 4096, 0.02, 0.0, 20, False)
    sp_hi, d_hi = flash._estimate_dosa_remaining_vs_dense(256, 262144, 4096, 0.60, 0.0, 20, False)
    assert sp_low < d_low and sp_hi > d_hi


@pytest.mark.parametrize("is_l20", [False, True])
def test_tiered_overflow_recovery_preserves_valid_rows_and_exact_l20(monkeypatch, is_l20):
    """#07: mixed numerical + cap-overflow failures preserve valid rows with zero ID truncation."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "16384")
    monkeypatch.setenv("DEEPINFER_DOSA_POLICY", "force")
    monkeypatch.setenv("DEEPINFER_DOSA_RECOVERY", "tiered")
    # Small cap triggers genuine cap-overflow on harder rows while keeping easier rows valid.
    monkeypatch.setenv("DEEPINFER_DOSA_CAP_FRAC", "0.08")
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)

    rng = np.random.default_rng(777)
    a = _tiny_indexer_args()
    a.index_topk = 512
    a.candidate_topk_blocks = 2048
    attn = _make_dummy_attn(a, 3 if is_l20 else 1)

    R, T = 32, 32768
    q_np = rng.standard_normal((R, 32, 128), dtype=np.float32) * 0.5
    k_np = rng.standard_normal((T, 128), dtype=np.float32) * 0.5
    w_np = np.zeros((R, 32), dtype=np.float32)
    # 12 positive heads -> exact anchor coverage (no omitted positive heads!)
    w_np[:, :12] = 0.25
    # Normal rows (14..31): pin strong distinct score on >=2048 distinct 8-key blocks (for L20 too!)
    # Wait: put them on keys [0..2048) for L2, and stride 8 across [0..16384) for L20 so HOT finds them.
    q_np[14:, :, :] = 0.0
    for h in range(12):
        q_np[14:, h, 1 + h] = 1.0
    if is_l20:
        # L20 pins 128 sink + 768 recent blocks and votes the rest; fill 128+1664+768 = 2560 strong distinct blocks!
        common_nb = (T - 64) // 8
        strong_blks = list(range(128)) + list(range(200, 200 + 1664)) + list(range(common_nb - 768, common_nb))
        for b in strong_blks:
            k_np[b * 8, 1:13] = 8.0
    else:
        k_np[0:2048, 1:13] = 8.0
    # Inject 4 numerical failures (all-negative weights -> admit == 0)
    w_np[0:4, :] = -0.25
    # Inject 6 wide-survivor rows (q=0 -> all keys tie at 0 -> cap overflow > 45% -> bucketed dense!)
    q_np[4:10, :, :] = 0.0
    # Keep normal rows (14..31) with zero overlap on dim 1 -> use dim 13..24 instead so normal rows stay < cap!
    if is_l20:
        k_np[0:20480, 1:13] = np.where(k_np[0:20480, 1:13] == 8.0, 8.0, 0.0)
    # Inject 4 exact cap-overflow rows (high score on 7,952 non-HOT keys -> > cap=2621, <= 45%*T -> paged refine!)
    q_np[10:14, :, :] = 0.0
    q_np[10:14, 0, 1] = 1.0
    k_np[4097:20000:2, 1] = 10.0  # odd offsets avoid L20's b*8 strong keys; 7952 survivors!
    q_np[14:, 0, 1] = 0.0
    q_np[14:, 0, 13] = 1.0
    if is_l20:
        for b in strong_blks:
            k_np[b * 8, 13] = 8.0
    else:
        k_np[0:2048, 13] = 8.0

    q = mx.array(q_np).astype(mx.bfloat16)
    k = mx.array(k_np).astype(mx.bfloat16)
    w = mx.array(w_np).astype(mx.bfloat16)
    vis = mx.array(np.linspace(T - 64, T, R, dtype=np.int32))
    mx.eval(q, k, w, vis)

    sh_ref = Shared()
    idx_ref, cand_ref = attn._index_block(q, w, vis, k, T, sh_ref, 0, R)
    sh_got = Shared()
    profile = {}
    idx_got = run_flash_indexer(attn, q, w, vis, k, T, sh_got, profile=profile)
    mx.eval(idx_ref, idx_got)
    np.testing.assert_array_equal(np.array(idx_got), np.array(idx_ref))
    if is_l20:
        mask_got = blocks_to_bool_mask(sh_got.candidate_blocks, T, a.candidate_block_size)
        mx.eval(cand_ref, mask_got)
        np.testing.assert_array_equal(np.array(mask_got), np.array(cand_ref))
    assert profile["slabs"]
    slab = profile["slabs"][0]
    assert slab["fail_numerical"] >= 4
    assert slab["fail_cap_overflow"] >= 4
    assert slab["valid_rows_preserved"] > 0
    assert slab["recovered_paged_rows"] >= 4
    assert slab["recovery_mode"] == "tiered"


def test_paged_refine_does_not_leak_invisible_hot_keys():
    """Reviewer #13 regression: rows with < k_eff visible HOT keys must pad with -1, never invisible IDs."""
    from deepinfer_mac.model.flash_indexer_mlx import _paged_refine_overflow_rows

    B, T, K = 2, 4096, 16
    q = mx.ones((B, 32, 128), dtype=mx.bfloat16)
    w = mx.ones((B, 32), dtype=mx.bfloat16)
    k = mx.ones((T, 128), dtype=mx.bfloat16)
    vis = mx.array([3, 5], dtype=mx.int32)
    # 32 hot keys, most invisible to vis=[3, 5]
    hot_keys = mx.arange(0, 64, 2, dtype=mx.int32)
    hot_scores = mx.ones((B, 32), dtype=mx.bfloat16)
    keep_words = mx.zeros((B, T // 32), dtype=mx.uint32)
    tile_counts = mx.zeros((B, 1), dtype=mx.int32)

    ids, _, _ = _paged_refine_overflow_rows(
        q, w, vis, k, keep_words, tile_counts, hot_scores, hot_keys,
        topk=K, is_candidate_source=False, cand_topk_blocks=8, page_budget=256,
    )
    mx.eval(ids)
    # Row 0 sees only even keys < 3 -> [0, 2]; row 1 sees [0, 2, 4]
    assert ids[0].tolist() == [0, 2] + [-1] * (K - 2)
    assert ids[1].tolist() == [0, 2, 4] + [-1] * (K - 3)


def test_certificate_family_bucketing_mixed_and_single(monkeypatch):
    """#10: mixed-family rows (0/8/14/24 pos heads) match dense bit-for-bit; single family skips sort."""
    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "16384")
    monkeypatch.setenv("DEEPINFER_DOSA_POLICY", "force")
    monkeypatch.setenv("DEEPINFER_DOSA_FAMILY_BUCKETING", "1")
    monkeypatch.setenv("DEEPINFER_DOSA_CAP_FRAC", "0.35")

    rng = np.random.default_rng(1010)
    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)

    R, T = 32, 20480
    q = fp4_act_quant(mx.array(rng.standard_normal((R, 32, 128), dtype=np.float32)).astype(mx.bfloat16))
    k = fp4_act_quant(mx.array(rng.standard_normal((T, 128), dtype=np.float32)).astype(mx.bfloat16))
    w_np = np.full((R, 32), -0.1, dtype=np.float32)
    # Family 0 (dense): rows 0..3 have 0 positive heads
    # Family narrow (<=12): rows 4..11 have 8 positive heads
    w_np[4:12, :8] = 0.25
    # Family mid (13..16): rows 12..19 have 14 positive heads
    w_np[12:20, :14] = 0.25
    # Family wide (>16): rows 20..31 have 24 positive heads
    w_np[20:32, :24] = 0.25
    w = mx.array(w_np).astype(mx.bfloat16)
    vis = mx.array(np.arange(T - R + 1, T + 1, dtype=np.int32))
    mx.eval(q, k, w, vis)

    ref, _ = attn._index_block(q, w, vis, k, T, Shared(), 0, R)
    profile = {}
    got = run_flash_indexer(attn, q, w, vis, k, T, Shared(), profile=profile)
    mx.eval(ref, got)
    np.testing.assert_array_equal(np.array(got), np.array(ref))
    fb = profile["family_buckets"][0]
    assert not fb["skipped_sort"]
    assert 0 in fb["buckets"] and len(fb["buckets"]) >= 3

    # Single-family input must skip sort/scatter
    w_single = mx.ones((R, 32), dtype=mx.bfloat16)
    p2 = {}
    got2 = run_flash_indexer(attn, q, w_single, vis, k, T, Shared(), profile=p2)
    ref2, _ = attn._index_block(q, w_single, vis, k, T, Shared(), 0, R)
    np.testing.assert_array_equal(np.array(got2), np.array(ref2))
    assert p2["family_buckets"][0]["skipped_sort"] is True


def test_gpu_row_status_reduction_edge_cases():
    """#12: GPU-resident status reducer matches host counts across clean/mixed/all-fail/empty slabs."""
    from deepinfer_mac.model.flash_indexer_mlx import _reduce_row_status_kernel

    kern = _reduce_row_status_kernel()
    # Mixed: row 0 ok(10), row 1 num_fail, row 2 cap_fail(overflow=1), row 3 ok(25), row 4 c>cap(50)
    counts = mx.array([10, 0, 5, 25, 50], dtype=mx.int32)
    overflow = mx.array([0, 1, 1, 0, 0], dtype=mx.int32)
    admit = mx.array([1, 0, 1, 1, 1], dtype=mx.uint8)
    st = kern(inputs=[counts, overflow, admit, mx.array([40], dtype=mx.int32)],
              grid=(128, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(5,)], output_dtypes=[mx.int32])[0]
    assert st.tolist() == [3, 1, 2, 25, 35]

    # All clean
    st_ok = kern(inputs=[mx.array([7, 19], mx.int32), mx.zeros((2,), mx.int32), mx.ones((2,), mx.uint8), mx.array([40], mx.int32)],
                 grid=(128, 1, 1), threadgroup=(128, 1, 1),
                 output_shapes=[(5,)], output_dtypes=[mx.int32])[0]
    assert st_ok.tolist() == [0, 0, 0, 19, 26]


@pytest.mark.parametrize("T", [4096 + 7, 4096 + 8, 4096 + 9, 9003])
def test_l20_dual_chunked_independent_blocks_and_boundaries(T):
    """#14: L20 dual chunked output matches full-score reference on 7/8/9 tails & forced global last_blk."""
    from deepinfer_mac.model.flash_indexer_mlx import _dense_l20_dual_chunked

    rng = np.random.default_rng(1414 + T)
    a = _tiny_indexer_args()
    a.index_topk = 64
    a.candidate_topk_blocks = 128
    attn = _make_dummy_attn(a, 3)

    R = 8
    q = fp4_act_quant(mx.array(rng.standard_normal((R, 32, 128), dtype=np.float32)).astype(mx.bfloat16))
    k = fp4_act_quant(mx.array(rng.standard_normal((T, 128), dtype=np.float32)).astype(mx.bfloat16))
    w = mx.array(rng.standard_normal((R, 32), dtype=np.float32) * 0.25).astype(mx.bfloat16)
    vis = mx.array([0, 7, 8, 9, 4095, 4096, 4097, T], dtype=mx.int32)
    mx.eval(q, k, w, vis)

    tok_ref, blk_mask_ref = attn._index_block(q, w, vis, k, T, Shared(), 0, R)
    tok_got, blk_ids_got = _dense_l20_dual_chunked(q, w, vis, k, a.index_topk, a.candidate_topk_blocks, 8, chunk_keys=2048)
    blk_mask_got = blocks_to_bool_mask(blk_ids_got, T, 8)
    mx.eval(tok_ref, blk_mask_ref, tok_got, blk_mask_got)
    np.testing.assert_array_equal(np.array(tok_got), np.array(tok_ref))
    np.testing.assert_array_equal(np.array(blk_mask_got), np.array(blk_mask_ref))


@pytest.mark.parametrize("group", [2, 4])
def test_shared_page_refine_exact_no_cross_contamination(group):
    """#16: Q2/Q4 shared candidate page refinement matches Q1 bit-for-bit across disjoint/partial/identical masks."""
    from deepinfer_mac.model.flash_indexer_mlx import (
        _compact_refine_kernel,
        _page_overlap_stats,
        _shared_page_refine_kernel,
        _tile_counts,
    )

    rng = np.random.default_rng(1616 + group)
    R, T = group + 1, 8192  # odd tail row exercises g_cnt < group
    nw = T // 32
    q = mx.array(rng.standard_normal((R, 32, 128), dtype=np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((R, 32), dtype=np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((T, 128), dtype=np.float32)).astype(mx.bfloat16)
    vis = mx.array([T - i * 137 for i in range(R)], dtype=mx.int32)

    words_np = np.zeros((R, nw), dtype=np.uint32)
    # Row 0 & 1 share partial overlap; include a disjoint word and a shared word!
    words_np[0, 0] = 0x000000FF
    words_np[1, 0] = 0x00000FF0  # overlap on bits 4..7, exclusive on 0..3 and 8..11
    words_np[0, 128] = 0x00000005  # tile 1
    for r in range(2, R):
        words_np[r, 0] = 0x000000AA
        words_np[r, 129] = 0x0000000F
    words = mx.array(words_np)
    ends = mx.cumsum(_tile_counts(words), axis=1)
    mx.eval(ends)
    pitch = int(mx.max(ends[:, -1]).item())
    ov = mx.zeros((R,), dtype=mx.int32)

    sc_q1, id_q1 = _compact_refine_kernel()(
        inputs=[q, w, k, words, ends, ov, vis, mx.array([pitch], mx.int32)],
        grid=(ends.shape[1] * 128, R, 1), threadgroup=(128, 1, 1),
        output_shapes=[(R, pitch), (R, pitch)], output_dtypes=[mx.bfloat16, mx.int32],
    )
    n_groups = (R + group - 1) // group
    sc_sh, id_sh = _shared_page_refine_kernel(group)(
        inputs=[q, w, k, words, ends, ov, vis, mx.array([pitch], mx.int32)],
        grid=(ends.shape[1] * 128, n_groups, 1), threadgroup=(128, 1, 1),
        output_shapes=[(R, pitch), (R, pitch)], output_dtypes=[mx.bfloat16, mx.int32],
    )
    mx.eval(sc_q1, id_q1, sc_sh, id_sh)
    ends_np = np.asarray(ends[:, -1])
    for r in range(R):
        c = int(ends_np[r])
        np.testing.assert_array_equal(np.asarray(id_sh[r, :c]), np.asarray(id_q1[r, :c]))
        np.testing.assert_array_equal(np.asarray(sc_sh[r, :c].view(mx.uint16)), np.asarray(sc_q1[r, :c].view(mx.uint16)))

    stats = _page_overlap_stats(words, group=group)
    assert stats["overlap_ratio"] >= 1.0 and stats["groups"] == 1


def test_compressor_state_incremental_rho_and_carry_votes(monkeypatch):
    """#18: incremental key norm summary computes deltas only; rollback/fork/L20 keep votes strictly scoped."""
    from deepinfer_mac.model.model import CompressorState, Growable

    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "16384")
    monkeypatch.setenv("DEEPINFER_DOSA_POLICY", "force")
    monkeypatch.setenv("DEEPINFER_DOSA_INCR_RHO", "1")
    monkeypatch.setenv("DEEPINFER_DOSA_CARRY_VOTES", "1")

    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)
    rng = np.random.default_rng(1818)
    k_full = fp4_act_quant(mx.array(rng.standard_normal((17408, 128), dtype=np.float32)).astype(mx.bfloat16))
    q = fp4_act_quant(mx.array(rng.standard_normal((16, 32, 128), dtype=np.float32)).astype(mx.bfloat16))
    w = mx.ones((16, 32), dtype=mx.bfloat16)

    comp = CompressorState(ratio=2, kv=Growable(128), index_k=Growable(128))
    sh = Shared()
    sh.comp = comp

    # Chunk 1: computes all 16384 key norms
    p1 = {}
    vis1 = mx.full((16,), 16384, mx.int32)
    out1 = run_flash_indexer(attn, q, w, vis1, k_full[:16384], 16384, sh, profile=p1)
    mx.eval(out1)
    assert p1["rho_recomputed_keys"] == 16384 and p1["rho_reused_keys"] == 0
    assert p1["carry_vote_hit"] is False
    assert comp.indexer_cache_bytes() > 16384 * 4

    # Chunk 2: append 1024 new keys -> only 1024 norms computed, carry vote hit!
    p2 = {}
    vis2 = mx.full((16,), 17408, mx.int32)
    out2 = run_flash_indexer(attn, q, w, vis2, k_full, 17408, sh, profile=p2)
    mx.eval(out2)
    assert p2["rho_recomputed_keys"] == 1024 and p2["rho_reused_keys"] == 16384
    assert p2["carry_vote_hit"] is True

    # Exactness vs cold call with no cache
    ref2, _ = attn._index_block(q, w, vis2, k_full, 17408, Shared(), 0, 16)
    np.testing.assert_array_equal(np.array(out2), np.array(ref2))

    # L20 votes stay isolated from L2 votes
    assert comp.get_hot_votes(1, 17408, is_candidate_source=True) is None
    assert comp.get_hot_votes(1, 17408, is_candidate_source=False) is not None

    # Fork shares read-only prefix rho, never mutable votes
    fork_comp = CompressorState(ratio=2, kv=Growable(128), index_k=Growable(128))
    fork_comp.attach_forked_rho(comp.fork_indexer_cache())
    assert fork_comp.seq_id != comp.seq_id
    assert fork_comp.index_k_rho_len == 17408
    assert fork_comp.get_hot_votes(1, 17408, is_candidate_source=False) is None

    # Rollback truncates norms and drops stale votes
    comp.truncate_indexer_cache(16000)
    assert comp.index_k_rho_len == 16000
    assert comp.get_hot_votes(1, 17408, is_candidate_source=False) is None

    # Clear drops everything
    comp.clear_indexer_cache()
    assert comp.index_k_rho_len == 0 and comp.indexer_cache_bytes() == 0


def test_candidate_workspace_reuse_and_concurrent_guard(monkeypatch):
    """#20: CandidateWorkspace reuses memory across non-overlapping layers and rejects aliasing."""
    from deepinfer_mac.model.flash_indexer_mlx import CandidateWorkspace, _choose_physical_slab_rows

    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "16384")
    monkeypatch.setenv("DEEPINFER_DOSA_POLICY", "force")
    monkeypatch.setenv("DEEPINFER_DOSA_PHYS_SLAB", "64")
    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)
    rng = np.random.default_rng(2020)
    q = fp4_act_quant(mx.array(rng.standard_normal((128, 32, 128), dtype=np.float32)).astype(mx.bfloat16))
    k = fp4_act_quant(mx.array(rng.standard_normal((16384, 128), dtype=np.float32)).astype(mx.bfloat16))
    w = mx.ones((128, 32), dtype=mx.bfloat16)
    vis = mx.full((128,), 16384, dtype=mx.int32)
    mx.eval(q, k, w, vis)

    ws = CandidateWorkspace(slot_id=0)
    sh = Shared()
    sh.workspace = ws
    assert _choose_physical_slab_rows(256) == 64

    p1, p2 = {}, {}
    o1 = run_flash_indexer(attn, q, w, vis, k, 16384, sh, profile=p1)
    o2 = run_flash_indexer(attn, q, w, vis, k, 16384, sh, profile=p2)
    ref, _ = attn._index_block(q, w, vis, k, 16384, Shared(), 0, 128)
    mx.eval(o1, o2, ref)
    np.testing.assert_array_equal(np.array(o1), np.array(ref))
    np.testing.assert_array_equal(np.array(o2), np.array(ref))
    assert p1["workspace"]["reused_this_call"] is False
    assert p2["workspace"]["reused_this_call"] is True
    assert p2["workspace"]["physical_slab_rows"] == 64

    # Concurrent double-acquire must raise (never alias in-use buffer)
    ws.acquire(layer_id=2, rows=64, cap=2048)
    with pytest.raises(RuntimeError):
        ws.acquire(layer_id=8, rows=64, cap=2048)
    ws.release()


def test_fused_screen_dot_ballot_matches_separated_and_preserves_exactness(monkeypatch):
    """#22: fused simdgroup_bfloat8x8 dot->ballot matches separated screen kernel & zero false drops."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", "16384")
    monkeypatch.setenv("DEEPINFER_DOSA_POLICY", "force")
    monkeypatch.setenv("DEEPINFER_DOSA_CAP_FRAC", "0.45")

    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)
    rng = np.random.default_rng(2222)
    R, T = 16, 16384
    q = fp4_act_quant(mx.array(rng.standard_normal((R, 32, 128), dtype=np.float32)).astype(mx.bfloat16))
    k = fp4_act_quant(mx.array(rng.standard_normal((T, 128), dtype=np.float32)).astype(mx.bfloat16))
    w = (mx.array(rng.standard_normal((R, 32), dtype=np.float32) + 0.3) * 0.25).astype(mx.bfloat16)
    vis = mx.array(np.arange(T - R + 1, T + 1, dtype=np.int32))
    mx.eval(q, k, w, vis)

    ref, _ = attn._index_block(q, w, vis, k, T, Shared(), 0, R)

    monkeypatch.setenv("DEEPINFER_DOSA_FUSED_SCREEN", "0")
    got_sep = run_flash_indexer(attn, q, w, vis, k, T, Shared())
    monkeypatch.setenv("DEEPINFER_DOSA_FUSED_SCREEN", "1")
    got_fused = run_flash_indexer(attn, q, w, vis, k, T, Shared())
    mx.eval(ref, got_sep, got_fused)
    np.testing.assert_array_equal(np.array(got_sep), np.array(ref))
    np.testing.assert_array_equal(np.array(got_fused), np.array(ref))

    # Also test direct P=18 (non-multiple-of-8 tail strip!) kernel vs separated kernel
    q_scr = fp4_act_quant(mx.array(rng.standard_normal((4, 18, 128), dtype=np.float32)).astype(mx.bfloat16))
    k_sl = fp4_act_quant(mx.array(rng.standard_normal((256, 128), dtype=np.float32)).astype(mx.bfloat16))
    we = mx.ones((4, 16), mx.float32) * 0.25
    wc = mx.ones((4, 16), mx.float32) * 0.05
    cs = mx.array([0.1, -0.1, 0.0, 0.2], mx.float32)
    us = mx.array([0.05, 0.0, 0.1, 0.05], mx.float32)
    gr = mx.full((4,), 0.01, mx.float32)
    ef = mx.full((4,), 0.001, mx.float32)
    ad = mx.ones((4,), mx.uint8)
    tp = mx.array([0.5, 1.0, 0.0, 2.0], mx.float32)
    kr = mx.ones((256,), mx.float32)
    ih = mx.zeros((256,), mx.uint8)
    vv = mx.array([256, 200, 127, 33], mx.int32)
    dots = mx.einsum("lpd,td->lpt", q_scr, k_sl)
    w_sep = flash._screen_bitmask_simd_kernel()(
        inputs=[dots, we, wc, cs, us, gr, ef, ad, tp, kr, ih, vv, mx.array([0], mx.int32)],
        grid=(8 * 32, 4, 1), threadgroup=(128, 1, 1),
        output_shapes=[(4, 8)], output_dtypes=[mx.uint32],
    )[0]
    w_fus = flash._fused_screen_dot_ballot_kernel()(
        inputs=[q_scr, k_sl, we, wc, cs, us, gr, ef, ad, tp, kr, ih, vv, mx.array([0], mx.int32), mx.array([256], mx.int32)],
        grid=(8 * 128, 4, 1), threadgroup=(128, 1, 1),
        output_shapes=[(4, 8)], output_dtypes=[mx.uint32],
    )[0]
    mx.eval(w_sep, w_fus)
    # Zero false drops: every bit kept by separated must be kept by fused (and should match exact!).
    ws_np, wf_np = np.asarray(w_sep, dtype=np.uint32), np.asarray(w_fus, dtype=np.uint32)
    assert int(np.count_nonzero(ws_np & ~wf_np)) == 0
    np.testing.assert_array_equal(wf_np, ws_np)


def test_short_query_exact_decode_batch_invariance():
    """#24: short decode fast path handles <512 directly, mixed lengths, and is batch-invariant."""
    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)
    rng = np.random.default_rng(2424)
    T = 4096
    q = fp4_act_quant(mx.array(rng.standard_normal((8, 32, 128), dtype=np.float32)).astype(mx.bfloat16))
    k = fp4_act_quant(mx.array(rng.standard_normal((T, 128), dtype=np.float32)).astype(mx.bfloat16))
    w = mx.array(rng.standard_normal((8, 32), dtype=np.float32) * 0.25).astype(mx.bfloat16)
    vis = mx.array([0, 1, 511, 512, 513, 1024, 2048, T], dtype=mx.int32)
    mx.eval(q, k, w, vis)

    # Full 8-row mixed batch vs reference
    ref, _ = attn._index_block(q, w, vis, k, T, Shared(), 0, 8)
    profile = {}
    got = run_flash_indexer(attn, q, w, vis, k, T, Shared(), profile=profile)
    mx.eval(ref, got)
    assert "short_query_fast" in profile.get("dense_mode", [])
    np.testing.assert_array_equal(np.array(got), np.array(ref))

    # Batch-invariance: single row must match its row inside the mixed 8-row batch
    for r in (0, 2, 4, 7):
        single = run_flash_indexer(attn, q[r:r+1], w[r:r+1], vis[r:r+1], k, T, Shared())
        mx.eval(single)
        np.testing.assert_array_equal(np.array(single[0]), np.array(got[r]))

    # Short context (<512) skips radix completely
    p_short = {}
    got_s = run_flash_indexer(attn, q[:2], w[:2], mx.array([12, 200], mx.int32), k[:256], 256, Shared(), profile=p_short)
    assert p_short["dense_mode"] == ["short_direct"]
    assert got_s[0, :12].tolist() == list(range(12)) and got_s[0, 12:].tolist() == [-1] * 500


@pytest.mark.parametrize("rows,tail", [(2, 128), (3, 0), (5, 1), (8, 16383)])
def test_m4_short_dense_matches_slab_rounding_and_topk(monkeypatch, rows, tail):
    from deepinfer_mac.model import flash_indexer_mlx as ix

    if not mx.metal.is_available() or mx.device_info().get("device_name") != "Apple M4":
        pytest.skip("base M4 only")
    n = 4 * ix.SLC_KEY_TILE + tail
    rng = np.random.default_rng(1234 + rows)
    q = rng.standard_normal((rows, 32, 128), dtype=np.float32)
    w = rng.standard_normal((rows, 32), dtype=np.float32)
    keys = rng.standard_normal((n + 32, 128), dtype=np.float32)
    if rows == 2:
        # For a 128-key remainder, fusing the last tile as well can move the
        # last key across the 512th-place boundary (different FP32 grouping).
        q.fill(0)
        q[:, 0] = 1
        w.fill(0)
        w[:, 0] = 1
        keys.fill(0)
        keys[:511, 0] = 1
        keys[511, 0] = 2**-27
        keys[n - 1, [0, 64, 65]] = [1, -1, 2**-26]
    q, w, keys = (mx.array(x, dtype=mx.bfloat16) for x in (q, w, keys))
    vis = mx.array([n, n - 1, 0, 1, 511, 512, 513, 16384][:rows], mx.int32)
    expected = ix._dense_slc_scores(q, w, keys[:n])
    actual = ix._m4_short_dense_scores(q, w, keys[:n])
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()

    def check(value, visible, mode):
        monkeypatch.setenv("DEEPINFER_M4_SHORT_DENSE", value)
        profile = {}
        result = ix._short_query_exact_topk(q, w, visible, keys, 512, profile=profile)
        assert profile["dense_mode"] == [mode]
        return result

    ref = check("0", vis, "short_query_fast")
    got = check("1", vis, "short_m4_dense32")
    assert mx.array_equal(got, ref).item()
    check("1", mx.minimum(vis, 4 * ix.SLC_KEY_TILE - 1), "short_query_fast")


def test_m4_short_dense_gates(monkeypatch):
    from deepinfer_mac.model import flash_indexer_mlx as ix

    n = 4 * ix.SLC_KEY_TILE
    q = mx.zeros((2, 32, 128), mx.bfloat16)
    w = mx.zeros((2, 32), mx.bfloat16)
    keys = mx.zeros((n, 128), mx.bfloat16)
    vis = mx.full((2,), n, mx.int32)
    monkeypatch.setenv("DEEPINFER_M4_SHORT_DENSE", "1")
    monkeypatch.setattr(ix, "_m4_short_dense_scores", lambda *args: pytest.fail("unexpected M4 dispatch"))
    ix._short_query_exact_topk(q[:1], w[:1], vis[:1], keys, 512)
    ix._short_query_exact_topk(q, w, vis, keys, 64)
    ix._short_query_exact_topk(q, w, vis, keys, 512, mx.ones((2, n), mx.bool_))
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Max"})
    ix._short_query_exact_topk(q, w, vis, keys, 512)


def test_radix_scan4_matches_baseline(monkeypatch):
    """Issue #12 comment #7 (holyeng): 4-pos/thread scan matches baseline across ties/NaN/tails."""
    rng = np.random.default_rng(1207)
    for T in (37, 511, 512, 513, 8195):
        R, K = 24, 512
        arr = rng.standard_normal((R, T)).astype(np.float32) * 8.0
        if T > 20:
            arr[:, 3:19] = arr[:, 3:4]
        arr[0, :] = 0.0  # full-row tie
        arr[1, ::2] = -0.0
        arr[1, 1::2] = +0.0
        arr[2, :min(10, T)] = np.nan
        if T > 25:
            arr[:, 25] = -np.inf
        sc = mx.array(arr).astype(mx.bfloat16)
        vis_np = rng.integers(0, T + 1, size=R, dtype=np.int32)
        vis_np[0] = 0
        vis_np[1] = 1
        vis_np[2] = min(511, T)
        vis_np[3] = min(512, T)
        vis_np[4] = min(513, T)
        vis = mx.array(vis_np)

        monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "0")
        ref = radix_topk_sorted(sc, vis, K, pad_to=K)
        monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "1")
        got = radix_topk_sorted(sc, vis, K, pad_to=K)
        mx.eval(ref, got)
        np.testing.assert_array_equal(np.array(got), np.array(ref), err_msg=f"Mismatch at T={T}")


@pytest.mark.parametrize("mode", ["1", "recompute"])
def test_block_prescreen_32_exact_ties_and_boundaries(monkeypatch, mode):
    """PR #20 chip-agnostic 32-key block-max exact pre-screen (gather & no-score-buffer recompute)."""
    rng = np.random.default_rng(20020)
    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)

    R, T = 10, 17003  # > 16896 and non-multiple of 32 & 8
    q_np = rng.standard_normal((R, 32, 128), dtype=np.float32)
    k_np = rng.standard_normal((T, 128), dtype=np.float32)
    w_np = rng.standard_normal((R, 32), dtype=np.float32) * 0.25
    # Force cross-block ties by duplicating keys across blocks
    k_np[600:640] = k_np[100:140]
    k_np[10000:10040] = k_np[100:140]
    # Full-row tie (all zeros)
    q_np[8] = 0.0
    q = fp4_act_quant(mx.array(q_np).astype(mx.bfloat16)).astype(mx.bfloat16)
    k = fp4_act_quant(mx.array(k_np).astype(mx.bfloat16)).astype(mx.bfloat16)
    w = mx.array(w_np).astype(mx.bfloat16)
    vis = mx.array([0, 1, 31, 32, 511, 512, 513, 1000, T - 5, T], dtype=mx.int32)
    mx.eval(q, k, w, vis)

    monkeypatch.setenv("DEEPINFER_SHORT_QUERY_FAST", "0")
    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", str(1 << 30))
    monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", "0")
    ref = run_flash_indexer(attn, q, w, vis, k, T, Shared())
    monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", mode)
    profile = {}
    got = run_flash_indexer(attn, q, w, vis, k, T, Shared(), profile=profile)
    mx.eval(ref, got)
    np.testing.assert_array_equal(np.array(got), np.array(ref))
    assert any("block_prescreen" in m for m in profile.get("dense_mode", []))


def test_m5_paths_are_opt_in_and_strictly_gated(monkeypatch):
    """PR #16 & PR #20 M5 MPP kernels stay opt-in and never dispatch on non-M5 GPUs."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.setattr(flash, "_m5_dense_kernel", lambda: pytest.fail("unexpected M5 dense dispatch"))
    q = mx.ones((flash.M5_MIN_ROWS, 32, 128), mx.bfloat16)
    w = mx.ones(q.shape[:2], mx.bfloat16)
    keys = mx.ones((flash.SLC_KEY_TILE, 128), mx.bfloat16)
    monkeypatch.delenv("DEEPINFER_M5_DENSE", raising=False)
    ref = flash._dense_slc_scores(q, w, keys)
    monkeypatch.setenv("DEEPINFER_M5_DENSE", "1")
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4", "max_recommended_working_set_size": 1 << 34})
    assert mx.array_equal(flash._dense_slc_scores(q, w, keys), ref).item()

    # M5 exact tiles also never runs on non-M5
    monkeypatch.setenv("DEEPINFER_M5_EXACT_TILES", "1")
    monkeypatch.setenv("DEEPINFER_DOSA_MIN_KEYS", str(1 << 30))
    a = _tiny_indexer_args()
    a.index_topk = 512
    attn = _make_dummy_attn(a, 1)
    profile = {}
    out = run_flash_indexer(attn, q, w, mx.full((flash.M5_MIN_ROWS,), flash.SLC_KEY_TILE, mx.int32),
                            keys, flash.SLC_KEY_TILE, None, profile=profile)
    mx.eval(out)
    assert not profile.get("m5_partition_rows")


def test_radix_bands_exact_parity_ties_padding_and_overflow(monkeypatch):
    """PR #22: banded radix matches default exactly across ties, signed zeros, NaN, -inf, and >512 tiles/band."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    rng = np.random.default_rng(2201)
    # 16 rows x 16512 covers partial tails, visibility edges, ties, signed zero, NaN, and -inf cutoff.
    R, T, K = 16, 16512, 512
    data = rng.standard_normal((R, T), dtype=np.float32) * 0.25
    data[0, :] = 0.0                                     # all-tie row
    data[1, :1000] = np.where(np.arange(1000) % 2 == 0, 0.0, -0.0)
    data[2, 100:200] = np.nan
    data[3, 500:700] = -np.inf                           # sparse valid keys -> -inf cutoff padding
    data[4, :] = -np.inf
    data[5, 300:1200] = 3.5                              # tie across band boundaries
    data[6, 0::128] = 4.0                                # single winner per 128-key tile
    data[7, 128 * 30:128 * 31] = 2.0
    scores = mx.array(data).astype(mx.bfloat16)
    vis = mx.array([T, T, T, 550, T, T, T, 0, 1, 511, 512, 513, 4096, 12345, T - 3, T], dtype=mx.int32)
    mx.eval(scores, vis)

    monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "0")
    monkeypatch.setenv("DEEPINFER_RADIX_BANDS", "0")
    ref = flash.radix_topk_sorted(scores, vis, K)
    monkeypatch.setenv("DEEPINFER_RADIX_BANDS", "1")
    got = flash.radix_topk_sorted(scores, vis, K)
    mx.eval(ref, got)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    # Exercise >512 full 128-key tiles per SIMD band (4 * 512 * 128 = 262144 < 262272).
    T_big = 262272
    big = mx.zeros((16, T_big), dtype=mx.bfloat16)
    # Place distinct winners strictly past tile 512 in every band and at the very end.
    pos = np.array([65600, 131200, 196800, T_big - 1, T_big - 130, 10, 50000], dtype=np.int32)
    big_np = np.full((16, T_big), -1.0, dtype=np.float32)
    big_np[:, pos] = 5.0
    big_np[:, pos[::2]] = 6.0
    big_np[1, T_big - 200:] = 7.0
    big = mx.array(big_np).astype(mx.bfloat16)
    vis_big = mx.full((16,), T_big, dtype=mx.int32)
    vis_big[2] = 511
    vis_big[3] = 262145
    mx.eval(big, vis_big)
    monkeypatch.setenv("DEEPINFER_RADIX_BANDS", "0")
    ref_big = flash.radix_topk_sorted(big, vis_big, K)
    monkeypatch.setenv("DEEPINFER_RADIX_BANDS", "1")
    got_big = flash.radix_topk_sorted(big, vis_big, K)
    mx.eval(ref_big, got_big)
    np.testing.assert_array_equal(np.asarray(got_big), np.asarray(ref_big))


def test_radix_bands_gating_and_scan4_precedence(monkeypatch):
    """PR #22: explicit SCAN4 wins over BANDS, and ineligible shapes stay unbanded."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    calls = []
    orig_k = flash._radix_topk_kernel
    orig_s4 = flash._radix_topk_scan4_kernel

    def wrap_k(banded=False):
        calls.append(("banded" if banded else "default"))
        return orig_k(banded)

    def wrap_s4():
        calls.append("scan4")
        return orig_s4()

    monkeypatch.setattr(flash, "_radix_topk_kernel", wrap_k)
    monkeypatch.setattr(flash, "_radix_topk_scan4_kernel", wrap_s4)

    monkeypatch.setenv("DEEPINFER_RADIX_BANDS", "1")
    monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "1")
    flash.radix_topk_sorted(mx.zeros((16, 16384), mx.bfloat16), mx.full((16,), 16384, mx.int32), 64)
    assert calls[-1] == "scan4"

    monkeypatch.setenv("DEEPINFER_RADIX_SCAN4", "0")
    flash.radix_topk_sorted(mx.zeros((15, 16384), mx.bfloat16), mx.full((15,), 16384, mx.int32), 64)
    assert calls[-1] == "default"
    flash.radix_topk_sorted(mx.zeros((16, 16383), mx.bfloat16), mx.full((16,), 16383, mx.int32), 64)
    assert calls[-1] == "default"
    flash.radix_topk_sorted(mx.zeros((16, 16384), mx.bfloat16), mx.full((16,), 16384, mx.int32), 513)
    assert calls[-1] == "default"
    flash.radix_topk_sorted(mx.zeros((16, 16384), mx.bfloat16), mx.full((16,), 16384, mx.int32), 512)
    assert calls[-1] == "banded"


def test_m6_mpp_crossover_and_dispatch_gates(monkeypatch):
    """PR #25: M6 MPP path is opt-in, strictly Apple M6, and respects crossover & fallback gates."""
    from deepinfer_mac.model import _m5_exact_tiles
    from deepinfer_mac.model import flash_indexer_mlx as flash

    assert not flash._m6_use_tiles(16, 262272)
    assert not flash._m6_use_tiles(32, 262272)
    assert not flash._m6_use_tiles(64, 131200)
    assert flash._m6_use_tiles(64, 196608)
    assert not flash._m6_use_tiles(128, 131071)
    assert flash._m6_use_tiles(128, 131072)
    assert flash._m6_use_tiles(256, 262272)

    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", "0")
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    device = {"device_name": "Apple M6", "max_recommended_working_set_size": 1 << 36}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(flash, "_mpp_dense_scores", lambda q, w, k: mx.zeros((q.shape[0], k.shape[0]), mx.bfloat16))
    monkeypatch.setattr(flash, "_dense_slc_scores", lambda q, w, k, **kw: mx.zeros((q.shape[0], k.shape[0]), mx.bfloat16))
    monkeypatch.setattr(flash, "radix_topk_sorted", lambda scores, *a, **kw: mx.zeros((scores.shape[0], 512), mx.int32))
    monkeypatch.setattr(_m5_exact_tiles, "run", lambda q, w, v, k, r, h: mx.zeros((q.shape[0], 512), mx.int32))

    def mode_for(rows, keys, *, env="1", dense_mode="auto", cand=False, pressure=False, topk=512, prescreen="0"):
        monkeypatch.setenv("DEEPINFER_M6_MPP", env)
        monkeypatch.setenv("DEEPINFER_DENSE_MODE", dense_mode)
        monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", prescreen)
        device["max_recommended_working_set_size"] = 0 if pressure else (1 << 36)
        q = mx.zeros((rows, 32, 128), mx.bfloat16)
        w = mx.zeros((rows, 32), mx.bfloat16)
        k = mx.zeros((keys, 128), mx.bfloat16)
        vis = mx.full((rows,), keys, mx.int32)
        prof = {}
        flash._dense_slab(q, w, vis, k, topk, cand, 0, 8, False, None, profile=prof)
        return prof.get("dense_mode", [])

    assert mode_for(256, 131072, env="0") == ["tiled"]
    assert mode_for(256, 131072) == ["m6_mpp_tiles"]
    assert mode_for(16, 196608) == ["m6_mpp_dense"]
    assert mode_for(256, 16384) == ["m6_mpp_dense"]
    assert mode_for(256, 16383) == ["tiled"]
    assert mode_for(256, 262273) == ["tiled"]
    assert mode_for(15, 131072) == ["tiled"]
    assert mode_for(256, 131072, cand=True) == ["tiled"]
    assert mode_for(256, 131072, topk=256) == ["tiled"]
    assert mode_for(256, 131072, dense_mode="block") == ["block"]
    assert mode_for(256, 131072, pressure=True) == ["block"]
    device["device_name"] = "Apple M4"
    assert mode_for(256, 131072) == ["tiled"]


def test_queued_dense_scores_parity_and_singleton_tail(monkeypatch):
    """PR #15: queued scorer folds singleton tails, bounds in-flight groups, and matches dense BF16 bits."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.setattr(flash, "SLC_KEY_TILE", 64)
    rng = np.random.default_rng(1501)
    q = mx.array(rng.standard_normal((65, 32, 128), dtype=np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((65, 32), dtype=np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((600, 128), dtype=np.float32)).astype(mx.bfloat16)
    mx.eval(q, w, k)

    ref = flash._dense_slc_scores(q, w, k, kt=8 * 64)
    groups = []
    orig_slc = flash._dense_slc_scores

    def rec(qg, wg, kg, kt=flash.SLC_KEY_TILE, **kw):
        groups.append(qg.shape[0])
        return orig_slc(qg, wg, kg, kt=kt, **kw)

    monkeypatch.setattr(flash, "_dense_slc_scores", rec)
    got = flash._queued_dense_scores(q, w, k)
    mx.eval(ref, got)
    assert groups == [32, 33]
    np.testing.assert_array_equal(np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16)))

    groups.clear()
    got33 = flash._queued_dense_scores(q[:33], w[:33], k)
    mx.eval(got33)
    assert groups == [33]


def test_queued_dense_dispatch_precedence(monkeypatch):
    """PR #15: DEEPINFER_INDEXER_QUEUE=1 is opt-in and yields to pressure, M5, prescreen, and candidates."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    device = {"device_name": "Apple M4", "max_recommended_working_set_size": 1 << 36}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(flash, "_queued_dense_scores", lambda q, w, k: mx.zeros((q.shape[0], k.shape[0]), mx.bfloat16))
    monkeypatch.setattr(flash, "_dense_slc_scores", lambda q, w, k, **kw: mx.zeros((q.shape[0], k.shape[0]), mx.bfloat16))
    monkeypatch.setattr(flash, "_dense_block_scores", lambda q, w, k, v: mx.zeros((q.shape[0], k.shape[0]), mx.bfloat16))
    monkeypatch.setattr(flash, "radix_topk_sorted", lambda scores, *a, **kw: mx.zeros((scores.shape[0], 512), mx.int32))

    def run(rows=64, keys=262144, *, qflag="1", dense_mode="auto", pressure=False,
            m5d="0", m5t="0", prescreen="0", cand=False, uses_cand=False):
        monkeypatch.setenv("DEEPINFER_INDEXER_QUEUE", qflag)
        monkeypatch.setenv("DEEPINFER_DENSE_MODE", dense_mode)
        monkeypatch.setenv("DEEPINFER_M5_DENSE", m5d)
        monkeypatch.setenv("DEEPINFER_M5_EXACT_TILES", m5t)
        monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", prescreen)
        device["max_recommended_working_set_size"] = 0 if pressure else (1 << 36)
        q = mx.zeros((rows, 32, 128), mx.bfloat16)
        w = mx.zeros((rows, 32), mx.bfloat16)
        k = mx.zeros((keys, 128), mx.bfloat16)
        vis = mx.full((rows,), keys, mx.int32)
        prof = {}
        flash._dense_slab(q, w, vis, k, 512, cand, 0, 8, uses_cand, None, profile=prof)
        return prof.get("dense_mode", [])

    assert run(qflag="0") == ["tiled"]
    assert run() == ["queued"]
    assert run(rows=33) == ["tiled"]
    assert run(rows=34, keys=131072) == ["tiled"]  # score_bytes < 1 GiB
    assert run(pressure=True) == ["block"]
    assert run(dense_mode="tiled") == ["tiled"]
    assert run(m5d="1") == ["tiled"]
    assert run(m5t="1") == ["tiled"]
    assert run(prescreen="1") == ["tiled", "block_prescreen_gather"]
    assert run(cand=True) == ["tiled"]
    assert run(uses_cand=True) == ["tiled"]


@pytest.mark.parametrize("keys, syncs", [(256, 0), (257, 1), (512, 1), (513, 2)])
def test_dense_tile_pairs_preserve_scores_and_leave_last_group_lazy(keys, syncs):
    """PR #24: eval_pairs retires even pairs before last tile with identical BF16 output."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    rng = np.random.default_rng(242)
    q = mx.array(rng.standard_normal((8, 32, 128), dtype=np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((8, 32), dtype=np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((keys, 128), dtype=np.float32)).astype(mx.bfloat16)
    profile = {"host_syncs": 3}
    expected = flash._dense_slc_scores(q, w, k, kt=128, profile=profile)
    assert profile["host_syncs"] == 3
    paired = flash._dense_slc_scores(q, w, k, kt=128, profile=profile, eval_pairs=True)
    assert profile["host_syncs"] == 3 + syncs
    assert mx.array_equal(paired, expected).item()


def test_m1_pro_pair_dispatch(monkeypatch):
    """PR #24: DEEPINFER_M1_PRO_PAIRS=1 is opt-in and strictly gated to Apple M1 Pro."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    monkeypatch.setenv("DEEPINFER_BLOCK_PRESCREEN", "0")
    monkeypatch.delenv("DEEPINFER_M1_PRO_PAIRS", raising=False)
    monkeypatch.delenv("DEEPINFER_INDEXER_QUEUE", raising=False)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    device = {"device_name": "Apple M1 Pro", "max_recommended_working_set_size": 1 << 36}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(flash, "_dense_slc_scores", lambda q, w, keys, *, profile, eval_pairs=False: eval_pairs)
    monkeypatch.setattr(flash, "radix_topk_sorted", lambda scores, *args, **kwargs: scores)
    q = mx.zeros((256, 32, 128), mx.bfloat16)
    w = mx.zeros((256, 32), mx.bfloat16)

    def paired(count=131072, candidates=False):
        keys = mx.zeros((count, 128), mx.bfloat16)
        result, _ = flash._dense_slab(q, w, None, keys, 512, False, 0, 8, candidates, None)
        return result

    assert not paired()
    monkeypatch.setenv("DEEPINFER_M1_PRO_PAIRS", "1")
    assert paired()
    assert not paired(131071)
    assert not paired(candidates=True)
    device["device_name"] = "Apple M1 Max"
    assert not paired()


@pytest.mark.parametrize("ties", [False, True])
def test_l20_block_first_exact_parity_and_forced_tail(monkeypatch, ties):
    """xieshubin2020 (Issue #12): exact dual output for ties, empty rows, partial & forced last_blk."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    rng = np.random.default_rng(1204)
    n = 32768
    vis = mx.array([0, 1, 7, 8, 9, 511, 512, 513, 16383, 16384, 16385, n - 9, n - 8, n - 7, n - 1, n], dtype=mx.int32)
    rows = len(vis)

    def bf(*shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q, w = bf(rows, 32, 128), bf(rows, 32)
    k = mx.ones((n, 128), mx.bfloat16) if ties else bf(n, 128)
    # Plant row 10 so its global last_blk (vis=16385 -> blk 2048) is strictly worse than blocks 0..2047.
    if not ties:
        q_np = np.array(q.astype(mx.float32))
        w_np = np.array(w.astype(mx.float32))
        k_np = np.array(k.astype(mx.float32))
        q_np[10] = 1.0
        w_np[10] = 1.0
        k_np[:2047 * 8] = 2.0
        k_np[2047 * 8:2048 * 8] = 1.0
        k_np[2048 * 8:16385] = -5.0  # negative dot -> ReLU=0, worst possible score
        q, w, k = [mx.array(x).astype(mx.bfloat16) for x in (q_np, w_np, k_np)]

    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "block")
    monkeypatch.setenv("DEEPINFER_L20_BLOCK_FIRST", "0")
    exp_tok, exp_blk = flash._dense_slab(q, w, vis, k, 512, True, 2048, 8, False, None)
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    monkeypatch.setenv("DEEPINFER_L20_BLOCK_FIRST", "1")
    prof = {}
    got_tok, got_blk = flash._dense_slab(q, w, vis, k, 512, True, 2048, 8, False, None, profile=prof)
    assert prof.get("dense_mode") == ["l20_block_first"]
    np.testing.assert_array_equal(np.asarray(got_tok), np.asarray(exp_tok))
    np.testing.assert_array_equal(np.asarray(got_blk), np.asarray(exp_blk))
    if ties:
        np.testing.assert_array_equal(np.asarray(got_tok[-1]), np.arange(512))
        np.testing.assert_array_equal(np.asarray(got_blk[-1]), np.r_[0:2047, n // 8 - 1])
    else:
        assert 2048 in set(np.asarray(got_blk[10]).tolist())

    # Generalized config: cand_topk_blocks == topk + 1 and non-multiple-of-4 rows (13 rows).
    got_t2, got_b2 = flash._l20_block_first(q[:13], w[:13], vis[:13], k, topk=64, cand_topk_blocks=65)
    scores13 = flash._dense_block_scores(q[:13], w[:13], k, vis[:13])
    np.testing.assert_array_equal(np.asarray(got_t2), np.asarray(flash.radix_topk_sorted(scores13, vis[:13], 64)))
    np.testing.assert_array_equal(np.asarray(got_b2), np.asarray(flash.select_candidate_block_ids(scores13, vis[:13], 65)))


def test_l20_block_first_dispatch_gates(monkeypatch):
    """xieshubin2020: chip-agnostic opt-in, requires cand_topk_blocks >= topk + 1 and block_size == 8."""
    from types import SimpleNamespace
    from deepinfer_mac.model import flash_indexer_mlx as flash

    device = {"device_name": "Apple M4", "max_recommended_working_set_size": 1 << 36}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    monkeypatch.setenv("DEEPINFER_L20_DUAL_CHUNKED", "0")
    monkeypatch.delenv("DEEPINFER_L20_BLOCK_FIRST", raising=False)
    monkeypatch.setattr(flash, "_dense_slc_scores", lambda *a, **kw: None)
    monkeypatch.setattr(flash, "_dense_block_scores", lambda *a: None)
    monkeypatch.setattr(flash, "select_candidate_block_ids", lambda *a: None)
    monkeypatch.setattr(flash, "radix_topk_sorted", lambda *a, **kw: None)
    monkeypatch.setattr(flash, "_l20_block_first", lambda *a, **kw: (True, True))

    q = SimpleNamespace(shape=(256, 32, 128), dtype=mx.bfloat16)
    w = SimpleNamespace(shape=(256, 32), dtype=mx.bfloat16)

    def enabled(n=131072, topk=512, blocks=2048, bsz=8, source=True, uses=False):
        keys = SimpleNamespace(shape=(n, 128), dtype=mx.bfloat16)
        return flash._dense_slab(q, w, None, keys, topk, source, blocks, bsz, uses, None)[0]

    assert not enabled()
    monkeypatch.setenv("DEEPINFER_L20_BLOCK_FIRST", "1")
    assert enabled()
    assert enabled(topk=512, blocks=513)
    assert not enabled(topk=512, blocks=512)  # violates cand_topk_blocks >= topk + 1
    assert not enabled(bsz=16)
    assert not enabled(n=131071)
    assert not enabled(source=False)
    assert not enabled(uses=True)
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "block")
    assert not enabled()
    monkeypatch.setenv("DEEPINFER_DENSE_MODE", "auto")
    device["max_recommended_working_set_size"] = 1
    assert not enabled()


def test_block_wide_reduce_scores_are_bit_identical():
    """DEEPINFER_BLOCK_WIDE_REDUCE=1: head terms rounded on all 32 lanes, and the block scorer returns the same bits."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    rng = np.random.default_rng(1226)
    rows = 5
    q = mx.array(rng.standard_normal((rows, 32, 128), dtype=np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((rows, 32), dtype=np.float32)).astype(mx.bfloat16)   # negative weights too
    for keys in (4096, 4096 + 3):   # a multiple of 8, and a tail block
        k_np = rng.standard_normal((keys, 128), dtype=np.float32) * 4
        k_np[100:140] = k_np[7]     # equal keys
        k_np[200] = 0
        k = mx.array(k_np).astype(mx.bfloat16)
        visible = mx.array([keys, keys - 1, 9, 0, keys // 2 + 5], mx.int32)
        blocks, groups, aligned = (keys + 7) // 8, ((keys + 7) // 8 + 31) // 32, keys % 8 == 0

        def dense(wide):
            return flash._score_blocks_kernel(dense=True, aligned=aligned, wide=wide)(
                inputs=[q, w, k, visible], grid=(groups * rows * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, blocks * 8)], output_dtypes=[mx.bfloat16])[0][:, :keys]

        assert mx.array_equal(dense(True).view(mx.uint16), dense(False).view(mx.uint16)).item()

        # Gathered candidate blocks, with missing (-1), repeated and out-of-range ids.
        ids = rng.integers(-1, blocks + 2, (rows, 70)).astype(np.int32)
        ids[:, 3] = ids[:, 4]
        cand = mx.array(ids)

        def gathered(wide):
            width = ((cand.shape[1] + 31) // 32) * 128
            return flash._score_blocks_kernel(aligned=aligned, wide=wide)(
                inputs=[q, w, k, cand, visible], grid=(width, rows, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, cand.shape[1] * 8)], output_dtypes=[mx.bfloat16])[0]

        assert mx.array_equal(gathered(True).view(mx.uint16), gathered(False).view(mx.uint16)).item()


def test_block_wide_reduce_dispatch(monkeypatch):
    """The opt-in reaches the three users of the block scorer, and nothing changes without it."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    monkeypatch.delenv("DEEPINFER_M4_PRO_GATHER", raising=False)
    monkeypatch.delenv("DEEPINFER_M5_DENSE", raising=False)
    built = []
    real = flash._score_blocks_kernel
    monkeypatch.setattr(flash, "_score_blocks_kernel", lambda **kw: built.append(kw) or real(**kw))
    rng = np.random.default_rng(7)
    keys = 32768
    q = mx.array(rng.standard_normal((2, 32, 128), dtype=np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((2, 32), dtype=np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((keys, 128), dtype=np.float32)).astype(mx.bfloat16)
    visible = mx.array([keys, keys - 5], mx.int32)
    cand = mx.array(rng.integers(0, keys // 8, (2, 64)).astype(np.int32))

    def run():
        built.clear()
        out = [flash._dense_block_scores(q, w, k, visible),          # pressure fallback, DEEPINFER_DENSE_MODE=block
               flash._gathered_scores(q, w, k, cand, visible),       # candidate blocks
               flash._dense_slc_scores(q[:1], w[:1], k)]             # one query over a long context
        mx.eval(out)
        return [kw.get("wide", False) for kw in built], [o.view(mx.uint16) for o in out]

    monkeypatch.delenv("DEEPINFER_BLOCK_WIDE_REDUCE", raising=False)
    wide_off, ref = run()
    assert wide_off == [False, False, False]
    monkeypatch.setenv("DEEPINFER_BLOCK_WIDE_REDUCE", "0")
    assert run()[0] == [False, False, False]
    monkeypatch.setenv("DEEPINFER_BLOCK_WIDE_REDUCE", "1")
    wide_on, got = run()
    assert wide_on == [True, True, True]
    assert all(mx.array_equal(a, b).item() for a, b in zip(got, ref))


def test_simd_unroll_is_bit_identical_and_off_by_default(monkeypatch):
    """DEEPINFER_SIMD_UNROLL=1: the two kernels that loop over 16 SIMD-group accumulators return the same bits."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal is required for these kernels")
    rng = np.random.default_rng(1226)
    rows, n = 16, 32768

    def bf(*shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q, w, k = bf(rows, 32, 128), bf(rows, 32), bf(n, 128)
    vis = mx.array([0, 1, 7, 8, 9, 511, 512, 513, 16383, 16384, 16385, n - 9, n - 8, n - 7, n - 1, n], dtype=mx.int32)
    ids = np.empty((rows, 2048), dtype=np.int32)
    for row in ids:
        row[:] = np.sort(rng.choice(n // 8, 2048, replace=False))
    ids[4, 3:] = -1
    cand = mx.array(ids)
    built = {"l20": [], "four": []}
    real_l20, real_four = flash._l20_block_scores_kernel, flash._gather_four_blocks_kernel
    monkeypatch.setattr(flash, "_l20_block_scores_kernel", lambda unroll=False: built["l20"].append(unroll) or real_l20(unroll))
    monkeypatch.setattr(flash, "_gather_four_blocks_kernel",
                        lambda partial=False, unroll=False: built["four"].append(unroll) or real_four(partial, unroll))
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4 Pro"})   # PR #27's kernel on any chip
    monkeypatch.setenv("DEEPINFER_M4_PRO_GATHER", "1")

    def run():
        for calls in built.values():
            calls.clear()
        tokens, blocks = flash._l20_block_first(q, w, vis, k)
        scores = flash._gathered_scores(q, w, k, cand, vis)
        mx.eval(tokens, blocks, scores)
        return dict(built), (tokens, blocks, scores.view(mx.uint16))

    monkeypatch.delenv("DEEPINFER_SIMD_UNROLL", raising=False)
    off, ref = run()
    assert off == {"l20": [False], "four": [False, False]}   # block-first scores its candidates with the same kernel
    monkeypatch.setenv("DEEPINFER_SIMD_UNROLL", "0")
    assert run()[0] == off
    monkeypatch.setenv("DEEPINFER_SIMD_UNROLL", "1")
    on, got = run()
    assert on == {"l20": [True], "four": [True, True]}
    assert all(mx.array_equal(a, b).item() for a, b in zip(got, ref))
    # Without the option the kernels are built from the source as it was: the marker expands to nothing.
    assert flash._UNROLL4[0] == "#define UNROLL4\n" and "unroll(full)" in flash._UNROLL4[1]


@pytest.mark.parametrize("tail", range(1, 8))
def test_four_block_tail_dispatch_composes_with_unroll_and_wide_reduce(monkeypatch, tail):
    """A final block of 1-7 keys through `_gathered_scores`, under every setting of the two options.

    The four-block scorer takes #44's partial kernel with or without the unroll pragma and never the 32-lane
    reduction; the general scorer takes the 32-lane reduction and never the pragma. Each of the eight settings
    returns the score bits and the ordered Top-512 of the default path with no option set.
    """
    from deepinfer_mac.model import flash_indexer_mlx as flash

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal is required for these kernels")
    rng = np.random.default_rng(1228 + tail)
    rows, n = 8, 24576 + tail
    last = (n - 1) // 8

    def bf(*shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(mx.bfloat16)

    q, w, keys = bf(rows, 32, 128), bf(rows, 32), bf(n, 128)
    w[-1] = 0  # every visible score of the last row ties
    blocks = np.broadcast_to(np.arange(2048, dtype=np.int32), (rows, 2048)).copy()
    blocks[1:, -1] = last  # the partial block closes a group of four ...
    blocks[0, tail % 4] = last  # ... or sits in any of its four slots, followed by padding
    blocks[0, tail % 4 + 1:] = -1
    visible = np.full(rows, n, dtype=np.int32)
    visible[1:] -= np.arange(rows - 1)  # some rows also hide part of the tail
    args = q, w, keys, mx.array(blocks), mx.array(visible)
    names = ("DEEPINFER_M4_GATHER", "DEEPINFER_SIMD_UNROLL", "DEEPINFER_BLOCK_WIDE_REDUCE")
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "Apple M4"})
    for name in names:
        monkeypatch.delenv(name, raising=False)
    scores, top = flash._gathered_scores(*args), flash.score_candidate_blocks_topk(*args, 512)
    mx.eval(scores, top)
    ref_scores, ref_top = np.array(scores.view(mx.uint16)), np.array(top)
    assert (ref_scores[:, -8:][:, :tail] != 0xFF80).any() and (ref_scores[1:, -8:][:, tail:] == 0xFF80).all()

    built = []
    four, general = flash._gather_four_blocks_kernel, flash._score_blocks_kernel
    monkeypatch.setattr(flash, "_gather_four_blocks_kernel",
                        lambda partial=False, unroll=False: built.append(("four", partial, unroll)) or four(partial, unroll))
    monkeypatch.setattr(flash, "_score_blocks_kernel",
                        lambda dense=False, aligned=False, wide=False: built.append(("general", aligned, wide)) or general(dense, aligned, wide))
    for gather in (False, True):
        for unroll in (False, True):
            for wide in (False, True):
                for name, on in zip(names, (gather, unroll, wide)):
                    monkeypatch.setenv(name, "1" if on else "0")
                built.clear()
                scores, top = flash._gathered_scores(*args), flash.score_candidate_blocks_topk(*args, 512)
                mx.eval(scores, top)
                assert set(built) == {("four", True, unroll) if gather else ("general", False, wide)}
                np.testing.assert_array_equal(np.array(scores.view(mx.uint16)), ref_scores)
                np.testing.assert_array_equal(np.array(top), ref_top)


def test_block_wide_reduce_recompute_is_bit_identical(monkeypatch):
    """DEEPINFER_BLOCK_WIDE_REDUCE=1 in PR #20's `recompute`: its two kernels round on all 32 lanes and return the same bits."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    rng = np.random.default_rng(1227)
    rows = 6
    q = mx.array(rng.standard_normal((rows, 32, 128), dtype=np.float32)).astype(mx.bfloat16)
    w = mx.array(rng.standard_normal((rows, 32), dtype=np.float32)).astype(mx.bfloat16)   # negative weights too
    for keys in (17024, 17003):   # more than 16,896: a multiple of 32, and a tail tile
        k_np = rng.standard_normal((keys, 128), dtype=np.float32) * 4
        k_np[600:640] = k_np[100:140]       # equal keys in other blocks
        k_np[10000:10040] = k_np[100:140]
        k = mx.array(k_np).astype(mx.bfloat16)
        visible = mx.array([keys, keys - 5, 513, 512, 31, 0], mx.int32)
        nb, aligned = (keys + 31) // 32, keys % 8 == 0

        def maxima(wide):
            return flash._score_max32_blocks_kernel(aligned=aligned, wide=wide)(
                inputs=[q, w, k, visible], grid=((nb + 31) // 32 * rows * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, nb)], output_dtypes=[mx.bfloat16])[0]

        ref = maxima(False)
        assert mx.array_equal(maxima(True).view(mx.uint16), ref.view(mx.uint16)).item()
        ids = flash.radix_topk_sorted(ref, mx.full((rows,), nb, mx.int32), 512)

        def refined(wide):
            return flash._refine_prescreen_32_kernel(aligned=aligned, wide=wide)(
                inputs=[q, w, k, visible, ids], grid=(528 * 128, rows, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, 16896)], output_dtypes=[mx.bfloat16])[0]

        assert mx.array_equal(refined(True).view(mx.uint16), refined(False).view(mx.uint16)).item()

        # The whole path: the option reaches both kernels, and the Top-512 is the dense one either way.
        built = []
        real_max, real_refine = flash._score_max32_blocks_kernel, flash._refine_prescreen_32_kernel
        monkeypatch.setattr(flash, "_score_max32_blocks_kernel", lambda **kw: built.append(kw.get("wide", False)) or real_max(**kw))
        monkeypatch.setattr(flash, "_refine_prescreen_32_kernel", lambda **kw: built.append(kw.get("wide", False)) or real_refine(**kw))
        dense = flash.radix_topk_sorted(flash._dense_slc_scores(q, w, k), visible, 512, pad_to=512)
        monkeypatch.delenv("DEEPINFER_BLOCK_WIDE_REDUCE", raising=False)
        off = flash.block_prescreen_recompute_topk(q, w, visible, k, 512)
        monkeypatch.setenv("DEEPINFER_BLOCK_WIDE_REDUCE", "1")
        on = flash.block_prescreen_recompute_topk(q, w, visible, k, 512)
        assert built == [False, False, True, True]
        assert mx.array_equal(off, dense).item() and mx.array_equal(on, dense).item()
        monkeypatch.setattr(flash, "_score_max32_blocks_kernel", real_max)
        monkeypatch.setattr(flash, "_refine_prescreen_32_kernel", real_refine)


def test_m4_pro_max8_ties_visible_tail_and_padding():
    """Keep earlier ties, preserve the prefix and include the final partial tile."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    rows, n = 16, flash.SLC_KEY_TILE + 21
    rng = np.random.default_rng(41)
    q = mx.array(rng.standard_normal((rows, 32, 128)), mx.bfloat16)
    w = mx.array(rng.standard_normal((rows, 32)), mx.bfloat16)
    keys = mx.array(rng.standard_normal((n, 128)), mx.bfloat16)
    vis = mx.array([0, 1, 7, 8, 31, 511, 512, 513, 543, 544, 4096, n - 22, n - 21, n - 20, n - 1, n])
    for length in (n - 21, n):
        k = keys[:length]
        v = mx.minimum(vis, length)
        scores = flash._dense_slc_scores(q, w, k)
        expected = radix_topk_sorted(scores, v, 512)
        got = flash._m4_pro_max8_topk(q, w, v, k)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))

    # One winner in each of 960 tied blocks and a strictly better final key.
    # The last admissible tie changes as the partial tail becomes visible.
    matrix = np.zeros((n, 128), np.float32)
    matrix[512:8192:8, 0] = 1
    matrix[-1, 0] = 2
    q = mx.ones((rows, 32, 128), mx.bfloat16)
    w = mx.ones((rows, 32), mx.bfloat16)
    got = np.asarray(flash._m4_pro_max8_topk(q, w, vis, mx.array(matrix, mx.bfloat16)))
    np.testing.assert_array_equal(got[-2], np.arange(512, 512 + 512 * 8, 8))
    np.testing.assert_array_equal(got[-1], np.r_[np.arange(512, 512 + 511 * 8, 8), n - 1])
    np.testing.assert_array_equal(got[0], -np.ones(512))
    np.testing.assert_array_equal(got[5], np.r_[np.arange(511), -1])
    np.testing.assert_array_equal(got[6], np.arange(512))


def test_m4_pro_max8_small_tile_cancellation():
    """PR #29 review. The gathered scorer and the fused screen can agree on the wrong last ID."""
    from deepinfer_mac.model import flash_indexer_mlx as flash

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal required")
    rows, n = 16, 131073
    query = np.zeros((rows, 32, 128), np.float32)
    weight = np.zeros((rows, 32), np.float32)
    keys = np.zeros((n, 128), np.float32)
    query[:, 0, :] = weight[:, 0] = 1
    keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    keys[-1, [0, 64, 65]] = [1, -1, 2**-26]
    q, w, k = (mx.array(x, mx.bfloat16) for x in (query, weight, keys))
    v = mx.full((rows,), n, mx.int32)
    expected = radix_topk_sorted(flash._dense_slc_scores(q, w, k), v, 512)
    got = flash._m4_pro_max8_topk(q, w, v, k)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


def test_m4_pro_max8_dispatch(monkeypatch):
    from types import SimpleNamespace
    from deepinfer_mac.model import flash_indexer_mlx as flash

    device = {"device_name": "Apple M4 Pro", "max_recommended_working_set_size": 1 << 36}
    monkeypatch.setattr(mx, "device_info", lambda: device)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    for key in ("M4_PRO_MAX8", "DENSE_MODE", "BLOCK_PRESCREEN", "INDEXER_QUEUE", "L20_BLOCK_FIRST"):
        monkeypatch.delenv("DEEPINFER_" + key, raising=False)
    monkeypatch.setattr(flash, "_m4_pro_max8_topk", lambda *args: True)
    monkeypatch.setattr(flash, "_dense_slc_scores", lambda *args, **kw: None)
    monkeypatch.setattr(flash, "_dense_block_scores", lambda *args: None)
    monkeypatch.setattr(flash, "_queued_dense_scores", lambda *args: None)
    monkeypatch.setattr(flash, "radix_topk_sorted", lambda *args, **kw: None)
    monkeypatch.setattr(flash, "select_candidate_block_ids", lambda *args: None)
    monkeypatch.setattr(flash, "block_prescreen_recompute_topk", lambda *args: None)

    def routed(rows=256, n=131072, topk=512, source=False, uses=False, dtype=mx.bfloat16):
        q = SimpleNamespace(shape=(rows, 32, 128), dtype=dtype)
        w = SimpleNamespace(shape=(rows, 32), dtype=dtype)
        keys = SimpleNamespace(shape=(n, 128), dtype=dtype)
        return flash._dense_slab(q, w, None, keys, topk, source, 2048, 8, uses, None)[0]

    assert not routed()
    monkeypatch.setenv("DEEPINFER_M4_PRO_MAX8", "1")
    assert routed() and routed(rows=16, n=196693) and routed(n=262272)
    assert not routed(n=131071) and not routed(n=262273) and not routed(rows=64)
    assert not routed(topk=256) and not routed(source=True) and not routed(uses=True)
    assert not routed(dtype=mx.float32)
    for key, value in (("DENSE_MODE", "tiled"), ("INDEXER_QUEUE", "1"), ("BLOCK_PRESCREEN", "recompute")):
        monkeypatch.setenv("DEEPINFER_" + key, value)
        assert not routed()
        monkeypatch.delenv("DEEPINFER_" + key)
    device["max_recommended_working_set_size"] = 1
    assert not routed()
    device["device_name"] = "Apple M4 Max"
    assert not routed(rows=16)


@pytest.mark.parametrize("which", ["q", "k", "qk"])
def test_m4_pro_max8_offset_views(which, monkeypatch):
    """A row-contiguous view may start two bytes into a vector."""
    from deepinfer_mac.model import flash_indexer_mlx as ix

    if not mx.metal.is_available() or mx.default_device() != mx.gpu or mx.device_info()["device_name"] != "Apple M4 Pro":
        pytest.skip("M4 Pro GPU required")

    def address(x):
        return np.asarray(x.view(mx.uint16)).ctypes.data

    def offset(x):
        buf = mx.concatenate([mx.zeros((1,), x.dtype), x.reshape(-1)])
        mx.eval(buf)
        view = buf[1:].reshape(x.shape)
        assert address(view) % 16 == 2
        return view

    gather = ix._gathered_scores

    def checked_gather(q, w, k, blocks, vis):
        assert address(q) % 16 == address(k) % 16 == 0
        return gather(q, w, k, blocks, vis)

    monkeypatch.setattr(ix, "_gathered_scores", checked_gather)
    rows, n = 16, 131073
    rng = np.random.default_rng(29)
    q, w, k = (mx.array(rng.integers(-3, 4, shape, dtype=np.int8), mx.bfloat16)
               for shape in [(rows, 32, 128), (rows, 32), (n, 128)])
    vis = mx.arange(n - rows + 1, n + 1, dtype=mx.int32)
    expected = radix_topk_sorted(ix._dense_slc_scores(q, w, k), vis, 512)
    mx.eval(expected)
    got = ix._m4_pro_max8_topk(offset(q) if "q" in which else q, w, vis, offset(k) if "k" in which else k)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.parametrize("rows", [16, 256])
@pytest.mark.parametrize("slot", [131071, 131072])
def test_m4_pro_max8_fp4_cutoff(rows, slot):
    """#61 cancellation at the last full block and the one-key remainder."""
    from deepinfer_mac.model import flash_indexer_mlx as ix

    if not mx.metal.is_available() or mx.default_device() != mx.gpu or mx.device_info()["device_name"] != "Apple M4 Pro":
        pytest.skip("M4 Pro GPU required")
    n = 131073
    q = mx.zeros((rows, 32, 128), mx.bfloat16)
    w = mx.zeros((rows, 32), mx.bfloat16)
    keys = mx.zeros((n, 128), mx.bfloat16)
    q[:, :, 0] = q[:, :, 32] = q[:, :, 64] = 1
    w[:, 0] = 1
    keys[:, 96] = 1
    keys[:511, 0] = 1
    keys[511, 0] = 2**-27
    keys[slot, 0], keys[slot, 32], keys[slot, 64] = 1, -1, 2**-26
    q4, k4 = fp4_act_quant(q), fp4_act_quant(keys)
    for x, y in ((q, q4), (keys, k4)):
        assert mx.array_equal(x.view(mx.uint16), y.view(mx.uint16)).item()
    vis = mx.full((rows,), n, mx.int32)
    scores = ix._dense_slc_scores(q4, w, k4, eval_pairs=True)
    expected = radix_topk_sorted(scores, vis, 512)
    mx.eval(expected)
    got = ix._m4_pro_max8_topk(q4, w, vis, k4)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
