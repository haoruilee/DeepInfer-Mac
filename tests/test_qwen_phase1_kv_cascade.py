"""Focused correctness tests for Qwen Phase 1: #02 incremental Q8 pages, #06 direct-read prefill, #08 Cascade Attention."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.paged_attention import (
    PAGE,
    PageCursor,
    PagedQ8PrefixKV,
    PagedQ8Wave,
    PagedWave,
    Q8PageLedger,
    dequantize_q8,
    find_cascade_groups,
    logaddexp_merge_lse,
)
from deepinfer_mac.qwen_pages import PromptPages
from deepinfer_mac.qwen_quantized_kv import direct_read_q8_prefill, quantize_pair
from scripts import qwen_slab_engine as qwen


def _rand(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


# ---------------------------------------------------------------------------
# #02: Incremental 64-token Q8 pages, COW tail, visible-length commit, zero leak
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim,hkv", [(32, 2), (64, 2), (128, 4)])
def test_02_random_chunk_splits_match_oneshot_byte_for_byte(dim, hkv):
    mx.random.seed(202)
    chunks = [1, 13, 63, 64, 65, 17, 100, 3, 256, 37]
    total = sum(chunks)
    full_k = _rand(1, hkv, total, dim)
    full_v = _rand(1, hkv, total, dim)
    ref_k, ref_v = quantize_pair(full_k, full_v)
    mx.eval(ref_k, ref_v)

    ledger = Q8PageLedger(record_trace=True)
    kv = PagedQ8PrefixKV(dim, ledger=ledger)
    pos = 0
    for c in chunks:
        kv.append_bf16_layer(0, full_k[:, :, pos:pos + c], full_v[:, :, pos:pos + c])
        pos += c
        kv.commit(pos)

    got_k, got_v = kv.q8_layer(0)
    mx.eval(got_k, got_v)
    assert got_k.dtype == mx.uint32 and got_v.dtype == mx.uint32
    assert mx.array_equal(got_k, ref_k).item()
    assert mx.array_equal(got_v, ref_v).item()

    expected_bytes = int(ref_k.nbytes + ref_v.nbytes)
    assert ledger.written_bytes == expected_bytes
    assert ledger.cow_bytes == 0
    assert ledger.written_bytes <= 1.2 * expected_bytes

    kv.release()
    assert ledger.live_pages == 0
    assert ledger.live_bytes == 0


def test_02_cow_shared_tail_prefix_view_and_zero_leak():
    mx.random.seed(203)
    dim, hkv = 128, 2
    ledger = Q8PageLedger()
    root = PagedQ8PrefixKV(dim, ledger=ledger)
    k0, v0 = _rand(1, hkv, 100, dim), _rand(1, hkv, 100, dim)
    ref_k0, ref_v0 = quantize_pair(k0, v0)
    root.append_bf16_layer(0, k0, v0)
    root.append_bf16_layer(1, k0, v0)
    root.commit(100)
    base_pages = ledger.live_pages
    assert base_pages == 4  # 2 layers * 2 pages (64 + 36)

    # Fork sharing both full page 0 and partial tail page 1.
    child = root.fork()
    k1, v1 = _rand(1, hkv, 20, dim), _rand(1, hkv, 20, dim)
    child.append_bf16_layer(0, k1, v1)
    child.append_bf16_layer(1, k1, v1)
    # Before commit, visible length is still 100.
    assert child.length == 100
    child.commit(120)
    assert root.length == 100 and child.length == 120
    assert ledger.cow_bytes > 0

    rk0, rv0 = root.q8_layer(0)
    assert mx.array_equal(rk0, ref_k0).item() and mx.array_equal(rv0, ref_v0).item()

    # Prefix view ending inside the partial page + COW append.
    mid = root.prefix(80)
    k2, v2 = _rand(1, hkv, 15, dim), _rand(1, hkv, 15, dim)
    mid.append_bf16_layer(0, k2, v2)
    mid.append_bf16_layer(1, k2, v2)
    mid.commit(95)
    assert root.length == 100 and mid.length == 95
    mk0, _ = mid.q8_layer(0)
    ref_k2, _ = quantize_pair(k2, v2)
    assert mx.array_equal(mk0[:, :, :80], ref_k0[:, :, :80]).item()
    assert mx.array_equal(mk0[:, :, 80:95], ref_k2).item()

    # Cancelled request leaves zero leaked pages.
    child.cancel()
    mid.release()
    assert ledger.live_pages == base_pages
    root.release()
    root.release()  # idempotent
    assert ledger.live_pages == 0
    assert ledger.live_bytes == 0


def test_02_prompt_pages_roundtrip_paged_q8():
    mx.random.seed(204)
    dim, hkv = 64, 2
    kv = PagedQ8PrefixKV(dim)
    k, v = _rand(1, hkv, 130, dim), _rand(1, hkv, 130, dim)
    kv.append_bf16_layer(0, k, v)
    kv.commit(130)
    pp = PromptPages(page_size=64, budget=16 << 20)
    tokens = list(range(130))
    pp.store("sys", tokens, kv, first=7)
    found = pp.lookup("sys", tokens)
    assert len(found) == 2
    restored = pp.restore(found)
    rk, rv = restored.q8_layer(0)
    ok, ov = kv.q8_layer(0)
    assert mx.array_equal(rk, ok[:, :, :128]).item()
    assert mx.array_equal(rv, ov[:, :, :128]).item()
    kv.release()


# ---------------------------------------------------------------------------
# #06: Direct-read Q8 paged causal prefill with online LSE
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dim,heads,hkv,q_tile", [
    (32, 8, 2, 8),
    (64, 8, 2, 16),
    (128, 32, 4, 8),
    (128, 32, 4, 16),
    (128, 32, 4, 32),
])
@pytest.mark.parametrize("hist_len,lq", [(0, 17), (1, 1), (63, 9), (65, 33), (200, 64)])
def test_06_direct_read_q8_prefill_matches_dequant_reference(dim, heads, hkv, q_tile, hist_len, lq):
    mx.random.seed(606)
    q = _rand(1, heads, lq, dim)
    k_cur = _rand(1, hkv, lq, dim)
    v_cur = _rand(1, hkv, lq, dim)
    slabs = []
    deq_ks, deq_vs = [], []
    if hist_len > 0:
        # Split history into multiple slabs plus an empty slab to verify skipping.
        mid = max(1, hist_len // 2)
        for seg_len in (mid, 0, hist_len - mid):
            if seg_len == 0:
                slabs.append((mx.zeros((1, hkv, 0, dim // 32 * 9), mx.uint32),
                              mx.zeros((1, hkv, 0, dim // 32 * 9), mx.uint32)))
                continue
            hk, hv = _rand(1, hkv, seg_len, dim), _rand(1, hkv, seg_len, dim)
            pk, pv = quantize_pair(hk, hv)
            slabs.append((pk, pv))
            deq_ks.append(dequantize_q8(pk, dim))
            deq_vs.append(dequantize_q8(pv, dim))

    out = direct_read_q8_prefill(q, k_cur, v_cur, slabs, q_tile=q_tile)
    mx.eval(out)
    # Also verify explicit scalar_metal kernel path matches on small/medium shapes.
    if dim == 128 and q_tile == 8 and hist_len == 65:
        out_sc = direct_read_q8_prefill(q, k_cur, v_cur, slabs, q_tile=q_tile, backend="scalar_metal")
        mx.eval(out_sc)
        diff_sc = float(np.max(np.abs(np.asarray(out_sc.astype(mx.float32)) - np.asarray(out.astype(mx.float32)))))
        assert diff_sc < 0.025, f"scalar_metal vs fused_deq_sdpa diff={diff_sc}"

    all_k = mx.concatenate([*deq_ks, k_cur], axis=2) if deq_ks else k_cur
    all_v = mx.concatenate([*deq_vs, v_cur], axis=2) if deq_vs else v_cur
    # Build causal mask matching (hist_len + i) >= j.
    if hist_len == 0:
        mask = "causal" if lq > 1 else None
    else:
        qi = mx.arange(lq)[:, None] + hist_len
        kj = mx.arange(hist_len + lq)[None, :]
        mask = qi >= kj
    if hist_len == 0:
        ref = mx.fast.scaled_dot_product_attention(q, k_cur, v_cur, scale=dim**-0.5, mask=mask)
    else:
        ref = mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32), all_k.astype(mx.float32), all_v.astype(mx.float32),
            scale=dim**-0.5, mask=mask,
        )
    diff = float(np.max(np.abs(np.asarray(out.astype(mx.float32)) - np.asarray(ref.astype(mx.float32)))))
    limit = 0.01 if hist_len == 0 else 0.025
    assert diff < limit, f"dim={dim} hist={hist_len} lq={lq} q_tile={q_tile} diff={diff}"


def test_06_extend_resident_paged_write_and_direct_read_parity(tmp_path):
    from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    model = qwen.QwenSlabModel(root, cache_gb=0.1, cold_start=False)
    try:
        slots = model.resident_slot_table()
        prefix = [5, 17, 24, 9] * 40  # 160 tokens (crosses 64-token page boundaries)
        suffix = [68, 41, 22, 44, 31, 12, 7]

        ledger_w = Q8PageLedger()
        _, kv_w = qwen._extend_resident(model, slots, prefix[:70], q8_mode="paged_write", q8_ledger=ledger_w)
        hw, kv_w = qwen._extend_resident(model, slots, prefix[70:] + suffix, kv_w, q8_mode="paged_write")

        ledger_d = Q8PageLedger()
        _, kv_d = qwen._extend_resident(model, slots, prefix[:70], q8_mode="direct_read", q8_ledger=ledger_d)
        hd, kv_d = qwen._extend_resident(model, slots, prefix[70:] + suffix, kv_d, q8_mode="direct_read")

        mx.eval(hw, hd)
        rel_diff = float(
            np.max(np.abs(np.asarray(hw.astype(mx.float32)) - np.asarray(hd.astype(mx.float32))))
            / max(1.0, float(np.max(np.abs(np.asarray(hw.astype(mx.float32))))))
        )
        assert rel_diff < 0.025, f"paged_write vs direct_read hidden rel_diff={rel_diff}"

        # Per-layer greedy next token matches and Q8 packed KV pages match byte-for-byte
        # on the unquantized first chunk (tokens [:70]) where inputs are identical.
        for i in model.layers:
            wk, wv = kv_w.q8_layer(i)
            dk, dv = kv_d.q8_layer(i)
            assert mx.array_equal(wk[:, :, :70], dk[:, :, :70]).item()
            assert mx.array_equal(wv[:, :, :70], dv[:, :, :70]).item()

        # Greedy next token matches.
        lw = model.head(mx.fast.rms_norm(hw[-1:], model.norm, model.a.rms_norm_eps))
        ld = model.head(mx.fast.rms_norm(hd[-1:], model.norm, model.a.rms_norm_eps))
        assert mx.argmax(lw, axis=-1).item() == mx.argmax(ld, axis=-1).item()

        # Releasing returns both ledgers to zero live pages.
        kv_w.release()
        kv_d.release()
        assert ledger_w.live_pages == 0 and ledger_d.live_pages == 0
    finally:
        model.close()


def test_02_exception_mid_append_leaves_zero_leaked_pages():
    ledger = Q8PageLedger()
    kv = PagedQ8PrefixKV(64, ledger=ledger)
    k0, v0 = _rand(1, 2, 70, 64), _rand(1, 2, 70, 64)
    kv.append_bf16_layer(0, k0, v0)
    kv.append_bf16_layer(1, k0, v0)
    kv.commit(70)
    base_pages = ledger.live_pages
    assert base_pages == 4

    # Simulate a failing forked append that mutates layer 0 then raises before commit.
    forked = kv.fork()
    try:
        forked.append_bf16_layer(0, _rand(1, 2, 20, 64), _rand(1, 2, 20, 64))
        raise RuntimeError("simulated mid-layer failure")
    except RuntimeError:
        forked.cancel()

    assert kv.length == 70
    assert ledger.live_pages == base_pages
    kv.release()
    assert ledger.live_pages == 0
    assert ledger.live_bytes == 0


# ---------------------------------------------------------------------------
# #08: Shared-prefix Cascade Attention (Q2/Q4 threadgroups + LSE merge)
# ---------------------------------------------------------------------------

def test_08_logaddexp_merge_handles_empty_segments():
    op = mx.array([[[[1.0, 2.0]]]], mx.float32)
    ot = mx.array([[[[3.0, 4.0]]]], mx.float32)
    inf_l = mx.array([[-float("inf")]], mx.float32)
    lp = mx.array([[0.5]], mx.float32)
    lt = mx.array([[1.2]], mx.float32)

    # Empty tail -> returns prefix
    r1 = logaddexp_merge_lse(op, lp, ot, inf_l, mx.float32)
    assert mx.array_equal(r1, op).item()
    # Empty prefix -> returns tail
    r2 = logaddexp_merge_lse(op, inf_l, ot, lt, mx.float32)
    assert mx.array_equal(r2, ot).item()
    # Both empty -> zeros (no NaN)
    r3 = logaddexp_merge_lse(op, inf_l, ot, inf_l, mx.float32)
    assert mx.array_equal(r3, mx.zeros_like(op)).item()
    # Both finite -> exact softmax blend
    r4 = logaddexp_merge_lse(op, lp, ot, lt, mx.float32)
    L = np.logaddexp(0.5, 1.2)
    expected = np.exp(0.5 - L) * np.array([1.0, 2.0]) + np.exp(1.2 - L) * np.array([3.0, 4.0])
    np.testing.assert_allclose(np.asarray(r4).reshape(-1), expected, rtol=1e-5, atol=1e-5)


def test_08_find_cascade_groups_boundaries():
    # Rows 0,1,2 share 5 complete pages; row 0 has empty tail (pos=319 -> 320 tokens);
    # row 3 is pure private; row 1,2 have partial tails.
    blocks = [
        [10, 11, 12, 13, 14],
        [10, 11, 12, 13, 14, 20],
        [10, 11, 12, 13, 14, 21, 22],
        [30, 31, 32, 33, 34, 35],
    ]
    pos = np.array([5 * PAGE - 1, 5 * PAGE + 3, 6 * PAGE + 10, 5 * PAGE + 20], dtype=np.int32)
    groups = find_cascade_groups(blocks, pos, min_shared_pages=4)
    assert len(groups) == 1
    g = groups[0]
    assert g["rows"] == [0, 1, 2]
    assert g["shared_pages"] == [10, 11, 12, 13, 14]
    assert g["has_tail"] == [False, True, True]
    assert g["has_borrowed"] is False


def test_08_group_scores_are_stable_and_ignore_incomplete_pages():
    # A and B score 8 via different row counts. C scores 9 and must come first.
    a, b, c = list(range(8)), [-2, -3, -4, -5], list(range(20, 29))
    blocks = [a, b, c, b + [40], a + [41], b + [42], c + [43], a[:4]]
    # The last row lacks a fourth complete page, even though its physical IDs match.
    lengths = [8 * PAGE, 4 * PAGE, 9 * PAGE, 5 * PAGE, 8 * PAGE + 1,
               4 * PAGE + 2, 10 * PAGE, 4 * PAGE - 1]
    groups = find_cascade_groups(blocks, np.array(lengths) - 1)
    assert groups == [
        dict(rows=[2, 6], shared_pages=c, shared_len=9, has_tail=[False, True], has_borrowed=False),
        dict(rows=[0, 4], shared_pages=a, shared_len=8, has_tail=[False, True], has_borrowed=False),
        dict(rows=[1, 3, 5], shared_pages=b, shared_len=4, has_tail=[False, True, True], has_borrowed=True),
    ]


@pytest.mark.parametrize("split", [4, 5, 131, 132, 133, 259, 260, 261])
def test_08_late_member_shortens_shared_run(split):
    base = list(range(300))
    third = base.copy()
    third[split] = -99
    groups = find_cascade_groups([base, base.copy(), third], np.full(3, 300 * PAGE - 1))
    assert groups == [dict(rows=[0, 1, 2], shared_pages=base[:split], shared_len=split,
                           has_tail=[True] * 3, has_borrowed=False)]


@pytest.mark.parametrize("kv_bits", [8, 16])
@pytest.mark.parametrize("dim,heads,hkv", [(32, 8, 2), (64, 8, 2), (128, 32, 4)])
@pytest.mark.parametrize("n_rows", [2, 4, 5])
def test_08_cascade_matches_single_row_pa_with_empty_and_mixed_tails(kv_bits, dim, heads, hkv, n_rows):
    mx.random.seed(808)
    model = SimpleNamespace(lo=0, hi=1, a=SimpleNamespace(n_kv_heads=hkv, head_dim=dim))
    shared_len = 6 * PAGE  # 6 full shared pages
    tail_lens = [0, 5, 64, 17, 1][:n_rows]
    base_toks = [42] * shared_len
    base_k, base_v = _rand(1, hkv, shared_len, dim), _rand(1, hkv, shared_len, dim)
    base_kv = qwen.SeqKV(shared_len, {0: base_k}, {0: base_v})

    states_ref, states_cas = [], []
    for r, tlen in enumerate(tail_lens):
        if tlen == 0:
            kv = base_kv
            ptoks = base_toks.copy()
            pos = shared_len - 1
        else:
            tk, tv = _rand(1, hkv, tlen, dim), _rand(1, hkv, tlen, dim)
            kv = qwen.SeqKV(shared_len + tlen, {0: tk}, {0: tv}, base=base_kv)
            ptoks = base_toks + [r + 1] * tlen
            pos = shared_len + tlen
        states_ref.append(SimpleNamespace(position=pos, prompt_tokens=ptoks, kv=kv))
        states_cas.append(SimpleNamespace(position=pos, prompt_tokens=ptoks, kv=kv))

    # For empty-tail row, put an extra token slot in state so bind allocates at least one page.
    for st in states_ref + states_cas:
        if st.position == shared_len - 1:
            st.position = shared_len

    ref_wave = PagedWave(model, kv_bits=kv_bits, cascade=False)
    cas_wave = PagedWave(model, kv_bits=kv_bits, cascade=True, min_cascade_pages=4)
    ref_wave.bind(states_ref)
    cas_wave.bind(states_cas)
    assert cas_wave.pos.cascade_groups, "expected cascade group for shared prefix"

    q = _rand(n_rows, heads, 1, dim)
    k = _rand(n_rows, hkv, 1, dim)
    v = _rand(n_rows, hkv, 1, dim)
    o_ref = ref_wave.pos.attend(q, k, v, ref_wave.k_cache[0], ref_wave.v_cache[0])
    o_cas = cas_wave.pos.attend(q, k, v, cas_wave.k_cache[0], cas_wave.v_cache[0])
    mx.eval(o_ref, o_cas)
    diff = float(np.max(np.abs(np.asarray(o_cas.astype(mx.float32)) - np.asarray(o_ref.astype(mx.float32)))))
    limit = 0.025 if kv_bits == 8 else 0.01
    assert diff < limit, f"kv_bits={kv_bits} dim={dim} n_rows={n_rows} max_diff={diff}"


@pytest.mark.parametrize("kv_bits", [8, 16])
def test_08_cascade_borrowed_negative_prefix_pages(kv_bits):
    mx.random.seed(818)
    dim, heads, hkv = 128, 32, 4
    n = 8192 + 12  # triggers borrowed negative prefix pages (>= 8192)
    m = SimpleNamespace(lo=0, hi=1, a=SimpleNamespace(n_kv_heads=hkv, head_dim=dim))
    base = qwen.SeqKV(8192, {0: _rand(1, hkv, 8192, dim)}, {0: _rand(1, hkv, 8192, dim)})
    pref = qwen.SeqKV(n, {0: _rand(1, hkv, 12, dim)}, {0: _rand(1, hkv, 12, dim)}, base=base)
    states_ref, states_cas = [], []
    for r in range(4):
        kv = qwen.SeqKV(n + r + 1, {0: _rand(1, hkv, r + 1, dim)}, {0: _rand(1, hkv, r + 1, dim)}, base=pref)
        states_ref.append(SimpleNamespace(position=n + r + 1, prompt_tokens=[9] * n + [r] * (r + 1), kv=kv))
        states_cas.append(SimpleNamespace(position=n + r + 1, prompt_tokens=[9] * n + [r] * (r + 1), kv=kv))

    ref_wave = PagedWave(m, kv_bits=kv_bits, cascade=False)
    cas_wave = PagedWave(m, kv_bits=kv_bits, cascade=True, min_cascade_pages=4)
    ref_wave.bind(states_ref)
    cas_wave.bind(states_cas)
    assert cas_wave.borrowed == 128
    assert cas_wave.pos.cascade_groups[0]["has_borrowed"] is True

    q = _rand(4, heads, 1, dim)
    k, v = _rand(4, hkv, 1, dim), _rand(4, hkv, 1, dim)
    pref_in = cas_wave.prefix.q8_layer(0) if kv_bits == 8 else cas_wave.prefix.layer(0)
    o_ref = ref_wave.pos.attend(q, k, v, ref_wave.k_cache[0], ref_wave.v_cache[0], prefix=pref_in)
    o_cas = cas_wave.pos.attend(q, k, v, cas_wave.k_cache[0], cas_wave.v_cache[0], prefix=pref_in)
    mx.eval(o_ref, o_cas)
    diff = float(np.max(np.abs(np.asarray(o_cas.astype(mx.float32)) - np.asarray(o_ref.astype(mx.float32)))))
    limit = 0.025 if kv_bits == 8 else 0.01
    assert diff < limit, f"borrowed kv_bits={kv_bits} max_diff={diff}"
