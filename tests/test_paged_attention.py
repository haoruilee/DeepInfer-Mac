"""GQA parity, shared full pages, private tails, reuse and arena growth."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.paged_attention import PAGE, PageCursor, PagedWave
from scripts.qwen_slab_engine import SeqKV


def rand(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


@pytest.mark.parametrize("dim", [32, 64, 128])
def test_scattered_pages_match_attention(dim):
    mx.random.seed(102)
    rows, heads, groups = 4, 8, 2
    pos = np.array([63, 64, 257, 1025])
    width = 17
    ids = np.random.default_rng(3).permutation(rows * width).reshape(rows, width)
    table = mx.array(ids, mx.int32)
    q = rand(rows, heads, 1, dim)
    k, v = rand(rows, groups, 1, dim), rand(rows, groups, 1, dim)
    keys, values = (rand(rows*width*PAGE, groups, dim) for _ in range(2))
    cursor = PageCursor(pos, table)
    out = cursor.attend(q, k, v, keys, values)
    for row, n in enumerate(pos):
        def unpack(pool, token):
            data = pool.reshape(-1, PAGE, groups, dim)[table[row]].reshape(-1, groups, dim)
            assert mx.array_equal(data[n], token[row, :, 0]).item()
            return data[:n+1].transpose(1, 0, 2)[None].astype(mx.float32)

        ref = mx.fast.scaled_dot_product_attention(q[row:row+1].astype(mx.float32),
                                                   unpack(keys, k), unpack(values, v), scale=dim**-0.5)
        np.testing.assert_allclose(np.asarray(out[row].astype(mx.float32)),
                                   np.asarray(ref[0]), rtol=0.005, atol=1e-5)


def test_growth_refill_and_lookahead_rollback():
    model = SimpleNamespace(lo=0, hi=2, a=SimpleNamespace(n_kv_heads=2, head_dim=32))
    wave = PagedWave(model)

    def state(key, n):
        kv = SeqKV(n, {i: rand(1, 2, n, 32) for i in range(2)},
                   {i: rand(1, 2, n, 32) for i in range(2)})
        return SimpleNamespace(position=n, prompt_tokens=[key] * n, kv=kv, remaining=1000000)

    a, b = state(1, 127), state(1, 127)
    wave.bind([a, b])
    assert wave.shared == 1 and wave.capacity == 4
    assert a.blocks[0] == b.blocks[0] and a.blocks[1] != b.blocks[1]
    a.kv = b.kv = None
    wave.advance()
    assert wave.pos.writes.tolist() == [192, 256]
    assert wave.capacity == 8
    # Drop a; rewind b by one speculative token and refill the freed pages.
    old = b.blocks.copy()
    c = state(2, 64)
    wave.bind([b, c])
    assert b.blocks == old and c.blocks[0] == a.blocks[1]
    assert wave.pos.writes.tolist()[0] == b.blocks[1] * PAGE + 63
    for i in range(2):
        got = wave.k_cache[i][c.blocks[0]*PAGE:(c.blocks[0]+1)*PAGE]
        assert mx.array_equal(got, c.kv.k[i][0].transpose(1, 0, 2)).item()


def test_grouped_long_pages_match_attention():
    mx.random.seed(105)
    rows, groups, heads, dim = 2, 2, 16, 128
    pos = np.array([127, 8192])
    width = 129
    table = mx.array(np.random.default_rng(8).permutation(rows * width).reshape(rows, width), mx.int32)
    q = rand(rows, heads, 1, dim)
    k, v = rand(rows, groups, 1, dim), rand(rows, groups, 1, dim)
    keys, values = (rand(rows * width * PAGE, groups, dim) for _ in range(2))
    out = PageCursor(pos, table).attend(q, k, v, keys, values)
    for row, n in enumerate(pos):
        def unpack(pool):
            data = pool.reshape(-1, PAGE, groups, dim)[table[row]].reshape(-1, groups, dim)
            return data[:n+1].transpose(1, 0, 2)[None].astype(mx.float32)

        ref = mx.fast.scaled_dot_product_attention(q[row:row+1].astype(mx.float32),
                                                   unpack(keys), unpack(values), scale=dim**-0.5)
        np.testing.assert_allclose(np.asarray(out[row].astype(mx.float32)),
                                   np.asarray(ref[0]), rtol=0.005, atol=1e-5)


def test_page_sharing_does_not_depend_on_prefix_cache_budget():
    model = SimpleNamespace(lo=0, hi=1, a=SimpleNamespace(n_kv_heads=1, head_dim=32))
    wave = PagedWave(model)
    n = 6 * PAGE + 9
    x = rand(1, 1, n, 32)
    kv = SeqKV(n, {0: x}, {0: -x})
    a = SimpleNamespace(position=n, prompt_tokens=[3] * n, kv=kv)
    b = SimpleNamespace(position=n, prompt_tokens=[3] * (5 * PAGE) + [7] * (PAGE + 9), kv=kv)
    wave.bind([a, b])
    assert wave.shared == 5 and len(wave.prefix_tags) == 7
    assert a.blocks[:5] == b.blocks[:5] and a.blocks[5:] != b.blocks[5:]
    a.kv = None
    wave.bind([a])
    assert len(wave.prefix_tags) == 6


def test_paged_upload_crosses_the_retained_prefix_boundary():
    model = SimpleNamespace(lo=0, hi=1, a=SimpleNamespace(n_kv_heads=1, head_dim=32))
    n = 2 * PAGE + 4
    x = rand(1, 1, n, 32)
    cached = x[:, :, :PAGE + 3]
    suffix = x[:, :, PAGE + 3:]
    base = SeqKV(PAGE + 3, {0: cached}, {0: -cached})
    split = SeqKV(n, {0: suffix}, {0: -suffix}, base=base)
    assert split.prefix(base.length) is base
    assert mx.array_equal(split.prefix(n - 1).layer(0)[0], x[:, :, :n-1]).item()
    assert mx.array_equal(split.span(PAGE, 2 * PAGE).k[0], x[:, :, PAGE:2 * PAGE]).item()

    wave = PagedWave(model)
    state = SimpleNamespace(kv=split, position=n, prompt_tokens=list(range(n)))
    wave.bind([state])
    storage = wave.k_cache[0].reshape(-1, PAGE, 1, 32)[mx.array(state.blocks)]
    assert mx.array_equal(storage.reshape(-1, 32)[:n], x.reshape(n, 32)).item()


@pytest.mark.parametrize("n", [4*PAGE - 1, 4*PAGE, 4*PAGE + 1])
@pytest.mark.parametrize("bits", [16, 8])
def test_bind_initial_upload_keeps_zero_tail(n, bits):
    from deepinfer_mac.qwen_quantized_kv import quantize_pair

    mx.random.seed(510)
    model = SimpleNamespace(lo=0, hi=2, a=SimpleNamespace(n_kv_heads=2, head_dim=32))
    wave = PagedWave(model, kv_bits=bits)
    k, v = ({i: rand(1, n, 2, 32).transpose(0, 2, 1, 3) for i in wave.layers} for _ in range(2))
    row = SimpleNamespace(kv=SeqKV(n, k, v), position=n, prompt_tokens=list(range(n)))
    wave.bind([row])
    # Even at an exact page boundary, reserve a zeroed slot for the next token.
    assert wave.capacity == n // PAGE + 1
    for i in wave.layers:
        expected = (k[i], v[i]) if bits == 16 else quantize_pair(k[i], v[i])
        for pool, want in zip((wave.k_cache, wave.v_cache), expected, strict=True):
            assert pool[i].shape == (wave.capacity * PAGE, *wave.shape)
            assert pool[i].dtype == wave.dtype
            assert mx.array_equal(pool[i][:n], want[0].transpose(1, 0, 2)).item()
            assert mx.all(pool[i][n:] == 0).item()


@pytest.mark.parametrize("blocked", [0, 1])
@pytest.mark.parametrize("kind", ["bf16", "quantize", "packed", "paged"])
def test_bind_upload_preserves_live_page_and_partial_tail(kind, blocked):
    from deepinfer_mac.paged_attention import PagedQ8PrefixKV, QuantizedPrefixKV
    from deepinfer_mac.qwen_quantized_kv import quantize_pair

    mx.random.seed(243)
    model = SimpleNamespace(lo=0, hi=1, a=SimpleNamespace(n_kv_heads=2, head_dim=32))
    wave = PagedWave(model, kv_bits=16 if kind == "bf16" else 8)

    def state(kv, token):
        return SimpleNamespace(kv=kv, position=kv.length, prompt_tokens=[token] * kv.length)

    # Keep either the first or second block live. The next upload must use
    # an offset span in the former case and step around a hole in the latter.
    small = rand(1, 2, 17, 32)
    rows = [state(SeqKV(17, {0: small}, {0: -small}), i) for i in range(2)]
    wave.bind(rows)
    live = rows[blocked]
    live.kv = None
    saved = [pool[0][blocked*PAGE:(blocked+1)*PAGE] for pool in (wave.k_cache, wave.v_cache)]
    mx.eval(*saved)

    n, cut = 2*PAGE + 7, PAGE + 3
    k, v = (rand(1, n, 2, 32).transpose(0, 2, 1, 3) for _ in range(2))
    head = SeqKV(cut, {0: k[:, :, :cut]}, {0: v[:, :, :cut]})
    kv = SeqKV(n, {0: k[:, :, cut:]}, {0: v[:, :, cut:]}, base=head)
    expected = (k, v) if kind == "bf16" else quantize_pair(k, v)
    if kind == "packed":
        base = QuantizedPrefixKV.from_seq_kv(head, [0], 32)
        tail_k, tail_v = quantize_pair(kv.k[0], kv.v[0])
        kv = QuantizedPrefixKV(n, {0: tail_k}, {0: tail_v}, 32, base=base)
    elif kind == "paged":
        kv = PagedQ8PrefixKV(32)
        kv.append_q8_layer(0, *expected)
        kv.commit(n)

    added = state(kv, 9)
    wave.bind([live, added])
    assert added.blocks == ([0, 2, 3] if blocked else [1, 2, 3])
    for pool, before, want in zip((wave.k_cache, wave.v_cache), saved, expected, strict=True):
        data = pool[0]
        assert mx.array_equal(data[blocked*PAGE:(blocked+1)*PAGE], before).item()
        pages = data.reshape(-1, PAGE, *data.shape[1:])[mx.array(added.blocks)]
        got = pages.reshape(-1, *data.shape[1:])[:n]
        assert mx.array_equal(got, want[0].transpose(1, 0, 2)).item()


@pytest.mark.parametrize("dim,heads,seed_tail", [(32, 4, 0), (128, 16, 0), (128, 16, 11)])
def test_paged_attention_borrows_full_prefix_pages(dim, heads, seed_tail):
    kv_heads, n = 2, 8195
    m = SimpleNamespace(lo=0, hi=1, a=SimpleNamespace(n_kv_heads=kv_heads, head_dim=dim))
    base = SeqKV(n, {0: rand(1, kv_heads, n, dim)}, {0: rand(1, kv_heads, n, dim)})
    prefix = base
    if seed_tail:
        n += seed_tail
        prefix = SeqKV(n, {0: rand(1, kv_heads, seed_tail, dim)},
                       {0: rand(1, kv_heads, seed_tail, dim)}, base=base)
    states = []
    for row in range(2):
        length = row + 2
        kv = SeqKV(n + length, {0: rand(1, kv_heads, length, dim)},
                   {0: rand(1, kv_heads, length, dim)}, base=prefix)
        states.append(SimpleNamespace(position=n + length, prompt_tokens=[42]*n + [row]*length, kv=kv))
    wave = PagedWave(m)
    wave.bind(states)
    assert wave.prefix is base and wave.borrowed == 128
    assert wave.capacity == 4 and len(wave.free) == 2
    assert states[0].blocks[:-1] == states[1].blocks[:-1]
    assert states[0].blocks[0] == -2 and states[0].blocks[-1] != states[1].blocks[-1]
    q = rand(2, heads, 1, dim)
    k, v = rand(2, kv_heads, 1, dim), rand(2, kv_heads, 1, dim)
    o = wave.pos.attend(q, k, v, wave.k_cache[0], wave.v_cache[0], prefix=base.layer(0))
    copied = PagedWave(m)
    copied.bind([SimpleNamespace(position=st.position, prompt_tokens=[42]*n + [row]*(st.position-n),
                                 kv=st.kv.span(0, st.position)) for row, st in enumerate(states)])
    ref_copied = copied.pos.attend(q, k, v, copied.k_cache[0], copied.v_cache[0])
    assert mx.array_equal(o, ref_copied).item()
    for row, st in enumerate(states):
        pk, pv = st.kv.layer(0)
        ref = mx.fast.scaled_dot_product_attention(
            q[row:row+1].astype(mx.float32), mx.concatenate([pk, k[row:row+1]], axis=2).astype(mx.float32),
            mx.concatenate([pv, v[row:row+1]], axis=2).astype(mx.float32), scale=dim**-0.5)
        np.testing.assert_allclose(np.asarray(o[row].astype(mx.float32)), np.asarray(ref[0]),
                                   rtol=0.005, atol=1e-5)

    states[0].kv = None
    wave.bind(states[:1])
    assert wave.prefix is base
    fresh = SeqKV(9, {0: rand(1, kv_heads, 9, dim)}, {0: rand(1, kv_heads, 9, dim)})
    wave.bind([SimpleNamespace(position=9, prompt_tokens=[1]*9, kv=fresh)])
    assert wave.prefix is None


@pytest.mark.parametrize("positions,borrowed,expected", [
    ([4096, 4127, 4159, 4160], 0, True),
    ([4096, 4099, 4159, 4160], 64, True),
    ([4095, 4096, 4159, 4160], 0, False),
    ([4096] * 3, 0, False),
])
def test_direct_grouped_reads(monkeypatch, positions, borrowed, expected):
    """PR #19: opt-in DEEPINFER_DIRECT_GQA=1 direct 8:1 BF16 reads match staged bit-for-bit."""
    from deepinfer_mac import paged_attention as pa

    mx.random.seed(408)
    rows, kv, dim = len(positions), 2, 128
    width = max(positions) // PAGE + 1 - borrowed
    ids = np.random.default_rng(41).permutation(rows * width).reshape(rows, width)
    prefix = None
    if borrowed:
        shared = np.tile(-2 - np.arange(borrowed), (rows, 1))
        ids = np.concatenate([shared, ids], axis=1)
        prefix = tuple(rand(1, kv, borrowed * PAGE + 3, dim) for _ in range(2))
    table = mx.array(ids, mx.int32)
    q = rand(rows, 8 * kv, 1, dim)
    k, v = (rand(rows, kv, 1, dim) for _ in range(2))
    pool = [rand(rows * width * PAGE, kv, dim) for _ in range(2)]
    calls = []
    orig_direct = pa._grouped_attention_direct_8to1

    def record(borrowed=False, direct=False):
        calls.append(direct)
        return orig_direct(borrowed, direct)

    monkeypatch.setattr(pa, "_grouped_attention_direct_8to1", record)
    monkeypatch.setenv("DEEPINFER_DIRECT_GQA", "1")
    cur = PageCursor(np.array(positions, np.int32), table)
    out_direct = cur.attend(q, k, v, mx.array(pool[0]), mx.array(pool[1]), prefix)
    assert calls == ([True] if expected else [])

    # Compare bit-for-bit against the staged 8:1 reference kernel when eligible.
    if expected:
        p0, p1 = mx.array(pool[0]), mx.array(pool[1])
        p0[cur.writes] = k.squeeze(2).astype(mx.bfloat16)
        p1[cur.writes] = v.squeeze(2).astype(mx.bfloat16)
        inputs = [q, p0, p1, table, cur.offsets]
        if prefix is not None:
            inputs.extend(prefix)
        out_dtype = mx.float32 if cur.parts > 1 else q.dtype
        tmpl = [
            ("HEADS", 8 * kv), ("KV_HEADS", kv), ("DIM", dim),
            ("PAGE_SIZE", PAGE), ("PARTS", cur.parts), ("OUT", out_dtype),
            ("GROUP", 8), ("TILE", 32),
        ]
        o_st, lse_st = orig_direct(prefix is not None, False)(
            inputs=inputs, template=tmpl,
            grid=(256 * cur.parts, kv, rows), threadgroup=(256, 1, 1),
            output_shapes=[(rows, 8 * kv, cur.parts, dim), (rows, 8 * kv, cur.parts)],
            output_dtypes=[out_dtype, mx.float32],
        )
        out_staged = o_st if cur.parts == 1 else pa._merge_parts()(
            inputs=[o_st, lse_st], template=[("PARTS", cur.parts), ("DIM", dim), ("OUT", q.dtype)],
            grid=(dim, rows * 8 * kv, 1), threadgroup=(dim, 1, 1),
            output_shapes=[q.shape], output_dtypes=[q.dtype],
        )[0]
        assert mx.array_equal(out_direct.view(mx.uint16), out_staged.view(mx.uint16)).item()
