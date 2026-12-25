"""Acceptance tests for Paged-Q8 KV cache and register-grouped Metal GQA (Gate G1.1)."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.paged_attention import PAGE, PageCursor, PagedQ8Wave, PagedWave, QuantizedPrefixKV, dequantize_q8
from deepinfer_mac.qwen_quantized_kv import quantize_pair
from deepinfer_mac.qwen_server import create_qwen_app
from scripts.qwen_slab_engine import SeqKV


def rand(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


@pytest.mark.parametrize("dim,heads,groups", [(32, 8, 2), (64, 8, 2), (128, 32, 4), (128, 40, 8)])
def test_paged_q8_scattered_pages_and_memory_savings(dim, heads, groups):
    mx.random.seed(404)
    rows = 3
    pos = np.array([63, 64, 1027], dtype=np.int32)
    width = 18
    ids = np.random.default_rng(11).permutation(rows * width).reshape(rows, width)
    table = mx.array(ids, mx.int32)

    q = rand(rows, heads, 1, dim)
    k, v = rand(rows, groups, 1, dim), rand(rows, groups, 1, dim)
    raw_k = rand(rows * width * PAGE, groups, dim)
    raw_v = rand(rows * width * PAGE, groups, dim)

    # Quantize pool into [total_tokens, groups, words]
    qk_pool, qv_pool = quantize_pair(
        raw_k.transpose(1, 0, 2)[None],
        raw_v.transpose(1, 0, 2)[None],
    )
    keys_q8 = mx.contiguous(qk_pool[0].transpose(1, 0, 2))
    vals_q8 = mx.contiguous(qv_pool[0].transpose(1, 0, 2))

    # Exact 43.75% memory reduction (9/16 ratio)
    assert keys_q8.nbytes * 16 == raw_k.nbytes * 9

    out = PageCursor(pos, table).attend(q, k, v, keys_q8, vals_q8)
    mx.eval(out)

    for row, n in enumerate(pos):
        def unpack_row(qpool):
            gathered = qpool.reshape(-1, PAGE, groups, qpool.shape[-1])[table[row]].reshape(-1, groups, qpool.shape[-1])[: n + 1]
            deq = dequantize_q8(gathered.transpose(1, 0, 2)[None], dim)
            return deq.astype(mx.float32)

        ref = mx.fast.scaled_dot_product_attention(
            q[row : row + 1].astype(mx.float32),
            unpack_row(keys_q8),
            unpack_row(vals_q8),
            scale=dim**-0.5,
        )
        diff = np.max(np.abs(np.asarray(out[row].astype(mx.float32)) - np.asarray(ref[0])))
        assert diff < 0.02, f"row={row} max diff={diff}"


@pytest.mark.parametrize("dim,heads,seed_tail", [(32, 8, 0), (128, 32, 0), (128, 32, 13)])
def test_paged_q8_borrowed_prefix_and_reclaim(dim, heads, seed_tail):
    mx.random.seed(909)
    kv_heads, n = 4, 8196
    m = SimpleNamespace(lo=0, hi=2, a=SimpleNamespace(n_kv_heads=kv_heads, head_dim=dim))
    base = SeqKV(
        n,
        {i: rand(1, kv_heads, n, dim) for i in range(2)},
        {i: rand(1, kv_heads, n, dim) for i in range(2)},
    )
    bf16_prefix_bytes = sum(x.nbytes for pool in (base.k, base.v) for x in pool.values())
    prefix = base
    if seed_tail:
        n += seed_tail
        prefix = SeqKV(
            n,
            {i: rand(1, kv_heads, seed_tail, dim) for i in range(2)},
            {i: rand(1, kv_heads, seed_tail, dim) for i in range(2)},
            base=base,
        )
    states = []
    for row in range(2):
        length = row + 3
        kv = SeqKV(
            n + length,
            {i: rand(1, kv_heads, length, dim) for i in range(2)},
            {i: rand(1, kv_heads, length, dim) for i in range(2)},
            base=prefix,
        )
        states.append(SimpleNamespace(position=n + length, prompt_tokens=[17] * n + [row] * length, kv=kv))

    # Build a full-copied Q8 reference wave BEFORE reclaiming base
    copied = PagedQ8Wave(m)
    copied.bind([
        SimpleNamespace(
            position=st.position,
            prompt_tokens=[17] * n + [row] * (st.position - n),
            kv=st.kv.span(0, st.position),
        )
        for row, st in enumerate(states)
    ])

    wave = PagedQ8Wave(m, reclaim_borrowed_prefix=True)
    wave.bind(states)
    assert isinstance(wave.prefix, QuantizedPrefixKV)
    assert wave.borrowed == 128
    # BF16 base dicts were reclaimed layer-by-layer and replaced with 43.75% smaller Q8 prefix
    assert len(base.k) == 0 and len(base.v) == 0
    assert wave.prefix_bytes * 16 == bf16_prefix_bytes * 9

    q = rand(2, heads, 1, dim)
    k, v = rand(2, kv_heads, 1, dim), rand(2, kv_heads, 1, dim)
    o = wave.pos.attend(q, k, v, wave.k_cache[0], wave.v_cache[0], prefix=wave.prefix.q8_layer(0))
    ref_copied = copied.pos.attend(q, k, v, copied.k_cache[0], copied.v_cache[0])
    assert mx.array_equal(o, ref_copied).item()

    # Verify QuantizedPrefixKV.layer(0) on-demand BF16 dequantization works for subsequent suffix forks
    dk, dv = wave.prefix.layer(0)
    assert dk.shape == (1, kv_heads, base.length, dim) and dk.dtype == mx.bfloat16
    assert dv.shape == (1, kv_heads, base.length, dim) and dv.dtype == mx.bfloat16


def test_paged_q8_growth_and_refill_lifecycle():
    model = SimpleNamespace(lo=0, hi=2, a=SimpleNamespace(n_kv_heads=4, head_dim=128))
    bf16_wave = PagedWave(model, kv_bits=16)
    q8_wave = PagedQ8Wave(model)

    def make_pair():
        res = []
        for _ in range(2):
            kv = SeqKV(127, {i: rand(1, 4, 127, 128) for i in range(2)}, {i: rand(1, 4, 127, 128) for i in range(2)})
            res.append(SimpleNamespace(position=127, prompt_tokens=[5] * 127, kv=kv))
        return res

    s16 = make_pair()
    s8 = [SimpleNamespace(position=127, prompt_tokens=[5] * 127, kv=s.kv) for s in s16]
    bf16_wave.bind(s16)
    q8_wave.bind(s8)
    assert q8_wave.shared == 1 and q8_wave.capacity == 4
    assert q8_wave.arena_bytes * 16 == bf16_wave.arena_bytes * 9

    for s in s8:
        s.kv = None
    q8_wave.advance()
    _ = q8_wave.pos
    assert q8_wave.capacity == 8


def test_paged_q8_shared_document_and_http_service(tmp_path):
    import asyncio
    import httpx
    from tokenizers import Tokenizer, models, pre_tokenizers
    from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint
    from experiments.qwen_shared_document_ab import run as run_shared_doc

    root = tmp_path / "slab"
    convert_checkpoint(_make_synthetic_qwen_checkpoint(tmp_path, is_moe=True), root)
    vocab = {str(i): i for i in range(255)}
    vocab["unk"] = 255
    tok = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(root / "tokenizer.json"))

    res_p16 = run_shared_doc(root, "paged", rows=24, mlx_width=4, prefill_chunk=32,
                             task="continuation", requests=4, decode_tokens=70, cache_gb=0.01)
    res_pq8 = run_shared_doc(root, "paged_q8", rows=24, mlx_width=4, prefill_chunk=32,
                             task="continuation", requests=4, decode_tokens=70, cache_gb=0.01)
    assert res_pq8["generated_tokens"] == 4 * 70
    assert res_pq8["shared_pages"] == res_p16["shared_pages"] > 0
    assert any(g["before"] > 0 for g in res_pq8["page_growth"])

    app = create_qwen_app(root, 0.01, paged=True, kv_bits=8)

    async def serve_once():
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            prompts = ["10 20 30 40 " * 20 + str(i) for i in range(4)]
            replies = await asyncio.gather(*(
                client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": p}], "max_tokens": 5})
                for p in prompts
            ))
            for r in replies:
                r.raise_for_status()
            stats = (await client.get("/stats")).json()
            assert stats["kv_bits"] == 8 and stats["paged"] is True
            assert stats["peak_shared_pages"] > 0

    asyncio.run(serve_once())


@pytest.mark.parametrize("dim,repeats,simds,borrowed,positions", [
    (128, 8, 4, 0, [0, 1, 3, 4, 6, 7, 8, 15, 62, 63, 64, 65, 134, 255]),
    (128, 8, 8, 0, [3, 7, 8, 9, 15, 16, 17, 63, 64, 255, 256, 1027]),
    (128, 8, 4, 2, [128, 129, 133, 191, 192, 8192]),
    (128, 4, 8, 1, [64, 70, 137, 192, 1094]),
    (128, 2, 4, 0, [0, 257, 323]),
    (128, 5, 4, 1, [68, 127, 511]),
    (64, 8, 4, 0, [0, 70, 263]),
])
def test_paired_q8_reads(monkeypatch, dim, repeats, simds, borrowed, positions):
    """Check raw partials and LSE as well as the rounded final output."""
    from deepinfer_mac import paged_attention as pa

    mx.random.seed(809)
    rows, kv = len(positions), 2
    private = max(positions) // PAGE + 1 - borrowed
    ids = np.random.default_rng(809).permutation(rows * private).reshape(rows, private)
    prefix = None
    if borrowed:
        shared = np.tile(-2 - np.arange(borrowed)[::-1], (rows, 1))
        ids = np.concatenate([shared, ids], axis=1)
        # The true stride includes the unused suffix of this head.
        prefix = quantize_pair(*(rand(1, kv, borrowed * PAGE + 11, dim) for _ in range(2)))
    table = mx.array(ids, mx.int32)
    q = rand(rows, repeats * kv, 1, dim)
    k, v = (rand(rows, kv, 1, dim) for _ in range(2))
    pool = quantize_pair(*(rand(1, kv, rows * private * PAGE, dim) for _ in range(2)))
    pool = [mx.contiguous(x[0].transpose(1, 0, 2)) for x in pool]
    calls = []

    def observe(factory):
        def get(use_prefix):
            def run(**kwargs):
                result = factory(use_prefix)(**kwargs)
                calls.append((factory.__name__, *result))
                return result
            return run
        return get

    for name in ("_paged_q8_attention", "_paired_q8_attention"):
        monkeypatch.setattr(pa, name, observe(getattr(pa, name)))

    def decode():
        cursor = PageCursor(positions, table, simds_override=simds)
        out = cursor.attend(q, k, v, mx.array(pool[0]), mx.array(pool[1]), prefix)
        mx.eval(out)
        return out

    monkeypatch.delenv("DEEPINFER_Q8_PAIR_READS", raising=False)
    expected = decode()
    monkeypatch.setenv("DEEPINFER_Q8_PAIR_READS", "1")
    actual = decode()
    assert [c[0] for c in calls] == [
        "_paged_q8_attention", "_paired_q8_attention" if dim == 128 else "_paged_q8_attention",
    ]
    for ref, got in zip((*calls[0][1:], expected), (*calls[1][1:], actual)):
        assert ref.shape == got.shape and ref.dtype == got.dtype
        bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
        assert mx.array_equal(ref.view(bits), got.view(bits)).item()

