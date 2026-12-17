"""GQA parity, shared full pages, private tails, reuse and arena growth."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac.paged_attention import PAGE, PageCursor, PagedWave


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
        kv = SimpleNamespace(length=n, k={i: rand(1, 2, n, 32) for i in range(2)},
                             v={i: rand(1, 2, n, 32) for i in range(2)})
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
    kv = SimpleNamespace(length=n, k={0: x}, v={0: -x})
    a = SimpleNamespace(position=n, prompt_tokens=[3] * n, kv=kv)
    b = SimpleNamespace(position=n, prompt_tokens=[3] * (5 * PAGE) + [7] * (PAGE + 9), kv=kv)
    wave.bind([a, b])
    assert wave.shared == 5 and len(wave.prefix_tags) == 7
    assert a.blocks[:5] == b.blocks[:5] and a.blocks[5:] != b.blocks[5:]
    a.kv = None
    wave.bind([a])
    assert len(wave.prefix_tags) == 6
