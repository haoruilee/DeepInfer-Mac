"""Compare Cascade's actual per-part scores, log normalizers and merged output."""

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac import paged_attention as pa


FLAG = "DEEPINFER_CASCADE_BF16_2X2"


def _bytes(values):
    bits = mx.uint16 if values.dtype == mx.bfloat16 else mx.uint32
    return np.asarray(values.view(bits)).copy()


def _observe(monkeypatch, q, k, v, pages, positions, prefix, setting):
    """Spy on actual launch geometry and partials, without replacing the computation."""
    calls = []
    name = "_cascade_shared_q8_kernel" if k.dtype == mx.uint32 else "_cascade_shared_bf16_kernel"
    kernel = getattr(pa, name)

    def tracked(borrowed):
        def dispatch(**kwargs):
            shapes = dict(kwargs["template"])
            partial, lse = kernel(borrowed)(**kwargs)
            calls.append((shapes, partial, lse))
            return partial, lse

        return dispatch

    with monkeypatch.context() as patch:
        if setting is None:
            patch.delenv(FLAG, raising=False)
        else:
            patch.setenv(FLAG, setting)
        patch.setattr(pa, name, tracked)
        groups = pa.find_cascade_groups(pages, positions)
        cursor = pa.PageCursor(positions, mx.array(pages, mx.int32), cascade_groups=groups)
        out = cursor._attend_cascade(q, k, v, prefix)
        assert mx.all(mx.isfinite(out)).item()
        return _bytes(out), [(shape, _bytes(p), _bytes(z)) for shape, p, z in calls]


@pytest.mark.parametrize("rows,shared,take,empty", [
    (2, 4, 0, False), (3, 17, 7, False), (4, 8, 0, False), (5, 33, 7, False),
    (8, 128, 128, False), (16, 19, 0, False), (4, 12, 7, True),
])
def test_cascade_bf16_identical_partials_and_output(monkeypatch, rows, shared, take, empty):
    mx.random.seed(6300 + rows)
    ids = [-2 - i for i in range(take)] + list(range(shared - take))
    pages = [ids + [shared - take + r] for r in range(rows)]
    # Empty, one-token, full and partial tails in the same group.
    tail = np.zeros(rows, dtype=int) if empty else np.resize([0, 1, pa.PAGE, 17], rows)
    positions = shared * pa.PAGE + tail - 1
    q = mx.random.normal((rows, 32, 1, 128)).astype(mx.bfloat16)
    shape = ((shared - take + rows) * pa.PAGE, 4, 128)
    k, v = (mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2))
    prefix = None
    if take:
        prefix = [mx.random.normal((1, 4, take * pa.PAGE, 128)).astype(mx.bfloat16) for _ in range(2)]

    run = (monkeypatch, q, k, v, pages, positions, prefix)
    before, old = _observe(*run, None)
    after, new = _observe(*run, "1")
    assert len(old) == len(new) == 1
    default, candidate = old[0][0], new[0][0]
    assert (default["ROW_TILE"], default["QGROUP"]) == ((4, 2) if rows >= 4 else (2, 4))
    assert not default["FULL_PAIRS"]
    assert candidate == {**default, "ROW_TILE": 2, "QGROUP": 2, "FULL_PAIRS": rows % 2 == 0}
    np.testing.assert_array_equal(new[0][1], old[0][1])
    np.testing.assert_array_equal(new[0][2], old[0][2])
    np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize("bits,heads,nkv,dim,setting,enabled", [
    (16, 32, 4, 128, "1", True),
    (16, 32, 4, 128, "0", False),
    (16, 32, 4, 128, "on", False),
    (8, 32, 4, 128, "1", False),
    (16, 16, 4, 128, "1", False),
    (16, 32, 8, 128, "1", False),
    (16, 32, 4, 64, "1", False),
])
def test_interleaved_groups_private_row_and_controls(monkeypatch, bits, heads, nkv, dim, setting, enabled):
    mx.random.seed(534)
    pages = [[(i % 2) * 4 + p for p in range(4)] + [8 + i] for i in range(9)]
    pages[4] = [17, 18, 19, 20, 21]  # Goes through ordinary paged attention.
    positions = 4 * pa.PAGE + np.arange(9)
    q = mx.random.normal((9, heads, 1, dim)).astype(mx.bfloat16)
    k, v = (mx.random.normal((1, nkv, 22 * pa.PAGE, dim)).astype(mx.bfloat16) for _ in range(2))
    if bits == 8:
        k, v = pa.quantize_pair(k, v)
    k, v = (mx.contiguous(a[0].transpose(1, 0, 2)) for a in (k, v))
    run = (monkeypatch, q, k, v, pages, positions, None)
    before, old = _observe(*run, None)
    after, new = _observe(*run, setting)
    assert len(old) == len(new) == 2
    for (a, p, z), (b, p2, z2) in zip(old, new):
        if bits == 8:
            assert "FULL_PAIRS" not in a
        else:
            assert not a["FULL_PAIRS"]
        assert b == ({**a, "ROW_TILE": 2, "QGROUP": 2, "FULL_PAIRS": True} if enabled else a)
        np.testing.assert_array_equal(p2, p)
        np.testing.assert_array_equal(z2, z)
    np.testing.assert_array_equal(after, before)

@pytest.mark.parametrize("scale", [0.0, 0.125, 16.0])
def test_full_pairs_maxima_and_ties(monkeypatch, scale):
    """Exercise repeated, rising and falling logits across page boundaries."""
    rows, shared, heads = 4, 9, 32
    pages = [list(range(shared)) + [shared + row] for row in range(rows)]
    pos = shared * pa.PAGE + np.array([0, 11, 13, 21])
    q = mx.full((rows, heads, 1, 128), scale, dtype=mx.bfloat16)
    count = (shared + rows) * pa.PAGE
    heights = mx.array([-3, 2, 2, -1, 3, 3, 4, -4], dtype=mx.float32)
    step = (mx.arange(count) // 4) % 8
    k = mx.broadcast_to(heights[step, None, None], (count, 4, 128)).astype(mx.bfloat16)
    mx.random.seed(241)
    v = mx.random.normal((count, 4, 128)).astype(mx.bfloat16)
    args = (monkeypatch, q, mx.contiguous(k), v, pages, pos, None)
    before, old = _observe(*args, None)
    after, new = _observe(*args, "1")
    assert not old[0][0]["FULL_PAIRS"] and new[0][0]["FULL_PAIRS"]
    np.testing.assert_array_equal(new[0][1], old[0][1])
    np.testing.assert_array_equal(new[0][2], old[0][2])
    np.testing.assert_array_equal(after, before)
