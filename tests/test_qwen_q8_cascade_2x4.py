"""Exact partials, per-part log normalizers and final outputs for the optional Q8 tile."""
import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac import paged_attention as pa
from deepinfer_mac.qwen_quantized_kv import quantize_pair

FLAG = "DEEPINFER_CASCADE_Q8_2X4"


def draw(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


@pytest.mark.parametrize("rows,pages", [(2, 4), (3, 7), (4, 95), (5, 131), (8, 193)])
@pytest.mark.parametrize("borrowed", [False, True])
def test_select_matches_q8_partials_and_tail_merge(monkeypatch, rows, pages, borrowed):
    mx.random.seed(400 + rows)
    # Interleave borrowed and local pages. Make the borrowed stride longer
    # than the shared span, and give every row its own writable tail.
    shared = [-2 - p if borrowed and p % 2 == 0 else p for p in range(pages)]
    blocks = [shared + [pages + row] for row in range(rows)]
    table = mx.array(blocks, mx.int32)
    positions = np.array([pages * pa.PAGE + i * 5 for i in range(rows)], dtype=np.int32)
    groups = pa.find_cascade_groups(blocks, positions)
    length = (pages + rows) * pa.PAGE
    packed = quantize_pair(draw(1, 4, length, 128), draw(1, 4, length, 128))
    keys, values = (mx.contiguous(x[0].transpose(1, 0, 2)) for x in packed)
    prefix = quantize_pair(draw(1, 4, length + 7, 128), draw(1, 4, length + 7, 128)) if borrowed else None
    q = draw(rows, 32, 1, 128)
    q[0] = 0  # All scores equal for this row.
    k, v = draw(rows, 4, 1, 128), draw(rows, 4, 1, 128)
    launch = pa._cascade_shared_q8_kernel
    calls = []

    def record(use_prefix, *, select_fma=False):
        kernel = launch(use_prefix, select_fma=select_fma)

        def run(**kwargs):
            parts, lse = kernel(**kwargs)
            calls.append((select_fma, dict(kwargs["template"]), parts, lse))
            return parts, lse
        return run

    monkeypatch.setattr(pa, "_cascade_shared_q8_kernel", record)
    outputs = []
    for enabled in ("0", "1"):
        monkeypatch.setenv(FLAG, enabled)
        cursor = pa.PageCursor(positions, table, cascade_groups=groups)
        out = cursor.attend(q, k, v, keys, values, prefix)
        mx.eval(out)
        outputs.append(out.view(mx.uint16))
    assert [call[0] for call in calls] == [False, True]
    selected = calls[1][1]
    assert (selected["ROW_TILE"], selected["QGROUP"], selected["SIMDS"]) == (2, 4, 4)
    for index in (2, 3):
        before, after = (call[index] for call in calls)
        assert mx.array_equal(before.view(mx.uint32), after.view(mx.uint32)).item()
    assert mx.array_equal(*outputs).item()


@pytest.mark.parametrize("heads,kv_heads,dim", [(8, 2, 64), (32, 8, 128), (16, 4, 128)])
def test_select_does_not_override_other_layouts(monkeypatch, heads, kv_heads, dim):
    monkeypatch.setenv(FLAG, "1")
    original = pa._cascade_shared_q8_kernel
    flags = []

    def capture(borrowed, *, select_fma=False):
        flags.append(select_fma)
        return original(borrowed, select_fma=select_fma)

    monkeypatch.setattr(pa, "_cascade_shared_q8_kernel", capture)
    positions = np.array([4 * pa.PAGE, 4 * pa.PAGE + 1], dtype=np.int32)
    blocks = [[0, 1, 2, 3, 4], [0, 1, 2, 3, 5]]
    cur = pa.PageCursor(positions, mx.array(blocks, mx.int32),
                        cascade_groups=pa.find_cascade_groups(blocks, positions))
    shape = (1, kv_heads, 6 * pa.PAGE, dim)
    keys, values = (mx.contiguous(x[0].transpose(1, 0, 2)) for x in quantize_pair(draw(*shape), draw(*shape)))
    q = draw(2, heads, 1, dim)
    mx.eval(cur.attend(q, draw(2, kv_heads, 1, dim), draw(2, kv_heads, 1, dim), keys, values))
    assert flags == [False]
