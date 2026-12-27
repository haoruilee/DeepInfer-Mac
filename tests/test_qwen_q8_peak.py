"""Bitwise parity and dispatch of the opt-in Q8 decode peak update."""
from unittest.mock import call, patch

import mlx.core as mx
import numpy as np
import pytest

from deepinfer_mac import paged_attention
from deepinfer_mac import qwen_quantized_kv as Q8
from scripts import qwen_slab_engine as qwen


def _inputs(lengths=(1, 129, 513, 2049), heads=32, kv=4, dim=128, dtype=mx.bfloat16, strided=False):
    length = max(lengths)
    q_shape = (len(lengths), heads, 1, dim * (2 if strided else 1))
    q = mx.random.normal(q_shape, key=mx.random.key(1)).astype(dtype)
    if strided:
        q = q[..., 1::2]
    # Keep the physical stride distinct from the live length. Expand only packed words for long contexts.
    capacity = length + 7
    shape = (4, kv, min(capacity, 2053), dim)
    k = mx.random.normal(shape, key=mx.random.key(2)).astype(mx.bfloat16)
    v = mx.random.normal(shape, key=mx.random.key(3)).astype(mx.bfloat16)
    k, v = Q8.quantize_pair(k, v)
    if capacity > shape[2]:
        index = mx.arange(capacity) % shape[2]
        k, v = mx.take(k, index, axis=2), mx.take(v, index, axis=2)
    slots = mx.array([2, 0, 3, 1][:len(lengths)], mx.int32)
    return q, k, v, mx.array(lengths, mx.int32) - 1, slots, length


@pytest.fixture
def decode(monkeypatch):
    select = Q8._attention_kernel
    merge = paged_attention._merge_parts()
    variants, parts = [], []

    def record_variant(fast_peak=False):
        variants.append(fast_peak)
        return select(fast_peak)

    def record_merge(*, inputs, **kwargs):
        parts.extend(inputs)
        return merge(inputs=inputs, **kwargs)

    monkeypatch.setattr(Q8, "_attention_kernel", record_variant)
    monkeypatch.setattr(Q8, "_merge_parts", lambda: record_merge)

    def run(args, expected, **kwargs):
        variants.clear()
        parts.clear()
        out = Q8.attention(*args, **kwargs)
        assert variants == [expected]
        assert len(parts) == (2 if args[-1] > 128 else 0)
        mx.eval(out, *parts)
        return out, *parts

    return run


def _assert_bits(ref, got):
    for name, x, y in zip(("output", "partial", "lse")[:len(ref)], ref, got, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype, name
        bits = mx.uint16 if x.dtype == mx.bfloat16 else mx.uint32
        assert mx.array_equal(x.view(bits), y.view(bits)).item(), name


def _compare(decode, args, eligible=True):
    ref = decode(args, False, fast_peak=False)
    _assert_bits(ref, decode(args, eligible, fast_peak=True))
    _assert_bits(ref, decode(args, False))
    return ref


@pytest.mark.parametrize("heads,lengths,counts", [
    pytest.param(32, (1, 129, 513, 2048), (1, 4, 8, 8), id="32-heads-2048"),
    pytest.param(64, (3, 511, 2048, 2049), (1, 4, 8, 16), id="64-heads-2049-strided"),
    pytest.param(32, (1, 512, 8192, 8193), (1, 4, 16, 32), id="32-heads-8193-strided"),
    pytest.param(64, (7, 513, 8191, 32768), (1, 8, 16, 32), id="64-heads-32768"),
])
def test_q8_fast_peak_ragged_slots(decode, heads, lengths, counts):
    args = _inputs(lengths, heads, strided=bool(lengths[-1] % 2))
    out, partial, lse = _compare(decode, args)
    assert out.shape == args[0].shape and out.dtype == mx.bfloat16
    assert lse.shape == (4, heads, max(counts)) and partial.shape == (*lse.shape, 128)
    assert lse.dtype == partial.dtype == mx.float32
    assert mx.all(mx.isfinite(partial)).item()
    live = mx.arange(lse.shape[-1]) < mx.array(counts)[:, None, None]
    assert mx.all(mx.where(live, mx.isfinite(lse), lse == -float("inf"))).item()
    assert mx.all(live[..., None] | (partial == 0)).item()
    assert mx.all(mx.isfinite(out)).item()


def test_q8_fast_peak_order_and_reentry(decode):
    # Each SIMD group visits every eighth token. Adjacent heads see falling, tied and rising scores.
    n = 2048
    shape = (4, 4, n, 128)
    ramp = (mx.arange(n) // 8).astype(mx.float32) / 64
    k = mx.broadcast_to(ramp[None, None, :, None], shape)
    keys, values = Q8.quantize_pair(k, mx.random.normal(shape, key=mx.random.key(4)))
    sign = (mx.arange(32) % 3 - 1).astype(mx.bfloat16)
    q = mx.broadcast_to(sign[None, :, None, None], (4, 32, 1, 128))
    positions = mx.full((4,), n - 1, mx.int32)
    slots = mx.array([3, 0, 2, 1], mx.int32)
    args = q, keys, values, positions, slots, n
    ref = _compare(decode, args)
    z = ref[2][0, :3]
    assert mx.all(z[0, 1:] < z[0, :-1]).item()
    assert mx.all(z[1, 1:] == z[1, :-1]).item()
    assert mx.all(z[2, 1:] > z[2, :-1]).item()
    other = _compare(decode, (-q, *args[1:]))
    assert not mx.array_equal(ref[2], other[2]).item()
    _assert_bits(ref, decode(args, True, fast_peak=True))
    # With identical query rows and lengths, reassigning slots must permute every output.
    order = mx.array([1, 3, 0, 2])
    shuffled = decode((q, keys, values, positions, slots[order], n), True, fast_peak=True)
    _assert_bits(tuple(x[order] for x in ref), shuffled)


@pytest.mark.parametrize("kwargs", [
    pytest.param(dict(lengths=(1, 2, 3, 128)), id="single-part"),
    pytest.param(dict(lengths=(1, 129, 513, 2047)), id="below-min"),
    pytest.param(dict(lengths=(1, 129, 513, 32769)), id="above-max"),
    pytest.param(dict(lengths=(1, 129, 2049)), id="rows"),
    pytest.param(dict(heads=16), id="query-heads"),
    pytest.param(dict(kv=2), id="kv-heads"),
    pytest.param(dict(dim=64), id="head-dim"),
    pytest.param(dict(dtype=mx.float32), id="query-dtype"),
])
def test_q8_fast_peak_falls_back(decode, kwargs):
    _compare(decode, _inputs(**kwargs), eligible=False)


def test_q8_fast_peak_through_rolling_decode(monkeypatch):
    # The flag belongs to the model, even if the environment changes before the first decode.
    args = qwen.QwenArgs("qwen3", 256, 64, 128, 1, 32, 4, 128, 1e-6, 1e6)
    weights = {f"self_attn.{name}_norm.weight": mx.ones((128,), mx.bfloat16) for name in "qk"}
    for i, (name, width) in enumerate(zip("qkvo", (4096, 512, 512, 4096), strict=True)):
        shape = (64, width) if name == "o" else (width, 64)
        w = mx.random.normal(shape, key=mx.random.key(50 + i))
        weights[f"self_attn.{name}_proj.weight"] = (w * 0.03).astype(mx.bfloat16)
    flag = "DEEPINFER_Q8_FAST_PEAK"
    monkeypatch.delenv(flag, raising=False)
    off = qwen.QwenGQA(args, weights)
    monkeypatch.setenv(flag, "1")
    on = qwen.QwenGQA(args, weights)
    x = mx.random.normal((4, 64), key=mx.random.key(70), dtype=mx.bfloat16)
    cursor = qwen.RollingCursor(np.array([0, 128, 512, 2048], np.int32), 4, [3, 0, 4, 1])

    def step(layer):
        k = mx.zeros((5, 4, 2056, 36), mx.uint32)
        v = mx.zeros_like(k)
        out = layer.decode_step(x, k, v, cursor)
        mx.eval(out, k, v)
        assert mx.all(mx.isfinite(out)).item()
        assert not mx.any(k[2]).item() and not mx.any(v[2]).item()
        return out, k, v

    with patch.object(Q8, "_attention_kernel", wraps=Q8._attention_kernel) as select:
        reference = step(off)
        monkeypatch.delenv(flag)
        actual = step(on)
        assert select.call_args_list == [call(False), call(True)]
    for a, b in zip(reference, actual, strict=True):
        dtype = mx.uint16 if a.dtype == mx.bfloat16 else mx.uint32
        assert mx.array_equal(a.view(dtype), b.view(dtype)).item()


def test_q8_fast_peak_routes_incompatible_layouts_to_legacy(monkeypatch):
    # Stop at dispatch: these shapes are not valid inputs to the legacy Metal kernel either.
    class LegacySelected(Exception):
        pass

    def stop(fast_peak=False):
        assert fast_peak is False
        raise LegacySelected

    monkeypatch.setattr(Q8, "_attention_kernel", stop)
    q, k, v, *tail = _inputs()
    with pytest.raises(TypeError):
        Q8.attention(q, k, v, *tail, True)  # fast_peak is keyword-only
    for args in (
        (mx.concatenate([q, q], axis=2), k, v),
        (q, k.view(mx.int32), v), (q, k, v.view(mx.int32)),
        (q, k, v[:, :, :-1]), (q, k[..., :-1], v[..., :-1]), (q, k[:, :, 0], v[:, :, 0]),
    ):
        with pytest.raises(LegacySelected):
            Q8.attention(*args, *tail, fast_peak=True)
