"""Acceptance tests for Metal GPU & GCD ARM64 lossless BF16 activation wire codec (Gate G5.1 & G5.2)."""
import time

import mlx.core as mx
import numpy as np

from deepinfer_mac.activation_wire import (
    pack_activation,
    pack_activation_mlx,
    pack_activation_numpy,
    unpack_activation,
    unpack_activation_mlx,
    unpack_activation_numpy,
)


def test_all_65536_bf16_bit_patterns_and_cross_codec_wire_identity():
    # Embed ALL 65,536 possible uint16 bit patterns (including +-0, subnormals, +-Inf, all NaNs)
    # inside a realistic BF16 activation tensor (530,000 elements -> 3 chunks with partial tail).
    rng = np.random.default_rng(20261219)
    n = 530_000  # divisible by 8, spans 2 full 262,144-element chunks + 1 partial 5,712-element chunk
    e = rng.integers(121, 127, size=n, dtype=np.uint16)
    m = rng.integers(0, 128, size=n, dtype=np.uint16)
    s = rng.integers(0, 2, size=n, dtype=np.uint16)
    values = ((s << 15) | (e << 7) | m).astype(np.uint16)

    # Inject every single 16-bit pattern 0x0000 .. 0xFFFF
    all_u16 = np.arange(65536, dtype=np.uint16)
    values[:65536] = all_u16
    shape = (100, 5300)
    values = values.reshape(shape)

    blocks_np = pack_activation_numpy(values)
    blocks_c = pack_activation(values)
    blocks_mlx = pack_activation_mlx(mx.array(values).view(mx.bfloat16))

    assert blocks_np is not None and blocks_c is not None and blocks_mlx is not None
    assert len(blocks_np) == len(blocks_c) == len(blocks_mlx) == 3
    for b_np, b_c, b_m in zip(blocks_np, blocks_c, blocks_mlx, strict=True):
        np.testing.assert_array_equal(b_c, b_np)
        np.testing.assert_array_equal(b_m, b_np)

    # Cross-decode every combination and verify exact 16-bit pattern equality (0 bit diffs, NaNs preserved)
    np.testing.assert_array_equal(unpack_activation(shape, blocks_np), values)
    np.testing.assert_array_equal(unpack_activation_numpy(shape, blocks_mlx), values)
    restored_u16 = unpack_activation_mlx(shape, blocks_c, as_bfloat16=False)
    mx.eval(restored_u16)
    np.testing.assert_array_equal(np.asarray(restored_u16), values)


def test_wire_codec_exceeds_5x_speedup_over_numpy_baseline():
    # 16.78 MB realistic stage activation slice (1024 * 2 * 4096 BF16 = 8,388,608 elements)
    rng = np.random.default_rng(7)
    shape = (1024, 2, 4096)
    e = rng.normal(loc=124.0, scale=1.4, size=shape).clip(110, 136).astype(np.uint16)
    m = rng.integers(0, 128, size=shape, dtype=np.uint16)
    s = rng.integers(0, 2, size=shape, dtype=np.uint16)
    values = ((s << 15) | (e << 7) | m).astype(np.uint16)

    # Warmup native & Metal kernels
    _ = unpack_activation(shape, pack_activation(values))

    t0 = time.perf_counter()
    b_np = pack_activation_numpy(values)
    u_np = unpack_activation_numpy(shape, b_np)
    dt_np = time.perf_counter() - t0

    t1 = time.perf_counter()
    b_fast = pack_activation(values)
    u_fast = unpack_activation(shape, b_fast)
    dt_fast = time.perf_counter() - t1

    np.testing.assert_array_equal(u_fast, u_np)
    assert dt_np / max(dt_fast, 1e-6) >= 5.0, f"speedup={dt_np / dt_fast:.2f}x ({dt_np*1e3:.1f} vs {dt_fast*1e3:.1f} ms)"


def test_wire_session_all_bf16_patterns_and_benchmark_helper():
    import pytest
    from deepinfer_mac.activation_wire import benchmark_codec_on_activation, negotiate_wire_session

    rng = np.random.default_rng(20261221)
    n = 131_072
    e = rng.integers(122, 126, size=n, dtype=np.uint16)
    m = rng.integers(0, 128, size=n, dtype=np.uint16)
    s = rng.integers(0, 2, size=n, dtype=np.uint16)
    values = ((s << 15) | (e << 7) | m).astype(np.uint16)
    values[:65536] = np.arange(65536, dtype=np.uint16)
    shape = (256, 512)
    values = values.reshape(shape)

    bench = benchmark_codec_on_activation(values, modes=("cpu", "metal"), reps=1)
    assert bench["raw_bytes"] == values.nbytes
    for mode in ("cpu", "metal"):
        assert bench["modes"][mode]["bit_exact"] is True
        assert bench["modes"][mode]["wire_bytes"] < values.nbytes

    for mode in ("cpu", "metal"):
        sess = negotiate_wire_session(
            ("bf16", mode),
            ("bf16", mode),
            raw_bytes=values.nbytes,
            compressed_bytes=bench["modes"][mode]["wire_bytes"],
            measured_bw_bytes_s=1.8e9,
            forced_mode=mode,
        )
        tag, payload = sess.encode_frame(values)
        assert tag == mode
        np.testing.assert_array_equal(sess.decode_frame(shape, tag, payload), values)
        other = "bf16"
        with pytest.raises(ValueError, match="mid-frame switch"):
            sess.decode_frame(shape, other, values)


def test_cpu_stage_sends_only_used_prefixes_of_one_scratch_buffer():
    from deepinfer_mac.activation_wire import _CHUNK, _native_lib
    from deepinfer_mac.pipeline import Stage

    tx = Stage.__new__(Stage)
    tx.pack_backend = "cpu"
    # A complete chunk and an eight-value tail with one escape.
    values = np.full(_CHUNK + 8, 124 << 7, dtype=np.uint16)
    values[-1] = 0x7FC1
    sent = tx._pack_hidden(values)
    compact = pack_activation(values)
    assert len(sent) == len(compact) == 2
    assert sent[-1].nbytes == 1 + 8 + 3 + 1
    if _native_lib() is not None:
        assert sent[0].base is not None and sent[0].base is sent[1].base
    for view, owned in zip(sent, compact, strict=True):
        assert view.flags.c_contiguous and owned.flags.owndata
        np.testing.assert_array_equal(view, owned)
    np.testing.assert_array_equal(unpack_activation(values.shape, sent), values)
