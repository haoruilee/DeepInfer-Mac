import numpy as np

from deepinfer_mac.activation_wire import pack_activation, unpack_activation


def test_activation_wire_roundtrips_escaped_exponents_in_each_block():
    shape = (16, 4, 5120)
    rng = np.random.default_rng(29)
    e = rng.integers(120, 126, shape, dtype=np.uint16)
    m = rng.integers(0, 128, shape, dtype=np.uint16)
    sign = rng.integers(0, 2, shape, dtype=np.uint16)
    values = (sign << 15) | (e << 7) | m
    values.flat[::257] = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC1]
    packed = pack_activation(values)
    assert len(packed) > 1
    assert sum(block.nbytes for block in packed) < 0.70 * values.nbytes
    np.testing.assert_array_equal(unpack_activation(shape, packed), values)


def test_activation_wire_all_escape_masks_and_single_group_tail():
    from deepinfer_mac.activation_wire import _CHUNK, pack_activation_numpy, unpack_activation_numpy

    # All 256 escape masks in order. Every fourth group starts with 124,
    # so the sampled histogram chooses the same base throughout the chunk.
    lanes = np.arange(8, dtype=np.uint16)
    masks = np.arange(256, dtype=np.uint16)[:, None]
    # Distinct escaped exponents make errors in their order observable.
    exps = np.where((masks >> lanes) & 1, 240 + lanes, 124).astype(np.uint16)
    groups = (exps << 7) | ((masks & 1) << 15) | lanes
    full = np.tile(groups.ravel(), _CHUNK // groups.size)
    # A final chunk of eight has only three packed bytes. Exercise both
    # an empty escape stream and a window straddling the packed bytes.
    for tail in (groups[0], groups[2], groups[254]):
        values = np.concatenate((full, tail))
        reference = pack_activation_numpy(values)
        blocks = pack_activation(values)
        assert len(blocks) == len(reference) == 2
        for actual, expected in zip(blocks, reference, strict=True):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(unpack_activation(values.shape, reference), values)
        np.testing.assert_array_equal(unpack_activation_numpy(values.shape, blocks), values)


def test_activation_wire_escape_window_and_partial_vector():
    from deepinfer_mac.activation_wire import _CHUNK, pack_activation_numpy

    # The first two groups have no escapes. The next two fill all 16
    # positions of one escape window; 0-3 complete groups follow it.
    values = np.full(_CHUNK + 56, 124 << 7, dtype=np.uint16)
    values[_CHUNK + 16 : _CHUNK + 32] = np.arange(240, 256, dtype=np.uint16) << 7
    values[_CHUNK + 33 :: 2] = 0xFF81
    for tail in (32, 40, 48, 56):
        x = values[:_CHUNK + tail]
        expected = pack_activation_numpy(x)
        blocks = pack_activation(x)
        for own, ref in zip(blocks, expected, strict=True):
            assert own.flags.owndata
            np.testing.assert_array_equal(own, ref)
        np.testing.assert_array_equal(unpack_activation(x.shape, expected), x)


def test_activation_wire_all_16_lane_escape_windows():
    from deepinfer_mac.activation_wire import pack_activation_numpy

    # One row per mask. Histogram sampling takes lane 0 of every even
    # mask, so 124 always stays in range and 240..255 always escape.
    masks = np.arange(1 << 16, dtype=np.uint16)[:, None]
    lanes = np.arange(16, dtype=np.uint16)
    exp = np.where((masks >> lanes) & 1, 240 + lanes, 124).astype(np.uint16)
    values = (exp << 7) | lanes | ((masks & 1) << 15)
    expected = pack_activation_numpy(values)
    assert sum(b.nbytes for b in expected) == 4 + 11 * values.size // 8 + values.size // 2
    for block, ref in zip(pack_activation(values), expected, strict=True):
        np.testing.assert_array_equal(block, ref)
    np.testing.assert_array_equal(unpack_activation(values.shape, expected), values)


def test_activation_wire_sparse_prefix_does_not_limit_later_escapes():
    from deepinfer_mac.activation_wire import _MIN_VALUES, pack_activation_numpy

    # A long clean prefix selects sparse decoding. The last two 32-value
    # tiles contain two real escapes (including bit 31), then a full window.
    values = np.full(_MIN_VALUES, 124 << 7, dtype=np.uint16)
    values[-64] = 0xFF80
    values[-33] = 0x7FC1
    values[-16:] = np.arange(240, 256, dtype=np.uint16) << 7
    expected = pack_activation_numpy(values)
    np.testing.assert_array_equal(pack_activation(values)[0], expected[0])
    np.testing.assert_array_equal(unpack_activation(values.shape, expected), values)


def test_activation_wire_keeps_small_or_incompressible_arrays_raw():
    assert pack_activation(np.zeros(4, dtype=np.uint16)) is None
    assert pack_activation(np.arange(1 << 16, dtype=np.uint16)) is None


def test_link_benefit_gate_and_session_lock():
    import pytest
    from deepinfer_mac.activation_wire import evaluate_link_benefit, negotiate_wire_session

    # 83.89 MB raw -> 60.0 MB compressed (~28.5% savings) on 1.8 GB/s link -> saves 13.27 ms.
    raw_b, comp_b, bw = 83_890_000, 60_000_000, 1.8e9
    dec_yes = evaluate_link_benefit(raw_b, comp_b, bw, unmasked_codec_s=0.005, queue_overhead_s=0.001, candidate_mode="cpu")
    assert dec_yes.compress is True and dec_yes.selected_mode == "cpu"
    assert dec_yes.net_saving_s > 0.0

    # Same payload on faster 3.7 GB/s link (6.46 ms saved) with 8 ms codec+queue -> stays raw BF16.
    dec_no = evaluate_link_benefit(raw_b, comp_b, 3.7e9, unmasked_codec_s=0.007, queue_overhead_s=0.001, candidate_mode="cpu")
    assert dec_no.compress is False and dec_no.selected_mode == "bf16"
    assert dec_no.net_saving_s <= 0.0

    # Session negotiation intersects supported modes and refuses mid-frame switches.
    sess = negotiate_wire_session(
        ("bf16", "cpu", "metal"),
        ("bf16", "cpu"),
        raw_bytes=raw_b,
        compressed_bytes=comp_b,
        measured_bw_bytes_s=1.8e9,
        codec_costs_s={"cpu": 0.005, "metal": 0.001},
        queue_overhead_s=0.001,
    )
    assert sess.mode == "cpu"
    with pytest.raises(ValueError, match="mid-frame switch"):
        sess.assert_frame_mode("metal")
    with pytest.raises(ValueError, match="mid-frame switch"):
        sess.assert_frame_mode("bf16")

    # Roundtrip incompressible tensor under compressed session via explicit raw_passthrough envelope.
    incomp = np.arange(1 << 16, dtype=np.uint16)
    tag, payload = sess.encode_frame(incomp)
    assert tag == "cpu:raw_passthrough"
    np.testing.assert_array_equal(sess.decode_frame(incomp.shape, tag, payload), incomp)
    with pytest.raises(ValueError, match="no mutually supported"):
        negotiate_wire_session(("metal",), ("cpu",), raw_bytes=raw_b, compressed_bytes=comp_b, measured_bw_bytes_s=bw)
