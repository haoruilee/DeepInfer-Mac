"""Native Qwen positions and the configured long-context YaRN ramp."""
import math

import mlx.core as mx
import numpy as np

import qwen_slab_engine as qwen


def test_yarn_prefill_and_ragged_decode_share_the_frequency_table():
    config = dict(model_type="qwen3", vocab_size=256, hidden_size=128, num_attention_heads=1,
                  num_key_value_heads=1, num_hidden_layers=1, intermediate_size=256)
    weights = {f"self_attn.{n}_proj.weight": mx.eye(128) for n in ("q", "k", "v", "o")}
    for n in ("q", "k"):
        weights[f"self_attn.{n}_norm.weight"] = mx.ones(128)

    default = qwen.QwenGQA(qwen.QwenArgs.from_config(config), weights)
    yarn = qwen.QwenGQA(qwen.QwenArgs.from_config({**config, "rope_scaling": {
        "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768,
    }}), weights)
    text = mx.arange(128, dtype=mx.float32).reshape(1, 1, 1, 128) / 128
    expected = mx.fast.rope(text, 128, traditional=False, scale=1.0, base=1e6, offset=41904)
    assert mx.array_equal(default._rotate(text, 41904), expected).item()

    positions = (32767, 41904, 64200)
    ragged = yarn._rotate(mx.broadcast_to(text, (3, 1, 1, 128)), mx.array(positions, mx.int32))
    for row, position in enumerate(positions):
        rotated = yarn._rotate(text, position)
        assert mx.array_equal(ragged[row:row+1], rotated).item()
        for channel, divisor in ((0, 1), (63, 4)):
            left, right = channel / 128, (64 + channel) / 128
            angle = position / (divisor * 1e6 ** (channel / 64))
            expected = (1 + 0.1 * math.log(4)) * (left * math.cos(angle) - right * math.sin(angle))
            np.testing.assert_allclose(rotated[0, 0, 0, channel].item(), expected, atol=2e-5)

    # Check a strided multi-token block against precise trig of the FP32
    # phases; the same position must rotate identically in prefill and decode.
    block = mx.broadcast_to(text, (3, 2, 1, 128)).transpose(0, 2, 1, 3)
    inverse = np.array(yarn.rope_inverse)
    phase = (np.array(positions, dtype=np.float32)[:, None, None]
             + np.arange(2, dtype=np.float32)[None, :, None]) * inverse[None, None, :]
    sine, cosine = np.sin(phase.astype(np.float64))[:, None], np.cos(phase.astype(np.float64))[:, None]
    # The amplitude is applied in the input dtype before the FP32 rotation.
    # Allow half an ulp at 1 for the final low-precision store.
    for dtype, rtol in ((mx.float32, 0), (mx.float16, 2**-11), (mx.bfloat16, 2**-8)):
        x = block.astype(dtype)
        actual = yarn._rotate(x, mx.array(positions, mx.int32))
        assert actual.dtype == dtype
        source = np.array((x * yarn.rope_amplitude).astype(mx.float32))
        a, b = np.split(source, 2, axis=-1)
        expected = np.concatenate((a * cosine - b * sine, b * cosine + a * sine), axis=-1)
        np.testing.assert_allclose(np.array(actual.astype(mx.float32)), expected, atol=2e-5, rtol=rtol)
        for row, position in enumerate(positions):
            one = yarn._rotate(x[row:row+1], position)
            assert mx.array_equal(one, actual[row:row+1]).item()
