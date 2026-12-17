"""Per-KV-source key distributions for the three FlashIndexer replay tools."""
import mlx.core as mx
import numpy as np

from deepinfer_mac.model.model import Attention, CompressorState, Growable, rms_norm
from deepinfer_mac.model.ops import fp4_act_quant, rope_tail


def key_distributions(attns, norms, embeddings, eps, capture):
    """Index sources retain the most recent KV owner, not the most recent ratio."""
    owners = {}
    params = {}
    for lid, layer in attns.items():
        if layer.owns_index_k:
            owner = lid
            name = f"L{lid}_k_pre"
            if capture is not None and name + "_chol" in capture:
                params[lid] = tuple(capture[name + suffix] for suffix in ("_sinks", "_mu", "_chol"))
            else:
                if capture is not None:
                    keys = capture[name].astype(np.float64)
                else:
                    h = rms_norm(embeddings, norms[lid], eps)
                    state = CompressorState(layer.ratio, Growable(512), Growable(128))
                    latent = layer._compress(h, state)
                    projected = rms_norm(layer.i_wk(latent), layer.i_k_norm, eps)
                    keys = np.array(projected.astype(mx.float32)).astype(np.float64)
                chol = np.linalg.cholesky(np.cov(keys[16:], rowvar=False) + 1e-6 * np.eye(128))
                params[lid] = keys[:16].astype(np.float32), keys[16:].mean(axis=0), chol
        owners[lid] = owner
    return owners, params


def synthesize_keys_chunked(
    T: int,
    r: int,
    sinks: np.ndarray,
    mu: np.ndarray,
    L_c: np.ndarray,
    src_attn: Attention,
    rng: np.random.Generator,
    chunk: int = 65536,
    *, dtype=np.float32,
) -> mx.array:
    """Synthesize `[T, 128]` BF16 post-RoPE FP4-quantized keys in <=64K chunks."""
    parts = []
    pos = 0
    if T > 0:
        n_sink = min(16, T)
        k_s = mx.array(sinks[:n_sink])
        gpos_s = mx.arange(0, n_sink) * r
        parts.append(fp4_act_quant(rope_tail(k_s, src_attn.rope.cos_sin(gpos_s), 64)).astype(mx.bfloat16))
        mx.eval(parts[-1])
        pos = n_sink
    while pos < T:
        c = min(chunk, T - pos)
        z = rng.standard_normal((c, 128), dtype=dtype)
        body = mu[None, :] + z @ L_c.T
        k_c = mx.array(body.astype(np.float32))
        gpos = mx.arange(pos, pos + c) * r
        k_q = fp4_act_quant(rope_tail(k_c, src_attn.rope.cos_sin(gpos), 64)).astype(mx.bfloat16)
        mx.eval(k_q)
        parts.append(k_q)
        pos += c
    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    mx.eval(out)
    del parts
    mx.clear_cache()
    return out
