"""Out-of-core 1-to-4 Mac unified-memory slab inference engine for non-DeepSeek architectures:
- Standard GQA + 128-Expert Softmax Top-8 Sparse MoE (`Qwen3-30B-A3B-4bit`, `qwen3_moe`)
- Standard GQA + 100% Dense SwiGLU Transformer (`Qwen3-14B-4bit`, `qwen3`)

Directly exercises DeepInfer-Mac's unmodified core systems stack without modifying `deepinfer_mac/`:
  1. `deepinfer_mac.store.ExpertStore` (`F_NOCACHE` `preadv` scatter into preallocated unified-memory
     `Slab` buffers, `cycle` ENU replacement, and per-layer Loop-Cut Hot Anchors)
  2. `deepinfer_mac.batch.Mesh` (Thunderbolt 4 TCP ring + dedicated `10.77.30.0/30` 1-hop return link)
  3. `deepinfer_mac.scaling.plan_thermal_io_stages` (Proposition 2 Coupled Passive-Thermal & Storage
     Minimax DP across heterogeneous M3/M4 nodes, unifying Sparse MoE `(E, k)` and Dense `(1, 1)`)
  4. `deepinfer_mac.scaling.group_waves_by_affinity` (2-opt Weighted-Jaccard prefill-signature wave packing)
  5. Zero-padding ragged variable-length prefill/decode + 24-byte in-flight EOS slot hot-swapping.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import mmap
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from functools import cached_property, lru_cache, partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import batch as BT  # noqa: E402
from deepinfer_mac import cpu_warm  # noqa: E402
from deepinfer_mac import format as F  # noqa: E402
from deepinfer_mac import pipeline as PL  # noqa: E402
from deepinfer_mac import scaling as SC  # noqa: E402
from deepinfer_mac.model.ops import rope_table
from deepinfer_mac.paged_attention import PageCursor
from deepinfer_mac import qwen_quantized_kv as Q8
from deepinfer_mac.store import ExpertStore  # noqa: E402
from hw_profiler import HardwareProfiler, analyze_moe_routing_histogram, flush_apfs_vnode_ubc  # noqa: E402


@dataclass
class QwenArgs:
    model_type: str
    vocab_size: int
    dim: int
    inter: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    n_experts: int = 1
    top_k: int = 1
    norm_topk_prob: bool = True
    eos_token_id: int = 151645
    rope_scaling: dict | None = None

    @property
    def is_moe(self) -> bool:
        return self.model_type == "qwen3_moe"

    @cached_property
    def rope_parameters(self):
        """Qwen's static YaRN shares one frequency table across all layers."""
        scaling = self.rope_scaling or {}
        kind = scaling.get("rope_type", scaling.get("type", "default"))
        if kind == "default":
            return self.rope_theta, None, 1.0
        if kind != "yarn":
            raise ValueError(f"unsupported Qwen rope_scaling type: {kind}")
        factor = float(scaling["factor"])
        original = int(scaling["original_max_position_embeddings"])
        if factor < 1 or original <= 0:
            raise ValueError("Qwen YaRN requires factor >= 1 and a positive original context length")
        inverse = rope_table(self.head_dim, original, self.rope_theta, factor,
                             scaling.get("beta_fast", 32), scaling.get("beta_slow", 1))
        ramp = 0.1 * math.log(factor)
        amplitude = scaling.get("attention_factor", 1.0 + ramp)
        return None, mx.array(inverse), float(amplitude)

    @classmethod
    def from_config(cls, cfg: dict) -> "QwenArgs":
        mtype = cfg["model_type"]
        is_moe = mtype == "qwen3_moe"
        n_heads = int(cfg["num_attention_heads"])
        dim = int(cfg["hidden_size"])
        head_dim = int(cfg.get("head_dim", dim // n_heads))
        eos = cfg.get("eos_token_id", 151645)
        if isinstance(eos, list):
            eos = int(eos[0])
        return cls(
            model_type=mtype,
            vocab_size=int(cfg["vocab_size"]),
            dim=dim,
            inter=int(cfg["moe_intermediate_size"] if is_moe else cfg["intermediate_size"]),
            n_layers=int(cfg["num_hidden_layers"]),
            n_heads=n_heads,
            n_kv_heads=int(cfg["num_key_value_heads"]),
            head_dim=head_dim,
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(cfg.get("rope_theta", 1000000.0)),
            n_experts=int(cfg["num_experts"]) if is_moe else 1,
            top_k=int(cfg["num_experts_per_tok"]) if is_moe else 1,
            norm_topk_prob=bool(cfg.get("norm_topk_prob", True)),
            eos_token_id=int(eos),
            rope_scaling=cfg.get("rope_scaling"),
        )


class QwenQuantEmbedding:
    def __init__(self, d: dict, prefix: str = "embed_tokens"):
        self.w = d[f"{prefix}.weight"]
        self.s = d.get(f"{prefix}.scales")
        self.b = d.get(f"{prefix}.biases")

    def __call__(self, ids) -> mx.array:
        idx = ids if isinstance(ids, mx.array) else mx.array(ids, dtype=mx.int32)
        if self.s is None:
            return self.w[idx]
        return mx.dequantize(
            self.w[idx],
            scales=self.s[idx],
            biases=self.b[idx],
            group_size=F.GROUP,
            bits=4,
            mode="affine",
        )


def _qwen_linear(x, w, scales, biases):
    if scales is None:
        return x.astype(w.dtype) @ w.T
    return mx.quantized_matmul(x, w, scales, biases, transpose=True,
                               group_size=F.GROUP, bits=4, mode="affine")


class QwenLinear:
    def __init__(self, d: dict, prefix: str):
        self.w = d[f"{prefix}.weight"]
        self.s = d.get(f"{prefix}.scales")
        self.b = d.get(f"{prefix}.biases")

    def __call__(self, x: mx.array) -> mx.array:
        return _qwen_linear(x, self.w, self.s, self.b)

    def short_prefill(self, x: mx.array, rows: int) -> mx.array:
        """PR #18: keep each prompt's Q4 projection shape while batching attention on M5."""
        if self.s is None or self.b is None:
            return self(x)
        if x.shape[-1] <= 2048 and self.w.shape[0] < 512:
            grouped = x.reshape(rows, -1, x.shape[-1])
            out = _qwen_linear(grouped, self.w[None], self.s[None], self.b[None])
            return out.reshape(x.shape[0], -1)
        return mx.concatenate([self(part) for part in mx.split(x, rows, axis=0)])


class MmapExpertReader:
    """OS `mmap` baseline (`Prima.cpp` / `llama.cpp` paradigm): maps `.bin` files directly into
    macOS unified-memory virtual address space without `F_NOCACHE` or preallocated Metal slabs."""

    def __init__(self, root: Path, keys: list[str] | None = None):
        meta = json.loads((root / "layout.json").read_text())["experts"]
        sel = sorted(meta) if keys is None else [k for k in keys if k in meta]
        self.layouts = {
            k: F.ExpertLayout(v["bits_w1"], v["bits_w3"], v["bits_w2"], v["dim"], v["inter"])
            for k, v in meta.items()
            if k in sel
        }
        self._fds: dict[str, int] = {}
        self._mms: dict[str, mmap.mmap] = {}
        self.stats = {"hits": 0, "misses": 0, "prefetch_hits": 0, "bytes": 0, "wait_s": 0.0}
        for k in sel:
            p = root / "experts" / f"{k}.bin"
            fd = os.open(p, os.O_RDONLY)
            self._fds[k] = fd
            self._mms[k] = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)

    def anchor_cap(self, key: str) -> int:
        return 0

    def batch_size(self, key: str, wanted: int = 16) -> int:
        return wanted

    def hit_rate(self) -> float:
        return 0.0

    def load_group(self, key: str, group: list[int]):
        t0 = time.perf_counter()
        mm = self._mms[key]
        lay = self.layouts[key]
        parts_spec = lay.parts()
        out_arrays: dict[str, list[mx.array]] = {name: [] for name, *_ in parts_spec}
        for e in group:
            base = int(e) * lay.stride
            for name, shape, dt, off, nb in parts_spec:
                np_dt = np.uint32 if dt == "uint32" else np.uint16
                arr_np = np.frombuffer(mm, dtype=np_dt, count=nb // np.dtype(np_dt).itemsize, offset=base + off).reshape(shape)
                a = mx.array(arr_np)
                if dt == "bfloat16":
                    a = a.view(mx.bfloat16)
                out_arrays[name].append(a)
            self.stats["misses"] += 1
            self.stats["bytes"] += lay.nbytes
        stacked = {name: mx.stack(vals, axis=0) for name, vals in out_arrays.items()}
        mx.eval(*stacked.values())
        self.stats["wait_s"] += time.perf_counter() - t0
        p1 = (stacked["w1.q"], stacked["w1.s"], stacked["w1.b"], lay.bits_w1)
        p3 = (stacked["w3.q"], stacked["w3.s"], stacked["w3.b"], lay.bits_w3)
        p2 = (stacked["w2.q"], stacked["w2.s"], stacked["w2.b"], lay.bits_w2)
        return p1, p3, p2

    def close(self) -> None:
        for mm in self._mms.values():
            mm.close()
        for fd in self._fds.values():
            os.close(fd)
        self._mms.clear()
        self._fds.clear()


class RaggedCursor:
    """Shared write indices, RoPE offsets and causal mask for one ragged decode step."""

    def __init__(self, positions, n_kv_heads):
        self.offsets = mx.array(positions, mx.int32)
        self.limit = int(np.max(positions)) + 1
        self.write = (mx.arange(len(positions), dtype=mx.int32)[:, None],
                      mx.arange(n_kv_heads, dtype=mx.int32)[None, :], self.offsets[:, None])
        self.mask = mx.arange(self.limit, dtype=mx.int32)[None, None, None, :] <= self.offsets[:, None, None, None]


@lru_cache(maxsize=1)
def _yarn_rope_kernel():
    """Rotate split-half Qwen heads using inverse frequencies and precise range reduction."""
    return mx.fast.metal_kernel(
        name="qwen_yarn_rope",
        input_names=["x", "inverse", "offsets"],
        output_names=["rotated"],
        ensure_row_contiguous=False,
        source="""
            uint i = thread_position_in_grid.x;
            uint half_dim = x_shape[3] / 2;
            uint pair = i % half_dim;
            uint row = i / half_dim;
            uint pos = row % x_shape[2];
            uint head = (row / x_shape[2]) % x_shape[1];
            uint batch = row / (x_shape[2] * x_shape[1]);
            uint start = offsets_shape[0] == 1 ? 0 : batch;
            float angle = float(offsets[start * offsets_strides[0]] + int(pos)) * inverse[pair];
            float cosine;
            float sine = metal::precise::sincos(angle, cosine);
            size_t base = batch * x_strides[0] + head * x_strides[1] + pos * x_strides[2];
            float a = float(x[base + pair * x_strides[3]]);
            float b = float(x[base + (pair + half_dim) * x_strides[3]]);
            size_t dest = size_t(row) * x_shape[3] + pair;
            rotated[dest] = a * cosine - b * sine;
            rotated[dest + half_dim] = b * cosine + a * sine;
        """, header="#pragma clang fp contract(off)\n")


@lru_cache(maxsize=1)
def _decode_qk_kernel():
    """One SIMD group per 128-channel Q/K head: native RMS and split-half RoPE."""
    return mx.fast.metal_kernel(
        name="qwen_decode_qk_norm_rope",
        input_names=["raw_q", "raw_k", "q_weight", "k_weight", "offsets", "log_base", "eps"],
        output_names=["query", "key"], ensure_row_contiguous=False, source="""
            uint row = threadgroup_position_in_grid.z, head = threadgroup_position_in_grid.y;
            uint lane = thread_position_in_threadgroup.x;
            bool is_key = head >= Q_HEADS;
            uint local_head = is_key ? head-Q_HEADS : head;
            uint start = local_head*128 + lane*4;
            float elements[4], sumsq = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                elements[j] = is_key ? float(raw_k[row*raw_k_strides[0]+(start+j)*raw_k_strides[1]])
                                     : float(raw_q[row*raw_q_strides[0]+(start+j)*raw_q_strides[1]]);
                sumsq += elements[j]*elements[j];
            }
            float inv = metal::precise::rsqrt(simd_sum(sumsq)/128.0f+eps);
            for (uint j = 0; j < 4; ++j) {
                uint d = lane*4+j, pair = d%64;
                float w = is_key ? float(k_weight[d]) : float(q_weight[d]);
                // Keep the two BF16 rounding points of native RMSNorm.
                float x = float(bfloat16_t(w*float(bfloat16_t(elements[j]*inv))));
                float other = simd_shuffle_xor(x,ushort(16));
                float theta = float(offsets[row])*metal::exp2(-float(pair)/64.0f*log_base);
                float cosine = metal::fast::cos(theta), sine = metal::fast::sin(theta);
                float y = d < 64 ? x*cosine-other*sine : other*sine+x*cosine;
                if (is_key) key[(size_t(row)*KV_HEADS+local_head)*128+d] = bfloat16_t(y);
                else query[(size_t(row)*Q_HEADS+local_head)*128+d] = bfloat16_t(y);
            }
        """)


def _decode_qk_impl(q, k, q_norm, k_norm, offsets, base_log2, eps):
    # The compiled tensor shapes are independent of the context position.
    rows, q_heads, kv_heads = q.shape[0], q.shape[1] // 128, k.shape[1] // 128
    return _decode_qk_kernel()(
        inputs=[q, k, q_norm, k_norm, offsets, base_log2, mx.array(eps, mx.float32)],
        template=[("Q_HEADS", q_heads), ("KV_HEADS", kv_heads)],
        grid=(32, q_heads+kv_heads, rows), threadgroup=(32, 1, 1),
        output_shapes=[(rows, q_heads, 1, 128), (rows, kv_heads, 1, 128)],
        output_dtypes=[mx.bfloat16, mx.bfloat16])


_decode_qk_norm_rope = mx.compile(_decode_qk_impl)


@mx.compile
def _resident_decode_front(h, weight, projection, cuts, q_norm, k_norm, offsets, log_base, eps):
    """The position is a device scalar; this graph is reused across layers and steps."""
    x = mx.fast.rms_norm(h, weight, eps)
    qkv = _qwen_linear(x, *projection)
    raw_q, raw_k, v = mx.split(qkv, cuts, axis=-1)
    q, k = _decode_qk_impl(raw_q, raw_k, q_norm, k_norm, offsets, log_base, eps)
    return q, k, v.reshape(h.shape[0], k.shape[1], 1, 128)


@lru_cache(maxsize=1)
def _m5_short_prefill_limit() -> int:
    return 32 if mx.device_info().get("device_name", "").startswith("Apple M5") else 0


class QwenGQA:
    """Standard Grouped-Query Attention with Qwen3 per-head RMSNorm (`q_norm`, `k_norm`) and RoPE."""

    def __init__(self, a: QwenArgs, d: dict, prefix: str = "self_attn"):
        self.a = a
        self.q_proj = QwenLinear(d, f"{prefix}.q_proj")
        self.k_proj = QwenLinear(d, f"{prefix}.k_proj")
        self.v_proj = QwenLinear(d, f"{prefix}.v_proj")
        self.o_proj = QwenLinear(d, f"{prefix}.o_proj")
        self.q_norm = d[f"{prefix}.q_norm.weight"]
        self.k_norm = d[f"{prefix}.k_norm.weight"]
        self.scale = a.head_dim**-0.5
        self.rope_base, self.rope_inverse, self.rope_amplitude = a.rope_parameters
        self.rope_log2 = mx.array(math.log2(self.rope_base), mx.float32) if self.rope_base is not None else None
        self.qkv_proj, self.qkv_cuts = self._pack_qkv()
        self.q8_fast_peak = _qwen_env_flag("DEEPINFER_Q8_FAST_PEAK")

    def _pack_qkv(self):
        # Aligned affine-Q4 projections can share one resident weight buffer.
        # Keep the original per-projection views for the wider GEMM path.
        projections = (self.q_proj, self.k_proj, self.v_proj)
        q = projections[0]
        if not all(p.s is not None and p.b is not None and p.w.shape[0] % 32 == 0
                   and p.w.dtype == q.w.dtype and p.w.shape[1:] == q.w.shape[1:]
                   and p.s.dtype == q.s.dtype and p.b.dtype == q.b.dtype for p in projections):
            return None, None
        widths = [p.w.shape[0] for p in projections]
        data = {"qkv.weight": mx.concatenate([p.w for p in projections], axis=0),
                "qkv.scales": mx.concatenate([p.s for p in projections], axis=0),
                "qkv.biases": mx.concatenate([p.b for p in projections], axis=0)}
        packed = QwenLinear(data, "qkv")
        mx.eval(packed.w, packed.s, packed.b)
        start = 0
        for p, width in zip(projections, widths, strict=True):
            end = start + width
            p.w, p.s, p.b = packed.w[start:end], packed.s[start:end], packed.b[start:end]
            start = end
        return packed, (widths[0], widths[0] + widths[1])

    def project_qkv(self, x, *, decode=False):
        # The single-row matvec preserves its reduction geometry in the
        # packed matrix and saves two projection launches per layer.
        if decode and x.shape[0] == 1 and self.qkv_proj is not None:
            return mx.split(self.qkv_proj(x), self.qkv_cuts, axis=-1)
        return self.q_proj(x), self.k_proj(x), self.v_proj(x)

    def _rotate(self, x, position):
        if self.rope_inverse is None:
            return mx.fast.rope(x, self.a.head_dim, traditional=False, base=self.rope_base,
                                scale=1.0, offset=position)
        if self.rope_amplitude != 1.0:
            x = x * self.rope_amplitude
        # Multiply by inverse frequencies and use precise range reduction:
        # long-position phases must agree across Metal GPU generations.
        offsets = mx.array(position, mx.int32).reshape(-1)
        pairs = x.size // 2
        return _yarn_rope_kernel()(
            inputs=[x, self.rope_inverse, offsets],
            grid=(pairs, 1, 1), threadgroup=(min(256, pairs), 1, 1),
            output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

    def _prefill_qkv(self, x, rows, offset, *, per_prompt: bool = False):
        a = self.a
        L = x.shape[0] // rows
        if per_prompt:
            q, k, v = (p.short_prefill(x, rows) for p in (self.q_proj, self.k_proj, self.v_proj))
        else:
            q, k, v = self.project_qkv(x)
        q = q.reshape(rows, L, a.n_heads, a.head_dim)
        q = mx.fast.rms_norm(q, self.q_norm, a.rms_norm_eps).transpose(0, 2, 1, 3)
        k = k.reshape(rows, L, a.n_kv_heads, a.head_dim)
        k = mx.fast.rms_norm(k, self.k_norm, a.rms_norm_eps).transpose(0, 2, 1, 3)
        v = v.reshape(rows, L, a.n_kv_heads, a.head_dim).transpose(0, 2, 1, 3)
        return self._rotate(q, offset), self._rotate(k, offset), v

    def prefill_seq(self, x: mx.array, rows: int = 1, *, past=None, keep_append=False,
                    fork_mask=None, q8_slabs=None, q8_q_tile: int = 8) -> tuple[mx.array, mx.array, mx.array]:
        """Causal prefill of equal-length sequences; only projections see flattened rows."""
        a = self.a
        L = x.shape[0] // rows
        if q8_slabs is not None:
            offset = sum(sk.shape[2] for sk, _ in q8_slabs)
            q, k, v = self._prefill_qkv(x, rows, offset)
            o = Q8.direct_read_q8_prefill(q, k, v, q8_slabs, q_tile=q8_q_tile)
            o = o.transpose(0, 2, 1, 3).reshape(rows * L, a.n_heads * a.head_dim)
            return self.o_proj(o), k, v
        offset = 0 if past is None else past[0].shape[2]
        # PR #18: avoid crossing MLX M5 QMV/QMM boundary when flattening short prompts.
        per_prompt = rows > 1 and fork_mask is None and L <= _m5_short_prefill_limit()
        q, k, v = self._prefill_qkv(x, rows, offset, per_prompt=per_prompt)
        if fork_mask is not None:
            # Pack the query rows along time, not the batch axis: every
            # branch can address the same prefix, with private causal tails.
            def pack(t):
                return t.transpose(1, 0, 2, 3).reshape(1, t.shape[1], rows * L, a.head_dim)

            o = mx.fast.scaled_dot_product_attention(
                pack(q), mx.concatenate((past[0], pack(k)), axis=2), mx.concatenate((past[1], pack(v)), axis=2),
                scale=self.scale, mask=fork_mask)
            o = o.transpose(0, 2, 1, 3).reshape(rows * L, a.n_heads * a.head_dim)
            return self.o_proj(o), k, v

        append_k, append_v = k, v
        if past is not None:
            k = mx.concatenate([past[0], k], axis=2)
            v = mx.concatenate([past[1], v], axis=2)
        mask = "causal" if L > 1 else None
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(rows * L, a.n_heads * a.head_dim)
        out = self.o_proj.short_prefill(o, rows) if per_prompt else self.o_proj(o)
        return out, append_k if keep_append else k, append_v if keep_append else v

    def verify_block(self, x, k_cache, v_cache, position):
        """Causal attention over a tentative block written into free KV slots."""
        a = self.a
        q, k, v = self._prefill_qkv(x, 1, position)
        length = x.shape[0]
        end = position + length
        k_cache[:, :, position:end] = k.astype(mx.bfloat16)
        v_cache[:, :, position:end] = v.astype(mx.bfloat16)
        o = mx.fast.scaled_dot_product_attention(
            q, k_cache[:, :, :end], v_cache[:, :, :end], scale=self.scale, mask="causal")
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(length, a.n_heads*a.head_dim))

    def decode_step(
        self,
        x: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        pos: int | np.ndarray | RaggedCursor | PageCursor,
        *,
        prefix=None,
    ) -> mx.array:
        """Batched 1-token decode across B rows: supports both uniform `int` pos and ragged `pos_vec [B]`."""
        a = self.a
        B = x.shape[0]
        if isinstance(pos, np.ndarray):
            pos = RaggedCursor(pos, a.n_kv_heads)
        offset = pos if isinstance(pos, (int, np.integer)) else pos.offsets
        q, k, v = self.project_qkv(x, decode=True)
        if (B == 1 and a.head_dim == 128 and self.rope_inverse is None
                and q.dtype == k.dtype == self.q_norm.dtype == self.k_norm.dtype == mx.bfloat16):
            offsets = mx.array(offset, mx.int32).reshape(-1)
            q, k = _decode_qk_norm_rope(q, k, self.q_norm, self.k_norm, offsets,
                                         self.rope_log2, a.rms_norm_eps)
        else:
            q = q.reshape(B, 1, a.n_heads, a.head_dim)
            q = mx.fast.rms_norm(q, self.q_norm, a.rms_norm_eps).transpose(0, 2, 1, 3)
            k = k.reshape(B, 1, a.n_kv_heads, a.head_dim)
            k = mx.fast.rms_norm(k, self.k_norm, a.rms_norm_eps).transpose(0, 2, 1, 3)
            q, k = self._rotate(q, offset), self._rotate(k, offset)
        v = v.reshape(B, 1, a.n_kv_heads, a.head_dim).transpose(0, 2, 1, 3)

        return self._attend_decode(q, k, v, k_cache, v_cache, pos, prefix)

    def resident_decode_step(self, h, in_norm, k_cache, v_cache, pos, *, prefix=None):
        a = self.a
        packed = self.qkv_proj
        if (packed is None or self.rope_inverse is not None or a.head_dim != 128
                or packed.s.dtype != mx.bfloat16
                or self.q_norm.dtype != mx.bfloat16 or self.k_norm.dtype != mx.bfloat16):
            return self.decode_step(mx.fast.rms_norm(h, in_norm, a.rms_norm_eps),
                                    k_cache, v_cache, pos, prefix=prefix)
        if isinstance(pos, np.ndarray):
            pos = RaggedCursor(pos, a.n_kv_heads)
        offset = pos if isinstance(pos, (int, np.integer)) else pos.offsets
        q, k, v = _resident_decode_front(
            h, in_norm, (packed.w, packed.s, packed.b), self.qkv_cuts,
            self.q_norm, self.k_norm, mx.array(offset, mx.int32).reshape(-1),
            self.rope_log2, a.rms_norm_eps)
        return self._attend_decode(q, k, v, k_cache, v_cache, pos, prefix)

    def _attend_decode(self, q, k, v, k_cache, v_cache, pos, prefix):
        a, B = self.a, q.shape[0]
        if isinstance(pos, PageCursor):
            o = pos.attend(q, k, v, k_cache, v_cache, prefix=prefix)
        elif k_cache.dtype == mx.uint32:
            if isinstance(pos, (int, np.integer)):
                p = int(pos)
                k_cache[:, :, p:p+1], v_cache[:, :, p:p+1] = Q8.quantize_pair(k, v)
                positions = mx.full((B,), p, mx.int32)
                physical = mx.arange(B, dtype=mx.int32)
                length = p + 1
            else:
                cursor = pos
                packed_k, packed_v = Q8.quantize_pair(k, v)
                k_cache[cursor.write] = packed_k.squeeze(2)
                v_cache[cursor.write] = packed_v.squeeze(2)
                positions, physical, length = cursor.offsets, cursor.write[0].reshape(-1), cursor.limit
            o = Q8.attention(q, k_cache, v_cache, positions, physical, length,
                             fast_peak=self.q8_fast_peak)
        elif isinstance(pos, (int, np.integer)):
            p = int(pos)
            k_cache[:, :, p : p + 1, :] = k.astype(mx.bfloat16)
            v_cache[:, :, p : p + 1, :] = v.astype(mx.bfloat16)
            o = mx.fast.scaled_dot_product_attention(
                q, k_cache[:, :, : p + 1, :], v_cache[:, :, : p + 1, :], scale=self.scale
            )
        else:
            cursor = pos
            k_cache[cursor.write] = k.squeeze(2).astype(mx.bfloat16)
            v_cache[cursor.write] = v.squeeze(2).astype(mx.bfloat16)
            if isinstance(cursor, RollingCursor):
                o = cursor.attend(q, k_cache, v_cache, self.scale)
            else:
                o = mx.fast.scaled_dot_product_attention(
                    q, k_cache[:, :, :cursor.limit, :], v_cache[:, :, :cursor.limit, :],
                    scale=self.scale, mask=cursor.mask
                )
        o = o.transpose(0, 2, 1, 3).reshape(B, a.n_heads * a.head_dim)
        return self.o_proj(o)


@lru_cache(maxsize=4)
def _moe_mix_kernel(ordered=False, residual=False):
    """Fuse FP32 route weighting, ordered top-k reduction and BF16 output."""
    return mx.fast.metal_kernel(
        name=f"qwen_route_mix_{int(ordered)}_{int(residual)}",
        input_names=["values", "weights"] + (["inverse"] if ordered else []) + (["skip"] if residual else []),
        output_names=["mixed"],
        source="""
            uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
            uint width = values_shape[2], k = values_shape[1];
            float acc = 0.0f;
            for (uint j = 0; j < k; ++j) {
                uint pair = row * k + j;
                #if REORDER
                uint src = inverse[pair];
                #else
                uint src = pair;
                #endif
                acc += float(values[src * width + d]) * weights[pair];
            }
            uint dest = row * width + d;
            bfloat16_t v = bfloat16_t(acc);
            #if RESIDUAL
            v = bfloat16_t(float(v) + float(skip[dest]));
            #endif
            mixed[dest] = v;
        """, header=f"#define REORDER {int(ordered)}\n#define RESIDUAL {int(residual)}\n#pragma clang fp contract(off)\n")


_EXPERT_VOTES = """
inline ulong expert_votes(const device uint* slots, uint expert, uint lane, uint pairs) {
    uint low = lane < pairs ? slots[lane] : ~0u;
    ulong lo = uint(simd_vote::vote_t(simd_ballot(low == expert)));
    if (pairs <= 32) return lo;
    uint high = lane + 32 < pairs ? slots[lane + 32] : ~0u;
    ulong hi = uint(simd_vote::vote_t(simd_ballot(high == expert)));
    return lo | (hi << 32);
}

inline uint first_pair(ulong mask) {
    uint low = uint(mask);
    return low ? ctz(low) : 32 + ctz(uint(mask >> 32));
}
"""


@lru_cache(maxsize=1)
def _q4_decode_plan_kernel():
    """Group up to four rows that read the same expert weight tile."""
    return mx.fast.metal_kernel(
        name="qwen_q4_decode_plan",
        input_names=["slots"],
        output_names=["plan"],
        source="""
            uint pair = threadgroup_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x;
            uint expert = slots[pair];
            constexpr uint WORDS = (PAIRS + 31) / 32;
            uint mask[WORDS];
            for (uint i = 0; i < WORDS; ++i) {
                uint candidate = i * 32 + lane;
                bool same = candidate < PAIRS && slots[candidate] == expert;
                mask[i] = uint(simd_vote::vote_t(simd_ballot(same)));
            }
            if (lane == 0) {
                uint word = pair >> 5, bit = pair & 31;
                uint before = popcount(mask[word] & ((1u << bit) - 1));
                for (uint i = 0; i < word; ++i) {
                    before += popcount(mask[i]);
                    mask[i] = 0;
                }
                mask[word] &= ~0u << bit;
                device uint* group = plan + pair * 4;
                for (uint i = 0; i < 4; ++i) group[i] = PAIRS;
                if (before % 4 == 0) {
                    for (uint i = 0; i < 4; ++i) {
                        while (word < WORDS && !mask[word]) ++word;
                        if (word == WORDS) break;
                        group[i] = word * 32 + ctz(mask[word]);
                        mask[word] &= mask[word] - 1;
                    }
                }
            }
        """)


def _q4_decode_plan(slots):
    pairs = slots.size
    return _q4_decode_plan_kernel()(
        inputs=[slots], template=[("PAIRS", pairs)], grid=(pairs * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(pairs, 4)], output_dtypes=[mx.uint32])[0]


@lru_cache(maxsize=2)
def _shared_gate_up_kernel(planned=False):
    """One physical expert owns all its routed rows, in original pair order."""
    return mx.fast.metal_kernel(
        name=f"qwen_shared_gate_up_q4_{int(planned)}",
        input_names=["x", "slots", "packed", "scales", "biases", "silu"] + (["plan"] if planned else []),
        output_names=["activated"],
        header=f"#define PLANNED {int(planned)}\n" + _EXPERT_VOTES,
        source="""
            uint pair = threadgroup_position_in_grid.y;
            uint lane = thread_position_in_threadgroup.x & 31;
            uint expert = slots[pair];
            #if PLANNED
            const device uint* recorded = plan + pair * 4;
            if (recorded[0] >= ROWS * 8) return;
            constexpr uint FANOUT = 4;
            #else
            ulong mask = expert_votes(slots, expert, lane, ROWS * 8);
            if (first_pair(mask) != pair) return;
            constexpr uint FANOUT = ROWS;
            #endif
            uint col = (thread_position_in_grid.x >> 5) * 2;
            float acc[FANOUT][4] = {};
            for (uint d = lane * 16; d < DIM; d += 512) {
                // Each SIMD lane loads the packed weights once, regardless of fan-out.
                uint2 bits[4];
                float scale[4], bias[4];
                for (uint j = 0; j < 4; ++j) {
                    size_t row = size_t(expert) * (2 * HIDDEN) + col + (j & 1) + (j >> 1) * HIDDEN;
                    bits[j] = reinterpret_cast<const device uint2*>(packed)[row * (DIM / 16) + d / 16];
                    scale[j] = float(scales[row * (DIM / 64) + d / 64]);
                    bias[j] = float(biases[row * (DIM / 64) + d / 64]);
                }
                #if PLANNED
                for (uint i = 0; i < FANOUT && recorded[i] < ROWS * 8; ++i) {
                    uint r = recorded[i] / 8;
                #else
                ulong remaining = mask;
                for (uint i = 0; i < FANOUT && remaining; ++i) {
                    uint r = first_pair(remaining) / 8;
                    remaining &= remaining - 1;
                #endif
                    float sums[4] = {};
                    float sum = 0;
                    for (uint g = 0; g < 4; ++g) {
                        float4 v = float4(reinterpret_cast<const device bfloat4*>(x)[r * (DIM / 4) + d / 4 + g]);
                        sum += v.x + v.y + v.z + v.w;
                        // Scale the activation once instead of shifting every weight nibble.
                        // The affine bias above uses the original, unscaled sum.
                        v *= float4(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
                        for (uint j = 0; j < 4; ++j) {
                            uint word = bits[j][g >> 1] >> (16 * (g & 1));
                            float4 q = float4(uint4(word) & uint4(15, 240, 3840, 61440));
                            sums[j] += dot(v, q);
                        }
                    }
                    for (uint j = 0; j < 4; ++j)
                        acc[i][j] += scale[j] * sums[j] + bias[j] * sum;
                }
            }
            #if PLANNED
            for (uint i = 0; i < FANOUT && recorded[i] < ROWS * 8; ++i) {
                uint dest = recorded[i];
            #else
            for (uint i = 0; i < FANOUT && mask; ++i) {
                uint dest = first_pair(mask);
                mask &= mask - 1;
            #endif
                for (uint j = 0; j < 2; ++j) {
                    bfloat g = bfloat(simd_sum(acc[i][j]));
                    bfloat u = bfloat(simd_sum(acc[i][j+2]));
                    if (!lane) {
                        activated[dest * HIDDEN + col + j] = silu[as_type<ushort>(g)] * u;
                    }
                }
            }
        """)


@lru_cache(maxsize=1)
def _silu_table():
    # Preserve both BF16 roundings, including MLX's sigmoid implementation.
    return nn.silu(mx.arange(65536, dtype=mx.uint16).view(mx.bfloat16))


def _shared_gate_up(x, slots, projection, plan=None):
    rows, dim = x.shape[0], x.shape[-1]
    hidden = projection[0].shape[1] // 2
    return _shared_gate_up_kernel(plan is not None)(
        inputs=[x, slots, *projection[:3], _silu_table()] + ([] if plan is None else [plan]),
        template=[("ROWS", rows), ("DIM", dim), ("HIDDEN", hidden)],
        grid=(hidden * 16, rows * 8, 1), threadgroup=(64, 1, 1),
        output_shapes=[(rows, 8, 1, hidden)], output_dtypes=[mx.bfloat16])[0]


@lru_cache(maxsize=2)
def _down_mix_kernel(add_residual=False):
    """Eight SIMD groups share an output tile, one per routed expert."""
    return mx.fast.metal_kernel(
        name="qwen_q4_down_mix_residual" if add_residual else "qwen_q4_down_mix",
        input_names=["act", "slots", "weights", "packed", "scales", "biases"] + (["residual"] if add_residual else []),
        header=f"#define ADD_RESIDUAL {int(add_residual)}\n",
        output_names=["mixed"],
        source="""
            uint row = threadgroup_position_in_grid.y;
            uint tid = thread_position_in_threadgroup.x;
            uint expert = tid >> 5, lane = tid & 31;
            uint pair = row * 8 + expert;
            uint col = threadgroup_position_in_grid.x * TILE;
            size_t start = size_t(slots[pair]) * DIM + col;
            float acc[TILE] = {};
            for (uint d = lane * 8; d < HIDDEN; d += 256) {
                uint offset = (pair * HIDDEN + d) / 4;
                float4 a = float4(reinterpret_cast<const device bfloat4*>(act)[offset]);
                float4 b = float4(reinterpret_cast<const device bfloat4*>(act)[offset + 1]);
                float sum = (a.x+a.y+a.z+a.w) + (b.x+b.y+b.z+b.w);
                a *= float4(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
                b *= float4(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
                for (uint j = 0; j < TILE; ++j) {
                    uint word = packed[(start+j) * (HIDDEN/8) + d/8];
                    uint4 lo = uint4(word) & uint4(15,240,3840,61440);
                    uint4 hi = uint4(word >> 16) & uint4(15,240,3840,61440);
                    size_t group = (start+j) * (HIDDEN/64) + d/64;
                    float dotp = dot(a,float4(lo)) + dot(b,float4(hi));
                    acc[j] += dotp * float(scales[group]) + sum * float(biases[group]);
                }
            }
            threadgroup float partial[8][TILE];
            for (uint j = 0; j < TILE; ++j) {
                bfloat value = bfloat(simd_sum(acc[j]));
                if (lane == j) partial[expert][j] = float(value) * weights[pair];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < TILE) {
                float result = 0;
                for (uint e = 0; e < 8; ++e) result += partial[e][tid];
                uint dest = row * DIM + col + tid;
                bfloat value = bfloat(result);
                #if ADD_RESIDUAL
                value = residual[dest] + value;
                #endif
                mixed[dest] = value;
            }
        """)


def _single_down_mix(act, slots, weights, projection, tile=4, *, residual=None):
    rows, hidden = act.shape[0], act.shape[-1]
    dim = projection[0].shape[1]
    return _down_mix_kernel(residual is not None)(
        inputs=[act, slots, weights, *projection[:3]] + ([] if residual is None else [residual]),
        template=[("HIDDEN", hidden), ("DIM", dim), ("TILE", tile)],
        grid=(dim // tile * 256, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, dim)], output_dtypes=[mx.bfloat16])[0]


@lru_cache(maxsize=3)
def _shared_down_kernel(weighted, planned=False):
    """Load each selected Q4 down tile once for every row that selected it."""
    return mx.fast.metal_kernel(
        name=f"qwen_shared_down_{int(weighted)}_{int(planned)}",
        input_names=(["act", "slots"] + (["weights"] if weighted else [])
                     + ["packed", "scales", "biases"] + (["plan"] if planned else [])),
        output_names=["partial"],
        header=f"#define WEIGHTED {int(weighted)}\n#define PLANNED {int(planned)}\n" + _EXPERT_VOTES,
        source="""
            uint pair = threadgroup_position_in_grid.y;
            uint lane = thread_position_in_threadgroup.x & 31;
            uint slot = slots[pair];
            #if PLANNED
            const device uint* recorded = plan + pair * 4;
            if (recorded[0] >= ROWS * 8) return;
            constexpr uint FANOUT = 4;
            #else
            ulong mask = expert_votes(slots, slot, lane, ROWS * 8);
            if (first_pair(mask) != pair) return;
            constexpr uint FANOUT = ROWS;
            #endif
            uint col = (thread_position_in_grid.x >> 5) * TILE;
            size_t start = size_t(slot) * DIM + col;
            float acc[FANOUT][TILE] = {};
            for (uint d = lane * 8; d < HIDDEN; d += 256) {
                uint words[TILE];
                float scale[TILE], bias[TILE];
                for (uint j = 0; j < TILE; ++j) {
                    words[j] = packed[(start+j) * (HIDDEN/8) + d/8];
                    size_t group = (start+j) * (HIDDEN/64) + d/64;
                    scale[j] = float(scales[group]);
                    bias[j] = float(biases[group]);
                }
                #if PLANNED
                for (uint i = 0; i < FANOUT && recorded[i] < ROWS * 8; ++i) {
                    uint offset = (recorded[i] * HIDDEN + d) / 4;
                #else
                ulong remaining = mask;
                for (uint i = 0; i < FANOUT && remaining; ++i) {
                    uint offset = (first_pair(remaining) * HIDDEN + d) / 4;
                    remaining &= remaining - 1;
                #endif
                    float4 a = float4(reinterpret_cast<const device bfloat4*>(act)[offset]);
                    float4 b = float4(reinterpret_cast<const device bfloat4*>(act)[offset + 1]);
                    float sum = (a.x+a.y+a.z+a.w) + (b.x+b.y+b.z+b.w);
                    a *= float4(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
                    b *= float4(1.0f, 1.0f/16, 1.0f/256, 1.0f/4096);
                    for (uint j = 0; j < TILE; ++j) {
                        uint4 lo = uint4(words[j]) & uint4(15,240,3840,61440);
                        uint4 hi = uint4(words[j] >> 16) & uint4(15,240,3840,61440);
                        float dotp = dot(a,float4(lo)) + dot(b,float4(hi));
                        acc[i][j] += dotp * scale[j] + sum * bias[j];
                    }
                }
            }
            #if PLANNED
            for (uint i = 0; i < FANOUT && recorded[i] < ROWS * 8; ++i) {
                uint dest = recorded[i];
            #else
            for (uint i = 0; i < FANOUT && mask; ++i) {
                uint dest = first_pair(mask);
                mask &= mask - 1;
            #endif
                for (uint j = 0; j < TILE; ++j) {
                    bfloat value = bfloat(simd_sum(acc[i][j]));
                    if (lane == 0) {
                        #if WEIGHTED
                        partial[dest * DIM + col + j] = float(value) * weights[dest];
                        #else
                        partial[dest * DIM + col + j] = value;
                        #endif
                    }
                }
            }
        """)


@lru_cache(maxsize=1)
def _ordered_route_sum_kernel():
    """The single-row down kernel's FP32 pair reduction, over multiple rows."""
    return mx.fast.metal_kernel(
        name="qwen_ordered_route_sum", input_names=["partial"], output_names=["mixed"],
        source="""
            uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
            uint width = partial_shape[2];
            float sum = 0.0f;
            for (uint e = 0; e < 8; ++e) sum += partial[(row * 8 + e) * width + d];
            mixed[row * width + d] = bfloat(sum);
        """)


def _down_mix(act, slots, weights, projection, tile=8, plan=None, *, ordered=False):
    rows, hidden = act.shape[0], act.shape[-1]
    dim = projection[0].shape[1]
    partial = _shared_down_kernel(weights is not None, plan is not None)(
        inputs=([act, slots] + ([] if weights is None else [weights])
                + list(projection[:3]) + ([] if plan is None else [plan])),
        template=[("HIDDEN", hidden), ("DIM", dim), ("TILE", tile), ("ROWS", rows)],
        grid=(dim // tile * 32, rows * 8, 1), threadgroup=(64, 1, 1),
        output_shapes=[(rows, 8, dim)], output_dtypes=[mx.bfloat16 if weights is None else mx.float32])[0]
    if weights is None:
        return partial
    if ordered:
        return _ordered_route_sum_kernel()(inputs=[partial], grid=(dim, rows, 1),
                                           threadgroup=(min(256, dim), 1, 1),
                                           output_shapes=[(rows, dim)], output_dtypes=[mx.bfloat16])[0]
    return partial.sum(axis=1).astype(mx.bfloat16)


@lru_cache(maxsize=1)
def _prefill_swiglu():
    return mx.compile(lambda g, u: nn.silu(g) * u, shapeless=True)


def _qwen_moe_group_ffn(xr: mx.array, rhs: mx.array, wk: mx.array | None, p1, p3, p2, *,
                       grouped=True, residual=None, inverse=None, decode=False) -> mx.array:
    """Qwen3 SwiGLU with flattened sorted pairs or direct [batch, top_k] indexing."""
    plan = None
    if (not grouped and p3 is None and p1[3] == 4 and xr.dtype == mx.bfloat16
            and (rhs.shape[0] in (1, 2, 3, 4, 8, 16) or (decode and 5 <= rhs.shape[0] <= 32))
            and rhs.shape[1] == 8
            and xr.shape[-1] % 512 == 0 and p1[0].shape[1] % 8 == 0):
        plan = _q4_decode_plan(rhs) if rhs.shape[0] > 8 else None
        act = _shared_gate_up(xr, rhs, p1, plan)
    else:
        g = mx.gather_qmm(xr, *p1[:3], rhs_indices=rhs, transpose=True, group_size=F.GROUP, bits=p1[3], sorted_indices=grouped)
        if p3 is None:
            g, u = mx.split(g, 2, axis=-1)
        else:
            u = mx.gather_qmm(xr, *p3[:3], rhs_indices=rhs, transpose=True, group_size=F.GROUP, bits=p3[3], sorted_indices=grouped)
        act = (_prefill_swiglu()(g, u) if grouped else nn.silu(g) * u).astype(xr.dtype)
    if (not grouped and 1 <= rhs.shape[0] <= 4 and rhs.shape[1] == 8 and act.dtype == mx.bfloat16 and p2[3] == 4
            and act.shape[-1] == 768 and p2[0].shape[1] == 2048):
        if rhs.shape[0] == 1:
            return _single_down_mix(act, rhs, wk, p2, residual=residual)
        return _down_mix(act, rhs, wk, p2)
    if (not grouped and (rhs.shape[0] in (8, 16) or (decode and 5 <= rhs.shape[0] <= 32))
            and rhs.shape[1] == 8 and act.dtype == mx.bfloat16
            and act.shape[-1] == 768 and p2[0].shape[1] == 2048 and p2[3] == 4):
        # Four columns leave more active threadgroups in flight on wide waves.
        tile = 4 if rhs.shape[0] > 16 else 8
        o = _down_mix(act, rhs, None, p2, tile=tile, plan=plan)
    else:
        o = mx.gather_qmm(act, *p2[:3], rhs_indices=rhs, transpose=True, group_size=F.GROUP, bits=p2[3], sorted_indices=grouped)
    values = o.reshape(-1, o.shape[-1])
    if grouped and inverse is None:
        return values if wk is None else wk * values.astype(mx.float32)

    rows, k = rhs.shape if inverse is None else wk.shape
    width = values.shape[-1]
    if xr.dtype == mx.bfloat16:
        inputs = [values.reshape(rows, k, width), wk]
        if inverse is not None:
            inputs.append(inverse)
        if residual is not None:
            inputs.append(residual)
        return _moe_mix_kernel(inverse is not None, residual is not None)(
            inputs=inputs, grid=(width, rows, 1),
            threadgroup=(min(width, 256), 1, 1), output_shapes=[(rows, width)],
            output_dtypes=[mx.bfloat16])[0]
    weighted = wk * values.astype(mx.float32)
    return weighted.reshape(rows, k, width).sum(axis=1).astype(xr.dtype)


def _route_topk(logits, k, normalize):
    probs = mx.softmax(logits.astype(mx.float32), axis=-1)
    idx = mx.argpartition(-probs, kth=k - 1, axis=-1)[:, :k]
    w = mx.take_along_axis(probs, idx, axis=-1)
    if normalize:
        w = w / mx.sum(w, axis=-1, keepdims=True)
    return w, idx


@lru_cache(maxsize=8)
def _route_slots_kernel(normalize=False, grouped=False, fused_softmax=False):
    """One SIMD group per row; optionally normalize logits in the selector."""
    return mx.fast.metal_kernel(
        name=f"qwen_route_slots_{int(normalize)}_{int(grouped)}_{int(fused_softmax)}",
        header=(f"#define NORMALIZE {int(normalize)}\n#define GROUPED {int(grouped)}\n"
                f"#define LOGITS {int(fused_softmax)}\n"),
        input_names=["scores", "slots"],
        output_names=["weights", "physical"] + (["owners", "inverse"] if grouped else []),
        source="""
            uint tid = thread_position_in_threadgroup.x, lane = tid & 31;
            #if GROUPED
            uint row = tid >> 5;
            threadgroup uint chosen[64];
            #else
            uint row = threadgroup_position_in_grid.x;
            #endif
            float p[4], selected = 0, total = 0;
            // Match MLX's four consecutive reads per lane, including the
            // FP32 denominator and probability rounding before Top-8.
            for (uint j = 0; j < 4; ++j)
                p[j] = float(scores[row*128+lane*4+j]);
            #if LOGITS
            float maximum = simd_max(max(max(p[0],p[1]),max(p[2],p[3])));
            float denom = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                p[j] = fast::exp(p[j]-maximum);
                denom += p[j];
            }
            float inv = 1.0f/simd_sum(denom);
            for (uint j = 0; j < 4; ++j) p[j] *= inv;
            #endif
            for (uint i = 0; i < 8; ++i) {
                float best = simd_max(max(max(p[0], p[1]), max(p[2], p[3])));
                total += best;
                uint id = 128;
                for (uint j = 0; j < 4; ++j)
                    if (p[j] == best) id = min(id, lane * 4 + j);
                id = simd_min(id);
                if (lane == i) {
                    selected = best;
                    #if GROUPED
                    chosen[row * 8 + i] = slots[id];
                    #else
                    physical[row * 8 + i] = slots[id];
                    #endif
                }
                for (uint j = 0; j < 4; ++j)
                    if (lane * 4 + j == id) p[j] = -INFINITY;
            }
            #if NORMALIZE
            selected /= total;
            #endif
            if (lane < 8) weights[row * 8 + lane] = selected;
            #if GROUPED
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64) {
                uint expert = chosen[tid], rank = 0;
                for (uint j = 0; j < 64; ++j)
                    rank += chosen[j] < expert || (chosen[j] == expert && j < tid);
                physical[rank] = expert;
                owners[rank] = tid >> 3;
                inverse[tid] = rank;
            }
            #endif
        """)


def _route_eight(logits, slots, normalize):
    rows = logits.shape[0]
    return _route_slots_kernel(normalize, fused_softmax=True)(
        inputs=[logits, slots], grid=(rows * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(rows, 8), (rows, 8)], output_dtypes=[mx.float32, mx.uint32])


def _route_sorted_eight(logits, slots, normalize):
    return _route_slots_kernel(normalize, grouped=True, fused_softmax=True)(
        inputs=[logits, slots], grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(8, 8), (64,), (64,), (64,)],
        output_dtypes=[mx.float32, mx.uint32, mx.uint32, mx.uint32])


def _qwen_env_flag(name: str) -> bool:
    import os
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def make_qwen_replay_record(
    *,
    mode: str,
    step: int,
    layer: int,
    layer_key: str,
    row: int,
    logical_experts: list[int],
    route_weights: list[float],
    physical_slots: list[int],
    gather_qmm_shape: list[int] | None,
    reduction_order: list[list[int]],
    top2_logit_margin: float | None = None,
    boundary_logit_margin: float | None = None,
    wave: int = 0,
    token_id: int | None = None,
) -> dict:
    """Build schema-v1 #05 routing-replay JSONL record matching DeepSeek `batch.py`."""
    return {
        "schema_version": 1,
        "model_family": "qwen",
        "mode": mode,
        "step": int(step),
        "layer": int(layer),
        "layer_key": str(layer_key),
        "row": int(row),
        "wave": int(wave),
        "logical_experts": [int(x) for x in logical_experts],
        "route_weights": [float(x) for x in route_weights],
        "physical_slots": [int(x) for x in physical_slots],
        "gather_qmm_shape": [int(x) for x in gather_qmm_shape] if gather_qmm_shape is not None else None,
        "reduction_order": [[int(e), int(rk)] for e, rk in reduction_order],
        "top2_logit_margin": float(top2_logit_margin) if top2_logit_margin is not None else None,
        "boundary_logit_margin": float(boundary_logit_margin) if boundary_logit_margin is not None else None,
        "token_id": int(token_id) if token_id is not None else None,
    }


def _resident_ffn_invariant(h, logits, slots, k, normalize, projections, residual=None,
                            *, recorder=None, step=0, layer=0, layer_key="L00", wave=0):
    """Batch-invariant resident MoE (#05): `sorted_indices=False` + canonical `(expert, rank)` f32 sum."""
    w, idx = _route_topk(logits, k, normalize)
    rows = h.shape[0]
    gate, up, down = projections
    # Run unsorted physical-slot gather_qmm so batch size/order/slot layout cannot alter tiling.
    rhs = slots[idx]
    xr = h[:, None, None, :]
    if up is None:
        gu = mx.gather_qmm(
            xr, *gate[:3], rhs_indices=rhs, transpose=True,
            group_size=F.GROUP, bits=gate[3], sorted_indices=False,
        )
        g, u = mx.split(gu, 2, axis=-1)
        act = (mx.sigmoid(g) * g * u).astype(h.dtype)
    else:
        g = mx.gather_qmm(
            xr, *gate[:3], rhs_indices=rhs, transpose=True,
            group_size=F.GROUP, bits=gate[3], sorted_indices=False,
        )
        u = mx.gather_qmm(
            xr, *up[:3], rhs_indices=rhs, transpose=True,
            group_size=F.GROUP, bits=up[3], sorted_indices=False,
        )
        act = (mx.sigmoid(g) * g * u).astype(h.dtype)
    pair_out = mx.gather_qmm(
        act, *down[:3], rhs_indices=rhs, transpose=True,
        group_size=F.GROUP, bits=down[3], sorted_indices=False,
    ).squeeze(2).astype(mx.float32)

    idx_np = np.asarray(idx, dtype=np.int32)
    w_np = np.asarray(w.astype(mx.float32), dtype=np.float32)
    rhs_np = np.asarray(rhs, dtype=np.int32)
    p_np = np.asarray(pair_out, dtype=np.float32)
    out_np = np.zeros((rows, h.shape[-1]), dtype=np.float32)
    logits_np = np.asarray(logits.astype(mx.float32), dtype=np.float32) if recorder is not None else None
    for r in range(rows):
        # Canonical ascending (logical_expert, original_route_rank) accumulation order.
        order = sorted(range(k), key=lambda rk: (int(idx_np[r, rk]), rk))
        acc = out_np[r]
        for rk in order:
            acc += p_np[r, rk] * w_np[r, rk]
        if recorder is not None:
            sorted_l = np.sort(logits_np[r])[::-1]
            top2_m = float(sorted_l[0] - sorted_l[1]) if len(sorted_l) >= 2 else None
            bnd_m = float(sorted_l[k - 1] - sorted_l[k]) if len(sorted_l) > k else None
            recorder(make_qwen_replay_record(
                mode="invariant",
                step=step,
                layer=layer,
                layer_key=layer_key,
                row=r,
                wave=wave,
                logical_experts=idx_np[r].tolist(),
                route_weights=w_np[r].tolist(),
                physical_slots=rhs_np[r].tolist(),
                gather_qmm_shape=[rows * k, 1, int(h.shape[-1])],
                reduction_order=[[int(idx_np[r, rk]), rk] for rk in order],
                top2_logit_margin=top2_m,
                boundary_logit_margin=bnd_m,
            ))
    out = mx.array(out_np, dtype=mx.float32)
    if residual is not None:
        out = out + residual.astype(mx.float32)
    return out.astype(h.dtype)


def _resident_ffn(h, logits, slots, k, normalize, projections, residual=None, *, decode=False,
                  invariant: bool | None = None, grouped_helper: bool | None = None,
                  recorder=None, step: int = 0, layer: int = 0, layer_key: str = "L00", wave: int = 0):
    use_inv = _qwen_env_flag("QWEN_INVARIANT_MOE") if invariant is None else bool(invariant)
    if use_inv:
        return _resident_ffn_invariant(
            h, logits, slots, k, normalize, projections, residual=residual,
            recorder=recorder, step=step, layer=layer, layer_key=layer_key, wave=wave,
        )
    use_grp = _qwen_env_flag("DEEPINFER_QWEN_GROUPED_FFN") if grouped_helper is None else bool(grouped_helper)
    if use_grp and h.shape[0] >= 8:
        from deepinfer_mac.expert_control import resident_moe_grouped_ffn

        w, idx = _route_topk(logits, k, normalize)
        gate, up, down = projections
        rhs = slots[idx]
        out, _info = resident_moe_grouped_ffn(
            h, rhs, w, gate, down, p_up=up, residual=residual, group_size=F.GROUP
        )
        return out
    if ((h.shape[0] == 16 or (decode and 9 <= h.shape[0] <= 32))
            and h.shape[1] == 2048 and h.dtype == mx.bfloat16 and k == 8 and logits.shape[-1] == 128):
        gate, up, down = projections
        if up is None and gate[3] == down[3] == 4 and down[0].shape[1:] == (2048, 96):
            # The SIMD top-eight selector also handles ragged wide waves.
            # It emits physical slots and normalized weights together, so
            # the shared Q4 projections can consume them without a gather.
            w, rhs = _route_eight(logits, slots, normalize)
            return _qwen_moe_group_ffn(h[:, None, None, :], rhs, w, *projections,
                                      grouped=False, residual=residual, decode=decode)
    if logits.shape[-1] == 128 and k == 8 and h.shape[0] <= 8:
        if h.shape[0] == 8 and h.dtype == mx.bfloat16:
            gate, up, down = projections
            if (h.shape[1] == 2048 and up is None and gate[3] == down[3] == 4
                    and down[0].shape[1:] == (2048, 96)):
                w, rhs = _route_eight(logits, slots, normalize)
                return _qwen_moe_group_ffn(h[:, None, None, :], rhs, w, *projections,
                                           grouped=False, residual=residual)
            w, rhs, owners, inverse = _route_sorted_eight(logits, slots, normalize)
            return _qwen_moe_group_ffn(h[owners][:, None, :], rhs, w, *projections,
                                      inverse=inverse, residual=residual)
        w, rhs = _route_eight(logits, slots, normalize)
        if h.shape[0] < 8:
            return _qwen_moe_group_ffn(h[:, None, None, :], rhs, w.reshape(-1, 1), *projections,
                                      grouped=False, residual=residual, decode=decode)
        rhs = rhs.reshape(-1)
    else:
        w, idx = _route_topk(logits, k, normalize)
        if h.shape[0] * k <= 64:
            # Broadcast each row inside gather_qmm, including short prefills.
            return _qwen_moe_group_ffn(h[:, None, None, :], slots[idx], w.reshape(-1, 1), *projections,
                                      grouped=False)
        rhs = slots[idx.reshape(-1)]
    order = mx.argsort(rhs)
    xr = h[order // k][:, None, :]
    if h.dtype == mx.bfloat16:
        inverse = mx.zeros_like(order)
        inverse[order] = mx.arange(order.size, dtype=order.dtype)
        # Read the sorted projections in router order, weighting and reducing
        # directly to [rows, hidden] instead of scattering the FP32 pairs.
        return _qwen_moe_group_ffn(xr, rhs[order], w, *projections, inverse=inverse)
    grouped = _qwen_moe_group_ffn(xr, rhs[order], w.reshape(-1)[order, None], *projections)
    # Restore router order: repeated-index atomic adds can round
    # differently on each prefill and change later greedy tokens.
    out = mx.zeros_like(grouped)
    out[order] = grouped
    return out.reshape(h.shape[0], k, -1).sum(axis=1).astype(h.dtype)


# Decode has a fixed shape; avoid caching a graph per prompt length.
@mx.compile
def _resident_decode(h, logits, slots, k, normalize, projections, residual=None):
    return _resident_ffn(h, logits, slots, k, normalize, projections, residual, decode=True)


@lru_cache(maxsize=1)
def _residual_rms_kernel():
    """Residual add and post-attention RMSNorm with MLX's four-read reduction."""
    return mx.fast.metal_kernel(
        name="qwen_residual_rms", input_names=["skip", "attn", "weight", "eps"],
        output_names=["residual", "normed"], source="""
            uint row = threadgroup_position_in_grid.y;
            uint tid = thread_position_in_threadgroup.x, lane = tid&31, sg = tid>>5;
            size_t base = size_t(row)*2048+tid*4;
            float x[4], sumsq = 0.0f;
            for (uint j = 0; j < 4; ++j) {
                bfloat16_t r = bfloat16_t(float(skip[base+j])+float(attn[base+j]));
                residual[base+j] = r;
                x[j] = float(r);
                sumsq += x[j]*x[j];
            }
            sumsq = simd_sum(sumsq);
            threadgroup float sums[32], inverse;
            if (!sg) sums[lane] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!lane) sums[sg] = sumsq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!sg) {
                float ss = simd_sum(sums[lane]);
                if (!lane) inverse = metal::precise::rsqrt(ss/2048.0f+eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0; j < 4; ++j)
                normed[base+j] = bfloat16_t(float(weight[tid*4+j])*float(bfloat16_t(x[j]*inverse)));
        """)


def _residual_rms(h, attention, weight, eps):
    return _residual_rms_kernel()(
        inputs=[h, attention, weight, mx.array(eps, mx.float32)],
        grid=(512, h.shape[0], 1), threadgroup=(512, 1, 1),
        output_shapes=[h.shape, h.shape], output_dtypes=[mx.bfloat16, mx.bfloat16])


@mx.compile
def _resident_post_decode(h, attention, weight, eps, gate, slots, normalize, projections):
    residual, normed = _residual_rms(h, attention, weight, eps)
    logits = _qwen_linear(normed, *gate)
    return _resident_ffn(normed, logits, slots, 8, normalize, projections, residual, decode=True)


@partial(mx.compile, shapeless=True)
def _reduce_streamed_pairs(pairs, weights):
    return (pairs.astype(mx.float32) * weights[..., None]).sum(axis=1).astype(pairs.dtype)


def _projection_window(projections, lo, hi):
    return tuple(None if p is None else (*(x[lo:hi] for x in p[:3]), p[3]) for p in projections)


def _projection_take(projections, take):
    """The slots `take`, gathered into compact arrays (a copy of those slots' weights)."""
    return tuple(None if p is None else (*(x[take] for x in p[:3]), p[3]) for p in projections)


def _wide_wave(rows, top_k, n_experts):
    """Waves the gather window applies to: the resident prefill width, with enough pairs for MLX to batch
    one launch over the layer's own experts (what the resident path gives it)."""
    return rows >= 64 and rows * top_k // n_experts >= 4


def _gather_window(projections, pair_slots):
    """Give a streamed group's sorted `gather_qmm` a launch that MLX batches.

    MLX picks the batched `gather_qmm_rhs` kernel only for `B >= 16` pairs with `B // E >= 4`, where `E` is
    the number of matrices in the weight array (`GatherQMM::eval_gpu`). Over a whole slab `E` is the slot
    count, so the kernel a group gets follows the cache size. Pass the group's slot span as a view when that
    satisfies the rule, otherwise its distinct slots gathered into a compact array; a group with too few
    pairs per slot is launched with every pair repeated. The batched kernel gives a pair the same bits
    whatever else is in the launch, so the caller keeps one copy of each. Returns
    `(projections, pair_slots, repeat)`.
    """
    b = int(pair_slots.size)
    if b >= 16 and b // int(projections[0][0].shape[0]) >= 4:
        return projections, pair_slots, 1
    lo, hi = int(pair_slots[0]), int(pair_slots[-1]) + 1
    if b >= 16 and b // (hi - lo) >= 4:
        return _projection_window(projections, lo, hi), (pair_slots - lo).astype(np.uint32), 1
    uniq, inverse = np.unique(pair_slots, return_inverse=True)
    repeat = max(-(-16 // b), -(-4 * int(uniq.size) // b))
    gathered = _projection_take(projections, mx.array(uniq.astype(np.uint32)))
    inverse = inverse.astype(np.uint32)
    return gathered, (inverse if repeat == 1 else np.repeat(inverse, repeat)), repeat


class _ActivationForecast:
    """Calibrate a next-layer router's score margin using its actual routes.

    Opt-in Phase 4 hook (`use_adaptive=True` or `DEEPINFER_ADAPTIVE_PREFETCH=1`)
    delegates to `deepinfer_mac.expert_control.AdaptiveForecastController` (#04).
    """

    def __init__(self, *, use_adaptive: bool | None = None, layer_key: str = "L00", controller=None):
        self.margin = 0.15
        self.pending = None
        self.predicted = self.matched = 0
        self.layer_key = layer_key
        self.use_adaptive = _qwen_env_flag("DEEPINFER_ADAPTIVE_PREFETCH") if use_adaptive is None else bool(use_adaptive)
        self._controller = controller
        if self.use_adaptive and self._controller is None:
            from deepinfer_mac.expert_control import AdaptiveForecastController

            self._controller = AdaptiveForecastController()

    def propose(self, scores, topk, limit, *, store=None, ahead: int = 1):
        if self.use_adaptive and self._controller is not None:
            plan = self._controller.propose(self.layer_key, scores, topk, limit, store=store, ahead=ahead)
            return plan.ids, plan.all_ranked
        order = np.argsort(-scores, kind="stable")
        rank = order[:topk]
        if topk == len(order):
            return rank[:limit].tolist(), rank.tolist()
        spread = max(float(scores[order[0]] - scores[order[min(15, len(order)-1)]]), 1e-6)
        gaps = (scores[rank] - scores[order[topk]]) / spread
        width = min(limit, max(min(4, topk), int(np.count_nonzero(gaps >= self.margin))))
        self.pending = rank, gaps, width
        return rank[:width].tolist(), rank.tolist()

    def observe(self, actual, *, wait_s: float = 0.0, lead_s: float = 0.0,
                absorbed_bytes: int = 0, wasted_bytes: int = 0):
        if self.use_adaptive and self._controller is not None:
            self._controller.observe(
                self.layer_key, actual,
                wait_s=wait_s, lead_s=lead_s,
                absorbed_bytes=absorbed_bytes, wasted_bytes=wasted_bytes,
            )
            st = self._controller.snapshot()["layers"].get(self.layer_key)
            if st is not None:
                self.predicted = st["predicted"]
                self.matched = st["matched"]
                self.margin = st["margin"]
            return
        if self.pending is None:
            return
        rank, gaps, width = self.pending
        selected = np.isin(rank, actual)
        self.predicted += width
        self.matched += int(selected[:width].sum())
        false_margin = float(gaps[~selected].max(initial=0))
        # A missed rank raises the margin; repeated accurate visits release it.
        # Only prefetch eligibility changes; exact routing still uses the real gate.
        self.margin = max(0.10, 0.94 * self.margin, false_margin + 0.025)
        self.pending = None


class _RouteTransport:
    """Previous-token gate-logit displacement, scoped to one live history."""

    def __init__(self):
        self.pending = {}
        self.drift = {}

    def predict(self, key, distance, base):
        pair = key, distance
        self.pending[pair] = base
        delta = self.drift.get(pair)
        return base if delta is None else base + 0.5 * delta

    def observe(self, key, actual):
        for distance in (1, 2):
            pair = key, distance
            base = self.pending.pop(pair, None)
            if base is not None:
                self.drift[pair] = actual - base

    def clear(self):
        self.pending.clear()
        self.drift.clear()


def _forecast_expert_union(scores, topk, width, limit):
    """Rank likely block experts by the number and rank of predicting rows."""
    order = np.argsort(-scores, axis=-1, kind="stable")[:, :topk]
    n = min(width, 4, topk)
    candidates = order[:, :n]
    counts = np.bincount(candidates.ravel(), weights=np.tile(np.arange(n, 0, -1), len(candidates)),
                         minlength=scores.shape[-1])
    ids = np.flatnonzero(counts)
    ranked = ids[np.argsort(-counts[ids], kind="stable")[:limit]].tolist()
    return ranked, np.unique(order).tolist()


class QwenSlabLayer:
    def __init__(
        self,
        a: QwenArgs,
        layer_id: int,
        d: dict,
        store: ExpertStore | MmapExpertReader,
        crosswave_anchors: bool = True,
        hit_first: bool = True,
        readahead: int = 16,
    ):
        self.a = a
        self.layer_id = layer_id
        self.key = f"L{layer_id:02d}"
        self.in_norm = d["input_layernorm.weight"]
        self.post_norm = d["post_attention_layernorm.weight"]
        self.attn = QwenGQA(a, d, "self_attn")
        self.gate = QwenLinear(d, "mlp.gate") if a.is_moe else None
        self.store = store
        self.crosswave_anchors = crosswave_anchors
        self.hit_first = hit_first
        self.readahead = readahead
        # Opt-in: batch the sorted gathers of wide waves over the slots they use (see _gather_window).
        self.gather_window = os.environ.get("DEEPINFER_QWEN_GATHER_WINDOW", "").strip().lower() in ("1", "on", "true", "yes")
        self.routing_counts = np.zeros(a.n_experts, dtype=np.int64) if a.is_moe else None
        self.prefill_slots = None
        self.compact_slots = None
        self.forecast = _ActivationForecast()
        self.forecast_scales = {}
        self.keep_warm = None  # set by QwenSlabModel when DEEPINFER_KEEP_WARM=1

    def route(self, h: mx.array) -> tuple[mx.array, mx.array]:
        assert self.gate is not None
        return _route_topk(self.gate(h), self.a.top_k, self.a.norm_topk_prob)

    def resident_ffn(self, h: mx.array, slots: mx.array, *, decode=False, residual=None) -> mx.array:
        """Keep top-k routing and physical slot grouping on device."""
        slots, projections = self.resident_projections(h, slots, decode)
        run = _resident_decode if decode else _resident_ffn
        args = h, self.gate(h), slots, self.a.top_k, self.a.norm_topk_prob, projections
        if residual is None:
            return run(*args)
        if (h.shape[0] == 8 and h.dtype == residual.dtype == mx.bfloat16
                and self.a.n_experts == 128 and self.a.top_k == 8):
            return run(*args, residual)
        down = projections[2]
        if (h.shape == (1, 2048) and h.dtype == residual.dtype == mx.bfloat16
                and self.a.n_experts == 128 and self.a.top_k == 8
                and down[3] == 4 and down[0].shape[1:] == (2048, 96)):
            return run(*args, residual)
        return residual + run(*args)

    def resident_single_decode(self, h, attention, slots, projections):
        gate = (self.gate.w, self.gate.s, self.gate.b)
        return _resident_post_decode(h, attention, self.post_norm, self.a.rms_norm_eps,
                                     gate, slots, self.a.norm_topk_prob, projections)

    def resident_projections(self, h, slots, decode=False):
        projections = self.store.slabs[self.key].moe_projections()
        wide = not decode and h.shape[0] >= 64
        if self.gather_window:
            # Decode waves as wide as the streamed groups that get a window (ffn_forward) take it too.
            wide = wide or _wide_wave(h.shape[0], self.a.top_k, self.a.n_experts)
        if wide and self.prefill_slots is not None:
            bound, local, lo, hi = self.prefill_slots
            if slots is bound:
                # Large sorted gathers use the layer's expert count to
                # choose a GEMM. Expose its contiguous run, not all layers.
                projections = _projection_window(projections, lo, hi)
                return local, projections
        if wide and self.compact_slots is not None:
            bound, local, take = self.compact_slots
            if slots is bound:
                # The layer's slots are interleaved with other layers', so there is no run to expose.
                # Gather them, as _gather_window does for a scattered streamed group: the launch then
                # covers the layer's own experts and MLX picks the kernel a contiguous layer gets.
                return local, _projection_take(projections, take)
        return slots, projections

    def issue_readahead(self, ids: list[int] | None) -> None:
        if self.readahead <= 0 or not ids or not hasattr(self.store, "prefetch"):
            return
        sub = ids[: self.readahead]
        if hasattr(self.store, "reserve_add"):
            self.store.reserve_add(self.key, sub)
        elif hasattr(self.store, "reserve"):
            self.store.reserve(self.key, sub)
        self.store.prefetch(self.key, sub, optional=True)

    def forecast_input(self, h, other):
        scale = self.forecast_scales.get(other.key)
        if scale is None:
            scale = other.post_norm.astype(mx.float32) / self.post_norm.astype(mx.float32)
            self.forecast_scales[other.key] = scale
        return (h.astype(mx.float32) * scale).astype(h.dtype)

    @staticmethod
    def single_stream_ffn(h, w, slots, slab):
        rhs = mx.array(slots, mx.uint32)[None, :]
        return _qwen_moe_group_ffn(h[:, None, None, :], rhs, w.astype(mx.float32).reshape(-1, 1),
                                   *slab.moe_projections(), grouped=False)

    @staticmethod
    def exact_stream_ffn_rows(h, weights, slots, slab):
        """Share Q4 tiles across tentative rows with the direct pair reduction."""
        if h.shape[0] == 1:
            return QwenSlabLayer.single_stream_ffn(h, weights, slots[0], slab)
        rhs = mx.array(slots, mx.uint32)
        p1, p3, p2 = slab.moe_projections()
        if p3 is not None or p1[3] != 4 or p2[3] != 4:
            return mx.concatenate([QwenSlabLayer.single_stream_ffn(h[j:j+1], weights[j:j+1], row, slab)
                                   for j, row in enumerate(slots)], axis=0)
        plan = _q4_decode_plan(rhs) if h.shape[0] > 8 else None
        act = _shared_gate_up(h, rhs, p1, plan)
        return _down_mix(act, rhs, weights.astype(mx.float32), p2, tile=4 if h.shape[0] > 16 else 8,
                         plan=plan, ordered=True)

    def ffn_forward(
        self,
        h: mx.array,
        last_ids: dict[str, list[int]] | None = None,
        next_layer: "QwenSlabLayer | None" = None,
        next_ids: list[int] | None = None,
        activation_width: int = 0,
        activation_adaptive: bool = False,
        transport: _RouteTransport | None = None,
        far_layer: "QwenSlabLayer | None" = None,
    ) -> tuple[mx.array, np.ndarray | None]:
        to_host = np.array if self.keep_warm is None else self.keep_warm.array
        if not self.a.is_moe:
            # 100% Dense SwiGLU FFN: `(E, k) = (1, 1)` record `e = 0` streamed through ExpertStore or mmap.
            if last_ids is not None:
                last_ids[self.key] = [0]
            if hasattr(self.store, "reserve"):
                self.store.reserve(self.key, [0])
            if next_layer is not None:
                next_layer.issue_readahead([0])
            if isinstance(self.store, MmapExpertReader):
                p1, p3, p2 = self.store.load_group(self.key, [0])
                s = 0
            else:
                slab, slots = self.store.get_slots(self.key, [0])
                p1, p3, p2 = slab.moe_projections()
                s = slots[0]
            g = mx.quantized_matmul(h, p1[0][s], p1[1][s], p1[2][s], transpose=True, group_size=F.GROUP, bits=p1[3])
            u = mx.quantized_matmul(h, p3[0][s], p3[1][s], p3[2][s], transpose=True, group_size=F.GROUP, bits=p3[3])
            act = (nn.silu(g) * u).astype(h.dtype)
            out = mx.quantized_matmul(act, p2[0][s], p2[1][s], p2[2][s], transpose=True, group_size=F.GROUP, bits=p2[3])
            return out.astype(h.dtype), None

        # Sparse MoE (e.g. Qwen3-30B-A3B 128-expert softmax Top-8)
        if transport is None:
            w, idx = self.route(h)
        else:
            actual_logits = self.gate(h).astype(mx.float32)
            w, idx = _route_topk(actual_logits, self.a.top_k, self.a.norm_topk_prob)
        early = None
        lookahead = None
        protect_next = None
        far_lookahead = None
        if activation_width and next_layer is not None and next_layer.readahead:
            next_input = h if transport is None else self.forecast_input(h, next_layer)
            forecast = next_layer.gate(next_input).astype(mx.float32)
            if transport is not None:
                forecast = transport.predict(next_layer.key, 1, forecast)
            far = (transport.predict(far_layer.key, 2, far_layer.gate(self.forecast_input(h, far_layer)).astype(mx.float32))
                   if far_layer is not None else None)
            mx.async_eval(idx, w, forecast, *([far] if far is not None else []))
            width = min(activation_width, next_layer.readahead, self.a.top_k)
            scores = to_host(forecast)[0]
            if activation_adaptive:
                rank, protect_next = next_layer.forecast.propose(scores, self.a.top_k, width)
            else:
                rank = np.argsort(-scores, kind="stable")[:width].tolist()
            lookahead = (next_layer.key, rank)
            if far is not None:
                scores = to_host(far)[0]
                order = np.argsort(-scores, kind="stable")
                spread = max(float(scores[order[0]] - scores[order[min(15, len(order)-1)]]), 1e-6)
                cutoff = scores[order[self.a.top_k]] if self.a.top_k < len(order) else scores[order[-1]]
                far_ids = [int(e) for e in order[:2] if scores[e] - cutoff >= 0.15 * spread]
                if far_ids:
                    far_lookahead = (far_layer.key, far_ids)
        elif next_ids and next_layer is not None and next_layer.readahead:
            # Launch attention + router first, then enqueue next-layer SSD
            # reads while Metal resolves the current layer's exact demand.
            mx.async_eval(idx, w)
            next_layer.issue_readahead(next_ids)
            early, next_layer = next_layer, None
        idx_np = to_host(idx).astype(np.int64)
        flat_e = idx_np.reshape(-1)
        if transport is not None:
            transport.observe(self.key, actual_logits)
        self.forecast.observe(flat_e)
        order_all = np.argsort(flat_e, kind="stable")
        fe_sorted = flat_e[order_all]
        if fe_sorted.size == 0:
            return mx.zeros_like(h), idx_np

        diff_idx = np.flatnonzero(np.diff(fe_sorted)) + 1
        bounds = np.empty(diff_idx.size + 2, dtype=np.int64)
        bounds[0] = 0
        bounds[1:-1] = diff_idx
        bounds[-1] = fe_sorted.size
        uniq_e = fe_sorted[bounds[:-1]]
        counts_arr = bounds[1:] - bounds[:-1]
        if self.routing_counts is not None:
            self.routing_counts[uniq_e] += counts_arr
        ids_sorted = uniq_e.tolist()
        max_eid = max(self.a.n_experts, int(fe_sorted[-1]) + 1)
        st = self.store
        BT._update_anchors(st, self.key, max_eid, uniq_e, counts_arr, self.crosswave_anchors)

        if self.hit_first and hasattr(st, "resident") and len(ids_sorted) > 1:
            hits, misses = [], []
            for e in ids_sorted:
                (hits if st.resident(self.key, e) else misses).append(e)
            ids = hits + misses if (hits and misses) else ids_sorted
        else:
            ids = ids_sorted

        if last_ids is not None:
            last_ids[self.key] = ids
        if hasattr(st, "reserve"):
            st.reserve(self.key, ids)
            # reserve replaces the previous demand set. Keep the in-flight
            # lookahead protected until the following router takes over.
            if early is not None:
                st.reserve_add(early.key, next_ids[:early.readahead])
            if lookahead is not None:
                st.reserve_add(lookahead[0], protect_next if protect_next is not None else lookahead[1])
            if far_lookahead is not None:
                st.reserve_add(*far_lookahead)

        grp_sz = st.batch_size(self.key, 16)
        if (h.shape == (1, 2048) and h.dtype == mx.bfloat16 and self.a.top_k == 8
                and grp_sz >= 8 and isinstance(st, ExpertStore)):
            # Eight distinct routes fit in one lease. Bind slots in router
            # order; avoid the pair-slot sort, activation gather and output scatter.
            if next_layer is not None and lookahead is None:
                next_layer.issue_readahead(next_ids)
            slab, physical = st.get_slots(self.key, flat_e, lookahead=lookahead, far_lookahead=far_lookahead)
            return self.single_stream_ffn(h, w, physical, slab), idx_np
        groups = [ids[i : i + grp_sz] for i in range(0, len(ids), grp_sz)]
        # Start the first demand before later groups can fill the SSD queue.
        # The reservation above keeps its slots live until get_slots pins them.
        if len(groups) > 1 and isinstance(st, ExpertStore):
            st.prefetch(self.key, groups[0])
        topk = idx_np.shape[1]
        slot_lut = np.empty(max_eid, dtype=np.uint32)
        # A single group already contains every routed pair, even when cache
        # hits were requested first. Sort directly by slot in that case.
        reordered = len(groups) > 1 and ids is not ids_sorted
        if reordered:
            e_start = np.empty(max_eid, dtype=np.int64)
            e_end = np.empty(max_eid, dtype=np.int64)
            e_start[uniq_e] = bounds[:-1]
            e_end[uniq_e] = bounds[1:]
        # One unique destination per route; reduction order must not
        # depend on SSD completion order, physical slots or hits-first.
        # On wide prefills, keep the native BF16 projections until the
        # final router-ordered reduction applies the FP32 weights.
        compact_pairs = h.dtype == mx.bfloat16 and h.shape[0] >= 128
        pairs = mx.zeros((flat_e.size, h.shape[1]), dtype=h.dtype if compact_pairs else mx.float32)
        next_queued = False
        prev_y = None
        # Window every group of a wide wave: there the resident path launches the layer over its own
        # experts on the batched kernel, and the streamed groups follow it whatever the cache size.
        window_groups = (self.gather_window and isinstance(st, ExpertStore)
                         and _wide_wave(h.shape[0], topk, self.a.n_experts))

        for gi, group in enumerate(groups):
            if hasattr(st, "prefetch"):
                for g_ahead in groups[gi + 1 : gi + 3]:
                    st.prefetch(self.key, g_ahead, optional=True)
            if not next_queued and next_layer is not None and lookahead is None and gi + 3 >= len(groups):
                next_layer.issue_readahead(next_ids)
                next_queued = True

            if isinstance(st, MmapExpertReader):
                p1, p3, p2 = st.load_group(self.key, group)
                slots = list(range(len(group)))
            else:
                slab, slots = st.get_slots(self.key, group, lookahead=lookahead if gi == 0 else None,
                                           far_lookahead=far_lookahead if gi == 0 else None)
                p1, p3, p2 = slab.moe_projections()
                if last_ids is None and h.shape[0] >= 64 and len(groups) == 1:
                    # A single prefill group can use the same layer-local
                    # gather geometry as resident prefill. Match the GEMM
                    # dispatch even when the request entered through SSD I/O.
                    with st.lock:
                        physical = [slab.lru.get((self.key, e)) for e in range(self.a.n_experts)]
                    if None not in physical:
                        lo, hi = min(physical), max(physical) + 1
                        if hi - lo == len(physical):
                            p1, p3, p2 = _projection_window((p1, p3, p2), lo, hi)
                            slots = [slot - lo for slot in slots]

            slot_lut[np.asarray(group, dtype=np.int64)] = np.asarray(slots, dtype=np.uint32)
            if len(groups) == 1:
                pair_slots = slot_lut[flat_e]
                pair_pos = np.argsort(pair_slots, kind="stable")
                pair_slots = pair_slots[pair_pos]
            elif not reordered:
                e0 = gi * grp_sz
                e1 = min(e0 + grp_sz, len(ids))
                p0, p1_idx = int(bounds[e0]), int(bounds[e1])
                pair_pos = order_all[p0:p1_idx]
                pair_slots = slot_lut[fe_sorted[p0:p1_idx]]
            else:
                pair_pos = np.concatenate([order_all[e_start[e] : e_end[e]] for e in group])
                pair_slots = slot_lut[flat_e[pair_pos]]

            if len(groups) > 1:
                s_ord = np.argsort(pair_slots, kind="stable")
                pair_pos = pair_pos[s_ord]
                pair_slots = pair_slots[s_ord]
            launch_pos = pair_pos
            repeat = 1
            if window_groups:
                (p1, p3, p2), pair_slots, repeat = _gather_window((p1, p3, p2), pair_slots)
                if repeat > 1:
                    launch_pos = np.repeat(pair_pos, repeat)
            rows_np = (launch_pos // topk).astype(np.int32)
            r = mx.array(rows_np)
            rhs = mx.array(pair_slots)
            xr = h[r][:, None, :]
            wk = None
            if not compact_pairs:
                cols_np = (launch_pos % topk).astype(np.int32)
                wk = w[r, mx.array(cols_np)].astype(mx.float32)[:, None]
            o = _qwen_moe_group_ffn(xr, rhs, wk, p1, p3, p2)
            if repeat > 1:
                o = o[::repeat]
            pairs[mx.array(pair_pos.astype(np.int32))] = o
            if gi + 1 < len(groups):
                if prev_y is not None:
                    mx.eval(prev_y)
                mx.async_eval(pairs)
                prev_y = pairs
        if prev_y is not None:
            mx.eval(pairs)
        values = pairs.reshape(h.shape[0], topk, -1)
        y = _reduce_streamed_pairs(values, w) if compact_pairs else values.sum(axis=1).astype(h.dtype)
        return y, idx_np


class QwenSlabModel:
    """Out-of-core stage-shardable Qwen3 / Qwen3-MoE model backed by `ExpertStore` or `MmapExpertReader`."""

    def __init__(
        self,
        root: Path,
        cache_gb: float = 1.0,
        stage_range: tuple[int, int] | None = None,
        need_embed: bool = True,
        need_head: bool = True,
        io_mode: str = "fnocache",
        crosswave_anchors: bool = True,
        hit_first: bool = True,
        readahead: int = 16,
        cold_start: bool = True,
    ):
        self.root = Path(root)
        cfg = json.loads((self.root / "config.json").read_text())
        self.a = QwenArgs.from_config(cfg)
        # Calibrated gate forecasts follow the native Qwen3-30B-A3B
        # single-row geometry. Other checkpoints keep their route-history
        # policy until their own routing distributions have been measured.
        self.activation_readahead = (
            8 if (self.a.dim, self.a.inter, self.a.n_experts, self.a.top_k) == (2048, 768, 128, 8) else 0
        )
        self.activation_adaptive = True
        self.transport_depth = 1
        lo, hi = (0, self.a.n_layers) if stage_range is None else stage_range
        self.lo, self.hi = lo, hi
        keys = [f"L{i:02d}" for i in range(lo, hi)]
        # Guarantee cold XNU vnode UBC before opening descriptors (eliminates rsync/mmap RAM residue)
        if cold_start:
            flush_apfs_vnode_ubc(self.root / "experts", keys)

        g = mx.load(str(self.root / "dense" / "globals.safetensors"))
        self.embed = QwenQuantEmbedding(g, "embed_tokens") if need_embed else None
        self.norm = g["norm.weight"] if need_head else None
        self.head = QwenLinear(g, "lm_head") if need_head else None
        del g

        if io_mode == "mmap":
            self.store: ExpertStore | MmapExpertReader = MmapExpertReader(self.root, keys)
        else:
            # If only stage keys exist on disk (e.g. Rank 0/1 partial shards), build temporary filtered layout view
            lay_doc = json.loads((self.root / "layout.json").read_text())
            if set(lay_doc["experts"].keys()) != set(keys) and not all(
                (self.root / "experts" / f"{k}.bin").exists() for k in lay_doc["experts"]
            ):
                # Rewrite layout.json in-place for this stage-only directory if not already filtered
                sub_doc = dict(lay_doc)
                sub_doc["experts"] = {k: lay_doc["experts"][k] for k in keys}
                (self.root / "layout.json").write_text(json.dumps(sub_doc, indent=2))
            max_req = self.a.top_k if self.a.is_moe else 1
            budget_bytes = int(cache_gb * (2**30))
            if self.a.is_moe and set(lay_doc["experts"]) == set(keys):
                # The uniform Qwen slab cannot use more slots than there are experts.
                stride = lay_doc["experts"][keys[0]]["stride"]
                budget_bytes = min(budget_bytes, max(4 * max_req, len(keys) * self.a.n_experts) * stride)
            st = ExpertStore(self.root, budget_bytes=budget_bytes, threads=8, max_request=max_req, pack_gate_up=self.a.is_moe)
            if len(keys) < len(st.layouts):
                st.replan_for_keys(keys, max_batch=16 if self.a.is_moe else 2)
            _attach_remote_donor(st)
            self.store = st

        self.layers: dict[int, QwenSlabLayer] = {}
        for i in range(lo, hi):
            d = mx.load(str(self.root / "dense" / f"L{i:02d}.safetensors"))
            self.layers[i] = QwenSlabLayer(
                self.a,
                i,
                d,
                self.store,
                crosswave_anchors=crosswave_anchors,
                hit_first=hit_first,
                readahead=readahead,
            )
            mx.eval(
                self.layers[i].in_norm,
                self.layers[i].post_norm,
                self.layers[i].attn.q_norm,
                self.layers[i].attn.k_norm,
            )
        # A streamed layer waits for Metal before it can pick expert rows; see deepinfer_mac/cpu_warm.py.
        self.keep_warm = cpu_warm.from_env()
        for layer in self.layers.values():
            layer.keep_warm = self.keep_warm

    def resident_slot_table(self) -> dict[int, mx.array]:
        """Bind physical slots for a greedy request only when no expert can be evicted.

        Qwen uses a uniform expert layout. Count padded slots, not tensor bytes.
        Refresh bindings per request so a cache reset never leaves stale indices.
        """
        if not self.a.is_moe or not isinstance(self.store, ExpertStore):
            raise ValueError("resident decode requires a Qwen MoE slab")
        slab = self.store.slabs[f"L{self.lo:02d}"]
        total = len(self.layers) * self.a.n_experts
        if slab.slots < total:
            raise MemoryError(f"resident decode needs {total * slab.layout.stride} bytes of expert cache")
        table = {}
        for i, layer in self.layers.items():
            ids = range(self.a.n_experts)
            if any((layer.key, e) not in slab.lru or (layer.key, e) in self.store.inflight for e in ids):
                for start in range(0, len(ids), slab.request_limit):
                    self.store.get_slots(layer.key, ids[start:start + slab.request_limit])
            physical = [slab.lru[layer.key, e] for e in ids]
            table[i] = mx.array(physical, dtype=mx.uint32)
            lo, hi = min(physical), max(physical) + 1
            layer.prefill_slots = ((table[i], mx.array([slot - lo for slot in physical], dtype=mx.uint32), lo, hi)
                                   if hi - lo == len(physical) else None)
            layer.compact_slots = None
            if layer.prefill_slots is None and layer.gather_window:
                # No contiguous run to bind: bind the layer's slots in slot order instead.
                rank = {slot: j for j, slot in enumerate(sorted(physical))}
                layer.compact_slots = (table[i], mx.array([rank[slot] for slot in physical], dtype=mx.uint32),
                                       mx.array(sorted(physical), dtype=mx.uint32))
        return table

    def close(self) -> None:
        if self.keep_warm is not None:
            self.keep_warm.close()
        self.store.close()


class QwenRawReference:
    """100% direct in-memory safetensors reference model for exact logit/token parity verification."""

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)
        cfg = json.loads((self.raw_dir / "config.json").read_text())
        self.a = QwenArgs.from_config(cfg)
        idx_path = self.raw_dir / "model.safetensors.index.json"
        if idx_path.exists():
            shards = sorted(set(json.loads(idx_path.read_text())["weight_map"].values()))
        else:
            shards = ["model.safetensors"]
        tensors: dict[str, mx.array] = {}
        for sh in shards:
            tensors.update(mx.load(str(self.raw_dir / sh)))
        if cfg.get("tie_word_embeddings", False) and "lm_head.weight" not in tensors:
            for suf in ("weight", "scales", "biases"):
                if f"model.embed_tokens.{suf}" in tensors:
                    tensors[f"lm_head.{suf}"] = tensors[f"model.embed_tokens.{suf}"]

        self.embed = QwenQuantEmbedding(tensors, "model.embed_tokens")
        self.norm = tensors["model.norm.weight"]
        self.head = QwenLinear(tensors, "lm_head")
        self.layers = []
        for i in range(self.a.n_layers):
            p = f"model.layers.{i}"
            sub = {k[len(p) + 1 :]: v for k, v in tensors.items() if k.startswith(p + ".")}
            attn = QwenGQA(self.a, sub, "self_attn")
            in_n = sub["input_layernorm.weight"]
            post_n = sub["post_attention_layernorm.weight"]
            if self.a.is_moe:
                gate = QwenLinear(sub, "mlp.gate")
                p1 = (
                    sub["mlp.switch_mlp.gate_proj.weight"],
                    sub["mlp.switch_mlp.gate_proj.scales"],
                    sub["mlp.switch_mlp.gate_proj.biases"],
                    4,
                )
                p3 = (
                    sub["mlp.switch_mlp.up_proj.weight"],
                    sub["mlp.switch_mlp.up_proj.scales"],
                    sub["mlp.switch_mlp.up_proj.biases"],
                    4,
                )
                p2 = (
                    sub["mlp.switch_mlp.down_proj.weight"],
                    sub["mlp.switch_mlp.down_proj.scales"],
                    sub["mlp.switch_mlp.down_proj.biases"],
                    4,
                )
                self.layers.append((in_n, attn, post_n, ("moe", gate, p1, p3, p2)))
            else:
                g_lin = QwenLinear(sub, "mlp.gate_proj")
                u_lin = QwenLinear(sub, "mlp.up_proj")
                d_lin = QwenLinear(sub, "mlp.down_proj")
                self.layers.append((in_n, attn, post_n, ("dense", g_lin, u_lin, d_lin)))
        del tensors
        gc.collect()
        mx.clear_cache()

    def _run_ffn(self, ffn_spec, h: mx.array) -> mx.array:
        if ffn_spec[0] == "dense":
            _, g_lin, u_lin, d_lin = ffn_spec
            return d_lin((nn.silu(g_lin(h)) * u_lin(h)).astype(h.dtype))
        _, gate, p1, p3, p2 = ffn_spec
        logits = gate(h)
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        k = self.a.top_k
        idx = mx.argpartition(-probs, kth=k - 1, axis=-1)[:, :k]
        w = mx.take_along_axis(probs, idx, axis=-1)
        if self.a.norm_topk_prob:
            w = w / mx.sum(w, axis=-1, keepdims=True)
        idx_np = np.array(idx).astype(np.int64)
        flat_e = idx_np.reshape(-1)
        order = np.argsort(flat_e, kind="stable")
        rows_np = (order // k).astype(np.int32)
        cols_np = (order % k).astype(np.int32)
        r = mx.array(rows_np)
        rhs = mx.array(flat_e[order].astype(np.uint32))
        xr = h[r][:, None, :]
        wk = w[r, mx.array(cols_np)].astype(mx.float32)[:, None]
        o = _qwen_moe_group_ffn(xr, rhs, wk, p1, p3, p2)
        y = mx.zeros((h.shape[0], h.shape[1]), dtype=mx.float32).at[r].add(o)
        return y.astype(h.dtype)

    def greedy_generate(self, prompt_ids: list[int], max_new: int) -> tuple[mx.array, list[int]]:
        a = self.a
        L = len(prompt_ids)
        max_cap = L + max_new + 4
        k_caches = [mx.zeros((1, a.n_kv_heads, max_cap, a.head_dim), dtype=mx.bfloat16) for _ in range(a.n_layers)]
        v_caches = [mx.zeros((1, a.n_kv_heads, max_cap, a.head_dim), dtype=mx.bfloat16) for _ in range(a.n_layers)]
        h = self.embed(prompt_ids)
        for i, (in_n, attn, post_n, ffn_spec) in enumerate(self.layers):
            ao, k_p, v_p = attn.prefill_seq(mx.fast.rms_norm(h, in_n, a.rms_norm_eps))
            k_caches[i][:, :, :L, :] = k_p.astype(mx.bfloat16)
            v_caches[i][:, :, :L, :] = v_p.astype(mx.bfloat16)
            h = h + ao
            h = h + self._run_ffn(ffn_spec, mx.fast.rms_norm(h, post_n, a.rms_norm_eps))
        prefill_logits = self.head(mx.fast.rms_norm(h[-1:], self.norm, a.rms_norm_eps)).astype(mx.float32)
        mx.eval(prefill_logits)
        tok = int(mx.argmax(prefill_logits[0]).item())
        out_ids = [tok]
        pos = L
        for _ in range(max_new - 1):
            hd = self.embed([tok])
            for i, (in_n, attn, post_n, ffn_spec) in enumerate(self.layers):
                hd = hd + attn.decode_step(mx.fast.rms_norm(hd, in_n, a.rms_norm_eps), k_caches[i], v_caches[i], pos)
                hd = hd + self._run_ffn(ffn_spec, mx.fast.rms_norm(hd, post_n, a.rms_norm_eps))
            lg = self.head(mx.fast.rms_norm(hd, self.norm, a.rms_norm_eps)).astype(mx.float32)
            mx.eval(lg)
            tok = int(mx.argmax(lg[0]).item())
            out_ids.append(tok)
            pos += 1
        return prefill_logits[0], out_ids


@dataclass
class SeqKV:
    length: int
    k: dict[int, mx.array]  # layer_id -> [1 or group width, Hkv, L, D] bf16
    v: dict[int, mx.array]
    base: SeqKV | None = None

    def layer(self, i):
        """Contiguous views for native prefill attention."""
        if self.base is None:
            return self.k[i], self.v[i]
        return tuple(mx.concatenate([head, tail], axis=2) for head, tail in
                     zip(self.base.layer(i), (self.k[i], self.v[i]), strict=True))

    def segments(self):
        """Half-open token bounds and the K/V views stored in each segment."""
        if self.base is None:
            yield 0, self.length, self.k, self.v
        else:
            yield from self.base.segments()
            yield self.base.length, self.length, self.k, self.v

    def prefix(self, length):
        if length == self.length:
            return self
        if self.base is not None and length <= self.base.length:
            return self.base.prefix(length)
        kept = length - (self.base.length if self.base is not None else 0)
        caches = [{i: x[:, :, :kept] for i,x in cache.items()} for cache in (self.k, self.v)]
        return SeqKV(length, *caches, base=self.base)

    def span(self, start, stop):
        """A standalone token range; concatenate only if it crosses the base boundary."""
        parts = [(k, v, max(lo, start)-lo, min(hi, stop)-lo)
                 for lo, hi, k, v in self.segments() if lo < stop and start < hi]
        if self.base is not None and (hasattr(self.base, "qk") or hasattr(self.base, "q8_layer")):
            from deepinfer_mac.paged_attention import QuantizedPrefixKV
            from deepinfer_mac.qwen_quantized_kv import quantize_pair

            qk_slices, qv_slices = [], []
            for k, v, lo, hi in parts:
                sample = next(iter(k.values()), None)
                if sample is not None and sample.dtype == mx.uint32:
                    qk_slices.append({i: mx.contiguous(x[:, :, lo:hi]) for i, x in k.items()})
                    qv_slices.append({i: mx.contiguous(x[:, :, lo:hi]) for i, x in v.items()})
                else:
                    qks, qvs = {}, {}
                    for i in k:
                        qks[i], qvs[i] = quantize_pair(k[i][:, :, lo:hi], v[i][:, :, lo:hi])
                    qk_slices.append(qks)
                    qv_slices.append(qvs)
            qk = qk_slices[0] if len(qk_slices) == 1 else {
                i: mx.concatenate([s[i] for s in qk_slices], axis=2) for i in qk_slices[0]}
            qv = qv_slices[0] if len(qv_slices) == 1 else {
                i: mx.concatenate([s[i] for s in qv_slices], axis=2) for i in qv_slices[0]}
            return QuantizedPrefixKV(stop - start, qk, qv, self.base.dim)
        caches = []
        for j in range(2):
            slices = []
            for k, v, lo, hi in parts:
                cache = k if j == 0 else v
                slices.append({i: x[:, :, lo:hi] for i, x in cache.items()})
            caches.append(slices[0] if len(slices) == 1 else {
                i: mx.concatenate([s[i] for s in slices], axis=2) for i in slices[0]})
        return SeqKV(stop - start, *caches)


class WaveKVState:
    """Batched GQA KV state for one wave of B rows across layers `[lo, hi)`, supporting both
    uniform-length lockstep decode and zero-padding ragged decode + in-flight EOS hot-swapping."""

    def __init__(
        self,
        a: QwenArgs,
        seq_kvs: list[SeqKV],
        repeats: list[int],
        lo: int,
        hi: int,
        max_new: int,
        ragged: bool = False,
        max_cap_override: int | None = None,
    ):
        B = sum(repeats)
        self.B = B
        self.lo, self.hi = lo, hi
        self.ragged = ragged
        max_l = max(sk.length for sk in seq_kvs)
        max_cap = max_cap_override if max_cap_override is not None else (max_l + max_new + 4)
        self.max_cap = max_cap
        self.k_cache: dict[int, mx.array] = {}
        self.v_cache: dict[int, mx.array] = {}
        for i in range(lo, hi):
            kc = mx.zeros((B, a.n_kv_heads, max_cap, a.head_dim), dtype=mx.bfloat16)
            vc = mx.zeros((B, a.n_kv_heads, max_cap, a.head_dim), dtype=mx.bfloat16)
            r0 = 0
            for sk, rep in zip(seq_kvs, repeats):
                r1 = r0 + rep
                L = sk.length
                kc[r0:r1, :, :L, :] = mx.broadcast_to(sk.k[i], (rep, a.n_kv_heads, L, a.head_dim))
                vc[r0:r1, :, :L, :] = mx.broadcast_to(sk.v[i], (rep, a.n_kv_heads, L, a.head_dim))
                r0 = r1
            self.k_cache[i] = kc
            self.v_cache[i] = vc
        if ragged:
            p_vec = np.zeros(B, dtype=np.int32)
            r0 = 0
            for sk, rep in zip(seq_kvs, repeats):
                p_vec[r0 : r0 + rep] = sk.length
                r0 += rep
            self.pos: int | np.ndarray = p_vec
        else:
            assert all(sk.length == seq_kvs[0].length for sk in seq_kvs)
            self.pos = int(seq_kvs[0].length)
        self.last_ids: dict[str, list[int]] = {}
        self.recurrent: dict[str, list[int]] = {}
        self.transport = _RouteTransport()
        mx.eval(*self.k_cache.values(), *self.v_cache.values())

    def swap_slot(self, r0: int, count: int, sk: SeqKV, a: QwenArgs) -> None:
        assert self.ragged and isinstance(self.pos, np.ndarray)
        self.recurrent.clear()
        self.last_ids.clear()
        self.transport.clear()
        L = sk.length
        r1 = r0 + count
        for i in range(self.lo, self.hi):
            self.k_cache[i][r0:r1, :, :L, :] = mx.broadcast_to(sk.k[i], (count, a.n_kv_heads, L, a.head_dim))
            self.v_cache[i][r0:r1, :, :L, :] = mx.broadcast_to(sk.v[i], (count, a.n_kv_heads, L, a.head_dim))
        self.pos[r0:r1] = L
        mx.eval(*(self.k_cache[i] for i in range(self.lo, self.hi)), *(self.v_cache[i] for i in range(self.lo, self.hi)))

    def advance(self) -> None:
        if isinstance(self.pos, np.ndarray):
            self.pos = self.pos + 1
        else:
            self.pos = int(self.pos) + 1

    def nbytes(self) -> int:
        return sum(x.nbytes for x in self.k_cache.values()) + sum(x.nbytes for x in self.v_cache.values())


def _contiguous_runs(slots):
    """Logical query intervals mapped to consecutive physical KV rows."""
    runs = []
    begin = 0
    for i in range(1, len(slots) + 1):
        if i == len(slots) or slots[i] != slots[i - 1] + 1:
            runs.append((slice(begin, i), slice(slots[begin], slots[i - 1] + 1)))
            begin = i
    return runs


class RollingCursor(RaggedCursor):
    """Write and attend directly to live spans of a persistent row arena."""

    def __init__(self, positions, n_kv_heads, slots):
        super().__init__(positions, n_kv_heads)
        self.write = (mx.array(slots, mx.int32)[:, None], *self.write[1:])
        self.runs = _contiguous_runs(slots)

    def attend(self, q, keys, values, scale):
        result = [mx.fast.scaled_dot_product_attention(
            q[logical], keys[physical, :, :self.limit], values[physical, :, :self.limit],
            scale=scale, mask=self.mask[logical]) for logical, physical in self.runs]
        return result[0] if len(result) == 1 else mx.concatenate(result, axis=0)


class RollingKVState:
    """Persistent contiguous KV slots with on-demand time-axis expansion.

    A departing row releases its slot; a new prompt fills that slot.
    Attention reads consecutive live spans in place. Resize copies occur
    when dimensions grow, or when compaction releases a large dead arena.
    """

    def __init__(self, a, lo, hi, kv_bits=16):
        self.a = a
        self.lo, self.hi = lo, hi
        self.kv_bits = kv_bits
        self.width = a.head_dim // Q8.GROUP * Q8.WORDS if kv_bits == 8 else a.head_dim
        self.dtype = mx.uint32 if kv_bits == 8 else mx.bfloat16
        self.capacity, self.max_cap = 0, 0
        self.slots = []
        self.k_cache, self.v_cache = {}, {}
        self.last_ids, self.recurrent = {}, {}
        self.transport = _RouteTransport()
        self.retained_copy_bytes = 0
        self.peak_bytes = 0

    @staticmethod
    def _rounded(n):
        return ((n + 31) // 32) * 32

    def _resize(self, rows, cap, transfers):
        # Group equal lengths so uniform waves copy each live span with one
        # indexed assignment. Ragged rows transfer only committed tokens.
        groups = {}
        for dst, src, length in transfers:
            groups.setdefault(length, []).append((dst, src))
        a = self.a
        plan = None
        if (self.kv_bits == 8 and len(groups) > 1 and _qwen_env_flag("DEEPINFER_Q8_RAGGED_RESIZE")
                and all(0 <= n <= min(cap, self.max_cap) for n in groups)
                and all(0 <= src < self.capacity for pairs in groups.values() for _, src in pairs)):
            # Share one (source row, valid words per head) map across all K/V
            # tensors. A new arrival has zero valid words until rebind fills it.
            entries = [(0, 0)] * rows
            for length, pairs in groups.items():
                for dst, src in pairs:
                    entries[dst] = (int(src), int(length) * self.width)
            plan = mx.array(entries, mx.uint32)
        for cache in (self.k_cache, self.v_cache):
            for i in range(self.lo, self.hi):
                old = cache.pop(i, None)
                if plan is not None:
                    buf = Q8.resize_ragged(old, plan, cap)
                else:
                    buf = mx.zeros((rows, a.n_kv_heads, cap, self.width), self.dtype)
                    for length, pairs in groups.items():
                        dst, src = zip(*pairs)
                        if len(pairs) == 1:
                            buf[dst[0]:dst[0]+1, :, :length] = old[src[0]:src[0]+1, :, :length]
                        else:
                            buf[mx.array(dst), :, :length] = old[mx.array(src), :, :length]
                del old
                if cap >= 4096:
                    mx.eval(buf)
                cache[i] = buf
        if cap >= 4096:
            mx.clear_cache()
        copied = sum(int(length) * len(pairs) for length, pairs in groups.items())
        self.retained_copy_bytes += 2 * (self.hi - self.lo) * copied * a.n_kv_heads * self.width * self.dtype.size
        self.capacity, self.max_cap = rows, cap

    def _expanded(self, required):
        return self._rounded(max(required + 32, self.max_cap + min(1024, max(32, self.max_cap // 4))))

    def _evaluate(self):
        mx.eval(*self.k_cache.values(), *self.v_cache.values())
        self.peak_bytes = max(self.peak_bytes, self.nbytes())

    def _q8_keep_holes_ok(self, kept_count: int, arriving_count: int, cap: int) -> bool:
        """Issue #12#19: skip Q8 shrink+regrow copies when gaps are small and occupancy >= 75%.

        Strict guards: opt-in `DEEPINFER_Q8_KEEP_HOLES=1`, Q8 cache, no new rows this step,
        unchanged time capacity, occupancy >= 75%, <= 2 MiB dead per layer and <= 64 MiB per stage.
        """
        if self.kv_bits != 8 or arriving_count != 0 or cap != self.max_cap or self.capacity <= 0:
            return False
        if not _qwen_env_flag("DEEPINFER_Q8_KEEP_HOLES"):
            return False
        holes = self.capacity - kept_count
        if holes <= 0 or kept_count * 4 < self.capacity * 3:
            return False
        # Q8 indexes physical rows directly. Charge the full allocated time
        # stride for both K and V, even when a departing row was shorter.
        dead_per_layer = 2 * holes * self.a.n_kv_heads * self.max_cap * self.width * self.dtype.size
        return dead_per_layer <= (2 << 20) and (self.hi - self.lo) * dead_per_layer <= (64 << 20)

    def rebind(self, sources, positions, *, consume=()):
        """Bind old logical row indices and fresh SeqKV objects; return slot order."""
        consume = set(consume)
        kept = {j: self.slots[src] for j, src in enumerate(sources) if isinstance(src, int)}
        arriving = {j: src for j, src in enumerate(sources) if isinstance(src, SeqKV)}
        required = max(positions) + 1
        count = len(sources)
        cap = self.max_cap
        if required > cap:
            cap = self._expanded(required)
        elif required * 2 < cap and len(kept) != len(self.slots):
            cap = self._rounded(required + 32)
        changed = bool(arriving) or len(kept) != len(self.slots)
        # Keep holes available for refills. Compact when time capacity
        # changes, the arena is mostly empty, or fragmentation would cost
        # more than four native attention launches per layer.
        compact = (cap != self.max_cap or count > self.capacity
                   or count * 3 < self.capacity)
        assigned = dict(kept)
        if not compact:
            occupied = set(kept.values())
            free = iter(j for j in range(self.capacity) if j not in occupied)
            assigned.update((j, next(free)) for j in arriving)
            runs = len(_contiguous_runs(sorted(assigned.values())))
            if runs > 4 and not self._q8_keep_holes_ok(len(kept), len(arriving), cap):
                compact = True
        stream_alloc = False
        if compact:
            order = sorted(kept, key=kept.get) + list(arriving)
            assigned = {j: slot for slot, j in enumerate(order)}
            transfers = [(assigned[j], src, positions[j]) for j, src in kept.items()]
            if not transfers and arriving:
                self.k_cache.clear()
                self.v_cache.clear()
                self.capacity, self.max_cap = count, cap
                stream_alloc = True
            else:
                self._resize(count, cap, transfers)
        else:
            order = sorted(assigned, key=assigned.get)
        if changed:
            self.last_ids.clear()
            self.recurrent.clear()
            self.transport.clear()
        a = self.a
        for i in range(self.lo, self.hi):
            if stream_alloc:
                self.k_cache[i] = mx.zeros((count, a.n_kv_heads, cap, self.width), self.dtype)
                self.v_cache[i] = mx.zeros((count, a.n_kv_heads, cap, self.width), self.dtype)
            for j, kv in arriving.items():
                if j in consume and kv.base is None:
                    key, value = kv.k.pop(i), kv.v.pop(i)
                else:
                    key, value = kv.layer(i)
                dst = assigned[j]
                if self.kv_bits == 8:
                    key, value = Q8.quantize_pair(key, value)
                self.k_cache[i][dst:dst+1, :, :kv.length] = key
                self.v_cache[i][dst:dst+1, :, :kv.length] = value
                del key, value
            if arriving and (self.kv_bits == 8 or cap >= 4096 or consume):
                # Finish each layer's upload before packing or releasing the next one.
                mx.eval(self.k_cache[i], self.v_cache[i])
                if consume and cap >= 4096 and (i - self.lo + 1) % 4 == 0:
                    mx.clear_cache()
        if stream_alloc and cap >= 4096:
            mx.clear_cache()
        self.slots = [assigned[j] for j in order]
        self.positions = np.array([positions[j] for j in order], dtype=np.int32)
        self.ragged = changed and bool(kept) or min(positions) != max(positions)
        if compact or arriving:
            self._evaluate()
        return order

    @property
    def pos(self):
        required = int(self.positions.max()) + 1
        if required > self.max_cap:
            transfers = [(dst, src, int(self.positions[dst])) for dst, src in enumerate(self.slots)]
            self._resize(len(self.slots), self._expanded(required), transfers)
            self.slots = list(range(len(self.slots)))
            self._evaluate()
        if len(self.slots) == self.capacity:
            if not self.ragged:
                return int(self.positions[0])
            return RaggedCursor(self.positions, self.a.n_kv_heads)
        return RollingCursor(self.positions, self.a.n_kv_heads, self.slots)

    def advance(self):
        self.positions = self.positions + 1

    def nbytes(self):
        return sum(x.nbytes for cache in (self.k_cache, self.v_cache) for x in cache.values())


def _prefill_layout(lens, histories, group_fresh):
    m_cnt = len(lens)
    offs = np.cumsum([0] + lens).tolist()
    if histories is None:
        histories = [None] * m_cnt
    seq_kvs = [SeqKV(length=n + (past.length if past else 0), k={}, v={})
               for n, past in zip(lens, histories, strict=True)]
    attention_batches = []
    fresh_by_length = {}
    for row, (length, past) in enumerate(zip(lens, histories, strict=True)):
        if group_fresh and past is None:
            fresh_by_length.setdefault(length, []).append(row)
        else:
            attention_batches.append((slice(offs[row], offs[row + 1]), [row]))
    for length, rows in fresh_by_length.items():
        if rows[-1] - rows[0] + 1 == len(rows):
            source = slice(offs[rows[0]], offs[rows[-1] + 1])
        else:
            source = mx.array([offs[row] for row in rows], mx.int32)[:, None] + mx.arange(length)
            source = source.reshape(-1)
        attention_batches.append((source, rows))

    return histories, offs, seq_kvs, attention_batches


def _prefill_attention(lay, h_cat, lens, histories, seq_kvs, attention_batches, eps):
    i = lay.layer_id
    m_cnt = len(lens)
    h_norm = mx.fast.rms_norm(h_cat, lay.in_norm, eps)
    attn_parts = [None] * m_cnt
    for source, rows in attention_batches:
        row = rows[0]
        past = histories[row]
        history = (past.k[i], past.v[i]) if past else None
        ao, kp, vp = lay.attn.prefill_seq(h_norm[source], len(rows), past=history)
        kp, vp = kp.astype(mx.bfloat16), vp.astype(mx.bfloat16)
        if len(rows) == 1:
            attn_parts[row], seq_kvs[row].k[i], seq_kvs[row].v[i] = ao, kp, vp
        else:
            length = lens[row]
            for slot, row in enumerate(rows):
                attn_parts[row] = ao[slot * length:(slot + 1) * length]
                seq_kvs[row].k[i] = kp[slot:slot + 1]
                seq_kvs[row].v[i] = vp[slot:slot + 1]
    return h_cat + (attn_parts[0] if m_cnt == 1 else mx.concatenate(attn_parts, axis=0))


def prefill_stage_batch(
    model: QwenSlabModel,
    h_cat: mx.array,
    lens: list[int],
    *,
    resident_slots: dict[int, mx.array] | None = None,
    histories: list[SeqKV | None] | None = None,
    group_fresh: bool = False,
) -> tuple[mx.array, list[SeqKV], list[dict[int, list[int]]]]:
    """Prefill independent sequences. Resident greedy mode skips host routing signatures."""
    a = model.a
    m_cnt = len(lens)
    histories, offs, seq_kvs, attention_batches = _prefill_layout(lens, histories, group_fresh)
    sigs: list[dict[int, list[int]]] = [{} for _ in range(m_cnt)]
    for i in range(model.lo, model.hi):
        lay = model.layers[i]
        nxt_lay = model.layers.get(i + 1)
        h_cat = _prefill_attention(lay, h_cat, lens, histories, seq_kvs, attention_batches, a.rms_norm_eps)
        h_ffn = mx.fast.rms_norm(h_cat, lay.post_norm, a.rms_norm_eps)
        if resident_slots is not None:
            h_cat = h_cat + lay.resident_ffn(h_ffn, resident_slots[i])
            continue
        ffn_out, idx_np = lay.ffn_forward(h_ffn, next_layer=nxt_lay, next_ids=[0] if not a.is_moe else None)
        if idx_np is not None:
            for m in range(m_cnt):
                sigs[m][i] = idx_np[offs[m + 1] - 1].tolist()
        h_cat = h_cat + ffn_out
        mx.eval(h_cat, *(seq_kvs[m].k[i] for m in range(m_cnt)), *(seq_kvs[m].v[i] for m in range(m_cnt)))
    return h_cat, seq_kvs, sigs


def mixed_prefill_decode_stage(model, h_cat, lens, histories, ws, h_decode, *, group_fresh=False):
    """One streamed expert sweep for prompt chunks and live single-token rows.

    Attention keeps each sequence's causal history. The layer router sees
    all tokens together, so overlapping experts require just one read/lease.
    """
    a = model.a
    histories, offs, seq_kvs, batches = _prefill_layout(lens, histories, group_fresh)
    sigs = [{} for _ in lens]
    pos = RaggedCursor(ws.pos, a.n_kv_heads) if isinstance(ws.pos, np.ndarray) else ws.pos
    # A changing membership makes the mixed route union a demand set,
    # rather than evidence of recurrence for speculative reads.
    ws.recurrent.clear()
    ws.transport.clear()
    for i, lay in model.layers.items():
        h_cat = _prefill_attention(lay, h_cat, lens, histories, seq_kvs, batches, a.rms_norm_eps)
        h_decode = h_decode + lay.attn.decode_step(
            mx.fast.rms_norm(h_decode, lay.in_norm, a.rms_norm_eps),
            ws.k_cache[i], ws.v_cache[i], pos)
        hidden = mx.concatenate((h_cat, h_decode), axis=0)
        normed = mx.fast.rms_norm(hidden, lay.post_norm, a.rms_norm_eps)
        fo, routes = lay.ffn_forward(normed, last_ids=ws.last_ids)
        for row, sig in enumerate(sigs):
            sig[i] = routes[offs[row + 1] - 1].tolist()
        hidden = hidden + fo
        h_cat, h_decode = hidden[:offs[-1]], hidden[offs[-1]:]
        mx.eval(hidden, *(kv.k[i] for kv in seq_kvs), *(kv.v[i] for kv in seq_kvs))
    ws.advance()
    return h_cat, seq_kvs, sigs, h_decode


def _predict_routes(previous, current):
    """Only recurrent experts earn speculative I/O under cache pressure."""
    prior = set(previous)
    return [e for e in current if e in prior]


def step_stage_wave(
    model: QwenSlabModel,
    ws: WaveKVState,
    h: mx.array,
    next_wave_first_ids: list[int] | None = None,
    *,
    resident_slots: dict[int, mx.array] | None = None,
) -> mx.array:
    """Advance one wave of B rows across layers `[model.lo, model.hi)`.

    For 100% Dense Transformers (`not a.is_moe`), there is no per-layer router host sync
    (`np.array(idx)`), so we maintain a 1-layer pipelined `async_eval` fence (`prev_h`) ensuring
    every layer's Metal kernel finishes reading its unified-memory slab slot before `slab.pins`
    rotates that slot back into the `F_NOCACHE` `preadv` eviction pool two layers later.
    """
    a = model.a
    # Resolve page growth before taking any layer cache references.
    pos = ws.pos
    if isinstance(pos, np.ndarray):
        pos = RaggedCursor(pos, a.n_kv_heads)
    # Use two-step prediction only if one decode sweep can exceed the slab.
    predict = (resident_slots is None and a.is_moe and isinstance(model.store, ExpertStore)
               and model.store.slabs[model.layers[model.lo].key].slots
               < len(model.layers) * min(a.n_experts, h.shape[0] * a.top_k))

    # Estimate queue pressure from route pairs before deduplication. With
    # three groups of work, prioritize this layer over cross-layer guesses.
    saturated = (predict and h.shape[0] * a.top_k >=
                 3 * model.store.batch_size(model.layers[model.lo].key, 16))
    activation_width = (min(model.activation_readahead, model.layers[model.lo].readahead)
                        if resident_slots is None and a.is_moe
                        and h.shape[0] == 1 and isinstance(model.store, ExpertStore)
                        and model.store.slabs[model.layers[model.lo].key].slots < len(model.layers) * a.n_experts
                        else 0)
    transport = ws.transport if activation_width and model.transport_depth else None
    if isinstance(ws, (WaveKVState, RollingKVState)) and h.shape[0] != 1:
        ws.transport.clear()

    def hints(layer):
        if saturated:
            return None
        if predict:
            # One observation is not evidence of reuse. Wait for a repeat.
            return ws.recurrent.get(layer.key)
        return ws.last_ids.get(layer.key, [0] if not a.is_moe else None)

    prev_h = None
    prefix = ws.prefix if isinstance(pos, PageCursor) else None
    for i in range(model.lo, model.hi):
        lay = model.layers[i]
        if resident_slots is None:
            if not activation_width:
                lay.issue_readahead(hints(lay))
            if i + 1 < model.hi:
                nxt_lay = model.layers[i + 1]
                nxt_ids = None if activation_width else hints(nxt_lay)
            else:
                nxt_lay = model.layers[model.lo]
                nxt_ids = next_wave_first_ids
        ao = lay.attn.decode_step(
            mx.fast.rms_norm(h, lay.in_norm, a.rms_norm_eps),
            ws.k_cache[i],
            ws.v_cache[i],
            pos,
            prefix=(
                (prefix.q8_layer(i) if hasattr(prefix, "q8_layer") and ws.k_cache[i].dtype == mx.uint32 else prefix.layer(i))
                if prefix is not None
                else None
            ),
        )
        h = h + ao
        normed = mx.fast.rms_norm(h, lay.post_norm, a.rms_norm_eps)
        if resident_slots is not None:
            h = lay.resident_ffn(normed, resident_slots[i], decode=True, residual=h)
        else:
            previous = ws.last_ids.get(lay.key)
            fo, _ = lay.ffn_forward(normed, last_ids=ws.last_ids, next_layer=nxt_lay, next_ids=nxt_ids,
                                    activation_width=activation_width if i + 1 < model.hi else 0,
                                    activation_adaptive=model.activation_adaptive, transport=transport,
                                    far_layer=model.layers.get(i+2) if transport is not None
                                    and model.transport_depth > 1 else None)
            h = h + fo
            if predict and not saturated and lay.readahead and not activation_width:
                # Promote experts repeated on consecutive steps. Only these
                # high-confidence predictions get a two-layer head start.
                if previous:
                    ws.recurrent[lay.key] = _predict_routes(previous, ws.last_ids[lay.key])
                if i + 2 < model.hi:
                    ahead = model.layers[i + 2]
                    hot = ws.recurrent.get(ahead.key)
                    if hot:
                        lay.store.prefetch(ahead.key, hot[:ahead.readahead], optional=True, cold=True)
        if not a.is_moe:
            if prev_h is not None:
                mx.eval(prev_h)
            mx.async_eval(h)
            prev_h = h
    if prev_h is not None:
        mx.eval(h)
    ws.advance()
    return h


def slab_greedy_generate(model: QwenSlabModel, prompt_ids: list[int], max_new: int) -> tuple[mx.array, list[int]]:
    """Single-sequence greedy generation through `QwenSlabModel` for exact parity verification."""
    steps = slab_greedy_steps(model, prompt_ids, max_new)
    first, logits = next(steps)
    return logits, [first, *(token for token, _ in steps)]


def slab_greedy_steps(model: QwenSlabModel, prompt_ids: list[int], max_new: int, *, resident=False):
    """Yield each greedy token as soon as available, with logits for parity checks."""
    for ids, logits in slab_greedy_batch_steps(model, [prompt_ids], max(1, max_new), resident=resident):
        yield ids[0], logits[0]


def slab_greedy_batch_steps(model: QwenSlabModel, prompts: list[list[int]], max_new: int, *, resident=False,
                            resident_prefill_tokens=None):
    """Yield (token IDs, logits) in input order for a fixed number of greedy steps per row."""
    if max_new <= 0:
        return
    if not prompts or not all(prompts):
        raise ValueError("expected nonempty prompts")
    assert model.embed is not None and model.norm is not None and model.head is not None
    slots = model.resident_slot_table() if resident else None
    lens = list(map(len, prompts))
    rows = len(lens)
    if resident_prefill_tokens is None:
        resident_prefill_tokens = 1024 if rows > 16 else 512 if rows > 8 else 256
    ragged = min(lens) != max(lens)
    h = model.embed([t for prompt in prompts for t in prompt])
    eps = model.a.rms_norm_eps
    # Keep the bounded expert-group prefill for large inputs. For short
    # prompts, flattening across rows can switch quantized projection
    # kernels (different rounding), so preserve per-sequence attention.
    prefill_slots = slots if sum(lens) <= resident_prefill_tokens else None
    if prefill_slots is None or ragged or (rows > 1 and lens[0] < 16):
        h, seq_kvs, _ = prefill_stage_batch(
            model, h, lens, resident_slots=prefill_slots,
            group_fresh=prefill_slots is not None and rows > 8 and min(lens) >= 16)
        repeats = [1] * rows
        last = h[mx.array(np.cumsum(lens, dtype=np.int32) - 1)]
    else:
        # Matrix projections and routing share a launch. Attention still has
        # a separate causal sequence and KV history for every request.
        # Copy each batched KV tensor into the wave once, without splitting rows.
        kv = SeqKV(lens[0], {}, {})
        seq_kvs, repeats = [kv], [rows]
        for i, layer in model.layers.items():
            normed = mx.fast.rms_norm(h, layer.in_norm, eps)
            attn, key, value = layer.attn.prefill_seq(normed, rows)
            kv.k[i], kv.v[i] = key.astype(mx.bfloat16), value.astype(mx.bfloat16)
            h = h + attn
            h = h + layer.resident_ffn(mx.fast.rms_norm(h, layer.post_norm, eps), slots[i])
        del kv, key, value
        last = h[lens[0] - 1::lens[0]]
    prefill_logits = model.head(mx.fast.rms_norm(last, model.norm, eps)).astype(mx.float32)
    token = mx.argmax(prefill_logits, axis=-1)
    yield token.tolist(), prefill_logits
    if max_new <= 1:
        return
    ws = WaveKVState(model.a, seq_kvs, repeats, model.lo, model.hi, max_new=max_new + 2, ragged=ragged)
    del seq_kvs, h, last, prefill_logits
    yield from _decode_steps(model, ws, slots, token, max_new - 1)


def _bind_single(model, slots, token):
    """Bind immutable Q4 projections for a single decode stream, not KV arena pointers."""
    a = model.a
    if slots is None or token.size != 1 or (a.dim, a.n_experts, a.top_k) != (2048, 128, 8):
        return None
    plan = []
    for i, layer in model.layers.items():
        projections = layer.store.slabs[layer.key].moe_projections()
        down = projections[2]
        if (down[3] != 4 or down[0].shape[1:] != (2048, 96)
                or layer.in_norm.dtype != mx.bfloat16 or layer.post_norm.dtype != mx.bfloat16):
            return None
        plan.append((i, layer, slots[i], projections))
    return plan


def _single_step(plan, ws, h, a):
    pos = ws.pos
    if isinstance(pos, np.ndarray):
        pos = RaggedCursor(pos, a.n_kv_heads)
    prefix = ws.prefix if isinstance(pos, PageCursor) else None
    for i, layer, slots, projections in plan:
        p_layer = (
            (prefix.q8_layer(i) if hasattr(prefix, "q8_layer") and ws.k_cache[i].dtype == mx.uint32 else prefix.layer(i))
            if prefix is not None
            else None
        )
        attention = layer.attn.resident_decode_step(h, layer.in_norm, ws.k_cache[i], ws.v_cache[i], pos,
                                                    prefix=p_layer)
        h = layer.resident_single_decode(h, attention, slots, projections)
    ws.advance()
    return h


@mx.compile
def _resident_decode_head(h, norm, head, eps):
    logits = _qwen_linear(mx.fast.rms_norm(h, norm, eps), *head).astype(mx.float32)
    return mx.argmax(logits, axis=-1), logits


def _decode_steps(model, ws, slots, token, count):
    plan = _bind_single(model, slots, token)
    pending = None
    for _ in range(count):
        h = model.embed(token)
        hd = (_single_step(plan, ws, h, model.a) if plan and h.dtype == mx.bfloat16
              else step_stage_wave(model, ws, h, resident_slots=slots))
        if plan:
            token, logits = _resident_decode_head(hd, model.norm, (model.head.w, model.head.s, model.head.b),
                                                  model.a.rms_norm_eps)
        else:
            logits = model.head(mx.fast.rms_norm(hd, model.norm, model.a.rms_norm_eps)).astype(mx.float32)
            token = mx.argmax(logits, axis=-1)
        if slots is None:
            result = token.tolist()
            if isinstance(model.store, ExpertStore):
                model.store.release_completed()
            yield result, logits
        else:
            # The immutable slab allows one token of overlap. The next embedding
            # consumes the device ID directly while the host collects its predecessor.
            mx.async_eval(token, logits)
            if pending is not None:
                try:
                    yield pending[0].tolist(), pending[1]
                except GeneratorExit:
                    # Charge outstanding work to this request on early EOS.
                    mx.eval(token)
                    raise
            pending = token, logits
    if pending is not None:
        yield pending[0].tolist(), pending[1]


def _extend_resident(model, slots, ids, past=None, *, route_sample=None, split_prefix=False,
                     reclaim_private=False, q8_mode=None, q8_q_tile: int = 8,
                     q8_slab_tokens: int = 4096, q8_ledger=None):
    """Append a causal block. Reclaim the old layers only in a private prefill.

    When `q8_mode` is `"paged_write"` (#02) or `"direct_read"` (#02 + #06), stores
    history in an incremental 64-token `PagedQ8PrefixKV` with COW tail semantics and
    atomic visible-length commit. Default `q8_mode=None` preserves the BF16 path.
    """
    from deepinfer_mac.paged_attention import PagedQ8PrefixKV

    if isinstance(past, PagedQ8PrefixKV) and q8_mode is None:
        q8_mode = "direct_read"
    length = (past.length if past else 0) + len(ids)
    eps = model.a.rms_norm_eps

    if q8_mode in ("paged_write", "direct_read"):
        created = False
        if past is None:
            kv = PagedQ8PrefixKV(model.a.head_dim, ledger=q8_ledger, slab_tokens=q8_slab_tokens)
            created = True
        elif isinstance(past, PagedQ8PrefixKV):
            kv = past.fork() if split_prefix else past
            created = split_prefix
        else:
            # Upgrade an existing BF16/QuantizedPrefixKV history into paged Q8.
            kv = PagedQ8PrefixKV(model.a.head_dim, ledger=q8_ledger, slab_tokens=q8_slab_tokens)
            created = True
            for i in model.layers:
                if hasattr(past, "q8_layer"):
                    qk_i, qv_i = past.q8_layer(i)
                    kv.append_q8_layer(i, qk_i, qv_i)
                else:
                    pk_i, pv_i = past.layer(i)
                    kv.append_bf16_layer(i, pk_i, pv_i)
            kv.commit(past.length)
        h = model.embed(ids)
        try:
            for i, layer in model.layers.items():
                normed_in = mx.fast.rms_norm(h, layer.in_norm, eps)
                if kv.length > 0 and q8_mode == "direct_read":
                    slabs = kv.q8_slab_chunks(i)
                    attn, key, value = layer.attn.prefill_seq(
                        normed_in, q8_slabs=slabs, q8_q_tile=q8_q_tile
                    )
                else:
                    history = kv.layer(i) if kv.length > 0 else None
                    attn, key, value = layer.attn.prefill_seq(
                        normed_in, past=history, keep_append=True
                    )
                    del history
                h = h + attn
                normed = mx.fast.rms_norm(h, layer.post_norm, eps)
                if route_sample is not None and i in (0, 8, 16, 24):
                    logits = layer.gate(normed)
                    route_sample.append(_route_topk(logits[-16:], model.a.top_k, False)[1])
                    indices, projections = layer.resident_projections(normed, slots[i])
                    h = h + _resident_ffn(
                        normed, logits, indices, model.a.top_k, model.a.norm_topk_prob, projections
                    )
                else:
                    h = h + layer.resident_ffn(normed, slots[i])
                nk, nv = kv.append_bf16_layer(i, key, value)
                del key, value
                mx.eval(h, nk, nv)
            kv.commit(length)
        except Exception:
            if created:
                kv.cancel()
            raise
        return h, kv

    if reclaim_private and not split_prefix:
        kv = past
    else:
        kv = SeqKV(length, {}, {}, base=past if split_prefix else None)
    h = model.embed(ids)
    for i, layer in model.layers.items():
        history = past.layer(i) if past else None
        attn, key, value = layer.attn.prefill_seq(mx.fast.rms_norm(h, layer.in_norm, eps),
                                                 past=history, keep_append=split_prefix)
        kv.k[i], kv.v[i] = key.astype(mx.bfloat16), value.astype(mx.bfloat16)
        h = h + attn
        normed = mx.fast.rms_norm(h, layer.post_norm, eps)
        if route_sample is not None and i in (0, 8, 16, 24):
            logits = layer.gate(normed)
            route_sample.append(_route_topk(logits[-16:], model.a.top_k, False)[1])
            indices, projections = layer.resident_projections(normed, slots[i])
            h = h + _resident_ffn(normed, logits, indices, model.a.top_k, model.a.norm_topk_prob, projections)
        else:
            h = h + layer.resident_ffn(normed, slots[i])
        if reclaim_private:
            mx.eval(h, kv.k[i], kv.v[i])
    kv.length = length
    return h, kv


def _fork_resident(model, slots, prefix, suffixes, *, pack_shared_prefix=False):
    """Prefill short branches together, keeping only their private append KV."""
    lengths = [len(s) for s in suffixes]
    width, rows = max(lengths), len(lengths)
    # Causal right-padding leaves the actual tokens and their RoPE offsets unchanged.
    ids = [i for s in suffixes for i in s + [s[-1]] * (width - len(s))]
    blocks = [SeqKV(prefix.length + n, {}, {}, base=prefix) for n in lengths]
    eps = model.a.rms_norm_eps
    h = model.embed(ids)
    mask = None
    if pack_shared_prefix:
        pos = mx.arange(rows * width)
        tail = (pos[:, None] // width == pos[None, :] // width) & (pos[:, None] >= pos[None, :])
        mask = mx.concatenate((mx.ones((rows * width, prefix.length), mx.bool_), tail), axis=1)
    quantized_prefix = hasattr(prefix, "qk") or hasattr(prefix, "q8_layer")
    for i, layer in model.layers.items():
        history = prefix.layer(i)
        if mask is None:
            history = tuple(mx.broadcast_to(x, (rows, *x.shape[1:])) for x in history)
        attn, key, value = layer.attn.prefill_seq(mx.fast.rms_norm(h, layer.in_norm, eps), rows,
                                                 past=history, keep_append=True, fork_mask=mask)
        del history
        for row, n in enumerate(lengths):
            blocks[row].k[i] = key[row:row+1, :, :n].astype(mx.bfloat16)
            blocks[row].v[i] = value[row:row+1, :, :n].astype(mx.bfloat16)
        h = h + attn
        h = h + layer.resident_ffn(mx.fast.rms_norm(h, layer.post_norm, eps), slots[i])
        if quantized_prefix:
            mx.eval(h, *(b.k[i] for b in blocks), *(b.v[i] for b in blocks))
    last = mx.array([r * width + n - 1 for r, n in enumerate(lengths)])
    return h[last], blocks


class _LookupDraft:
    """Incremental two-token posting lists; refine matches to at most eight tokens."""

    def __init__(self):
        self.ends = {}
        self.indexed = 2
        self.source = None
        self.match_length = 0

    def propose(self, history, limit):
        for end in range(self.indexed, len(history)):
            self.ends.setdefault(tuple(history[end-2:end]), []).append(end)
        self.indexed = len(history)
        best, pos = 1, None
        for end in reversed(self.ends.get(tuple(history[-2:]), ())):
            n = 2
            while n < min(8, end) and history[-n-1] == history[end-n-1]:
                n += 1
            if n > best:
                best, pos = n, end
                if best == 8:
                    break
        self.source = pos
        self.match_length = best if pos is not None else 0
        return [] if pos is None else history[pos:pos + limit]


@dataclass
class StreamLookupStats:
    verified: int = 0
    accepted: int = 0
    blocks: int = 0
    block_tokens: int = 0
    direct_steps: int = 0
    emitted: int = 0
    verify_bytes: int = 0
    direct_bytes: int = 0
    verify_seconds: float = 0.0
    direct_seconds: float = 0.0
    draft_seconds: float = 0.0
    neural_trials: int = 0
    neural_blocks: int = 0
    neural_verified: int = 0
    neural_accepted: int = 0
    exact_blocks: int = 0


class _SSDProposalCost:
    """Choose a neural proposal by useful tokens per streamed expert sweep.

    Opt-in Phase 4 hook (`use_controller=True` or `DEEPINFER_SPEC_COST_CONTROLLER=1`)
    delegates to `deepinfer_mac.expert_control.SpeculativeCostController` (#17).
    """

    def __init__(self, moe=True, *, use_controller: bool | None = None, controller=None):
        self.alpha = 0.55 if moe else 0.1
        self.draft_cost = 0.04
        self.seen = np.zeros(10, dtype=np.int64)
        self.hits = np.zeros(10, dtype=np.int64)
        self.use_controller = (
            _qwen_env_flag("DEEPINFER_SPEC_COST_CONTROLLER")
            if use_controller is None
            else bool(use_controller)
        )
        self._controller = controller
        if self.use_controller and self._controller is None:
            from deepinfer_mac.expert_control import SpeculativeCostController

            self._controller = SpeculativeCostController(moe=moe)

    @staticmethod
    def _bin(probability):
        return min(9, int(probability * 10))

    def probability(self, confidence):
        if self._controller is not None:
            return self._controller.probability(confidence)
        i = self._bin(confidence)
        return (4 * confidence + self.hits[i]) / (4 + self.seen[i])

    @staticmethod
    def _union_increment(index):
        return 1 / (1 + 0.18 * index)

    def permits(self, confidence, previous, *, mode: str = "neural"):
        if self._controller is not None:
            return self._controller.permits(confidence, previous, mode=mode)
        useful, survival, cost = 1.0, 1.0, 1.0
        for i, p in enumerate(previous):
            survival *= self.probability(p)
            useful += survival
            cost += self.alpha * self._union_increment(i) + self.draft_cost
        extra = survival * self.probability(confidence)
        next_cost = cost + self.alpha * self._union_increment(len(previous)) + self.draft_cost
        margin = 1.03 if not previous else 1.0
        return (useful + extra) / next_cost > margin * useful / cost

    def observe(self, probabilities, matched, verify_seconds, draft_seconds, direct_seconds):
        if self._controller is not None:
            self._controller.observe(probabilities, matched, verify_seconds, draft_seconds, direct_seconds)
            self.alpha = self._controller.alpha
            self.draft_cost = self._controller.draft_cost
            return
        for i, p in enumerate(probabilities[:matched+1]):
            b = self._bin(p)
            self.seen[b] += 1
            self.hits[b] += i < matched
        union = sum(self._union_increment(j) for j in range(len(probabilities)))
        alpha = max(0.05, (verify_seconds / direct_seconds - 1) / union)
        draft = draft_seconds / (len(probabilities) * direct_seconds)
        self.alpha = 0.75 * self.alpha + 0.25 * alpha
        self.draft_cost = 0.75 * self.draft_cost + 0.25 * draft

    def observe_round(self, acct):
        if self._controller is not None:
            self._controller.observe_round(acct)
            self.alpha = self._controller.alpha
            self.draft_cost = self._controller.draft_cost

    def summary(self):
        if self._controller is not None:
            return self._controller.summary()
        return {"alpha": self.alpha, "draft_cost": self.draft_cost}


def _verify_streamed_block(model, ws, ids):
    """Route all tentative inputs together while the committed cursor stays fixed."""
    h = model.embed(ids)
    eps = model.a.rms_norm_eps
    pos = int(ws.pos)
    routes = {}
    for i, layer in model.layers.items():
        h = h + layer.attn.verify_block(mx.fast.rms_norm(h, layer.in_norm, eps),
                                        ws.k_cache[i], ws.v_cache[i], pos)
        fo, chosen = layer.ffn_forward(
            mx.fast.rms_norm(h, layer.post_norm, eps), next_layer=model.layers.get(i+1),
            next_ids=[0] if not model.a.is_moe else None)
        if chosen is not None:
            routes[layer.key] = chosen
        h = h + fo
        mx.eval(h, ws.k_cache[i], ws.v_cache[i])
    return h, routes


def _verify_streamed_exact(model, ws, ids):
    """Use ordinary one-row arithmetic at each position, leasing its layer's union once.

    Causal KV writes follow position order; routers see one input each, then
    the known expert union is leased before executing the same single-row
    Q4 kernels used by direct generation. Small row groups fit one slab
    window, so the previous two lazy-compute windows remain usable.
    """
    h = model.embed(ids)
    a, eps = model.a, model.a.rms_norm_eps
    pos, rows = int(ws.pos), len(ids)
    store = model.store
    routes = {}
    for i, layer in model.layers.items():
        hidden, norms, weights, choices = [], [], [], []
        for j in range(rows):
            r = h[j:j+1]
            r = r + layer.attn.decode_step(mx.fast.rms_norm(r, layer.in_norm, eps),
                                          ws.k_cache[i], ws.v_cache[i], pos+j)
            normed = mx.fast.rms_norm(r, layer.post_norm, eps)
            w, idx = layer.route(normed)
            hidden.append(r)
            norms.append(normed)
            weights.append(w)
            choices.append(idx)
        indices = mx.concatenate(choices, axis=0)
        next_layer = model.layers.get(i+1)
        lookahead, protect_next = None, None
        if model.activation_readahead and next_layer is not None and next_layer.readahead:
            forecast = next_layer.gate(mx.concatenate(norms, axis=0)).astype(mx.float32)
            mx.async_eval(indices, *weights, forecast)
            ranked, protect_next = _forecast_expert_union(np.array(forecast), a.top_k,
                                                           model.activation_readahead, next_layer.readahead)
            lookahead = (next_layer.key, ranked)
        idx_np = np.array(indices).astype(np.int64)
        routes[layer.key] = idx_np
        union, counts = np.unique(idx_np, return_counts=True)
        layer.routing_counts[union] += counts
        store.reserve(layer.key, union)
        if lookahead is not None:
            store.reserve_add(next_layer.key, protect_next)

        cap = store.slabs[layer.key].slots // 4
        groups, group, needed = [], [], set()
        for j, selected in enumerate(idx_np):
            selection = set(selected.tolist())
            if group and len(needed | selection) > cap:
                groups.append((group, sorted(needed)))
                group, needed = [], set()
            group.append(j)
            needed.update(selection)
        groups.append((group, sorted(needed)))
        outputs = []
        for gi, (positions, experts) in enumerate(groups):
            slab, physical = store.get_slots(layer.key, experts,
                                             lookahead=lookahead if gi+1 == len(groups) else None,
                                             observe=False)
            slot = dict(zip(experts, physical, strict=True))
            inputs = mx.concatenate([norms[j] for j in positions], axis=0)
            w = mx.concatenate([weights[j] for j in positions], axis=0)
            physical_rows = [[slot[int(e)] for e in idx_np[j]] for j in positions]
            ffn = layer.exact_stream_ffn_rows(inputs, w, physical_rows, slab)
            block = [hidden[j] + ffn[k:k+1] for k, j in enumerate(positions)]
            if len(groups) > 1:
                mx.eval(*block)
            outputs.extend(block)
        h = mx.concatenate(outputs, axis=0)
    return h, routes


def slab_lookup_steps(model, prompt_ids, max_new, draft_tokens, *, prefill_chunk=None, stats=None,
                      draft_model=None):
    """Greedy n-gram or neural verification with one SSD expert union per block.

    Verification writes into the uncommitted region of the normal decode
    arena. Only the accepted prefix advances its cursor; the next step
    overwrites rejected KV. Direct steps retain the regular single-row
    streaming path and continue to look for a new copy anchor.
    """
    if not 1 <= draft_tokens <= 255 or not prompt_ids:
        raise ValueError("lookup needs a prompt and 1 to 255 draft tokens")
    if max_new <= 0:
        return
    if stats is None:
        stats = StreamLookupStats()
    # Share the prompt's expert union in one sweep, just as plain SSD
    # generation does. An explicit chunk size can bound long prefill work.
    prefill_chunk = len(prompt_ids) if prefill_chunk is None else prefill_chunk
    prior = None
    for start in range(0, len(prompt_ids), prefill_chunk):
        ids = prompt_ids[start:start+prefill_chunk]
        h, kvs, _ = prefill_stage_batch(model, model.embed(ids), [len(ids)], histories=[prior])
        prior = kvs[0]
    eps = model.a.rms_norm_eps
    logits = model.head(mx.fast.rms_norm(h[-1:], model.norm, eps)).astype(mx.float32)
    first = mx.argmax(logits, axis=-1).item()
    stats.emitted += 1
    yield first, logits[0]
    left = max_new - 1
    if not left:
        return
    ws = WaveKVState(model.a, [prior], [1], model.lo, model.hi, max_new=max_new)
    del prior, kvs, h
    history = list(prompt_ids) + [first]
    lookup = _LookupDraft()
    neural = _ModelDraft(draft_model) if draft_model is not None else None
    cost = _SSDProposalCost(model.a.is_moe) if neural is not None else None
    exact = (neural is not None and isinstance(model.store, ExpertStore)
             and (model.a.dim, model.a.inter, model.a.n_experts, model.a.top_k) == (2048, 768, 128, 8)
             and model.layers[model.lo].in_norm.dtype == mx.bfloat16)
    # A short first proposal calibrates overlap cheaply. Accepted blocks
    # expand quickly to the configured maximum.
    window, cooldown = min(4, draft_tokens), 0
    direct_rate = None
    neural_pause = 0
    store = model.store
    while left:
        draft = lookup.propose(history, min(left-1, window)) if left > 1 and not cooldown else []
        # A terminating token needs only its target logit, rather than a
        # speculative input and another expert sweep beyond the terminator.
        if model.a.eos_token_id in draft:
            draft = draft[:draft.index(model.a.eos_token_id)]
        neural_span = False
        probabilities = []
        draft_elapsed = 0.0
        # A short common bigram is a weak copy anchor in open-ended text.
        # With a resident drafter, leave those positions to its cost policy.
        if neural is not None and lookup.match_length < 4:
            draft = []
        if (not draft and neural is not None and direct_rate is not None
                and left > 1 and not cooldown and not neural_pause):
            start = time.perf_counter()
            draft, probabilities = neural.propose_adaptive(history, min(left-1, draft_tokens),
                                                            cost.permits, model.a.eos_token_id)
            draft_elapsed = time.perf_counter() - start
            stats.draft_seconds += draft_elapsed
            stats.neural_trials += 1
            neural_span = bool(draft)
            if not neural_span:
                # Repoll a cheap draft on the next token: even short gaps in
                # confidence can be followed by a long predictable span.
                # Space expensive empty probes to around 10% of direct
                # decode time, resuming on the intervening true prefix.
                neural_pause = min(5, math.ceil(draft_elapsed / (0.10 * direct_rate)))
        then, before = time.perf_counter(), store.stats["bytes"]
        if draft:
            source_next = lookup.source + len(draft) if lookup.source is not None else len(history)
            bonus_hint = history[source_next] if source_next < len(history) else None
            inputs = [history[-1], *draft]
            if exact:
                h, routes = _verify_streamed_exact(model, ws, inputs)
                logits = mx.concatenate([model.head(mx.fast.rms_norm(h[j:j+1], model.norm, eps)).astype(mx.float32)
                                         for j in range(len(inputs))], axis=0)
                stats.exact_blocks += 1
            else:
                h, routes = _verify_streamed_block(model, ws, inputs)
                logits = model.head(mx.fast.rms_norm(h, model.norm, eps)).astype(mx.float32)
            target = mx.argmax(logits, axis=-1).tolist()
            matched = 0
            while matched < len(draft) and draft[matched] == target[matched]:
                matched += 1
            take = matched + 1
            ws.pos += take
            ws.recurrent.clear()
            ws.transport.clear()
            for layer, chosen in routes.items():
                ws.last_ids[layer] = sorted(set(chosen[matched].tolist()))
            if exact:
                store.commit_routes(routes, take)
                for layer in model.layers.values():
                    chosen = routes[layer.key][:take]
                    ids, counts = np.unique(chosen[-1], return_counts=True)
                    BT._update_anchors(store, layer.key, model.a.n_experts, ids, counts,
                                       layer.crosswave_anchors, visits=chosen)
            if isinstance(store, ExpertStore):
                store.release_completed()
            elapsed = time.perf_counter() - then
            stats.blocks += 1
            stats.verified += len(draft)
            stats.verify_seconds += elapsed
            stats.verify_bytes += store.stats["bytes"] - before
            if neural_span:
                if matched < len(draft):
                    neural.trim_to(len(history) + matched)
                cost.observe(probabilities, matched, elapsed, draft_elapsed, direct_rate)
                stats.neural_blocks += 1
                stats.neural_verified += len(draft)
                if not matched or (elapsed + draft_elapsed) / take > direct_rate:
                    cooldown = 2
            elif matched == len(draft):
                # The bonus token supplies an extra verified match against
                # the same copy span. Use the available width immediately.
                window = draft_tokens if target[matched] == bonus_hint else min(draft_tokens, window*2)
            else:
                window = max(1, min(window, matched+1))
                if not matched or (direct_rate and elapsed/take > direct_rate):
                    cooldown = 2
        else:
            h = step_stage_wave(model, ws, model.embed([history[-1]]))
            logits = model.head(mx.fast.rms_norm(h, model.norm, eps)).astype(mx.float32)
            target = mx.argmax(logits, axis=-1).tolist()
            take = 1
            if isinstance(store, ExpertStore):
                store.release_completed()
            elapsed = time.perf_counter() - then
            direct_rate = elapsed if direct_rate is None else 0.75*direct_rate+0.25*elapsed
            cooldown = max(0, cooldown-1)
            neural_pause = max(0, neural_pause-1)
            stats.direct_steps += 1
            stats.direct_seconds += elapsed
            stats.direct_bytes += store.stats["bytes"] - before
        history.extend(target[:take])
        left -= take
        for j, token in enumerate(target[:take]):
            if draft:
                stats.block_tokens += 1
                stats.accepted += int(j < matched)
                if neural_span:
                    stats.neural_accepted += int(j < matched)
            stats.emitted += 1
            yield token, logits[j]


class _ModelDraft:
    """Per-request MLX-LM draft cache. Only the verified prefix survives rejection."""

    def __init__(self, model):
        from mlx_lm.models.cache import make_prompt_cache
        self.model = model
        self.cache = make_prompt_cache(model)
        self.offset = 0

    def trim_to(self, length):
        from mlx_lm.models.cache import trim_prompt_cache
        extra = self.offset - length
        if extra > 0:
            if trim_prompt_cache(self.cache, extra) != extra:
                raise ValueError("draft model requires a trimmable KV cache")
            self.offset -= extra

    def propose(self, history, limit):
        x = mx.array([history[self.offset:]])
        tokens = []
        for _ in range(limit):
            self.offset += x.shape[1]
            logits = self.model(x, cache=self.cache)
            x = mx.argmax(logits[:, -1:, :], axis=-1)
            tokens.append(x)
        return mx.concatenate(tokens, axis=1)[0].tolist()

    def propose_adaptive(self, history, limit, permits, eos):
        """Stop at the first proposal whose estimated useful sweep gain falls."""
        x = mx.array([history[self.offset:]])
        tokens, probabilities = [], []
        for _ in range(limit):
            self.offset += x.shape[1]
            logits = self.model(x, cache=self.cache)[0, -1].astype(mx.float32)
            token = mx.argmax(logits)
            confidence = mx.exp(mx.max(logits) - mx.logsumexp(logits))
            mx.eval(token, confidence)
            token_id, p = token.item(), confidence.item()
            if token_id == eos or not permits(p, probabilities):
                break
            tokens.append(token_id)
            probabilities.append(p)
            x = token.reshape(1, 1)
        return tokens, probabilities


class QwenSession:
    """One resident MoE document, independent suffixes, optional greedy prompt lookup."""

    def __init__(self, model, prefix_ids, *, prefill_chunk=256):
        self.model = model
        self.prefill_chunk = prefill_chunk
        self.prefix = list(prefix_ids)
        self.kv = None
        self.first_token = None
        self.verified = self.accepted = self.blocks = 0
        if self.prefix:
            slots = model.resident_slot_table()
            for start in range(0, len(self.prefix), prefill_chunk):
                _, self.kv = _extend_resident(model, slots, self.prefix[start:start + prefill_chunk], self.kv)
                mx.eval(*self.kv.k.values(), *self.kv.v.values())

    def reuse_prompt(self, ids):
        """Keep the shared causal state, leaving at least one token for logits."""
        self.first_token = None
        n = 0
        while n < min(len(self.prefix), len(ids) - 1) and self.prefix[n] == ids[n]:
            n += 1
        if n != len(self.prefix):
            self.prefix = self.prefix[:n]
            self.kv = self.kv.prefix(n) if n else None
        return n

    def replay_prompt(self, first, max_new):
        """Continue an exact cached prompt without rerunning its final prefill."""
        yield first
        if max_new > 1:
            model = self.model
            ws = WaveKVState(model.a, [self.kv], [1], model.lo, model.hi, max_new=max_new)
            slots = model.resident_slot_table()
            for ids, _ in _decode_steps(model, ws, slots, mx.array([first]), max_new - 1):
                yield ids[0]

    def steps(self, suffix, max_new, *, draft_tokens=0, draft_model=None, retain_prompt=False):
        """Yield token IDs. Supply only the new tokens following the fixed prefix."""
        if not 0 <= draft_tokens <= 255:
            raise ValueError("verification blocks support 0 to 255 draft tokens")
        if not suffix:
            raise ValueError("a nonempty suffix is required")
        if max_new <= 0:
            return
        model = self.model
        slots = model.resident_slot_table()
        kv = self.kv
        for start in range(0, len(suffix), self.prefill_chunk):
            h, kv = _extend_resident(model, slots, suffix[start:start + self.prefill_chunk], kv)
        logits = model.head(mx.fast.rms_norm(h[-1:], model.norm, model.a.rms_norm_eps))
        token = mx.argmax(logits, axis=-1)
        first = token.item()
        if retain_prompt:
            self.prefix.extend(suffix)
            self.kv = kv
            self.first_token = first
        yield first
        left = max_new - 1
        if not left:
            return
        if not draft_tokens:
            ws = WaveKVState(model.a, [kv], [1], model.lo, model.hi, max_new=max_new)
            for ids, _ in _decode_steps(model, ws, slots, token, left):
                yield ids[0]
            return

        history = (self.prefix if retain_prompt else self.prefix + list(suffix)) + [first]
        lookup = _LookupDraft()
        neural = _ModelDraft(draft_model) if draft_model is not None else None
        direct_s = 0.0
        neural_s = 0.0
        neural_tokens = neural_blocks = 0
        window, misses = draft_tokens, 0
        while left:
            if left == 1 or misses >= 3:
                ws = WaveKVState(model.a, [kv], [1], model.lo, model.hi, max_new=left)
                for ids, _ in _decode_steps(model, ws, slots, mx.array([history[-1]]), left):
                    yield ids[0]
                return
            # Prefer free copying to a second model. Calibrate on a useful
            # target token before spending any time on neural proposals.
            draft = lookup.propose(history, min(left - 1, draft_tokens))
            use_neural = neural is not None and not draft and direct_s > 0
            start = time.perf_counter()
            if use_neural:
                draft = neural.propose(history, min(left - 1, window))
            h, candidate = _extend_resident(model, slots, [history[-1], *draft], kv)
            logits = model.head(mx.fast.rms_norm(h, model.norm, model.a.rms_norm_eps))
            target = mx.argmax(logits, axis=-1).tolist()
            matched = 0
            while matched < len(draft) and draft[matched] == target[matched]:
                matched += 1
            misses = 0 if matched else misses + 1
            # A corrected field can re-anchor a long verbatim span immediately.
            # Only neural proposals pay one model pass per extra draft token.
            if not draft and neural is not None:
                direct_s = time.perf_counter() - start
                misses = 0
            elif use_neural:
                # A lookup can extend history before the next neural call.
                # Discard rejected draft inputs before that length can hide them.
                if matched < len(draft):
                    neural.trim_to(len(history) + matched)
                neural_s += time.perf_counter() - start
                neural_tokens += matched + 1
                neural_blocks += 1
                window = min(window + 1, draft_tokens) if matched == len(draft) else max(1, matched + 1)
                # Amortize the draft prompt fill across two blocks. A slow
                # draft can still hand off to prompt lookup on a copy span.
                if neural_blocks >= 2 and neural_s >= direct_s * neural_tokens:
                    neural = None
                    misses = max(misses, 2)
            self.blocks += 1
            self.verified += len(draft)
            self.accepted += matched
            # Keep the input token and accepted draft only. The correction
            # (or bonus token) becomes the first input of the next block.
            take = matched + 1
            if take < len(target):
                length = kv.length + take
                candidate.length = length
                for cache in (candidate.k, candidate.v):
                    for i in cache:
                        cache[i] = cache[i][:, :, :length, :]
            kv = candidate
            history.extend(target[:take])
            left -= take
            yield from target[:take]


def load_tokenizer(model_dir: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))


PARITY_PROMPTS = [
    "Explain why unified memory and F_NOCACHE preadv eliminate page-cache double buffering on Apple Silicon:",
    "Write a Python function `binary_search_left(arr, target)` and prove its loop invariant:",
    "请用严谨的计算机体系结构语言解释为什么无风扇 MacBook Air 在持续推理时会触发被动热节流：",
    "Derive the closed-form geometric series sum for sum_{k=0}^{n-1} r^k when r != 1:",
    "SELECT department, AVG(salary) FROM employees GROUP BY department HAVING COUNT(*) > 5; Explain execution:",
    "In distributed systems, compare Chandy-Lamport consistent global snapshots against synchronous stop-the-world barriers:",
]


def build_qwen_prompts(
    tok,
    count: int,
    target_len: int = 32,
    variable_len: bool = False,
    pad_to_max: bool = False,
) -> list[list[int]]:
    from prompts import PROMPTS as SUITE_PROMPTS

    pad_id = tok.token_to_id("<|endoftext|>") or 151643
    out: list[list[int]] = []
    rng = np.random.default_rng(42)
    grid = np.geomspace(16, 128, num=max(count, 1)).round().astype(int)
    grid[0], grid[-1] = 16, 128
    perm = rng.permutation(len(grid))
    raw_targets = [int(grid[perm[i]]) for i in range(count)]
    max_t = max(raw_targets) if raw_targets else target_len
    # QWEN_PROMPT_FILE=x.jsonl (experiments/datasets.py records from QWEN_PROMPT_OFFSET on): distinct real
    # requests, non-thinking chat template, the user turn cut so that the prompt has the target length
    pfile = os.environ.get("QWEN_PROMPT_FILE", "").strip()
    recs = []
    if pfile:
        off = int(os.environ.get("QWEN_PROMPT_OFFSET", "0"))
        with open(Path(pfile).expanduser(), encoding="utf-8") as fp:
            recs = [json.loads(x) for x in fp if x.strip()][off : off + count]
        if len(recs) < count:
            raise ValueError(f"{pfile}: {len(recs)} records from offset {off}, need {count}")
    head_ids = tok.encode("<|im_start|>user\n").ids
    tail_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").ids
    for i in range(count):
        want = raw_targets[i] if (variable_len or pad_to_max) else target_len
        if recs:
            body0 = tok.encode((recs[i].get("messages") or [{"content": recs[i].get("prompt", "")}])[-1]["content"]).ids
            need = max(1, want - len(head_ids) - len(tail_ids))
            body = body0 or [pad_id]
            while len(body) < need:  # equal-length batches: a short question is repeated, as the suite prompts are
                body = body + body0
            ids = head_ids + body[:need] + tail_ids
        else:
            base = SUITE_PROMPTS[i % len(SUITE_PROMPTS)]
            text = f"<|im_start|>user\n[Request #{i + 1}] {base} Provide a detailed step-by-step technical derivation and implementation notes.<|im_end|>\n<|im_start|>assistant\n"
            ids = tok.encode(text).ids
            while len(ids) < want:
                ids = ids + tok.encode(" Continue analyzing latency, memory bandwidth, and correctness.").ids
        ids = ids[:want]
        if pad_to_max and len(ids) < max_t:
            ids = [pad_id] * (max_t - len(ids)) + ids
        out.append([int(x) for x in ids])
    return out


def cmd_parity(args) -> dict:
    raw_dir = Path(args.raw_dir)
    slab_dir = Path(args.slab_dir)
    tok = load_tokenizer(slab_dir)

    os.environ["DEEPINFER_CACHE_POLICY"] = "cycle"
    os.environ["STORE_LOOP_CUT"] = "1"
    ExpertStore.POLICY = "cycle"
    ExpertStore.LOOP_CUT = True

    print(f"[parity] Loading raw in-memory reference from {raw_dir} ...", flush=True)
    t0 = time.perf_counter()
    ref = QwenRawReference(raw_dir)
    print(f"[parity] Raw reference loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    prompt_records = []
    for p_txt in PARITY_PROMPTS[: args.num_prompts]:
        formatted = f"<|im_start|>user\n{p_txt}<|im_end|>\n<|im_start|>assistant\n"
        p_ids = [int(x) for x in tok.encode(formatted).ids]
        ref_logits, ref_toks = ref.greedy_generate(p_ids, args.max_new)
        prompt_records.append(
            {
                "prompt": p_txt,
                "prompt_ids": p_ids,
                "ref_logits_np": np.array(ref_logits, dtype=np.float32),
                "ref_tokens": ref_toks,
            }
        )

    del ref
    gc.collect()
    mx.clear_cache()

    print(f"[parity] Loading out-of-core QwenSlabModel ({args.cache_gb:.2f} GiB slab) from {slab_dir} ...", flush=True)
    slab_model = QwenSlabModel(slab_dir, cache_gb=args.cache_gb, io_mode="fnocache")
    results = []
    total_toks = 0
    matched_toks = 0
    max_logit_diff = 0.0

    for rec in prompt_records:
        sl_logits, sl_toks = slab_greedy_generate(slab_model, rec["prompt_ids"], args.max_new)
        sl_np = np.array(sl_logits, dtype=np.float32)
        ldiff = float(np.max(np.abs(sl_np - rec["ref_logits_np"])))
        max_logit_diff = max(max_logit_diff, ldiff)
        matches = sum(int(a == b) for a, b in zip(rec["ref_tokens"], sl_toks))
        total_toks += len(sl_toks)
        matched_toks += matches
        gen_text = tok.decode(sl_toks)
        results.append(
            {
                "prompt": rec["prompt"],
                "prompt_len": len(rec["prompt_ids"]),
                "max_abs_prefill_logit_diff": round(ldiff, 7),
                "exact_greedy_match": sl_toks == rec["ref_tokens"],
                "matched_tokens": matches,
                "total_tokens": len(sl_toks),
                "ref_tokens": rec["ref_tokens"],
                "slab_tokens": sl_toks,
                "generated_text": gen_text,
            }
        )
        print(
            f"  prompt ({len(rec['prompt_ids'])} tok): logit_diff={ldiff:.2e} match={matches}/{len(sl_toks)} "
            f"| text={gen_text[:72]!r}",
            flush=True,
        )

    st_stats = dict(slab_model.store.stats)
    hit_rate = slab_model.store.hit_rate()
    slab_model.close()
    summary = {
        "model_type": slab_model.a.model_type,
        "n_layers": slab_model.a.n_layers,
        "n_experts": slab_model.a.n_experts,
        "top_k": slab_model.a.top_k,
        "cache_gb": args.cache_gb,
        "num_prompts": len(results),
        "max_new_tokens": args.max_new,
        "total_generated_tokens": total_toks,
        "matched_greedy_tokens": matched_toks,
        "all_greedy_exact_match": matched_toks == total_toks,
        "max_abs_prefill_logit_diff": round(max_logit_diff, 7),
        "store_stats": st_stats,
        "store_hit_rate": round(hit_rate, 4),
        "samples": results,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"[parity DONE] exact_match={summary['all_greedy_exact_match']} "
        f"({matched_toks}/{total_toks}), max_logit_diff={max_logit_diff:.2e}, "
        f"bytes_streamed={st_stats['bytes'] / 1e9:.2f} GB",
        flush=True,
    )
    return summary


def sample_bench_logits(logits, temperature):
    """PIPE_TEMP also controls greedy, matched-workload Qwen benchmark runs."""
    if temperature <= 0:
        return mx.argmax(logits, axis=-1)
    return mx.random.categorical(logits if temperature == 1 else logits / temperature)


def dump_bench_tokens(prefix, meta, *, first=None, tokens=None):
    """Use the same rank-local NPZ contract as the DeepSeek batch benchmarks."""
    path = Path(f"{prefix}.r{meta['rank']}.npz").expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"meta": np.array(json.dumps(meta))}
    if first is not None:
        arrays["first"] = np.asarray(first, dtype=np.int32)
    if tokens is not None:
        arrays["tokens"] = np.asarray(tokens, dtype=np.int32)
    np.savez_compressed(path, **arrays)
    return str(path)


def _attach_remote_donor(store: ExpertStore) -> None:
    """Attach optional L2 peer-RAM donor pool specified by `PIPE_REMOTE_DONOR=host:port`."""
    spec = os.environ.get("PIPE_REMOTE_DONOR", "").strip()
    if not spec or not hasattr(store, "attach_remote"):
        return
    from deepinfer_mac.remote_slab import RemoteExpertClient  # noqa: E402

    host, port_s = spec.rsplit(":", 1)
    port = int(port_s)
    client = RemoteExpertClient(host, port)
    store.attach_remote(client, own=True)
    print(f"[remote_slab] attached donor {host}:{port} ({len(client._directory)} entries)", flush=True)


def _store_extra_breakdown(st0: dict, st1: dict) -> dict[str, int]:
    return {
        k: int(st1[k] - st0.get(k, 0))
        for k in ("shield_hits", "ssd_bytes", "remote_hits", "remote_bytes", "remote_fallbacks")
        if k in st1
    }


def cmd_single(args) -> dict:
    slab_dir = Path(args.slab_dir)
    os.environ["DEEPINFER_CACHE_POLICY"] = args.policy
    os.environ["DEEPINFER_PAGE_CACHE"] = "1" if args.page_cache else "0"
    os.environ["STORE_LOOP_CUT"] = "1" if args.anchors else "0"
    ExpertStore.POLICY = args.policy
    ExpertStore.PAGE_CACHE = bool(args.page_cache)
    ExpertStore.LOOP_CUT = bool(args.anchors)

    temperature = float(os.environ.get("PIPE_TEMP", "1"))
    token_dump = os.environ.get("PIPE_TOKEN_DUMP", "")
    mx.random.seed(args.seed)
    tok = load_tokenizer(slab_dir)
    prompts = build_qwen_prompts(
        tok,
        args.prompts,
        target_len=args.prompt_len,
        variable_len=args.ragged,
        pad_to_max=args.padded_max,
    )
    model = QwenSlabModel(
        slab_dir,
        cache_gb=args.cache_gb,
        io_mode=args.io_mode,
        crosswave_anchors=bool(args.anchors),
        hit_first=bool(args.hit_first),
        readahead=args.readahead,
    )
    import atexit
    atexit.register(model.close)

    t0 = time.perf_counter()
    flat_ids = [tid for p in prompts for tid in p]
    lens = [len(p) for p in prompts]
    h0 = model.embed(flat_ids)
    h_out, seq_kvs, _ = prefill_stage_batch(model, h0, lens)
    offs = np.cumsum([0] + lens).tolist()
    last_idx = mx.array([offs[m + 1] - 1 for m in range(len(lens))], dtype=mx.int32)
    lg0 = model.head(mx.fast.rms_norm(h_out[last_idx], model.norm, model.a.rms_norm_eps)).astype(mx.float32)
    mx.eval(lg0)
    ttft_s = time.perf_counter() - t0

    rep = args.rows // args.prompts
    cur_toks = []
    for m in range(args.prompts):
        sampled = sample_bench_logits(mx.broadcast_to(lg0[m : m + 1], (rep, lg0.shape[-1])), temperature)
        cur_toks.extend(np.array(sampled, dtype=np.int32).tolist())
    first = list(cur_toks) if token_dump else None
    generated = []
    del h0, h_out, lg0

    ws = WaveKVState(
        model.a,
        seq_kvs,
        [rep] * args.prompts,
        0,
        model.a.n_layers,
        max_new=args.steps + 4,
        ragged=bool(args.ragged),
    )
    seq_kvs.clear()
    gc.collect()
    mx.clear_cache()
    if model.a.is_moe:
        for lay in model.layers.values():
            if lay.routing_counts is not None:
                lay.routing_counts.fill(0)

    hw_prof = HardwareProfiler(interval_s=0.4).start()
    st0 = dict(model.store.stats)
    step_times: list[float] = []
    step_gb: list[float] = []
    step_wait: list[float] = []
    for k in range(args.steps):
        b0 = model.store.stats["bytes"]
        w0 = model.store.stats["wait_s"]
        ts = time.perf_counter()
        hd = model.embed(cur_toks)
        first_key = "L00"
        hd = step_stage_wave(model, ws, hd, next_wave_first_ids=ws.last_ids.get(first_key))
        # Block-wise head sampling to keep logit peak tiny at B >= 256
        parts = []
        hn = mx.fast.rms_norm(hd, model.norm, model.a.rms_norm_eps)
        for r0 in range(0, args.rows, 128):
            parts.append(sample_bench_logits(model.head(hn[r0 : r0 + 128]).astype(mx.float32), temperature))
            mx.eval(parts[-1])
        nxt = mx.concatenate(parts)
        mx.eval(nxt)
        cur_toks = np.array(nxt, dtype=np.int32).tolist()
        dt = time.perf_counter() - ts
        if token_dump:
            generated.append(cur_toks)
        gb = (model.store.stats["bytes"] - b0) / 1e9
        wt = model.store.stats["wait_s"] - w0
        step_times.append(dt)
        step_gb.append(gb)
        step_wait.append(wt)
        print(
            f"[single] step {k:2d}/{args.steps}: {dt:5.2f}s ({args.rows / dt:6.1f} tok/s) | "
            f"SSD {gb:4.2f} GB (wait {wt:4.2f}s) | peak {mx.get_peak_memory() / 2**30:4.2f} GiB",
            flush=True,
        )

    hw_summary = hw_prof.stop()
    st1 = dict(model.store.stats)
    r_hits = st1.get("hits", 0) - st0.get("hits", 0)
    p_hits = st1.get("prefetch_hits", 0) - st0.get("prefetch_hits", 0)
    d_miss = st1.get("misses", 0) - st0.get("misses", 0)
    tot_req = max(1, r_hits + p_hits + d_miss)
    moe_prof = {}
    if model.a.is_moe:
        hist = np.stack([model.layers[i].routing_counts for i in sorted(model.layers)], axis=0)
        moe_prof = analyze_moe_routing_histogram(hist, model.a.top_k)

    h2 = step_times[len(step_times) // 2 :]
    h2_gb = step_gb[len(step_gb) // 2 :]
    h2_wt = step_wait[len(step_wait) // 2 :]
    hit_rate = (r_hits + p_hits) / float(tot_req)
    comp_gb = BT.compressor_gb()
    peak_gb = mx.get_peak_memory() / (2**30)
    tok_s_h2 = float(args.rows * len(h2) / sum(h2))
    bw_mean = hw_summary["power_and_thermal"]["board_watts_mean"]
    model.close()

    res = {
        "mode": "single_mac",
        "model_type": model.a.model_type,
        "n_layers": model.a.n_layers,
        "io_mode": args.io_mode,
        "policy": args.policy,
        "page_cache": bool(args.page_cache),
        "anchors": bool(args.anchors),
        "cache_gb": args.cache_gb,
        "rows": args.rows,
        "prompts": args.prompts,
        "prompt_len": args.prompt_len,
        "steps": args.steps,
        "tokens": args.rows * args.steps,
        "temp": temperature,
        "seed": args.seed,
        "ttft_s": round(ttft_s, 3),
        "tok_s_all": round(float(args.rows * len(step_times) / sum(step_times)), 2),
        "tok_s_second_half": round(tok_s_h2, 2),
        "tpot_p50_s": round(float(np.percentile(h2, 50)), 3),
        "tpot_p95_s": round(float(np.percentile(h2, 95)), 3),
        "tpot_p99_s": round(float(np.percentile(h2, 99)), 3),
        "ssd_gb_per_step": round(float(np.mean(h2_gb)), 3),
        "ssd_wait_s": round(float(np.mean(h2_wt)), 3),
        "slab_hit_rate": round(hit_rate, 4),
        "store_breakdown": {
            "resident_hits": int(r_hits),
            "async_prefetch_hits": int(p_hits),
            "blocking_misses": int(d_miss),
            "resident_hit_pct": round(100.0 * r_hits / tot_req, 2),
            "async_prefetch_hit_pct": round(100.0 * p_hits / tot_req, 2),
            "blocking_miss_pct": round(100.0 * d_miss / tot_req, 2),
            **_store_extra_breakdown(st0, st1),
        },
        "joules_per_token": round(bw_mean / tok_s_h2, 4) if bw_mean > 0 and tok_s_h2 > 0 else None,
        "peak_gb": round(peak_gb, 3),
        "compressor_gb": round(comp_gb, 3),
        "hw_profile": hw_summary,
        "moe_routing_profile": moe_prof,
    }
    if token_dump:
        meta = {"rank": 0, "hosts": [os.uname().nodename], "rows": args.rows, "waves": 1,
                "steps": args.steps, "group_rows": rep, "prompts_per_wave": args.prompts,
                "record_ids": list(range(args.prompts)), "wave_prompt_ids": [list(range(args.prompts))],
                "input_ids": prompts, "temp": temperature, "seed": args.seed, "schedule": "single"}
        res["token_dump"] = dump_bench_tokens(token_dump, meta, first=[first], tokens=[generated])
    print(json.dumps(res), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    return res


def plan_qwen_stages(
    slab_dir: Path,
    hosts: list[str],
    spec: str,
    rows: int,
    prompts: int,
    steps: int,
    cache_gb: float,
    affinity: bool,
) -> list[tuple[int, int]]:
    lay_doc = json.loads((slab_dir / "layout.json").read_text())
    n_layers = int(lay_doc["n_layers"])
    if not spec.startswith("auto"):
        return PL.parse_stages(spec, n_layers)
    amb = spec.split(":", 1)[1] if ":" in spec else "cold"
    kinds = ["m3" if h.endswith(".2") else ("m4_dev" if h.endswith(".3") else "m4") for h in hosts]
    nodes = [SC.preset_node(k, amb, f"r{i}-{k}") for i, k in enumerate(kinds)]
    n_exp = int(lay_doc["n_experts"])
    top_k = int(lay_doc["top_k"])
    first_v = next(iter(lay_doc["experts"].values()))
    stride = int(first_v["stride"])
    lay_specs = [SC.LayerSpec(i, expert_bytes=stride, n_experts=n_exp, top_k=top_k) for i in range(n_layers)]
    eff = SC.effective_streams(prompts, rows, steps * 0.7)
    aff_red = 0.15 if (affinity and n_exp > 1) else 0.0
    planned = SC.plan_thermal_io_stages(nodes, lay_specs, rows, eff, cache_gb, aff_red)
    return planned["stages"]


def cmd_pipe(args) -> dict:
    slab_dir = Path(args.slab_dir)
    rank = int(args.rank)
    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    world = len(hosts)
    rows, waves, steps = int(args.rows), int(args.waves), int(args.steps)
    np_wave = int(args.prompts)
    assert rows % np_wave == 0

    os.environ["DEEPINFER_CACHE_POLICY"] = args.policy
    os.environ["DEEPINFER_PAGE_CACHE"] = "1" if args.page_cache else "0"
    os.environ["STORE_LOOP_CUT"] = "1" if args.anchors else "0"
    ExpertStore.POLICY = args.policy
    ExpertStore.PAGE_CACHE = bool(args.page_cache)
    ExpertStore.LOOP_CUT = bool(args.anchors)

    temperature = float(os.environ.get("PIPE_TEMP", "1"))
    token_dump = os.environ.get("PIPE_TOKEN_DUMP", "")
    stages = plan_qwen_stages(
        slab_dir,
        hosts,
        args.stages,
        rows,
        np_wave,
        steps,
        args.cache_gb,
        bool(args.affinity),
    )
    lo_r, hi_r = stages[rank]
    is_first = rank == 0
    is_last = rank == world - 1
    spec_str = ",".join(f"{a}-{b - 1}" for a, b in stages)
    if is_first:
        print(f"[pipe] stages={spec_str} hosts={hosts} rows={rows} waves={waves} steps={steps}", flush=True)

    mx.random.seed(args.seed)
    model = QwenSlabModel(
        slab_dir,
        cache_gb=args.cache_gb,
        stage_range=(lo_r, hi_r),
        need_embed=is_first,
        need_head=is_last,
        io_mode=args.io_mode,
        crosswave_anchors=bool(args.anchors),
        hit_first=bool(args.hit_first),
        readahead=args.readahead,
    )
    import atexit
    atexit.register(model.close)
    a = model.a
    mesh = BT.Mesh(rank, hosts, port=args.port)

    distinct_waves = waves > 1 and (args.distinct_waves or (np_wave > 1 and (args.affinity or args.ragged or args.padded_max)))
    n_init_prompts = waves * np_wave if distinct_waves else np_wave
    eos_cycle = (4, 6, 8, 10, 12, 14, 18, 22)
    n_res_prompts = (
        waves * sum(1 for p in range(np_wave) if eos_cycle[p % len(eos_cycle)] < steps)
        if (args.ragged and args.continuous_eos)
        else 0
    )

    tok = load_tokenizer(slab_dir)
    all_prompts = build_qwen_prompts(
        tok,
        n_init_prompts + n_res_prompts,
        target_len=args.prompt_len,
        variable_len=bool(args.ragged),
        pad_to_max=bool(args.padded_max),
    )
    init_prompts = all_prompts[:n_init_prompts]
    res_prompts = all_prompts[n_init_prompts:]

    # 1. Pipeline-sharded zero-padding batched prefill over Thunderbolt 4
    t_pf0 = time.perf_counter()
    init_lens = [len(p) for p in init_prompts]
    if is_first:
        flat_ids = [tid for p in init_prompts for tid in p]
        h_in = model.embed(flat_ids)
        mx.eval(h_in)
        prev_sigs: list[dict[int, list[int]]] = [{} for _ in range(n_init_prompts)]
    else:
        msg_pf = mesh.recv(rank - 1)
        prev_sigs = msg_pf[0]
        h_in = BT._mx(msg_pf[1], True)

    h_out, init_kvs, part_sigs = prefill_stage_batch(model, h_in, init_lens)
    for m in range(n_init_prompts):
        prev_sigs[m].update(part_sigs[m])
    del h_in

    if not is_last:
        mesh.send(rank + 1, [prev_sigs, BT._np(h_out.astype(mx.bfloat16))])
        del h_out
        if is_first:
            ret = mesh.recv(world - 1)
            full_sigs, prefilled_first_raw = ret[0], ret[1]
        else:
            full_sigs, prefilled_first_raw = None, None
    else:
        offs = np.cumsum([0] + init_lens).tolist()
        last_idx = mx.array([offs[m + 1] - 1 for m in range(n_init_prompts)], dtype=mx.int32)
        lg_all = model.head(mx.fast.rms_norm(h_out[last_idx], model.norm, a.rms_norm_eps)).astype(mx.float32)
        mx.eval(lg_all)
        del h_out
        rep = rows // np_wave
        prefilled_first_raw = []
        if distinct_waves:
            for m in range(n_init_prompts):
                s_ids = sample_bench_logits(mx.broadcast_to(lg_all[m : m + 1], (rep, lg_all.shape[-1])), temperature)
                prefilled_first_raw.append(np.array(s_ids, dtype=np.int32).tolist())
        else:
            prefilled_first_raw = [[] for _ in range(waves)]
            for m in range(np_wave):
                for w in range(waves):
                    s_ids = sample_bench_logits(mx.broadcast_to(lg_all[m : m + 1], (rep, lg_all.shape[-1])), temperature)
                    prefilled_first_raw[w].extend(np.array(s_ids, dtype=np.int32).tolist())
        del lg_all
        full_sigs = prev_sigs
        if not is_first:
            mesh.send(0, [full_sigs, prefilled_first_raw])

    ttft_s = time.perf_counter() - t_pf0

    # Optional reserve prompts for continuous EOS slot hot-swapping
    res_kvs: list[SeqKV] = []
    res_first_toks: list[int] = []
    if n_res_prompts > 0:
        res_lens = [len(p) for p in res_prompts]
        if is_first:
            r_in = model.embed([tid for p in res_prompts for tid in p])
            mx.eval(r_in)
        else:
            r_in = BT._mx(mesh.recv(rank - 1)[0], True)
        r_out, res_kvs, _ = prefill_stage_batch(model, r_in, res_lens)
        del r_in
        if not is_last:
            mesh.send(rank + 1, [BT._np(r_out.astype(mx.bfloat16))])
            del r_out
            if is_first:
                res_first_toks = mesh.recv(world - 1)[0]
        else:
            r_offs = np.cumsum([0] + res_lens).tolist()
            r_last = mx.array([r_offs[m + 1] - 1 for m in range(n_res_prompts)], dtype=mx.int32)
            r_lg = model.head(mx.fast.rms_norm(r_out[r_last], model.norm, a.rms_norm_eps)).astype(mx.float32)
            mx.eval(r_lg)
            del r_out
            res_first_toks = [int(sample_bench_logits(r_lg[m : m + 1], temperature)[0].item()) for m in range(n_res_prompts)]
            del r_lg
            if not is_first:
                mesh.send(0, [res_first_toks])

    # 2. Affinity wave grouping (Proposition 1 + 2-opt Weighted-Jaccard packing)
    groups = None
    if distinct_waves:
        if args.affinity and a.is_moe:
            if is_first:
                sig_matrix = [[full_sigs[m][l] for l in range(a.n_layers)] for m in range(n_init_prompts)]
                groups = SC.group_waves_by_affinity(sig_matrix, waves, n_experts=a.n_experts)
                for peer in mesh.peers:
                    mesh.send(peer, [groups])
            else:
                groups = mesh.recv(0)[0]
        else:
            groups = [list(range(w * np_wave, (w + 1) * np_wave)) for w in range(waves)]
        wave_idxs = groups
        first_tokens = (
            [[t for m in grp for t in prefilled_first_raw[m]] for grp in groups] if is_first else None
        )
    else:
        wave_idxs = [list(range(np_wave)) for _ in range(waves)]
        first_tokens = prefilled_first_raw if is_first else None

    rep = rows // np_wave
    max_cap_all = (
        max(max(len(p) for p in init_prompts), max((len(p) for p in res_prompts), default=0)) + steps + 6
    )
    wave_states = [
        WaveKVState(
            a,
            [init_kvs[m] for m in wave_idxs[w]],
            [rep] * np_wave,
            lo_r,
            hi_r,
            max_new=steps + 4,
            ragged=bool(args.ragged),
            max_cap_override=max_cap_all,
        )
        for w in range(waves)
    ]
    init_kvs.clear()
    gc.collect()
    mx.clear_cache()
    if a.is_moe:
        for lay in model.layers.values():
            if lay.routing_counts is not None:
                lay.routing_counts.fill(0)
    st_decode0 = dict(model.store.stats)
    sent_decode0 = mesh.sent
    hw_prof = HardwareProfiler(interval_s=0.4).start()

    # 3. Asynchronous background socket threads so Metal compute never blocks on TCP I/O
    inq: queue.Queue = queue.Queue()
    outq: queue.Queue = queue.Queue(maxsize=16)
    stopping = False
    errs: list[BaseException] = []

    def _recv_loop(peer_r: int):
        try:
            while True:
                m = mesh.recv(peer_r)
                if m[0] == "stop":
                    inq.put(m)
                    return
                inq.put(m)
        except BaseException as exc:  # noqa: BLE001
            if not stopping:
                errs.append(exc)
                inq.put(["stop"])

    def _send_loop():
        try:
            while True:
                item = outq.get()
                if item is None:
                    return
                dst_r, payload = item
                mesh.send(dst_r, payload)
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    prev_peer = (world - 1) if is_first else (rank - 1)
    next_peer = 0 if is_last else (rank + 1)
    threading.Thread(target=_recv_loop, args=(prev_peer,), daemon=True).start()
    threading.Thread(target=_send_loop, daemon=True).start()

    done_at: list[tuple[float, int, int]] = []
    step_logs: list[dict] = []
    generated = np.empty((waves, steps, rows), dtype=np.int32) if token_dump and is_last else None
    swaps_executed = 0
    res_cursor = 0

    def maybe_eos_swap(w: int, k: int, toks: list[int]) -> tuple[list[int], tuple]:
        nonlocal swaps_executed, res_cursor
        if not (args.ragged and args.continuous_eos and res_kvs):
            return toks, ()
        swaps = []
        out_t = None
        for sp in range(np_wave):
            if k == eos_cycle[sp % len(eos_cycle)] and res_cursor < len(res_kvs):
                rid = res_cursor
                res_cursor += 1
                r0 = sp * rep
                swaps.append((r0, rep, rid))
                if out_t is None:
                    out_t = list(toks)
                out_t[r0 : r0 + rep] = [res_first_toks[rid]] * rep
                swaps_executed += 1
        return (toks if out_t is None else out_t), tuple(swaps)

    if args.schedule == "flexgen":
        # FlexGen weight-major multi-wave sweep: sweeps all `waves` sequentially per layer, barriers per step
        cur_w_toks = [list(first_tokens[w]) for w in range(waves)] if is_first else None
        for k in range(steps):
            idle_s = 0.0
            if not is_first:
                t_i0 = time.perf_counter()
                msg = inq.get()
                idle_s = time.perf_counter() - t_i0
                if msg[0] == "stop":
                    break
                hs = [BT._mx(arr, True) for arr in msg[1:]]
            else:
                if k > 0:
                    t_i0 = time.perf_counter()
                    msg = inq.get()
                    idle_s = time.perf_counter() - t_i0
                    if msg[0] == "stop":
                        break
                    cur_w_toks = msg[1]
                hs = [model.embed(cur_w_toks[w]) for w in range(waves)]
                mx.eval(*hs)

            b0 = model.store.stats["bytes"]
            w0 = model.store.stats["wait_s"]
            t_s0 = time.perf_counter()
            # Weight-major: load layer `i` once, run all `waves` through layer `i` before advancing to `i + 1`
            for i in range(lo_r, hi_r):
                lay = model.layers[i]
                nxt_lay = model.layers.get(i + 1)
                for w in range(waves):
                    ws = wave_states[w]
                    ao = lay.attn.decode_step(
                        mx.fast.rms_norm(hs[w], lay.in_norm, a.rms_norm_eps),
                        ws.k_cache[i],
                        ws.v_cache[i],
                        ws.pos,
                    )
                    hs[w] = hs[w] + ao
                    fo, _ = lay.ffn_forward(
                        mx.fast.rms_norm(hs[w], lay.post_norm, a.rms_norm_eps),
                        last_ids=ws.last_ids,
                        next_layer=nxt_lay if w == waves - 1 else None,
                        next_ids=[0] if (nxt_lay is not None and not a.is_moe) else None,
                    )
                    hs[w] = hs[w] + fo
                    mx.eval(hs[w])
            for w in range(waves):
                wave_states[w].advance()

            if is_last:
                sampled_all = []
                for w in range(waves):
                    hn = mx.fast.rms_norm(hs[w], model.norm, a.rms_norm_eps)
                    parts = []
                    for r0 in range(0, rows, 128):
                        parts.append(sample_bench_logits(model.head(hn[r0 : r0 + 128]).astype(mx.float32), temperature))
                        mx.eval(parts[-1])
                    sampled_all.append(np.array(mx.concatenate(parts), dtype=np.int32).tolist())
                if generated is not None:
                    generated[:, k, :] = sampled_all
                done_at.append((time.perf_counter(), waves - 1, k))
                if k + 1 < steps:
                    outq.put((0, ["toks", sampled_all]))
                else:
                    outq.put((0, ["stop"]))
            else:
                outq.put((next_peer, ["hs", *[BT._wire_view(x.astype(mx.bfloat16)) for x in hs]]))

            st_dt = time.perf_counter() - t_s0
            step_logs.append(
                {
                    "wave": 0,
                    "k": k,
                    "s": st_dt / waves,
                    "idle_s": idle_s / waves,
                    "GB": (model.store.stats["bytes"] - b0) / 1e9 / waves,
                    "ssd_wait_s": (model.store.stats["wait_s"] - w0) / waves,
                }
            )
        if is_first:
            # Wait for final stop from last rank, then propagate stop around ring
            if steps > 1:
                _ = inq.get()
        if not is_last:
            outq.put((next_peer, ["stop"]))
    else:
        # Circulating multi-wave pipeline (`waves` waves in flight simultaneously across `world` Macs)
        if is_first:
            for w in range(waves):
                inq.put(["seed", w, 0, first_tokens[w]])

        total_wave_steps = waves * steps
        processed = 0
        t_idle_start = time.perf_counter()
        while processed < total_wave_steps:
            msg = inq.get()
            idle_s = time.perf_counter() - t_idle_start
            if msg[0] == "stop":
                break

            if is_first:
                _, w, k, toks_in = msg
                toks_use, swaps = maybe_eos_swap(w, k, toks_in)
                for r0, cnt, rid in swaps:
                    wave_states[w].swap_slot(r0, cnt, res_kvs[rid], a)
                h = model.embed(toks_use)
                mx.eval(h)
            else:
                _, w, k, swaps, h_np = msg
                for r0, cnt, rid in swaps:
                    wave_states[w].swap_slot(r0, cnt, res_kvs[rid], a)
                h = BT._mx(h_np, True)

            b0 = model.store.stats["bytes"]
            w0 = model.store.stats["wait_s"]
            t_s0 = time.perf_counter()

            nxt_w = (w + 1) % waves
            if args.schedule == "shadow" or os.environ.get("PIPE_SHADOW_COHORT", "0") == "1":
                partner = (w ^ 1) if (w ^ 1) < waves else nxt_w
                # Prefer the immediate successor wave in the ring so experts loaded during `w`
                # stay shielded in the slab for `nxt_w`'s pass without stalling `w`.
                # `partner = w ^ 1` is only a fallback for layer keys missing from `nxt_w`
                # (kept to preserve W3 replay parity).
                shield_routes = dict(wave_states[nxt_w].last_ids)
                if partner != nxt_w:
                    for lk, lids in wave_states[partner].last_ids.items():
                        if lk not in shield_routes:
                            shield_routes[lk] = lids
                model.store.set_wave_shield(shield_routes)
            first_l_key = f"L{lo_r:02d}"
            nxt_w_ids = wave_states[nxt_w].last_ids.get(first_l_key, [0] if not a.is_moe else None)
            h = step_stage_wave(model, wave_states[w], h, next_wave_first_ids=nxt_w_ids)

            if is_last:
                hn = mx.fast.rms_norm(h, model.norm, a.rms_norm_eps)
                parts = []
                for r0 in range(0, rows, 128):
                    parts.append(sample_bench_logits(model.head(hn[r0 : r0 + 128]).astype(mx.float32), temperature))
                    mx.eval(parts[-1])
                sampled = np.array(mx.concatenate(parts), dtype=np.int32).tolist()
                now_done = time.perf_counter()
                done_at.append((now_done, w, k))
                if generated is not None:
                    generated[w, k] = sampled
                if k + 1 < steps:
                    outq.put((0, ["seed", w, k + 1, sampled]))
            else:
                mx.eval(h)
                outq.put((next_peer, ["wave", w, k, swaps, BT._wire_view(h.astype(mx.bfloat16))]))

            st_dt = time.perf_counter() - t_s0
            gb = (model.store.stats["bytes"] - b0) / 1e9
            wt = model.store.stats["wait_s"] - w0
            step_logs.append({"wave": w, "k": k, "s": st_dt, "idle_s": idle_s, "GB": gb, "ssd_wait_s": wt})
            processed += 1
            if processed % waves == 0 or k == steps - 1:
                print(
                    f"[rank {rank}] wave {w} step {k:2d}: stage {st_dt:5.2f}s idle {idle_s:5.2f}s "
                    f"SSD {gb:4.2f} GB (wait {wt:4.2f}s) peak {mx.get_peak_memory() / 2**30:4.2f} GiB",
                    flush=True,
                )
            t_idle_start = time.perf_counter()

        stopping = True
        outq.put((next_peer, ["stop"]))

    outq.put(None)
    time.sleep(0.15)
    if errs:
        raise errs[0]

    hw_summary = hw_prof.stop()
    st_decode1 = dict(model.store.stats)
    r_hits = st_decode1.get("hits", 0) - st_decode0.get("hits", 0)
    p_hits = st_decode1.get("prefetch_hits", 0) - st_decode0.get("prefetch_hits", 0)
    d_miss = st_decode1.get("misses", 0) - st_decode0.get("misses", 0)
    tot_req = max(1, r_hits + p_hits + d_miss)
    decode_wire_bytes = max(0, mesh.sent - sent_decode0)
    moe_prof = {}
    if a.is_moe:
        hist = np.stack([model.layers[i].routing_counts for i in sorted(model.layers)], axis=0)
        moe_prof = analyze_moe_routing_histogram(hist, a.top_k)

    half = step_logs[len(step_logs) // 2 :] if step_logs else step_logs
    anchor_cap = model.store.anchor_cap(f"L{lo_r:02d}") if hasattr(model.store, "anchor_cap") else 0
    hit_rate = (r_hits + p_hits) / float(tot_req)
    peak_gb = mx.get_peak_memory() / (2**30)
    comp_gb = BT.compressor_gb()

    out = {
        "rank": rank,
        "host": hosts[rank],
        "hosts": hosts,
        "model_type": a.model_type,
        "n_layers_total": a.n_layers,
        "stage_layers": f"{lo_r}-{hi_r - 1}",
        "stages_spec": spec_str,
        "schedule": args.schedule,
        "io_mode": args.io_mode,
        "policy": args.policy,
        "page_cache": bool(args.page_cache),
        "anchors": bool(args.anchors),
        "anchor_cap_per_layer": int(anchor_cap),
        "affinity": bool(args.affinity),
        "cache_gb": args.cache_gb,
        "rows": rows,
        "waves": waves,
        "prompts_per_wave": np_wave,
        "steps": steps,
        "temp": temperature,
        "seed": args.seed,
        "completed_wave_steps": len(step_logs) * (waves if args.schedule == "flexgen" else 1),
        "ttft_s": round(ttft_s, 3),
        "stage_s": round(float(np.mean([r["s"] for r in half])), 4),
        "idle_s": round(float(np.mean([r["idle_s"] for r in half])), 4),
        "ssd_gb_per_wave": round(float(np.mean([r["GB"] for r in half])), 4),
        "ssd_wait_s": round(float(np.mean([r["ssd_wait_s"] for r in half])), 4),
        "slab_hit_rate": round(hit_rate, 4),
        "store_breakdown": {
            "resident_hits": int(r_hits),
            "async_prefetch_hits": int(p_hits),
            "blocking_misses": int(d_miss),
            "resident_hit_pct": round(100.0 * r_hits / tot_req, 2),
            "async_prefetch_hit_pct": round(100.0 * p_hits / tot_req, 2),
            "blocking_miss_pct": round(100.0 * d_miss / tot_req, 2),
            **_store_extra_breakdown(st_decode0, st_decode1),
        },
        "tb4_network": {
            "decode_sent_mb": round(decode_wire_bytes / 1e6, 3),
            "wire_mb_per_wave": round((decode_wire_bytes / 1e6) / max(1, len(step_logs)), 3),
        },
        "peak_gb": round(peak_gb, 3),
        "compressor_gb": round(comp_gb, 3),
        "hw_profile": hw_summary,
        "moe_routing_profile": moe_prof,
    }
    if groups is not None and is_first:
        out["wave_groups"] = groups
    if args.ragged or args.padded_max:
        out["ragged_mode"] = (
            "ragged_continuous_eos"
            if (args.ragged and args.continuous_eos)
            else ("ragged_static" if args.ragged else "padded_max_static")
        )
        n_swaps_exp = waves * sum(1 for p in range(np_wave) if eos_cycle[p % len(eos_cycle)] < steps)
        out["swaps_executed"] = int(swaps_executed if is_first else (n_swaps_exp if args.continuous_eos else 0))

    if is_last and len(done_at) >= 2:
        if args.schedule == "flexgen":
            ts_list = [ts for ts, _, _ in done_at]
            tok_s_all = (rows * waves) * (len(ts_list) - 1) / max(1e-6, ts_list[-1] - ts_list[0])
            h2_ts = ts_list[len(ts_list) // 2 :]
            tok_s_h2 = (rows * waves) * (len(h2_ts) - 1) / max(1e-6, h2_ts[-1] - h2_ts[0])
            itls = np.diff(ts_list)
            tpots = itls
        else:
            ts_all = [ts for ts, _, _ in done_at]
            tok_s_all = rows * (len(ts_all) - 1) / max(1e-6, ts_all[-1] - ts_all[0])
            h2_d = done_at[len(done_at) // 2 :]
            tok_s_h2 = rows * (len(h2_d) - 1) / max(1e-6, h2_d[-1][0] - h2_d[0][0])
            itls = np.diff([ts for ts, _, _ in h2_d])
            by_w: dict[int, list[float]] = {}
            for ts, w_id, _ in h2_d:
                by_w.setdefault(w_id, []).append(ts)
            tpot_list = [dt for w_ts in by_w.values() for dt in np.diff(w_ts)]
            tpots = np.array(tpot_list if tpot_list else itls, dtype=np.float64)

        out["tok_s_all"] = round(float(tok_s_all), 2)
        out["tok_s_second_half"] = round(float(tok_s_h2), 2)
        out["tokens"] = len(done_at) * rows * (waves if args.schedule == "flexgen" else 1)
        out["itl_p50_s"] = round(float(np.percentile(itls, 50)), 3)
        out["itl_p95_s"] = round(float(np.percentile(itls, 95)), 3)
        out["itl_p99_s"] = round(float(np.percentile(itls, 99)), 3)
        out["tpot_p50_s"] = round(float(np.percentile(tpots, 50)), 3)
        out["tpot_p95_s"] = round(float(np.percentile(tpots, 95)), 3)
        out["tpot_p99_s"] = round(float(np.percentile(tpots, 99)), 3)

        if args.ragged or args.padded_max:
            if args.ragged and args.continuous_eos:
                occ_all, occ_h2 = 1.0, 1.0
            else:
                b_np = [eos_cycle[p % len(eos_cycle)] for p in range(np_wave)]
                occ_all = sum(min(b, steps) for b in b_np) / float(np_wave * steps)
                k_mid = steps // 2
                occ_h2 = sum(max(0, min(b, steps) - k_mid) for b in b_np) / float(np_wave * (steps - k_mid))
            out["useful_occupancy_second_half_pct"] = round(occ_h2 * 100.0, 2)
            out["useful_tok_s_all"] = round(float(tok_s_all * occ_all), 2)
            out["useful_tok_s_second_half"] = round(float(tok_s_h2 * occ_h2), 2)

    if token_dump and (is_first or is_last):
        if is_last and len(done_at) != steps * (1 if args.schedule == "flexgen" else waves):
            raise RuntimeError(f"incomplete Qwen pipeline token dump: {len(done_at)} completions")
        meta = {"rank": rank, "hosts": hosts, "rows": rows, "waves": waves, "steps": steps,
                "group_rows": rep, "prompts_per_wave": np_wave, "wave_prompt_ids": wave_idxs,
                "record_ids": list(range(n_init_prompts)), "input_ids": init_prompts,
                "reserve_input_ids": res_prompts, "temp": temperature, "seed": args.seed,
                "schedule": args.schedule}
        out["token_dump"] = dump_bench_tokens(token_dump, meta, first=first_tokens if is_first else None,
                                              tokens=generated)
    model.close()
    print(json.dumps(out), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Qwen3 MoE & Dense out-of-core unified-memory slab engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_par = sub.add_parser("parity")
    p_par.add_argument("raw_dir")
    p_par.add_argument("slab_dir")
    p_par.add_argument("--cache-gb", type=float, default=0.85)
    p_par.add_argument("--num-prompts", type=int, default=6)
    p_par.add_argument("--max-new", type=int, default=24)
    p_par.add_argument("--out", default="")

    p_sng = sub.add_parser("single")
    p_sng.add_argument("slab_dir")
    p_sng.add_argument("--rows", type=int, default=256)
    p_sng.add_argument("--prompts", type=int, default=16)
    p_sng.add_argument("--prompt-len", type=int, default=32)
    p_sng.add_argument("--steps", type=int, default=16)
    p_sng.add_argument("--cache-gb", type=float, default=1.0)
    p_sng.add_argument("--io-mode", choices=["fnocache", "mmap"], default="fnocache")
    p_sng.add_argument("--policy", choices=["cycle", "lru"], default="cycle")
    p_sng.add_argument("--page-cache", type=int, default=0)
    p_sng.add_argument("--anchors", type=int, default=1)
    p_sng.add_argument("--hit-first", type=int, default=1)
    p_sng.add_argument("--readahead", type=int, default=16)
    p_sng.add_argument("--ragged", type=int, default=0)
    p_sng.add_argument("--padded-max", type=int, default=0)
    p_sng.add_argument("--seed", type=int, default=7)
    p_sng.add_argument("--out", default="")

    p_pip = sub.add_parser("pipe")
    p_pip.add_argument("slab_dir")
    p_pip.add_argument("rank", type=int)
    p_pip.add_argument("hosts")
    p_pip.add_argument("stages")
    p_pip.add_argument("rows", type=int)
    p_pip.add_argument("waves", type=int)
    p_pip.add_argument("steps", type=int)
    p_pip.add_argument("--prompts", type=int, default=16)
    p_pip.add_argument("--prompt-len", type=int, default=32)
    p_pip.add_argument("--cache-gb", type=float, default=0.60)
    p_pip.add_argument("--schedule", choices=["wave", "shadow", "flexgen"], default="wave")
    p_pip.add_argument("--io-mode", choices=["fnocache", "mmap"], default="fnocache")
    p_pip.add_argument("--policy", choices=["cycle", "lru"], default="cycle")
    p_pip.add_argument("--page-cache", type=int, default=0)
    p_pip.add_argument("--anchors", type=int, default=1)
    p_pip.add_argument("--hit-first", type=int, default=1)
    p_pip.add_argument("--readahead", type=int, default=16)
    p_pip.add_argument("--affinity", type=int, default=0)
    p_pip.add_argument("--distinct-waves", type=int, default=0)
    p_pip.add_argument("--ragged", type=int, default=0)
    p_pip.add_argument("--padded-max", type=int, default=0)
    p_pip.add_argument("--continuous-eos", type=int, default=0)
    p_pip.add_argument("--port", type=int, default=5640)
    p_pip.add_argument("--seed", type=int, default=7)
    p_pip.add_argument("--out", default="")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "parity":
        cmd_parity(args)
    elif args.cmd == "single":
        cmd_single(args)
    elif args.cmd == "pipe":
        cmd_pipe(args)


if __name__ == "__main__":
    main()
