"""Convert MLX 4-bit Qwen3 (Dense `qwen3` and Sparse MoE `qwen3_moe`) checkpoints into
16 KiB page-aligned `ExpertStore` slab format (`deepinfer_mac/format.py` + `store.py`).

Zero re-quantization: preserves exact U32 packed 4-bit weights and BF16 scales/biases bit-for-bit.
- `qwen3_moe` (e.g. `Qwen3-30B-A3B-4bit`): 128 routed experts/layer written as 128 contiguous
  16 KiB-aligned `ExpertLayout(4, 4, 4, dim=2048, inter=768)` records per `experts/L{nn}.bin`.
- `qwen3` Dense (e.g. `Qwen3-14B-4bit`): each layer's SwiGLU FFN (`gate_proj, up_proj, down_proj`)
  written as 1 contiguous 16 KiB-aligned `ExpertLayout(4, 4, 4, dim=5120, inter=17408)` record (`e=0`)
  per `experts/L{nn}.bin`, corresponding to the `(E, k) = (1, 1)` dense special case of `ExpertStore`.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deepinfer_mac import format as F  # noqa: E402


def _raw_bytes(arr: mx.array, expected_dtype: str) -> bytes:
    if expected_dtype == "uint32":
        if arr.dtype != mx.uint32:
            raise TypeError(f"expected uint32 tensor, got {arr.dtype}")
        return np.array(arr, dtype=np.uint32).tobytes()
    if expected_dtype == "bfloat16":
        if arr.dtype != mx.bfloat16:
            arr = arr.astype(mx.bfloat16)
        return np.array(arr.view(mx.uint16), dtype=np.uint16).tobytes()
    raise ValueError(f"unsupported dtype {expected_dtype!r}")


def convert_checkpoint(raw_dir: Path, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    cfg = json.loads((raw_dir / "config.json").read_text())
    model_type = cfg["model_type"]
    if model_type not in ("qwen3", "qwen3_moe"):
        raise ValueError(f"unsupported model_type {model_type!r}")

    n_layers = int(cfg["num_hidden_layers"])
    dim = int(cfg["hidden_size"])
    is_moe = model_type == "qwen3_moe"
    inter = int(cfg["moe_intermediate_size"] if is_moe else cfg["intermediate_size"])
    n_experts = int(cfg["num_experts"]) if is_moe else 1
    top_k = int(cfg["num_experts_per_tok"]) if is_moe else 1

    q_cfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    bits = int(q_cfg.get("bits", 4))
    group_size = int(q_cfg.get("group_size", 64))
    if bits != 4 or group_size != F.GROUP:
        raise ValueError(f"expected 4-bit group_size=64 checkpoint, got bits={bits} group_size={group_size}")

    lay = F.ExpertLayout(4, 4, 4, dim=dim, inter=inter)
    pad_bytes = b"\x00" * (lay.stride - lay.nbytes)

    (out_dir / "dense").mkdir(parents=True, exist_ok=True)
    (out_dir / "experts").mkdir(parents=True, exist_ok=True)

    for meta_name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
    ):
        src = raw_dir / meta_name
        if src.exists():
            shutil.copy2(src, out_dir / meta_name)

    idx_path = raw_dir / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text())["weight_map"]
    else:
        single = raw_dir / "model.safetensors"
        hdr_tensors = mx.load(str(single))
        weight_map = {k: "model.safetensors" for k in hdr_tensors}
        del hdr_tensors

    shard_cache: dict[str, dict[str, mx.array]] = {}

    def load_shard_cached(shard_name: str) -> dict[str, mx.array]:
        if shard_name not in shard_cache:
            # Keep at most 2 shards open in RAM so conversion stays < 10 GiB even on 5 GiB shards.
            if len(shard_cache) >= 2:
                oldest = next(iter(shard_cache))
                del shard_cache[oldest]
                mx.clear_cache()
            shard_cache[shard_name] = mx.load(str(raw_dir / shard_name))
        return shard_cache[shard_name]

    def get_tensor(key: str) -> mx.array:
        sh = weight_map[key]
        return load_shard_cached(sh)[key]

    # 1. Global tensors (embed_tokens, norm, lm_head)
    globals_dict: dict[str, mx.array] = {}
    for k in sorted(weight_map):
        if ".layers." not in k:
            clean = k[len("model.") :] if k.startswith("model.") else k
            globals_dict[clean] = get_tensor(k)
    if cfg.get("tie_word_embeddings", False) and "lm_head.weight" not in globals_dict:
        for suf in ("weight", "scales", "biases"):
            ek = f"embed_tokens.{suf}"
            if ek in globals_dict:
                globals_dict[f"lm_head.{suf}"] = globals_dict[ek]
    mx.save_safetensors(str(out_dir / "dense" / "globals.safetensors"), globals_dict)
    del globals_dict

    # 2. Per-layer dense attention/norms/router + page-aligned FFN/expert `.bin`
    experts_meta: dict[str, dict] = {}
    for l_idx in range(n_layers):
        l_key = f"L{l_idx:02d}"
        prefix = f"model.layers.{l_idx}."
        dense_layer: dict[str, mx.array] = {}
        for k in sorted(k for k in weight_map if k.startswith(prefix)):
            sub = k[len(prefix) :]
            if is_moe and sub.startswith("mlp.switch_mlp."):
                continue
            if (not is_moe) and sub.startswith("mlp."):
                continue
            dense_layer[sub] = get_tensor(k)
        mx.save_safetensors(str(out_dir / "dense" / f"{l_key}.safetensors"), dense_layer)
        del dense_layer

        bin_path = out_dir / "experts" / f"{l_key}.bin"
        tmp_bin = bin_path.with_suffix(".bin.tmp")
        if is_moe:
            g_q = get_tensor(f"{prefix}mlp.switch_mlp.gate_proj.weight")
            g_s = get_tensor(f"{prefix}mlp.switch_mlp.gate_proj.scales")
            g_b = get_tensor(f"{prefix}mlp.switch_mlp.gate_proj.biases")
            u_q = get_tensor(f"{prefix}mlp.switch_mlp.up_proj.weight")
            u_s = get_tensor(f"{prefix}mlp.switch_mlp.up_proj.scales")
            u_b = get_tensor(f"{prefix}mlp.switch_mlp.up_proj.biases")
            d_q = get_tensor(f"{prefix}mlp.switch_mlp.down_proj.weight")
            d_s = get_tensor(f"{prefix}mlp.switch_mlp.down_proj.scales")
            d_b = get_tensor(f"{prefix}mlp.switch_mlp.down_proj.biases")
            mx.eval(g_q, g_s, g_b, u_q, u_s, u_b, d_q, d_s, d_b)
            with tmp_bin.open("wb") as fp:
                for e in range(n_experts):
                    chunks = [
                        _raw_bytes(g_q[e], "uint32"),
                        _raw_bytes(g_s[e], "bfloat16"),
                        _raw_bytes(g_b[e], "bfloat16"),
                        _raw_bytes(u_q[e], "uint32"),
                        _raw_bytes(u_s[e], "bfloat16"),
                        _raw_bytes(u_b[e], "bfloat16"),
                        _raw_bytes(d_q[e], "uint32"),
                        _raw_bytes(d_s[e], "bfloat16"),
                        _raw_bytes(d_b[e], "bfloat16"),
                    ]
                    rec = b"".join(chunks)
                    if len(rec) != lay.nbytes:
                        raise RuntimeError(f"{l_key} expert {e}: {len(rec)} != {lay.nbytes}")
                    fp.write(rec)
                    if pad_bytes:
                        fp.write(pad_bytes)
        else:
            g_q = get_tensor(f"{prefix}mlp.gate_proj.weight")
            g_s = get_tensor(f"{prefix}mlp.gate_proj.scales")
            g_b = get_tensor(f"{prefix}mlp.gate_proj.biases")
            u_q = get_tensor(f"{prefix}mlp.up_proj.weight")
            u_s = get_tensor(f"{prefix}mlp.up_proj.scales")
            u_b = get_tensor(f"{prefix}mlp.up_proj.biases")
            d_q = get_tensor(f"{prefix}mlp.down_proj.weight")
            d_s = get_tensor(f"{prefix}mlp.down_proj.scales")
            d_b = get_tensor(f"{prefix}mlp.down_proj.biases")
            mx.eval(g_q, g_s, g_b, u_q, u_s, u_b, d_q, d_s, d_b)
            with tmp_bin.open("wb") as fp:
                chunks = [
                    _raw_bytes(g_q, "uint32"),
                    _raw_bytes(g_s, "bfloat16"),
                    _raw_bytes(g_b, "bfloat16"),
                    _raw_bytes(u_q, "uint32"),
                    _raw_bytes(u_s, "bfloat16"),
                    _raw_bytes(u_b, "bfloat16"),
                    _raw_bytes(d_q, "uint32"),
                    _raw_bytes(d_s, "bfloat16"),
                    _raw_bytes(d_b, "bfloat16"),
                ]
                rec = b"".join(chunks)
                if len(rec) != lay.nbytes:
                    raise RuntimeError(f"{l_key} dense FFN: {len(rec)} != {lay.nbytes}")
                fp.write(rec)
                if pad_bytes:
                    fp.write(pad_bytes)

        tmp_bin.replace(bin_path)
        experts_meta[l_key] = lay.to_json()
        if (l_idx + 1) % 8 == 0 or l_idx + 1 == n_layers:
            print(
                f"  converted {l_idx + 1}/{n_layers} layers ({bin_path.stat().st_size / 2**20:.1f} MiB/layer)",
                flush=True,
            )

    shard_cache.clear()
    mx.clear_cache()

    layout_doc = {
        "model_type": model_type,
        "n_layers": n_layers,
        "dim": dim,
        "inter": inter,
        "n_experts": n_experts,
        "top_k": top_k,
        "experts": experts_meta,
    }
    (out_dir / "layout.json").write_text(json.dumps(layout_doc, indent=2))
    elapsed = time.perf_counter() - t0
    total_exp_gib = (n_layers * n_experts * lay.stride) / (2**30)
    print(
        f"=== Converted {model_type} ({n_layers} layers, {n_experts} records/layer, "
        f"{total_exp_gib:.2f} GiB slab records) -> {out_dir} in {elapsed:.1f}s ===",
        flush=True,
    )
    return layout_doc


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: convert_qwen_slabs.py <raw_dir> <out_dir>")
    convert_checkpoint(Path(sys.argv[1]), Path(sys.argv[2]))


if __name__ == "__main__":
    main()
