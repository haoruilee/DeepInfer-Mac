"""Full-depth Qwen3-30B QKV parity smoke with a 512 MiB expert slab.

PYTHONPATH=. python experiments/qwen_streamed_qkv_parity.py "$SLAB"
One cache-cleared pass per arm checks the first five IDs and their logits.
The timing is incidental to the parity check.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import struct
import subprocess
from time import perf_counter

import mlx.core as mx
import numpy as np

from qwen_metal_decode_ab import ROOT, RUN, SOURCE
from scripts import qwen_slab_engine as q


def tensor_sizes(path):
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    return {name: (tensor["data_offsets"][1] - tensor["data_offsets"][0], tensor["shape"])
            for name, tensor in header.items() if name != "__metadata__"}


def nominal_weight_bytes(slab):
    """Logical active weight payload per single-row decode, excluding KV/temporaries."""
    config = json.loads((slab / "config.json").read_text())
    layout = json.loads((slab / "layout.json").read_text())["experts"]
    expert = sum(r["nbytes"] * config["num_experts_per_tok"] for r in layout.values())
    dense = sum(n for file in (slab / "dense").glob("L*.safetensors")
                for n, _ in tensor_sizes(file).values())
    globals_ = tensor_sizes(slab / "dense/globals.safetensors")
    head = sum(n for name, (n, _) in globals_.items() if not name.startswith("embed_tokens."))
    embed = sum(n // shape[0] for name, (n, shape) in globals_.items() if name.startswith("embed_tokens."))
    return dict(active_experts=expert, dense_layers=dense, head_and_norm=head,
                embedding_row=embed, total=expert + dense + head + embed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("slab", type=Path)
    slab = p.parse_args().slab.expanduser()
    record = next(r for r in map(json.loads, SOURCE.read_text().splitlines()) if r.get("run") == RUN)
    prompt = record["input_ids"][0]
    mx.set_cache_limit(128 << 20)
    model = q.QwenSlabModel(slab, cache_gb=.5, cold_start=False)
    try:
        views = []
        for i, layer in model.layers.items():
            d = mx.load(str(slab / "dense" / f"L{i:02d}.safetensors"))
            separate = [q.QwenLinear(d, f"self_attn.{n}_proj") for n in ("q", "k", "v")]
            mx.eval(*(x for v in separate for x in (v.w, v.s, v.b)))
            views.append((layer.attn, layer.attn.project_qkv, separate))

        def replay(legacy):
            for at, fn, p in views:
                at.project_qkv = (lambda x, *, decode=False, p=p: tuple(v(x) for v in p)) if legacy else fn
            model.store.clear_cache()
            start = perf_counter()
            rows = list(q.slab_greedy_steps(model, prompt, 5))
            return [t for t, _ in rows], [np.array(v.astype(mx.float32)) for _, v in rows], perf_counter() - start

        before, a, old_s = replay(True)
        after, b, new_s = replay(False)
        error = max(float(np.max(np.abs(x - y))) for x, y in zip(a, b, strict=True))
        print(json.dumps(dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                               text=True).strip(),
                              mlx=version("mlx"), device=mx.device_info()["device_name"],
                              cache_gib=.5, layers=len(model.layers), prompt=prompt,
                              before_tokens=before, after_tokens=after, max_logit_diff=error,
                              before_s=old_s, after_s=new_s, peak_mlx_bytes=mx.get_peak_memory(),
                              weight_bytes=nominal_weight_bytes(slab),
                              protocol="one cache-cleared pass per arm; numerical parity scope")), flush=True)
        if before != after or error:
            raise RuntimeError("full-model QKV numerical parity changed")
    finally:
        model.close()


if __name__ == "__main__":
    main()
