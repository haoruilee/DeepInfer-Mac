"""Measure causal cross-layer and residual-transport router forecasts.

Capture real Qwen decode inputs with qwen_ssd_decode_ab.py --trace
--hidden-dir DIR. Predict future expert IDs from earlier normalized
residuals and the preceding token's layer-to-layer logit displacement.
Only prior-token information contributes to the transported forecast.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from scripts.qwen_slab_engine import QwenLinear


DISTANCES = tuple(range(1, 25))
MIXES = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_gates(slab, layers):
    gates, norms = [], []
    for i in range(layers):
        tensors = mx.load(str(slab / "dense" / f"L{i:02d}.safetensors"))
        gate = QwenLinear(tensors, "mlp.gate")
        w = (mx.dequantize(gate.w, gate.s, gate.b, group_size=64, bits=4)
             if gate.s is not None else gate.w)
        gates.append(np.array(w.astype(mx.float32)))
        norms.append(np.array(tensors["post_attention_layernorm.weight"].astype(mx.float32)))
    return np.stack(gates), np.stack(norms)


def top(scores, k):
    return np.argsort(-scores, axis=-1, kind="stable")[..., :k].astype(np.uint8)


def analyze(record, bits, gates, norms):
    hidden = (bits.astype(np.uint32) << 16).view(np.float32)
    routes = np.asarray([[row["route"][0] for row in step] for step in record["routes"]])
    steps, layers, k = routes.shape
    experts = gates.shape[1]
    actual = np.zeros((steps, layers, experts), dtype=bool)
    np.put_along_axis(actual, routes, True, axis=2)
    unit = hidden / norms[None, :, :]
    actual_scores = np.stack([hidden[:, i] @ gates[i].T for i in range(layers)], axis=1)
    reports, forecasts = {}, {}
    for distance in DISTANCES:
        metrics = {"native": [], **{f"mix-{mix:g}": [] for mix in MIXES}, "causal-fit": []}
        predicted = {method: np.zeros((steps, layers-distance, k), dtype=np.uint8) for method in metrics}
        for a in range(layers-distance):
            l = a + distance
            base = (unit[:, a] * norms[l]) @ gates[l].T
            prior_delta = actual_scores[:-1, l] - base[:-1]
            native = hidden[:, a] @ gates[l].T
            predicted["native"][:, a] = top(native, k)
            for mix in MIXES:
                scores = base.copy()
                scores[1:] += mix * prior_delta
                predicted[f"mix-{mix:g}"][:, a] = top(scores, k)
            # Estimate the offset's correlation using *earlier* observed
            # displacements, never the token whose routes are predicted.
            dot = np.sum(prior_delta[1:] * prior_delta[:-1], axis=-1)
            energy = np.sum(prior_delta[:-1] ** 2, axis=-1)
            beta = np.full(steps-1, .5, dtype=np.float32)
            if steps > 2:
                beta[1:] = np.clip((np.cumsum(dot) + .5) / (np.cumsum(energy) + 1), 0, 1)
            scores = base.copy()
            scores[1:] += beta[:, None] * prior_delta
            predicted["causal-fit"][:, a] = top(scores, k)
        for name, ids in predicted.items():
            matches = np.take_along_axis(actual[:, distance:], ids, axis=-1)
            reports.setdefault(str(distance), {})[name] = [float(matches[..., :n].mean()) for n in (1, 4, 8)]
            if name in ("native", "mix-0.5"):
                forecasts[f"d{distance}-{name}"] = ids
    return reports, forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slab", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("hidden_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(128 << 20)
    with args.trace.open() as f:
        environment = json.loads(next(f))
        records = [json.loads(line) for line in f]
    gates, norms = load_gates(args.slab, environment["layers"])
    for r in records:
        with np.load(args.hidden_dir / r["hidden_capture"]) as capture:
            report, ranks = analyze(r, capture["hidden_bits"], gates, norms)
        np.savez_compressed(args.out / f'{r["case"]}-forecasts.npz', **ranks)
        print(json.dumps(dict(case=r["case"], precision_top1_top4_top8=report)), flush=True)


if __name__ == "__main__":
    main()
