"""Replay paged Q8 decode through seven synthetic Qwen MoE layers on Metal.

PYTHONPATH=. python experiments/qwen_paged_q8_decode_ab.py --seed 458

The usual tiny fixture has 32 channels, which would compare the fallback
to itself. Use 128 per head and 8:1 GQA. All experts stay resident. Time
16 greedy steps by default, excluding the prompt and the initial Q8 upload.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_cross_model_generality import _make_synthetic_qwen_checkpoint  # noqa: E402
from convert_qwen_slabs import convert_checkpoint  # noqa: E402
from deepinfer_mac import paged_attention as pa  # noqa: E402
from qwen_slab_engine import QwenSlabModel, _decode_steps, prefill_stage_batch  # noqa: E402


def prepare(model, slots, prompts):
    """Prefill before timing. Bound the temporary activations per row."""
    state, first = [], []
    for tokens in prompts:
        history = None
        for start in range(0, len(tokens), 256):
            part = tokens[start:start + 256]
            h, histories, _ = prefill_stage_batch(
                model, model.embed(part), [len(part)], resident_slots=slots, histories=[history]
            )
            history = histories[0]
            mx.eval(h, *history.k.values(), *history.v.values())
        assert history.length == len(tokens)
        state.append(history)
        first.append(h[-1:])
    normed = mx.fast.rms_norm(mx.concatenate(first), model.norm, model.a.rms_norm_eps)
    token = mx.argmax(model.head(normed), axis=-1)
    mx.eval(token)
    return state, token


def compare(model, slots, rows, length, steps, rounds, seed):
    rng = np.random.default_rng(seed)
    prompts = rng.integers(0, 256, size=(rows, length)).tolist()
    start_ns = perf_counter_ns()
    caches, token = prepare(model, slots, prompts)
    prefill_us = (perf_counter_ns() - start_ns) / 1000
    initial_bytes = model.store.stats["bytes"]

    def run(mode):
        with patch.dict(os.environ, {"DEEPINFER_Q8_PAIR_READS": str(mode)}):
            wave = pa.PagedQ8Wave(model, simds_override=4)
            wave.bind([SimpleNamespace(kv=c, position=length, prompt_tokens=p)
                       for c, p in zip(caches, prompts, strict=True)])
            mx.eval(wave.table, *wave.k_cache.values(), *wave.v_cache.values())
            mx.synchronize()
            start = perf_counter_ns()
            decoded = list(_decode_steps(model, wave, slots, token, steps))
            mx.synchronize()
            us = (perf_counter_ns() - start) / (1000 * steps)
        assert len(decoded) == steps and wave.positions.tolist() == [length + steps] * rows
        ids = np.asarray([v[0] for v in decoded], dtype=np.int32)
        scores = np.stack([np.asarray(v[1].astype(mx.float32)) for v in decoded])
        assert scores.shape == (steps, rows, 256) and np.isfinite(scores).all()
        assert model.store.stats["bytes"] == initial_bytes
        return us, hashlib.sha256(ids.tobytes() + scores.tobytes()).hexdigest(), ids

    # Count dispatches only during warm-up. Comparing a fallback to itself
    # would give bitwise parity without exercising the proposed kernel.
    def warmup(mode, name):
        with patch.object(pa, name, wraps=getattr(pa, name)) as calls:
            _, fingerprint, ids = run(mode)
            assert calls.call_count == steps * len(model.layers)
            return fingerprint, ids

    expected, ids = warmup(0, "_paged_q8_attention")
    actual, _ = warmup(1, "_paired_q8_attention")
    assert actual == expected
    samples = [[], []]
    wins = 0
    for i in range(rounds):
        for mode in ([0, 1, 1, 0] if i % 2 == 0 else [1, 0, 0, 1]):
            us, fingerprint, _ = run(mode)
            assert fingerprint == expected, (rows, length, mode, fingerprint, expected)
            samples[mode].append(us)
        # Compare the two block totals within the same ABBA or BAAB round.
        wins += sum(samples[1][-2:]) < sum(samples[0][-2:])
    a, b = map(median, samples)
    return dict(rows=rows, prompt=length, steps=steps, rounds=rounds, wins=wins,
                baseline_step_us=a, paired_step_us=b, drop_pct=100 * (1 - b / a),
                prefill_us=prefill_us, baseline_samples_us=samples[0], paired_samples_us=samples[1],
                output_ids=ids.tolist(), output_sha256=expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=458)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.steps) < 1:
        parser.error("Use positive rounds and steps")
    cases = [(1, 64), (4, 1024), (4, 4096), (1, 8193), (4, 8193)]
    if args.reverse:
        cases.reverse()
    with TemporaryDirectory() as work:
        directory = Path(work)
        root = directory / "slab"
        checkpoint = _make_synthetic_qwen_checkpoint(directory, is_moe=True, n_heads=8, n_kv_heads=1, head_dim=128)
        convert_checkpoint(checkpoint, root)
        model = QwenSlabModel(root, cache_gb=0.125, cold_start=False)
        try:
            slots = model.resident_slot_table()
            for rows, length in cases:
                stats = compare(model, slots, rows, length, args.steps, args.rounds, args.seed)
                print(json.dumps(dict(seed=args.seed, mlx=mx.__version__, **stats)), flush=True)
        finally:
            model.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required.")
    main()
