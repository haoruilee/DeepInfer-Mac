"""Measure serial and batched greedy generation on the same warm Qwen MoE fixture."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx
import numpy as np


def host_batch(q, model, prompts, count):
    """Run the original prefill and wave APIs with greedy rather than random sampling."""
    lens = list(map(len, prompts))
    h = model.embed([t for prompt in prompts for t in prompt])
    h, kvs, _ = q.prefill_stage_batch(model, h, lens)
    h = h[mx.array(np.cumsum(lens, dtype=np.int32) - 1)]
    tokens = None
    for i in range(count):
        if i:
            if i == 1:
                state = q.WaveKVState(model.a, kvs, [1] * len(lens), model.lo, model.hi,
                                      max_new=count + 2, ragged=len(set(lens)) > 1)
            h = q.step_stage_wave(model, state, model.embed(tokens))
        logits = model.head(mx.fast.rms_norm(h, model.norm, model.a.rms_norm_eps))
        tokens = mx.argmax(logits, axis=-1).tolist()
        yield tokens


def mlx_batch(model, prompts, count):
    """MLX-LM model and KV cache with one-step-ahead greedy dispatch."""
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    tokens = mx.array(prompts)
    previous = None
    for _ in range(count):
        logits = model(tokens, cache=cache)[:, -1, :]
        tokens = mx.argmax(logits, axis=-1, keepdims=True)
        mx.async_eval(tokens)
        if previous is not None:
            yield previous.reshape(-1).tolist()
        previous = tokens
    yield previous.reshape(-1).tolist()


def measure(q, model, prompts, engine, batched):
    outputs = []
    start = perf_counter()
    count = 32
    if engine == "mlx-lm":
        for group in ([prompts] if batched else [[p] for p in prompts]):
            outputs.extend(list(row) for row in zip(*mlx_batch(model, group, count)))
    elif batched:
        if engine == "resident":
            steps = q.slab_greedy_batch_steps(model, prompts, count, resident=True)
            columns = [ids for ids, _ in steps]
        else:
            columns = list(host_batch(q, model, prompts, count))
        outputs = [list(row) for row in zip(*columns)]
    else:
        for prompt in prompts:
            kwargs = {"resident": True} if engine == "resident" else {}
            outputs.append([token for token, _ in q.slab_greedy_steps(model, prompt, count, **kwargs)])
    elapsed = perf_counter() - start
    assert len(outputs) == len(prompts) and all(len(row) == count for row in outputs)
    return outputs, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=["host", "resident", "mlx-lm"], required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve() / "tests"))
    from test_cross_model_generality import _make_synthetic_qwen_checkpoint, convert_checkpoint
    import qwen_slab_engine as q

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = _make_synthetic_qwen_checkpoint(root, is_moe=True)
        if args.engine == "mlx-lm":
            from mlx_lm.utils import load_model

            config = dict(decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=256)
            model, _ = load_model(raw, model_config=config)
        else:
            convert_checkpoint(raw, root / "model")
            model = q.QwenSlabModel(root / "model", cache_gb=112 * 16384 / 2**30)
        try:
            rng = np.random.default_rng(42)
            trials = []
            for trial in range(5):
                prompts = rng.integers(3, 256, (8, 30)).tolist()
                record = {}
                modes = [False, True] if trial % 2 else [True, False]
                for batched in modes:
                    outputs, elapsed = measure(q, model, prompts, args.engine, batched)
                    record["batch" if batched else "serial"] = dict(seconds=elapsed, tokens=outputs)
                if trial == 0:
                    if args.engine != "mlx-lm":
                        initial = model.store.stats["bytes"]
                else:
                    if args.engine != "mlx-lm":
                        assert model.store.stats["bytes"] == initial
                    trials.append(record)
                    print([round(record[k]["seconds"], 4) for k in ("serial", "batch")],
                          sum(a == b for a, b in zip(record["serial"]["tokens"], record["batch"]["tokens"])))
            args.output.write_text(json.dumps(trials))
        finally:
            if args.engine != "mlx-lm":
                model.close()


if __name__ == "__main__":
    main()
