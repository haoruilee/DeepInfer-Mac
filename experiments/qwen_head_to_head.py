"""Fixed-token, single-stream Qwen3 runs. Run one backend per fresh process."""
import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

PROMPTS = [
    "Write a Python function that checks whether a binary tree is balanced.",
    "Prove that the sum of the first n odd positive integers equals n squared.",
    "用中文解释为什么数据库索引会加快查询，但会拖慢写入。",
    "Explain why a hash table can have constant expected lookup time.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["slab", "slab-resident", "mlx-lm", "mlx-lm-lazy"])
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache-gb", type=float, default=4)
    parser.add_argument("--decode-tokens", type=int, default=8, help="tokens per post-warmup prompt")
    parser.add_argument("--orders", action="store_true", help="score eight reconciliation requests, stopping at EOS")
    args = parser.parse_args()
    if args.orders:
        from serve_load import order
        jobs = [order(i, "reconcile_digits") for i in range(400, 408)]
    else:
        jobs = [(p, None) for p in PROMPTS]
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    if args.engine.startswith("slab"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from qwen_slab_engine import QwenSlabModel, slab_greedy_steps
        load_start = perf_counter()
        model = QwenSlabModel(args.model, cache_gb=args.cache_gb)

        def steps(ids, count):
            return slab_greedy_steps(model, ids, count, resident=args.engine == "slab-resident")
    else:
        from mlx_lm import load
        from mlx_lm.utils import load_model
        from mlx_lm.generate import generate_step
        load_start = perf_counter()
        lazy = args.engine == "mlx-lm-lazy"
        if args.orders:
            model, _ = load_model(args.model, lazy=lazy)
        else:
            model, _ = load(str(args.model), lazy=lazy)

        def steps(ids, count):
            return generate_step(mx.array(ids), model, max_tokens=count)

    result = dict(engine=args.engine, mlx=version("mlx"), load_s=perf_counter() - load_start,
                  model_type=json.loads((args.model / "config.json").read_text())["model_type"], runs=[])
    if args.engine.startswith("slab"):
        result["cache_gib"] = args.cache_gb
    else:
        result["mlx_lm"] = version("mlx-lm")

    eos = tokenizer.token_to_id("<|im_end|>")
    for i, (prompt, expected) in enumerate(jobs):
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ids = tokenizer.encode(text).ids
        count = 8 if args.orders else (args.decode_tokens if i else 2)
        start = perf_counter()
        stream = steps(ids, count)
        first = next(stream)[0]
        ttft = perf_counter() - start
        tokens = [first]
        if args.orders:
            while len(tokens) < count and tokens[-1] != eos:
                tokens.append(next(stream)[0])
            stream.close()
        else:
            tokens.extend(token for token, _ in stream)
        seconds = perf_counter() - start
        assert len(tokens) == count or args.orders and tokens[-1] == eos
        row = dict(warmup=not args.orders and i == 0, input_ids=ids, output_ids=tokens, first_s=ttft, total_s=seconds)
        if args.engine == "slab":
            row.update(store_bytes=model.store.stats["bytes"], store_wait_s=model.store.stats["wait_s"])
        if args.orders:
            answer = tokenizer.decode(tokens).strip()
            row.update(id=400 + i, expected=expected, answer=answer, correct=answer == expected)
        result["runs"].append(row)
        result["peak_mlx_bytes"] = mx.get_peak_memory()
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(args.engine, i, ttft, seconds, tokens, flush=True)
    if args.engine.startswith("slab"):
        model.close()


if __name__ == "__main__":
    main()
