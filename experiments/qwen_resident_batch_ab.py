"""Same-checkpoint greedy batch comparison with MLX-LM's public BatchGenerator."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from qwen_streamed_online import MIXED
from qwen_sustained import TOPICS


def run(root, engine, count, rows=8, resident_prefill_tokens=256):
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    eos = tokenizer.token_to_id("<|im_end|>")
    extended = TOPICS + ("database indexes", "thermodynamic equilibrium", "poetic metre",
                        "the Euler characteristic", "battery recycling", "shared-nothing databases",
                        "memory bandwidth", "TCP congestion control")
    typical = [f"Explain {topic} in five detailed paragraphs." for topic in extended[:rows]]
    tasks = MIXED[:rows]
    questions = [q + " Return only the answer." for q, _ in tasks]

    def encode(texts):
        return [tokenizer.encode(
            f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ).ids for p in texts]

    mx.set_cache_limit(128 << 20)
    load = perf_counter()
    if engine == "mlx-lm":
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.utils import load_model

        model, _ = load_model(root)

        def replay(prompts, limit):
            gen = BatchGenerator(model, prefill_batch_size=len(prompts), completion_batch_size=len(prompts))
            ids = {uid: i for i, uid in enumerate(gen.insert(prompts, max_tokens=[limit] * len(prompts)))}
            results = [[] for _ in prompts]
            start = perf_counter()
            first = None
            try:
                while responses := gen.next_generated():
                    for response in responses:
                        results[ids[response.uid]].append(response.token)
                    if first is None and all(results):
                        first = perf_counter() - start
                return results, first, perf_counter() - start
            finally:
                gen.close()
    else:
        from scripts import qwen_slab_engine as q

        model = q.QwenSlabModel(root, cache_gb=16, cold_start=False)

        def replay(prompts, limit):
            results = [[] for _ in prompts]
            start = perf_counter()
            first = None
            for row, _ in q.slab_greedy_batch_steps(model, prompts, limit, resident=True,
                                                   resident_prefill_tokens=resident_prefill_tokens):
                for result, token in zip(results, row, strict=True):
                    result.append(token)
                if first is None:
                    first = perf_counter() - start
            return results, first, perf_counter() - start

    load_s = perf_counter() - load
    try:
        prompts = encode(typical)
        replay(prompts, 2)
        mx.reset_peak_memory()
        ids, first_s, elapsed = replay(prompts, count)
        if any(len(row) != count for row in ids):
            raise RuntimeError("incomplete fixed-length continuations")
        peak = mx.get_peak_memory()
        answers, _, _ = replay(encode(questions), 8)

        def answer_text(row):
            return tokenizer.decode(row[:row.index(eos)] if eos in row else row).strip()

        score = [answer_text(row).casefold() == target.casefold() for row, (_, target) in zip(answers, tasks, strict=True)]
        return dict(engine=engine, mlx=version("mlx"), load_s=load_s, tokens=count, rows=rows,
                    resident_prefill_tokens=resident_prefill_tokens if engine == "resident" else None,
                    input_ids=prompts, ids=ids, first_all_s=first_s, seconds=elapsed, peak_mlx_bytes=peak,
                    accuracy=sum(score), answers=[answer_text(row) for row in answers])
    finally:
        if engine != "mlx-lm":
            model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("resident", "mlx-lm"))
    p.add_argument("model", type=Path)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--rows", type=int, choices=(1, 8, 16), default=8)
    p.add_argument("--resident-prefill-tokens", type=int, default=256,
                   help="use the resident prefill kernel up to this total prompt length")
    args = p.parse_args()
    print(json.dumps(run(args.model.expanduser(), args.engine, args.tokens, args.rows, args.resident_prefill_tokens),
                     ensure_ascii=False), flush=True)
