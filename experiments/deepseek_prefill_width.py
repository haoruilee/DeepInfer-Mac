"""Measure configured prefill width on identical full-model natural input IDs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from deepinfer_mac import LLM
from deepinfer_mac.engine import SamplingParams
from scripts import bench_e2e_long_prefill as corpus_builder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--cache-gb", type=float, default=3.4)
    p.add_argument("--corpus-root", type=Path, help="freeze the corpus source files across engine revisions")
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    llm = LLM(expert_cache_gb=a.cache_gb, packed_kv=True, prefill_chunk=a.chunk,
              speculative=False, bounded_replay=not a.full)
    try:
        if a.corpus_root is not None:
            corpus_builder.ROOT = a.corpus_root.expanduser()
        corpus = corpus_builder.build_natural_long_tokens(llm, a.context)
        query = "In one sentence, explain why batching reduces the number of expert-weight reads."
        source = corpus_builder.make_prompt_of_exact_length(llm, corpus, a.context, query)
        mx.reset_peak_memory()
        print(json.dumps(dict(stage="start", context=len(source), chunk=a.chunk,
                              cache_gib=a.cache_gb, mode="full" if a.full else "bounded", mlx=mx.__version__)), flush=True)
        t0 = perf_counter()
        times, ids = [], []
        for o in llm.stream(source, SamplingParams(temperature=0, max_tokens=a.tokens, ignore_eos=True)):
            ids.append(o.token_id)
            times.append(perf_counter() - t0)
            if len(ids) == 1:
                print(json.dumps(dict(stage="first", seconds=times[-1], peak_mlx_bytes=mx.get_peak_memory())), flush=True)
        print(json.dumps(dict(stage="done", times_s=times, ids=ids, text=llm.tokenizer.decode(ids),
                              stats=llm.last_stats, peak_mlx_bytes=mx.get_peak_memory())), flush=True)
    finally:
        llm.close()


if __name__ == "__main__":
    main()
