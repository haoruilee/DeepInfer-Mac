"""Replay one long DeepSeek prefix and compare exact index paths on each append."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from deepinfer_mac import LLM
from deepinfer_mac.model import flash_indexer_mlx as index
from scripts import bench_e2e_long_prefill as corpus_builder


def emit(stage, **stats):
    print(json.dumps(dict(stage=stage, **stats)), flush=True)


def replay(args):
    if args.corpus_root is not None:
        corpus_builder.ROOT = args.corpus_root.expanduser()
    llm = LLM(expert_cache_gb=args.cache_gb, prefill_chunk=args.chunk,
              speculative=False, packed_kv=args.packed_kv, bounded_replay=True)
    original_indexer = index.run_flash_indexer
    audits, references = None, None
    captures = set()
    context = 0

    def indexer(attn, q, w, visible, keys, count, shared, **kwargs):
        if audits is None:
            return original_indexer(attn, q, w, visible, keys, count, shared, **kwargs)
        profile = {}
        start = perf_counter()
        selected = original_indexer(attn, q, w, visible, keys, count, shared, profile=profile)
        mx.eval(selected)
        elapsed = perf_counter() - start
        layer = attn.layer_id
        if args.capture and layer == 2 and context not in captures:
            args.capture.mkdir(parents=True, exist_ok=True)
            arrays = {"q": q, "w": w, "visible": visible, "keys": keys, "topk": selected}
            np.savez(args.capture / f"layer2-{context}.npz", **{
                name: np.asarray(value.view(mx.uint16) if value.dtype == mx.bfloat16 else value)
                for name, value in arrays.items()})
            captures.add(context)
        ids = np.array(selected)
        mismatch = 0 if references is None else int(np.count_nonzero(ids != references[layer]))
        audits.append((layer, ids, dict(layer=layer, sec=elapsed, keys=count, rows=len(q),
                                      mismatch=mismatch, profile=profile)))
        return selected

    index.run_flash_indexer = indexer
    dense_min_keys = str(1 << 30)
    try:
        os.environ["DEEPINFER_FLASH_INDEXER"] = "1"
        os.environ["DEEPINFER_DOSA_MIN_KEYS"] = dense_min_keys
        tokens = corpus_builder.build_natural_long_tokens(llm, args.context + 2048)
        note = llm.encode("\nExplain how the model can reuse weights and still produce diverse outputs.\n")
        anchor = min(8500, len(tokens) - 256)
        suffix = (tokens[anchor:anchor + 256] + note)[-256:]
        state = llm.model.new_state()
        progress = perf_counter()
        emit("start", target=args.context, checkpoints=args.checkpoints, chunk=args.chunk,
             packed=args.packed_kv, mlx=mx.__version__)
        for lo in range(0, args.context, args.chunk):
            part = tokens[lo:min(lo + args.chunk, args.context)]
            context = lo + len(part)
            counters = llm.weights.experts.stats
            before = counters["bytes"]
            start = perf_counter()
            mx.reset_peak_memory()
            llm.model.forward(state, part, replay_from=len(part))
            mx.eval([r.kv for i, r in enumerate(state.rings) if i <= max(llm.args.kv_source_layers)],
                    [c.kv.buf for c in state.comp.values()],
                    [c.index_k.buf for c in state.comp.values() if c.index_k is not None])
            emit("chunk", context=context, seconds=perf_counter() - start,
                 cumulative_s=perf_counter() - progress, payload_bytes=counters["bytes"] - before,
                 peak_mlx_bytes=mx.get_peak_memory(),
                 compressed_bytes=sum(c.kv.buf.nbytes for c in state.comp.values()),
                 index_bytes=sum(c.index_k.buf.nbytes for c in state.comp.values() if c.index_k is not None))
            if context not in args.checkpoints:
                continue
            snapshot = state.snapshot()
            modes = [("tiled", dense_min_keys)]
            if context // 2 >= args.forced_min_keys:
                modes.append(("forced", str(args.forced_min_keys)))
            if context // 2 >= 1 << 18:
                modes.append(("default", None))
            references = None
            for name, minimum in modes:
                if minimum is None:
                    os.environ.pop("DEEPINFER_DOSA_MIN_KEYS", None)
                else:
                    os.environ["DEEPINFER_DOSA_MIN_KEYS"] = minimum
                state.restore(snapshot)
                audits = []
                mx.reset_peak_memory()
                start = perf_counter()
                logits = np.asarray(llm.model.forward(state, suffix, replay_from=len(suffix) - llm.keep_tokens)[-1])
                if references is None:
                    references = {layer: ids for layer, ids, _ in audits}
                    reference_logits = logits
                emit("append", context=context, mode=name, input_tokens=len(suffix),
                     seconds=perf_counter() - start, peak_mlx_bytes=mx.get_peak_memory(),
                     max_logit_delta=float(np.max(np.abs(logits - reference_logits))),
                     greedy=int(np.argmax(logits)), layers=[stats for _, _, stats in audits])
            audits = None
            state.restore(snapshot)
            os.environ["DEEPINFER_DOSA_MIN_KEYS"] = dense_min_keys
        emit("done", context=context, seconds=perf_counter() - progress)
    finally:
        index.run_flash_indexer = original_indexer
        llm.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", required=True)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--cache-gb", type=float, default=3.4)
    parser.add_argument("--corpus-root", type=Path, help="read the technical corpus from a frozen checkout")
    parser.add_argument("--capture", type=Path, help="save actual Layer-2 inputs at each checkpoint")
    parser.add_argument("--packed-kv", action="store_true")
    parser.add_argument("--forced-min-keys", type=int, default=65536)
    args = parser.parse_args()
    if args.chunk <= 0 or any(n <= 0 or n % args.chunk or n > args.context for n in args.checkpoints):
        parser.error("checkpoints must be positive multiples of --chunk within --context")
    replay(args)


if __name__ == "__main__":
    main()
