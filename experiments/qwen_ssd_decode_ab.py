"""Real-model ordinary generation and routing traces for SSD cache studies.

The same prompts, greedy target and output limits serve every cache arm.
Trace mode records the actual per-token routes and optional next-layer
gate predictions; use uninstrumented runs for latency comparisons.
"""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from deepinfer_mac.qwen_server import Backend, Chat, qwen as q


CASES = {
    "explain": "Explain how a binary search tree stores data and handles insertions, in five detailed paragraphs.",
    "story": "Write the beginning of an original story about a lighthouse keeper who discovers a strange signal during a winter storm.",
    "code": "Explain how to implement a thread-safe bounded producer-consumer queue in Python. Include a code example and discuss the design.",
    "zh": "解释为什么海洋潮汐每天会发生变化，并用几个具体的例子说明月球、太阳和海岸地形的作用。",
    "science": "Describe how photosynthesis turns light into chemical energy, then explain how drought affects the process.",
    "history": "Write an engaging account of how the first printing presses changed education and commerce in Europe.",
}


class RouteCapture:
    def __init__(self, model, predict, hidden=False):
        self.model = model
        self.predict = predict
        self.decoding = False
        self.prefill = []
        self.steps = []
        self.pending = []
        self.originals = []
        self.keep_hidden = hidden
        self.hidden = []
        self.pending_hidden = []

    def __enter__(self):
        for i, layer in self.model.layers.items():
            original = layer.ffn_forward
            self.originals.append((layer, original))

            def forward(h, *args, original=original, i=i, **kwargs):
                result, routes = original(h, *args, **kwargs)
                if self.decoding:
                    record = dict(layer=i, route=routes.tolist())
                    if self.keep_hidden:
                        self.pending_hidden.append(np.array(h.astype(mx.bfloat16).view(mx.uint16))[0])
                    if self.predict and i+1 in self.model.layers:
                        gate = self.model.layers[i+1].gate(h)
                        logits = np.array(gate.astype(mx.float32))[0]
                        rank = np.argsort(-logits, kind="stable")[:16]
                        record["next_rank"] = rank.tolist()
                        record["next_score"] = logits[rank].tolist()
                    self.pending.append(record)
                else:
                    self.prefill.append(dict(layer=i, route=np.unique(routes).tolist()))
                return result, routes

            layer.ffn_forward = forward
        return self

    def __exit__(self, *exc):
        for layer, original in self.originals:
            layer.ffn_forward = original

    def advance(self):
        if self.decoding:
            self.steps.append(self.pending)
            self.pending = []
            if self.keep_hidden:
                self.hidden.append(self.pending_hidden)
                self.pending_hidden = []
        self.decoding = True


def delta(after, before):
    return {k: after[k]-before[k] for k in before}


def replay(backend, content, limit, capture=False, predict=False, draft_width=0, hidden=False):
    model, store = backend.model, backend.model.store
    chat = Chat(messages=[dict(role="user", content=content)], max_tokens=limit)
    prompt = backend.encode(chat)[1]
    store.clear_cache()
    for layer in model.layers.values():
        layer.forecast = q._ActivationForecast()
    before = store.stats.copy()
    tokens, intervals = [], []
    lookup_stats = q.StreamLookupStats()
    capture_routes = RouteCapture(model, predict, hidden) if capture else None
    if capture_routes:
        capture_routes.__enter__()
    try:
        stream = (q.slab_lookup_steps(model, prompt, limit, draft_width, stats=lookup_stats,
                                      draft_model=backend.draft)
                  if draft_width else q.slab_greedy_steps(model, prompt, limit))
        mx.reset_peak_memory()
        start = previous = perf_counter()
        try:
            for token, _ in stream:
                now = perf_counter()
                intervals.append(now-previous)
                previous = now
                if not tokens:
                    first = store.stats.copy()
                tokens.append(token)
                if capture_routes:
                    capture_routes.advance()
                if token == backend.eos:
                    break
        finally:
            stream.close()
        seconds = perf_counter()-start
        store.spec_pool.submit(lambda: None).result()
        final = store.stats.copy()
        record = dict(seconds=seconds, first_s=intervals[0], decode_s=sum(intervals[1:]),
                      prefill=delta(first, before), decode=delta(final, first),
                      token_s=intervals, input_ids=prompt, tokens=tokens,
                      output=backend.tokenizer.decode(tokens, skip_special_tokens=True),
                      peak_mlx_bytes=mx.get_peak_memory(), lookup=asdict(lookup_stats))
        record["forecast"] = dict(predicted=sum(layer.forecast.predicted for layer in model.layers.values()),
                                  matched=sum(layer.forecast.matched for layer in model.layers.values()))
        if capture_routes:
            record.update(prefill_routes=capture_routes.prefill, routes=capture_routes.steps)
            if hidden:
                record["hidden_bits"] = np.asarray(capture_routes.hidden, dtype=np.uint16)
        return record
    finally:
        if capture_routes:
            capture_routes.__exit__(None, None, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slab", type=Path)
    parser.add_argument("--cache", type=float, default=0.5)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--case", choices=tuple(CASES), action="append")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--hidden-dir", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--readahead", type=int, default=16)
    parser.add_argument("--activation", type=int, action="append")
    parser.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--transport-depth", type=int, action="append")
    parser.add_argument("--coalesce", type=int, action="append")
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--draft-width", type=int, action="append")
    args = parser.parse_args()
    cases = args.case or ["explain", "story", "code", "zh"]
    mx.set_cache_limit(128 << 20)
    backend = Backend(args.slab.expanduser(), args.cache, 0, args.draft)
    model, store = backend.model, backend.model.store
    activations = args.activation or [model.activation_readahead]
    if args.adaptive is not None:
        model.activation_adaptive = args.adaptive
    transports = args.transport_depth or [model.transport_depth]
    coalesces = args.coalesce or [int(store.COALESCE_IO)]
    draft_widths = args.draft_width or [0]
    if args.hidden_dir:
        args.hidden_dir.mkdir(parents=True, exist_ok=True)
        args.trace = True
    if args.trace and any(draft_widths):
        parser.error("route trace mode measures ordinary single-token steps")
    try:
        for layer in model.layers.values():
            layer.readahead = args.readahead
        list(backend.generate(Chat(messages=[dict(role="user", content="Hello!")], max_tokens=2)))
        print(json.dumps(dict(kind="environment", model="Qwen3-30B-A3B", layers=len(model.layers),
                              cache_gib=args.cache, slots=store.slabs["L00"].slots,
                              record_bytes=store.layouts["L00"].nbytes,
                              policy=store.POLICY, readahead=args.readahead, activations=activations,
                              adaptive=model.activation_adaptive,
                              transports=transports,
                              coalesces=coalesces,
                              draft=str(args.draft) if args.draft else None, draft_widths=draft_widths,
                              io_split=store.IO_SPLIT, page_cache=store.PAGE_CACHE,
                              trace=args.trace, predict=args.predict, mlx=version("mlx"),
                              device=mx.device_info(), cases={k: CASES[k] for k in cases})), flush=True)
        for repeat in range(args.repeat):
            for name in cases:
                for activation in activations:
                    model.activation_readahead = activation
                    for transport in transports:
                        model.transport_depth = transport
                        for coalesce in coalesces:
                            store.COALESCE_IO = bool(coalesce)
                            for draft_width in draft_widths:
                                result = replay(backend, CASES[name], args.tokens, args.trace, args.predict,
                                                draft_width, hidden=args.hidden_dir is not None)
                                if args.hidden_dir:
                                    path = args.hidden_dir / f"{name}-{repeat}-{activation}-{transport}-{draft_width}.npz"
                                    np.savez_compressed(path, hidden_bits=result.pop("hidden_bits"),
                                                        tokens=result["tokens"], input_ids=result["input_ids"])
                                    result["hidden_capture"] = path.name
                                print(json.dumps(dict(kind="run", case=name, repeat=repeat, activation=activation,
                                                      transport=transport, coalesce=coalesce, draft_width=draft_width,
                                                      **result)), flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    main()
