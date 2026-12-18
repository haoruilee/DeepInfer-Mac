"""ABBA replay of real SSD-backed Qwen generation with and without lookup.

Copying measures the useful output per expert sweep; free-form generation
measures the cost of opportunistic proposals on ordinary text. Both arms
use the same greedy target, a 512 MiB expert slab and identical prompts.
"""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import mlx.core as mx

from deepinfer_mac.qwen_server import Backend, Chat, qwen as q


COPY = " ".join(str(i) for i in range(11, 35))
STRUCTURED = '{"region":"north","orders":[1824,5931,7402,2285,9167,3816],"status":"ready","owner":"warehouse"}'
CASES = {
    "copy": ("Copy exactly the following numbers, preserving their order and spaces. "
             "Return only the numbers.\n" + COPY, 96, COPY),
    "explain": ("Explain how a binary search tree stores data in two clear sentences.", 32, None),
    "structured": ("Repeat this JSON record exactly on one line, without commentary:\n"+STRUCTURED,
                   96, STRUCTURED),
}


def replay(backend, case, width):
    content, limit, expected = case
    chat = Chat(messages=[dict(role="user", content=content)], max_tokens=limit)
    prompt = backend.encode(chat)[1]
    model, store = backend.model, backend.model.store
    store.clear_cache()
    before = store.stats.copy()
    stats = q.StreamLookupStats()
    stream = (q.slab_lookup_steps(model, prompt, limit, width, stats=stats)
              if width else q.slab_greedy_steps(model, prompt, limit))
    outputs = []
    mx.reset_peak_memory()
    start = perf_counter()
    try:
        for token, _ in stream:
            if not outputs:
                first_s = perf_counter()-start
                first_bytes = store.stats["bytes"]-before["bytes"]
            outputs.append(token)
            if token == backend.eos:
                break
    finally:
        stream.close()
    elapsed = perf_counter()-start
    total_bytes = store.stats["bytes"]-before["bytes"]
    answer = backend.tokenizer.decode(outputs, skip_special_tokens=True).strip()
    return dict(seconds=elapsed, first_s=first_s, decode_s=elapsed-first_s,
                total_bytes=total_bytes, first_bytes=first_bytes, decode_bytes=total_bytes-first_bytes,
                wait_s=store.stats["wait_s"]-before["wait_s"], tokens=outputs,
                correct=None if expected is None else answer.split()==expected.split(), output=answer,
                peak_mlx_bytes=mx.get_peak_memory(), lookup=asdict(stats))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("slab",type=Path)
    p.add_argument("--width",default=12,type=int)
    p.add_argument("--case",choices=tuple(CASES),action="append")
    opts=p.parse_args()
    mx.set_cache_limit(128<<20)
    backend=Backend(opts.slab.expanduser(),0.5,0,None)
    try:
        list(backend.generate(Chat(messages=[dict(role="user",content="Hello!")],max_tokens=2)))
        print(json.dumps(dict(kind="environment",model="Qwen3-30B-A3B",layers=len(backend.model.layers),
                              cache_gib=0.5,mlx=version("mlx"),device=mx.device_info(),
                              width=opts.width,cases={k:CASES[k] for k in (opts.case or ["copy","explain"])})),flush=True)
        for name in opts.case or ["copy","explain"]:
            runs={"plain":[],"lookup":[]}
            for arm,width in (("plain",0),("lookup",opts.width),("lookup",opts.width),("plain",0)):
                result=replay(backend,CASES[name],width)
                runs[arm].append(result)
                print(json.dumps(dict(kind="run",case=name,arm=arm,width=width,**result)),flush=True)
            exact=all(r["tokens"]==runs["plain"][0]["tokens"] for series in runs.values() for r in series)
            print(json.dumps(dict(kind="summary",case=name,exact_ids=exact,
                                  complete_speedup=mean(r["seconds"] for r in runs["plain"])/mean(r["seconds"] for r in runs["lookup"]),
                                  decode_speedup=mean(r["decode_s"] for r in runs["plain"])/mean(r["decode_s"] for r in runs["lookup"]),
                                  decode_byte_ratio=mean(r["decode_bytes"] for r in runs["plain"])/mean(r["decode_bytes"] for r in runs["lookup"]),
                                  emitted_per_block=sum(r["lookup"]["block_tokens"] for r in runs["lookup"])/
                                  max(1,sum(r["lookup"]["blocks"] for r in runs["lookup"])))),flush=True)
    finally:
        backend.model.close()


if __name__=="__main__":
    main()
