"""Measure only the zero-replay last-source specialization on real weights."""
import argparse
import json
import os
import time

import mlx.core as mx
import numpy as np

from deepinfer_mac import LLM
from scripts import bench_e2e_long_prefill as corpus

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--context", type=int, default=8192)
p.add_argument("--chunk", type=int, default=4096)
p.add_argument("--packed-kv", action="store_true")
a = p.parse_args()

llm = LLM(expert_cache_gb=3.4, prefill_chunk=a.chunk, bounded_replay=True,
          speculative=False, packed_kv=a.packed_kv)
try:
    tokens = corpus.build_natural_long_tokens(llm, a.context + 6000)
    prompt = corpus.make_prompt_of_exact_length(llm, tokens, a.context,
                                                "Summarize the material above in clear English.")
    prefix, probe, suffix = prompt[:-a.chunk-256], prompt[-a.chunk-256:-256], prompt[-256:]
    os.environ["DEEPINFER_FLASH_INDEXER"] = "1"
    st = llm.model.new_state()
    t = time.perf_counter()
    llm._feed_body(st, prefix)
    mx.eval([r.kv for r in st.rings], [c.kv.buf for c in st.comp.values()], [c.index_k.buf for c in st.comp.values() if c.index_k])
    snap = st.snapshot()
    print(json.dumps(dict(stage="prefix", context=len(prefix), prepare_s=time.perf_counter()-t)),flush=True)
    results = {}
    for mode, threshold in (("full", "999999"), ("skipped", "256")):
        os.environ["DEEPINFER_HOIST_YOCO_MIN_L"] = threshold
        st.restore(snap)
        count0 = llm.weights.experts.stats['bytes']
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.perf_counter()
        assert llm.model.forward(st, probe, replay_from=len(probe)) is None
        i = max(llm.args.kv_source_layers)
        funcs = [st.rings[i].kv, st.comp[i].kv.view(), st.comp[i].index_k.view()]
        mx.eval(*funcs)
        partial_s = time.perf_counter() - start
        read = llm.weights.experts.stats['bytes'] - count0
        vals = [np.array(v.view(mx.uint16)) for v in funcs]
        start = time.perf_counter()
        logits = np.array(llm.model.forward(st, suffix, replay_from=len(suffix)-llm.keep_tokens)[-1],
                          dtype=np.float32)
        results[mode] = vals, logits
        print(json.dumps(dict(stage="arm", mode=mode, skipped_chunk=len(probe), replayed_body=len(suffix),
                              chunk_s=partial_s, chunk_expert_bytes=read, append_s=time.perf_counter()-start,
                              peak_mlx_bytes=mx.get_peak_memory(), greedy_id=int(np.argmax(logits)))),flush=True)
    (a0, la), (b0, lb) = results.values()
    print(json.dumps(dict(stage="compare", fields=["swa_kv", "compressed_kv", "index_k"],
                          mismatch=[int(np.count_nonzero(x!=y)) for x,y in zip(a0,b0)],
                          max_logit_delta=float(np.max(np.abs(la-lb))), first_equal=int(np.argmax(la))==int(np.argmax(lb)))),flush=True)
finally:
    llm.close()
