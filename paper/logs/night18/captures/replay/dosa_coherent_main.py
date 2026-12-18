"""Exact selectable HOT keys from real DeepSeek index-route captures."""
import inspect
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix

raw = np.load(Path(sys.argv[1]))
q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ('q', 'w', 'keys')]
vis = mx.array(raw['visible']).astype(mx.int32)
truth = mx.array(raw['topk']).astype(mx.int32)
R, _, _ = q.shape
T = len(keys)
K = truth.shape[1]
common = int(vis[0].item())
mx.set_cache_limit(512 << 20)
mx.eval(q, w, keys, vis, truth)


def parallel_vote(ids, common, limit, nkeys, sink, recent):
    return ix._parallel_hot_keys(ids, common, limit, nkeys, sink, recent)


def original_vote(ids, common, limit, nkeys, sink, recent):
    return ix._vote_hot_keys_kernel()(
        inputs=[ids, mx.array([common, limit, sink, recent], mx.int32), keys],
        grid=(128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(limit,), (nkeys,), (common,)],
        output_dtypes=[mx.int32, mx.uint8, mx.uint32])[:2]


def measure(fn, n=5):
    ref=fn(); mx.eval(ref)
    times=[]
    for _ in range(n):
        start=perf_counter(); out=fn(); mx.eval(out); times.append((perf_counter()-start)*1000)
    return statistics.median(times), times, ref


for tag, data in [('8anchors',truth[mx.arange(8, dtype=mx.int32)*R//8]),('carry',truth)]:
    p=(data, common, 4096, T, 128, 896)
    a,at,ar=measure(lambda:original_vote(*p)); b,bt,br=measure(lambda:parallel_vote(*p))
    print(json.dumps(dict(stage='vote',tag=tag,T=T,original=a,parallel=b,a=at,b=bt,
                          same_hot=mx.array_equal(ar[0],br[0]).item(),same_mask=mx.array_equal(ar[1],br[1]).item())), flush=True)

rho=ix._key_l2_norm_kernel()(inputs=[keys],grid=(T,1,1),threadgroup=(256,1,1),
                            output_shapes=[(T,)],output_dtypes=[mx.float32])[0]
sample=keys[mx.arange(64,dtype=mx.int32)*(T//64)]
mx.eval(rho,sample)
alt=inspect.getsource(ix._dosa_slab)
base=alt.replace('if 65536 <= common_vis < (1 << 25):','if False:')
variants={}
for name, source in [('original',base),('parallel',alt)]:
    scope={**ix.__dict__,'DOSA_SCREEN_P':20,'parallel_vote':parallel_vote}; exec(source,scope)
    variants[name]=scope['_dosa_slab']
stats = {}
for mode in ('aligned-dense', 'slc-dense'):
    fn=lambda:ix.radix_topk_sorted((ix._dense_block_scores(q,w,keys,vis) if mode == 'aligned-dense'
                                    else ix._dense_slc_scores(q,w,keys)),vis,K)
    ms, samples, out = measure(fn,7)
    print(json.dumps(dict(stage='dense',mode=mode,ms=ms,wrong=int(mx.sum(out!=truth).item()))),flush=True)
for tag, data in [('anchors',None),('carry',truth)]:
    samples={name:[] for name in variants}
    for trial, name in enumerate(('original','parallel','parallel','original')*3):
        fn=variants[name]
        profile={}
        mx.reset_peak_memory()
        start=perf_counter()
        got=fn(q,w,vis,keys,rho,sample,K,False,2048,8,data,common,0.64,profile)[0]
        mx.eval(got)
        dt=(perf_counter()-start)*1000
        print(json.dumps(dict(stage='scan',variant=name,tag=tag,T=T,trial=trial,ms=dt,
            peak=mx.get_peak_memory(),wrong=int(mx.sum(got!=truth).item()),profile=profile)), flush=True)
        if trial>=4:
            samples[name].append(dt)
    print(json.dumps(dict(stage='pair',tag=tag,medians={name:statistics.median(val)
                                                  for name,val in samples.items()})),flush=True)
