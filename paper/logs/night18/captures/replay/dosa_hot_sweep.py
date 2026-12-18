"""Test whether a stronger seed makes certified scanning faster on a real low-coherence trace."""
import inspect
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix

raw=np.load(Path(sys.argv[1]))
q,w,keys=[mx.array(raw[k]).view(mx.bfloat16) for k in ('q','w','keys')]
vis=mx.array(raw["visible"]).astype(mx.int32)
truth=mx.array(raw["topk"]).astype(mx.int32)
R,_,_=q.shape
T=len(keys)
K=truth.shape[1]
common=int(vis[0].item())
mx.set_cache_limit(64<<20)
mx.eval(q,w,keys,vis,truth)

def measure(name, call, conf=None):
    profile={}
    ix_result=call(profile)
    mx.eval(ix_result)
    mismatch=int(mx.sum(ix_result!=truth).item())
    values=[]
    for _ in range(3):
        t=perf_counter()
        mx.eval(call({}))
        values.append((perf_counter()-t)*1000)
    print(json.dumps(dict(name=name,conf=conf,ms=values,median=statistics.median(values),
                          mismatch=mismatch,profile=profile)),flush=True)

measure('dense-slc',lambda _:ix.radix_topk_sorted(ix._dense_slc_scores(q,w,keys),vis,K))
measure('dense-fused',lambda _:ix.radix_topk_sorted(ix._dense_block_scores(q,w,keys,vis),vis,K))
rho=ix._key_l2_norm_kernel()(inputs=[keys],grid=(T,1,1),threadgroup=(256,1,1),
                            output_shapes=[(T,)],output_dtypes=[mx.float32])[0]
sample=keys[mx.arange(64,dtype=mx.int32)*(T//64)]
mx.eval(rho,sample)
base=inspect.getsource(ix._dosa_slab)
for p,anchors,hot in [(20,4,2048),(20,8,4096),(20,16,6144),(20,16,8192),
                      (22,8,4096),(22,16,6144),(24,8,4096),(24,16,6144),
                      (26,4,2048),(28,4,2048),(28,8,4096)]:
    s=base.replace('mx.array([0, R // 3, (2 * R) // 3, R - 1], dtype=mx.int32)',
                   f'mx.arange({anchors},dtype=mx.int32)*(R-1)//({anchors}-1)')
    s=s.replace('mx.full((4,), common_vis',f'mx.full(({anchors},), common_vis')
    s=s.replace('S_hot = min(4096, max(2048, ((common_vis // 128 + 127) // 128) * 128))',f'S_hot = {hot}')
    scope={**ix.__dict__,'DOSA_SCREEN_P':p}
    exec(s,scope)
    fn=scope['_dosa_slab']
    measure('forced',lambda profile:fn(q,w,vis,keys,rho,sample,K,False,2048,8,None,common,1.0,profile)[0],
            dict(heads=p,anchors=anchors,hot=hot))
