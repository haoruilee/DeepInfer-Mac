"""Measure whether more representative query anchors improve exact DoSA screening."""
import inspect
import json
from statistics import median
import sys
from time import perf_counter

import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix


def directions(q,w):
    v=(q.astype(mx.float32)*mx.maximum(w.astype(mx.float32),0)[...,None]).reshape(len(q),-1)
    return v / mx.maximum(mx.linalg.norm(v,axis=1,keepdims=True),1e-12)


def local_center(q,w,n):
    v=directions(q,w)
    width=len(q)//n
    v=v[:width*n].reshape(n,width,-1)
    affinity=(v* v.sum(axis=1,keepdims=True)).sum(axis=-1)
    return mx.arange(n,dtype=mx.int32)*width+affinity.argmax(axis=1).astype(mx.int32)


def facility(q,w,n):
    v=directions(q,w).astype(mx.bfloat16)
    sim=(v @ v.T).astype(mx.float32)
    best=mx.full((len(v),),-1.0,dtype=mx.float32)
    used=mx.zeros((len(v),),mx.bool_)
    c=[]
    for _ in range(n):
        gain=mx.maximum(sim-best[None,:],0).sum(axis=1)
        ix=mx.argmax(mx.where(used,-mx.inf,gain)).astype(mx.int32)
        used = used | (mx.arange(len(v))==ix)
        best=mx.maximum(best,sim[ix])
        c.append(ix)
    return mx.stack(c)


def coverage(q,w,n):
    v=directions(q,w).astype(mx.bfloat16)
    sim=(v @ v.T).astype(mx.float32)
    best=mx.full((len(v),),-1.0,dtype=mx.float32)
    center=sim.sum(axis=1).argmax()
    ids=[]
    for _ in range(n):
        ids.append(center.astype(mx.int32))
        best=mx.maximum(best, sim[center])
        center=mx.argmin(best)
    return mx.stack(ids)


base=inspect.getsource(ix._dosa_slab)
base=base.replace('mx.full((4,), common_vis','mx.full((8,), common_vis')
base=base.replace('S_hot = min(4096, max(2048, ((common_vis // 128 + 127) // 128) * 128))', 'S_hot = 4096')
variants={
 'uniform':'mx.arange(8, dtype=mx.int32)*(R-1)//7',
 'local-center':'local_center(q,w,8)',
 'facility':'facility(q,w,8)',
 'coverage':'coverage(q,w,8)',
}
functions={}
for name,e in variants.items():
    source=base.replace('mx.array([0, R // 3, (2 * R) // 3, R - 1], dtype=mx.int32)',e)
    ns={**ix.__dict__,'DOSA_SCREEN_P':22,'local_center':local_center,'facility':facility,'coverage':coverage}
    exec(source,ns)
    functions[name]=ns['_dosa_slab']

mx.set_cache_limit(128<<20)
for arg in sys.argv[1:]:
    d=np.load(arg)
    q,w,k=[mx.array(d[part]).view(mx.bfloat16) for part in ('q','w','keys')]
    vis=mx.array(d['visible'],mx.int32)
    target=mx.array(d['topk'],mx.int32)
    t=len(k); common=int(vis[0].item()); topk=target.shape[1]
    rho=ix._key_l2_norm_kernel()(inputs=[k],grid=(t,1,1),threadgroup=(256,1,1),
                                  output_shapes=[(t,)],output_dtypes=[mx.float32])[0]
    sample=k[mx.arange(64,dtype=mx.int32)*(t//64)]
    mx.eval(q,w,k,vis,target,rho,sample)
    got={name:[] for name in (*functions,'dense')}
    summaries={}
    def call(name,profile):
        if name=='dense':
            return ix.radix_topk_sorted(ix._dense_block_scores(q,w,k,vis),vis,topk)
        return functions[name](q,w,vis,k,rho,sample,topk,False,2048,8,None,common,1.0,profile)[0]
    for name in got:
        profile={}
        value=call(name,profile)
        summaries[name]=dict(mismatch=int(mx.sum(value!=target).item()),profile=profile)
    for rep in range(4):
        for name in (got if rep%2==0 else reversed(list(got))):
            s=perf_counter();mx.eval(call(name,{}));got[name].append((perf_counter()-s)*1000)
    print(json.dumps(dict(trace=arg,keys=t,rows=len(q),ms=got,median={x:median(v) for x,v in got.items()},result=summaries)),flush=True)
