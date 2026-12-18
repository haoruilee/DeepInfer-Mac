import inspect
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix

tiles = 32768, 8192, 12288, 16384
source = inspect.getsource(ix._dosa_slab).replace(
    'mx.array([0, R // 3, (2 * R) // 3, R - 1], dtype=mx.int32)',
    'mx.arange(8, dtype=mx.int32)*(R-1)//7').replace(
    'mx.full((4,), common_vis', 'mx.full((8,), common_vis')
variants = {}
for tile in tiles:
    exact = source.replace('screen_kt = 32768', f'screen_kt = {tile}')
    env = {**ix.__dict__, 'DOSA_SCREEN_P':20}
    exec(exact, env)
    variants[tile] = env['_dosa_slab']
mx.set_cache_limit(64 << 20)

for path in map(Path, sys.argv[1:]):
    data = np.load(path)
    q, w, keys = [mx.array(data[k]).view(mx.bfloat16) for k in ('q','w','keys')]
    vis = mx.array(data['visible']).astype(mx.int32)
    truth = mx.array(data['topk']).astype(mx.int32)
    n = len(keys)
    common = int(vis[0].item())
    sample = keys[mx.arange(64, dtype=mx.int32) * (n // 64)]
    rho = ix._key_l2_norm_kernel()(inputs=[keys], grid=(n,1,1), threadgroup=(256,1,1),
                                 output_shapes=[(n,)], output_dtypes=[mx.float32])[0]
    mx.eval(q,w,keys,vis,truth,sample,rho)
    def run(tile):
        return variants[tile](q,w,vis,keys,rho,sample,truth.shape[1],False,2048,8,None,common,1.0)[0]
    out={}
    for tile in tiles:
        z=run(tile); mx.eval(z)
        out[tile]=dict(mismatch=int(mx.sum(z != truth).item()), ms=[], peak_bytes=[])
    for rep in range(6):
        for tile in (tiles if rep%2==0 else reversed(tiles)):
            mx.reset_peak_memory()
            t=perf_counter()
            mx.eval(run(tile))
            out[tile]['ms'].append((perf_counter()-t)*1000)
            out[tile]['peak_bytes'].append(mx.get_peak_memory())
    for val in out.values():
        val['median_ms']=statistics.median(val['ms'])
    print(json.dumps(dict(trace=path.name,keys=n,geometry='8 anchors / P20',results=out)),flush=True)
