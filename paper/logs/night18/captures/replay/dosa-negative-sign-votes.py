import inspect
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix

original = inspect.getsource(ix._plan_dosa_kernel)
pair = """                if ((tid & 31) == 0) sg_red[sg] = err_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float err_tot = (tid == 0) ? sqrt(max(sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3], 0.0f)) : 0.0f;
                if ((tid & 31) == 0) sg_red[sg] = mag_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float mag_tot = sqrt(max(sg_red[0] + sg_red[1] + sg_red[2] + sg_red[3], 0.0f));"""
pair_reduction = """                if ((tid & 31) == 0) sg_pair[sg] = float2(err_sg, mag_sg);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    float2 totals = sg_pair[0] + sg_pair[1] + sg_pair[2] + sg_pair[3];
                    float err_tot = sqrt(max(totals.x, 0.0f));
                    float mag_tot = sqrt(max(totals.y, 0.0f));"""
assert pair in original
fixed = original.replace('        threadgroup float sg_red[4];', '        threadgroup float sg_red[4];\n        threadgroup float2 sg_pair[4];').replace(pair, pair_reduction).replace('name="flash_plan_dosa_bf16"', 'name="flash_plan_dosa_bf16_pair"')
variant = fixed.replace(
    'for (int s = 0; s < S_samp; s++) {',
    'for (int s = 0; w_sh[h] < 0.0f && s < S_samp; s++) {',
    1).replace('name="flash_plan_dosa_bf16_pair"', 'name="flash_plan_dosa_bf16_negative_serial"')
def compile_source(src):
    scope = dict(ix.__dict__)
    exec(src, scope)
    return scope['_plan_dosa_kernel']
fixed_plan, new_plan = [compile_source(s) for s in (fixed, variant)]
mx.set_cache_limit(64 << 20)


def evaluate(fn):
    t = perf_counter()
    result = fn()
    mx.eval(result)
    return (perf_counter() - t) * 1e3, result


def compare(key, a, b, reps, *, exact=True):
    _, aa = evaluate(a)
    _, bb = evaluate(b)
    times = [[], []]
    for rep in range(reps):
        for i in ((0, 1) if rep % 2 == 0 else (1, 0)):
            ts, _ = evaluate((a, b)[i])
            times[i].append(ts)
    matches = [bool(mx.array_equal(a, b).item()) for a, b in zip(
        aa if isinstance(aa, (list, tuple)) else [aa],
        bb if isinstance(bb, (list, tuple)) else [bb], strict=True)]
    print(json.dumps(dict(stage=key, equal=matches, control=times[0], proposed=times[1],
                          medians=[statistics.median(v) for v in times])),flush=True)
    if exact:
        assert all(matches)
    return aa


for path in map(Path, sys.argv[1:]):
    data = np.load(path)
    q, w, keys = [mx.array(data[k]).view(mx.bfloat16) for k in ('q', 'w', 'keys')]
    vis = mx.array(data['visible']).astype(mx.int32)
    truth = mx.array(data['topk']).astype(mx.int32)
    rows, nkeys = q.shape[0], len(keys)
    common = int(vis[0].item())
    sample = keys[mx.arange(64, dtype=mx.int32) * (nkeys // 64)]
    admit = mx.ones((rows,), dtype=mx.uint8)
    rho = ix._key_l2_norm_kernel()(inputs=[keys], grid=(nkeys, 1, 1), threadgroup=(256, 1, 1),
                                 output_shapes=[(nkeys,)], output_dtypes=[mx.float32])[0]
    mx.eval(q, w, keys, vis, truth, sample, admit, rho)
    print(json.dumps(dict(trace=path.name, rows=rows, keys=nkeys)), flush=True)
    for p in (18, 20, 22, 24, 26):
        def bind(kernel, weights=w):
            return lambda: kernel()(
                inputs=[q,weights,sample,admit], template=[('P',p)],
                grid=(rows*128,1,1), threadgroup=(128,1,1),
                output_shapes=[(rows,p,128),(rows,p-2),(rows,p-2),*((rows,),)*5],
                output_dtypes=[mx.bfloat16, *[mx.float32]*6, mx.uint8])
        compare(f'planner-p{p}', bind(fixed_plan), bind(new_plan), 12)
        if p in (18, 22):
            compare(f'original-pair-p{p}', bind(ix._plan_dosa_kernel), bind(fixed_plan), 6, exact=False)
    source = inspect.getsource(ix._dosa_slab).replace(
        'mx.array([0, R // 3, (2 * R) // 3, R - 1], dtype=mx.int32)',
        'mx.arange(8, dtype=mx.int32)*(R-1)//7').replace('mx.full((4,), common_vis', 'mx.full((8,), common_vis')
    functions = []
    for planner in (fixed_plan, new_plan):
        env = {**ix.__dict__, '_plan_dosa_kernel':planner, 'DOSA_SCREEN_P':22}
        exec(source, env)
        def bind_slab(fn):
            return lambda: fn(q,w,vis,keys,rho,sample,truth.shape[1],False,2048,8,None,common,1.0)[0]
        functions.append(bind_slab(env['_dosa_slab']))
    ids = compare('certified-screen-p22', *functions, 8)
    print(json.dumps(dict(trace=path.name, mismatch=int(mx.sum(ids != truth).item()))),flush=True)
