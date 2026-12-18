"""Matched real-weight Qwen decode-graph replay.

The control uses the same packed QKV and resident Q4 expert projections,
with separate native Q/K RMSNorm + RoPE and post-attention residual/norm
operations. The candidate uses the compiled fused blocks. Stage mode
measures layers 0–3; --streamed checks all 48 actual layers.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from scripts import qwen_slab_engine as q


ROOT = Path(__file__).resolve().parent.parent
STEPS = 128
WARMUP = 8


def legacy_qk(raw_q, raw_k, q_norm, k_norm, offset, eps):
    rows = raw_q.shape[0]
    def one(raw, weight):
        x = raw.reshape(rows, 1, raw.shape[1]//128, 128)
        norm = mx.fast.rms_norm(x, weight, eps).transpose(0, 2, 1, 3)
        return mx.fast.rope(norm, 128, traditional=False, base=1e6, scale=1.0, offset=offset)
    return one(raw_q, q_norm), one(raw_k, k_norm)


def legacy_attention(attn, x, keys, values, pos, *, prefix=None):
    raw_q, raw_k, raw_v = attn.project_qkv(x, decode=True)
    qx, kx = legacy_qk(raw_q, raw_k, attn.q_norm, attn.k_norm, pos, attn.a.rms_norm_eps)
    v = raw_v.reshape(x.shape[0], 1, attn.a.n_kv_heads, 128).transpose(0, 2, 1, 3)
    return attn._attend_decode(qx, kx, v, keys, values, pos, prefix)


def legacy_router(logits, slots):
    probabilities = mx.softmax(logits.astype(mx.float32),axis=-1)
    return q._route_slots_kernel(True)(
        inputs=[probabilities,slots],grid=(logits.shape[0]*32,1,1),threadgroup=(32,1,1),
        output_shapes=[(logits.shape[0],8),(logits.shape[0],8)],output_dtypes=[mx.float32,mx.uint32])


@mx.compile
def legacy_experts(x, logits, slots, projections, residual):
    weights, physical = legacy_router(logits,slots)
    return q._qwen_moe_group_ffn(x[:,None,None,:],physical,weights.reshape(-1,1),*projections,
                                 grouped=False,residual=residual,decode=True)


def legacy_post(layer, h, attention, slots, projections):
    residual = h + attention
    normed = mx.fast.rms_norm(residual, layer.post_norm, layer.a.rms_norm_eps)
    return legacy_experts(normed, layer.gate(normed), slots, projections, residual)


def legacy_step(plan, wave, h, a):
    pos = wave.pos
    for i, layer, slots, projections in plan:
        ao = legacy_attention(layer.attn, mx.fast.rms_norm(h, layer.in_norm, a.rms_norm_eps),
                              wave.k_cache[i], wave.v_cache[i], pos)
        h = legacy_post(layer, h, ao, slots, projections)
    wave.advance()
    return h


def separate_front_step(plan, wave, h, a):
    pos = wave.pos
    for i, layer, slots, projections in plan:
        ao = layer.attn.decode_step(mx.fast.rms_norm(h,layer.in_norm,a.rms_norm_eps),
                                    wave.k_cache[i],wave.v_cache[i],pos)
        h = layer.resident_single_decode(h,ao,slots,projections)
    wave.advance()
    return h


def stage_replay(model, plan, kv, ids, arm, audit=False, pipeline=False):
    wave = q.WaveKVState(model.a, [kv], [1], model.lo, model.hi, max_new=STEPS+2)
    hidden = []
    step = {"legacy":legacy_step,"separate_front":separate_front_step,
            "compiled_front":q._single_step}[arm]
    previous = None
    for j, token in enumerate(ids[:STEPS]):
        if j == WARMUP:
            if previous is not None:
                mx.eval(previous)
                previous = None
            start = perf_counter()
        out = step(plan, wave, model.embed([token]), model.a)
        if pipeline:
            mx.async_eval(out)
            if previous is not None:
                mx.eval(previous)
            previous = out
        else:
            mx.eval(out)
        if audit:
            hidden.append(np.array(out.astype(mx.float32)))
    if previous is not None:
        mx.eval(previous)
    ms = (perf_counter()-start)*1000/(STEPS-WARMUP)
    if audit:
        for cache in (wave.k_cache, wave.v_cache):
            hidden.extend(np.array(x[:, :, :wave.pos].astype(mx.float32)) for x in cache.values())
    return ms, hidden


def timed_pair(control, candidate, n=256):
    results = {"legacy": [], "fused": []}
    a, b = control(), candidate()
    error = max(float(mx.max(mx.abs(x-y)).item()) for x,y in zip(
        a if isinstance(a, (tuple,list)) else [a], b if isinstance(b, (tuple,list)) else [b], strict=True))
    for name, fn in (("legacy", control), ("fused", candidate), ("fused", candidate), ("legacy", control)):
        for _ in range(8):
            mx.eval(fn())
        start = perf_counter()
        for _ in range(n):
            mx.eval(fn())
        results[name].append((perf_counter()-start)*1e6/n)
    return dict(microseconds=results, speedup=mean(results["legacy"])/mean(results["fused"]), max_abs_diff=error)


def stage(root):
    source = ROOT / "paper/logs/night18/qwen30-resident-32.jsonl"
    record = next(r for r in map(json.loads,source.read_text().splitlines())
                  if r.get("run")=="qwen-product32r-fixed-32")
    ids = record["ids"][0]
    model = q.QwenSlabModel(root,cache_gb=1.5,stage_range=(0,4),need_head=True,cold_start=False)
    try:
        slots = model.resident_slot_table()
        _, kv = q._extend_resident(model,slots,record["input_ids"][0])
        mx.eval(*kv.k.values(),*kv.v.values())
        plan = q._bind_single(model, slots, mx.array([ids[0]]))
        fused_qk = q._decode_qk_norm_rope
        print(json.dumps(dict(kind="environment", mlx=version("mlx"), device=mx.device_info(),
                              layers=[0,4], real_weights=True, steps=STEPS, measured_steps=STEPS-WARMUP,
                              prompt=record["input_ids"][0], teacher_ids=ids[:STEPS])),flush=True)
        # Actual layer-zero projection, residual and expert inputs.
        i, layer, table, projections = plan[0]
        h = model.embed([ids[0]])
        x = mx.fast.rms_norm(h,layer.in_norm,model.a.rms_norm_eps)
        raw_q, raw_k, _ = layer.attn.project_qkv(x,decode=True)
        qk_args = raw_q, raw_k, layer.attn.q_norm, layer.attn.k_norm
        offset = mx.array([kv.length], mx.int32)
        eps = model.a.rms_norm_eps
        mx.eval(raw_q, raw_k)
        print(json.dumps(dict(kind="component", component="qk_norm_rope",
                              **timed_pair(lambda:legacy_qk(*qk_args,kv.length,eps),
                                           lambda:fused_qk(*qk_args,offset,layer.attn.rope_log2,eps)))),flush=True)
        packed = layer.attn.qkv_proj

        def legacy_front():
            x = mx.fast.rms_norm(h, layer.in_norm, eps)
            rq, rk, rv = layer.attn.project_qkv(x, decode=True)
            qx, kx = legacy_qk(rq,rk,layer.attn.q_norm,layer.attn.k_norm,kv.length,eps)
            return qx, kx, rv.reshape(1,layer.attn.a.n_kv_heads,1,128)

        def fused_front():
            return q._resident_decode_front(h,layer.in_norm,(packed.w,packed.s,packed.b),
                                            layer.attn.qkv_cuts,layer.attn.q_norm,layer.attn.k_norm,
                                            offset,layer.attn.rope_log2,eps)

        print(json.dumps(dict(kind="component",component="attention_front",
                              **timed_pair(legacy_front,fused_front))),flush=True)
        wave = q.WaveKVState(model.a,[kv],[1],model.lo,model.hi,3)
        ao = legacy_attention(layer.attn,x,wave.k_cache[i],wave.v_cache[i],wave.pos)
        mx.eval(h,ao)

        def legacy_rms():
            r = h+ao
            return r,mx.fast.rms_norm(r,layer.post_norm,eps)

        print(json.dumps(dict(kind="component", component="residual_rms",
                              **timed_pair(legacy_rms,lambda:q._residual_rms(h,ao,layer.post_norm,eps)))),flush=True)
        logits = layer.gate(mx.fast.rms_norm(h+ao,layer.post_norm,eps))
        mx.eval(logits)
        print(json.dumps(dict(kind="component",component="softmax_top8",
                              **timed_pair(lambda:legacy_router(logits,table),
                                           lambda:q._route_eight(logits,table,True)))),flush=True)
        print(json.dumps(dict(kind="component", component="post_attention_moe",
                              **timed_pair(lambda:legacy_post(layer,h,ao,table,projections),
                                           lambda:layer.resident_single_decode(h,ao,table,projections)))),flush=True)

        def legacy_head():
            lg = model.head(mx.fast.rms_norm(h,model.norm,eps)).astype(mx.float32)
            return mx.argmax(lg,axis=-1),lg

        print(json.dumps(dict(kind="component",component="head_argmax",
                              **timed_pair(legacy_head,lambda:q._resident_decode_head(
                                  h,model.norm,(model.head.w,model.head.s,model.head.b),eps),n=96))),flush=True)
        # Audit and prewarm all complete graphs outside timed repeats.
        _, ref = stage_replay(model,plan,kv,ids,"legacy",audit=True)
        arms = ("legacy","separate_front","compiled_front")
        for arm in arms[1:]:
            _, actual = stage_replay(model,plan,kv,ids,arm,audit=True)
            error = max(float(np.max(np.abs(a-b))) for a,b in zip(ref,actual,strict=True))
            print(json.dumps(dict(kind="audit",arm=arm,max_hidden_and_kv_diff=error)),flush=True)
        for pipeline in (False,True):
            results = {arm:[] for arm in arms}
            for name in (arms+tuple(reversed(arms)))*2:
                ms, _ = stage_replay(model,plan,kv,ids,name,pipeline=pipeline)
                results[name].append(ms)
                print(json.dumps(dict(kind="stage", arm=name, pipeline=pipeline, milliseconds=ms,
                                      peak_mlx_bytes=mx.get_peak_memory())),flush=True)
            print(json.dumps(dict(kind="summary",pipeline=pipeline,
                                  speedup_median={name:median(results["legacy"])/median(results[name]) for name in arms[1:]},
                                  speedup_mean={name:mean(results["legacy"])/mean(results[name]) for name in arms[1:]},
                                  milliseconds=results)),flush=True)
    finally:
        model.close()


def streamed(root):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(root/"tokenizer.json"))
    prompt = tok.encode("Explain how a binary tree stores data.").ids
    model = q.QwenSlabModel(root,cache_gb=0.5,cold_start=False)
    try:
        fused_attention = q.QwenGQA.decode_step
        ref = None
        for name,kernel in (("legacy",legacy_attention),("fused",fused_attention),
                            ("fused",fused_attention),("legacy",legacy_attention)):
            model.store.clear_cache()
            start = perf_counter()
            with patch.object(q.QwenGQA,"decode_step",kernel):
                result = [(token,np.array(logits.astype(mx.float32)))
                          for token,logits in q.slab_greedy_steps(model,prompt,8)]
            elapsed = perf_counter()-start
            if ref is None:
                ref = result
            print(json.dumps(dict(kind="full_streamed",arm=name,layers=len(model.layers),seconds=elapsed,
                                  ids=[token for token,_ in result],
                                  exact_tokens=[x[0] for x in ref]==[x[0] for x in result],
                                  max_logit_diff=max(float(np.max(np.abs(a[1]-b[1]))) for a,b in zip(ref,result)))),flush=True)
    finally:
        model.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("slab",type=Path)
    p.add_argument("--streamed",action="store_true")
    a=p.parse_args()
    mx.set_cache_limit(128<<20)
    (streamed if a.streamed else stage)(a.slab.expanduser())
