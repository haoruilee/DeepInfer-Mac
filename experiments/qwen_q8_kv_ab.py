"""Real Qwen3-30B KV-precision replay: memory, decode speed and retrieval.

Stage mode uses four resident real-weight layers and teacher-forced IDs.
Retrieval mode uses all 48 layers behind a 512 MiB streamed expert cache.
The prompt prefill uses BF16 in every arm, matching the server's Q8 option.
"""
import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import mlx.core as mx
import numpy as np

from deepinfer_mac.qwen_server import Backend, Chat, qwen as q
from qwen_shared_document_ab import common_prefix, workload


ROOT = Path(__file__).resolve().parent.parent


def stage_replay(model, slots, prefix, tokens, rows, precision):
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    active = mx.get_active_memory()
    lengths = [prefix.length - 17*i for i in range(rows)]
    kvs = [prefix.prefix(n) for n in lengths]
    wave = q.RollingKVState(model.a, model.lo, model.hi, precision)
    start = perf_counter()
    wave.rebind(kvs, lengths)
    upload = perf_counter() - start
    plan = q._bind_single(model, slots, mx.array([tokens[0][0]])) if rows == 1 else None
    times, hidden = [], []
    for j in range(32):
        x = model.embed([tokens[r][j] for r in range(rows)])
        start = perf_counter()
        out = q._single_step(plan, wave, x, model.a) if plan else q.step_stage_wave(
            model, wave, x, resident_slots=slots)
        mx.eval(out)
        if j >= 8:
            times.append(perf_counter() - start)
        hidden.append(np.array(out.astype(mx.float32)))
    return dict(upload_s=upload, decode_ms=mean(times)*1000, samples_ms=[t*1000 for t in times],
                arena_bytes=wave.nbytes(), peak_mlx_bytes=mx.get_peak_memory(),
                initial_active_mlx_bytes=active), hidden


def stage(root, context):
    model = q.QwenSlabModel(root, cache_gb=1.5, stage_range=(0, 4), need_head=False, cold_start=False)
    try:
        slots = model.resident_slot_table()
        source = ROOT / "paper/logs/night18/qwen30-resident-32.jsonl"
        record = next(r for r in map(json.loads, source.read_text().splitlines())
                      if r.get("run") == "qwen-product32r-fixed-32")
        seed = record["input_ids"][0]
        ids = (seed * ((context + len(seed)-1)//len(seed)))[:context]
        prefix = None
        for start in range(0, len(ids), 512):
            _, prefix = q._extend_resident(model, slots, ids[start:start+512], prefix)
            mx.eval(*prefix.k.values(), *prefix.v.values())
        print(json.dumps(dict(kind="environment", mlx=version("mlx"), device=mx.device_info(),
                              stage_layers=[0, 4], real_weights=True, prefix_tokens=context)), flush=True)
        for length in sorted({min(2048, context), min(8192, context), context}):
            for rows in (1, 4):
                snapshot = prefix.prefix(length)
                before = None
                runs = {name: [] for name in ("bf16", "q8_packed")}
                for name in ("bf16", "q8_packed", "q8_packed", "bf16"):
                    result, hidden = stage_replay(model, slots, snapshot, record["ids"], rows,
                                                  16 if name == "bf16" else 8)
                    if before is None:
                        before = np.concatenate(hidden, axis=0)
                    h = np.concatenate(hidden, axis=0)
                    result["relative_hidden_rmse"] = float(np.linalg.norm(h-before)/np.linalg.norm(before))
                    result["hidden_cosine"] = float(np.sum(h*before)/np.sqrt(np.sum(h*h)*np.sum(before*before)))
                    runs[name].append(result)
                    print(json.dumps(dict(kind="stage", arm=name, context=length, rows=rows, **result)), flush=True)
                ms = {name: mean(r["decode_ms"] for r in series) for name, series in runs.items()}
                print(json.dumps(dict(kind="stage_summary", context=length, rows=rows, ms=ms,
                                      q8_vs_bf16=ms["bf16"]/ms["q8_packed"],
                                      arena_ratio=runs["bf16"][0]["arena_bytes"]/runs["q8_packed"][0]["arena_bytes"])),
                      flush=True)
    finally:
        model.close()


def retrieval(root, document_rows, task):
    """Same BF16 prompt snapshot, then precision-controlled full-depth decoding."""
    backend = Backend(root, 0.5, 0, None)
    model = backend.model
    texts, expected = workload(document_rows, task, 4)
    limit = 64 if task == "copy" else 12
    chats = [Chat(messages=[dict(role="user", content=text)], max_tokens=limit) for text in texts]
    prompts = [backend.encode(chat)[1] for chat in chats]
    prefix = common_prefix(prompts)
    start = perf_counter()
    history = None
    try:
        for lo in range(0, len(prefix), 256):
            chunk = prefix[lo:lo+256]
            _, caches, _ = q.prefill_stage_batch(
                model, model.embed(chunk), [len(chunk)], histories=[history])
            history = caches[0]
        suffixes = [p[len(prefix):] for p in prompts]
        lens = list(map(len, suffixes))
        h, caches, _ = q.prefill_stage_batch(model, model.embed(sum(suffixes, [])),
                                              lens, histories=[history] * len(prompts))
        first = mx.argmax(model.head(mx.fast.rms_norm(
            h[mx.array(np.cumsum(lens, dtype=np.int32)-1)], model.norm, model.a.rms_norm_eps)), axis=-1)
        first = first.tolist()
        print(json.dumps(dict(kind="environment", mlx=version("mlx"), device=mx.device_info(), layers=len(model.layers),
                              cache_gib=0.5, task=task, prompt_tokens=list(map(len, prompts)), build_s=perf_counter()-start,
                              expected=expected, first_tokens=first)), flush=True)
        del h, history
        for bits in (16, 8, 8, 16):
            model.store.clear_cache()
            gc.collect()
            mx.clear_cache()
            mx.reset_peak_memory()
            wave = q.RollingKVState(model.a, model.lo, model.hi, bits)
            start = perf_counter()
            order = wave.rebind(caches, [kv.length for kv in caches])
            upload = perf_counter()-start
            assert order == list(range(len(caches)))
            outputs = [[i] for i in first]
            counter = model.store.stats["bytes"]
            start = perf_counter()
            stream = q._decode_steps(model, wave, None, mx.array(first), limit-1)
            try:
                for tokens, _ in stream:
                    for row, token in enumerate(tokens):
                        if backend.eos not in outputs[row]:
                            outputs[row].append(token)
                    if all(backend.eos in row for row in outputs):
                        break
            finally:
                stream.close()
            elapsed = perf_counter()-start
            answers = [backend.tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in outputs]
            print(json.dumps(dict(kind="retrieval", kv_bits=bits, seconds=elapsed, upload_s=upload,
                                  correct=sum(a.split()==b.split() for a,b in zip(answers,expected,strict=True)),
                                  exact_text_matches=sum(a==b for a,b in zip(answers,expected,strict=True)), output=answers,
                                  ids=outputs, arena_bytes=wave.nbytes(), peak_mlx_bytes=mx.get_peak_memory(),
                                  expert_bytes=model.store.stats["bytes"]-counter)), flush=True)
            del wave
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slab", type=Path)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--retrieval", type=int, metavar="DOCUMENT_ROWS")
    parser.add_argument("--task", choices=("lookup", "copy"), default="lookup")
    args = parser.parse_args()
    mx.set_cache_limit(128<<20)
    if args.retrieval:
        retrieval(args.slab.expanduser(), args.retrieval, args.task)
    else:
        stage(args.slab.expanduser(), args.context)


if __name__ == "__main__":
    main()
