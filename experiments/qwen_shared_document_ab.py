"""Warm shared-document replay against contiguous Qwen and MLX-LM's prompt cache."""
import argparse
import json
from copy import copy
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter

import mlx.core as mx
from tokenizers import Tokenizer

from deepinfer_mac.qwen_server import Backend, Chat, Row, qwen


def workload(rows, task, requests=4):
    if task == "lookup":
        rng = Random(874)
        values = rng.sample(range(10000, 99999), rows)
        doc = "".join(f"Order {i}: {value}.\n" for i, value in enumerate(values))
        queries = (rows // 13, rows // 3, 2 * rows // 3, rows - 3,
                   rows // 9, rows // 4, rows // 2, 3 * rows // 4)[:requests]
        return ([doc + f"Find Order {i} above. Return only its recorded number." for i in queries],
                [str(values[i]) for i in queries])

    doc = "".join(f"Order {i}: {17230+i}.\n" for i in range(rows))
    if task == "continuation":
        topics = ("audit controls for a large order ledger", "a database index for these records",
                  "detecting anomalies in the ledger", "parallel processing of the order history",
                  "reconciling independent copies of the ledger", "designing a backup and recovery plan",
                  "building a reproducible performance benchmark", "protecting consistency during concurrent updates")
        return [doc + f"\nWrite a detailed technical essay of at least 1,000 words about {topic}."
                for topic in topics[:requests]], None
    answers = [" ".join(str(i + j) for j in range(16)) for i in range(requests)]
    texts = [doc + "Copy only the following numbers: " + answer for answer in answers]
    return texts, answers


def common_prefix(prompts):
    end = next((i for i, ids in enumerate(zip(*prompts)) if len(set(ids)) > 1), min(map(len, prompts)))
    return prompts[0][:min(end, min(map(len, prompts)) - 1)]


def run(root, mode, rows, mlx_width, kv_bits=None, prefill_chunk=256, task="copy", requests=4,
        decode_tokens=64, cache_gb=16, q8_prefill_mode="legacy", q8_q_tile=8, cascade=False,
        adaptive_split=False, fused_slot_write=False, qgroup_override=None, simds_override=None):
    texts, expected = workload(rows, task, requests)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    eos = tokenizer.token_to_id("<|im_end|>")
    chats = [Chat(messages=[dict(role="user", content=text)], max_tokens=decode_tokens) for text in texts]
    prompts = [tokenizer.encode(
        f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ).ids for text in texts]
    prefix = common_prefix(prompts)
    results = [[] for _ in prompts]
    token_times = [[] for _ in prompts]
    first = [None] * len(prompts)
    mx.set_cache_limit(128 << 20)
    swap_before = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    borrowed = 0
    page_growth = []

    def record(row, token):
        now = perf_counter() - start
        if first[row] is None:
            first[row] = now
        results[row].append(token)
        token_times[row].append(now)

    if mode.startswith("mlx-"):
        from mlx_lm.generate import BatchGenerator, generate_step, maybe_quantize_kv_cache
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.utils import load_model

        model, _ = load_model(root)
        if mode == "mlx-batch":
            warm = BatchGenerator(model, prefill_batch_size=mlx_width, completion_batch_size=mlx_width)
            warm.insert([p[-16:] for p in prompts], max_tokens=[2] * len(prompts))
            while warm.next_generated():
                pass
            warm.close()
        else:
            list(generate_step(mx.array(prompts[0][-16:]), model, max_tokens=2,
                               kv_bits=kv_bits, quantized_kv_start=0))

        cache = make_prompt_cache(model)
        started = perf_counter()
        mx.reset_peak_memory()
        for lo in range(0, len(prefix), prefill_chunk):
            model(mx.array(prefix[lo:lo + prefill_chunk])[None], cache=cache)
            maybe_quantize_kv_cache(cache, 0, 64, kv_bits)
            mx.eval([kv.state for kv in cache])
        prep_s = perf_counter() - started
        prep_peak = mx.get_peak_memory()
        mx.clear_cache()
        mx.reset_peak_memory()
        start = perf_counter()
        if mode == "mlx-batch":
            gen = BatchGenerator(model, prefill_batch_size=mlx_width,
                                 completion_batch_size=mlx_width, stop_tokens=[[eos]])
            uid_to_row = {uid: i for i, uid in enumerate(gen.insert(
                [p[len(prefix):] for p in prompts], max_tokens=[decode_tokens] * len(prompts),
                caches=[[copy(kv) for kv in cache] for _ in prompts],
                all_tokens=[prefix.copy() for _ in prompts]))}
            try:
                while responses := gen.next_generated():
                    for response in responses:
                        record(uid_to_row[response.uid], response.token)
            finally:
                gen.close()
        else:
            for row, prompt in enumerate(prompts):
                gen = generate_step(mx.array(prompt[len(prefix):]), model, max_tokens=decode_tokens,
                                    prompt_cache=[copy(kv) for kv in cache],
                                    kv_bits=kv_bits, quantized_kv_start=0)
                try:
                    for token, _ in gen:
                        record(row, token)
                        if token == eos:
                            break
                finally:
                    gen.close()
        mx.synchronize()
        seconds = perf_counter() - start
        shared = 0
    else:
        from deepinfer_mac.paged_attention import PagedWave, QuantizedPrefixKV, quantize_pair

        def extend_resident_q8(model, slots, ids, past=None):
            """Incrementally prefill a shared prefix directly into packed affine Q8 per layer.

            Avoids materializing the full BF16 prefix KV cache (saves 43.75% of prefix KV RAM
            during prefill on 24 GB unified-memory Macs; only one layer is dequantized at a time).
            """
            length = (past.length if past is not None else 0) + len(ids)
            kv_q = past if past is not None else QuantizedPrefixKV(length, {}, {}, model.a.head_dim)
            h = model.embed(ids)
            eps = model.a.rms_norm_eps
            for i, layer in model.layers.items():
                history = past.layer(i) if past is not None else None
                attn, key, value = layer.attn.prefill_seq(
                    mx.fast.rms_norm(h, layer.in_norm, eps), past=history, keep_append=True
                )
                del history
                nk, nv = quantize_pair(key, value)
                del key, value
                if past is not None:
                    pk, pv = kv_q.qk.pop(i), kv_q.qv.pop(i)
                    next_k = mx.concatenate([pk, nk], axis=2)
                    next_v = mx.concatenate([pv, nv], axis=2)
                    del pk, pv, nk, nv
                else:
                    next_k, next_v = nk, nv
                h = h + attn
                h = h + layer.resident_ffn(mx.fast.rms_norm(h, layer.post_norm, eps), slots[i])
                mx.eval(h, next_k, next_v)
                kv_q.qk[i], kv_q.qv[i] = next_k, next_v
            kv_q.length = length
            return h, kv_q

        is_paged = mode in ("paged", "paged_q8")
        eff_kv_bits = 8 if mode == "paged_q8" else (kv_bits or 16)
        backend = Backend(
            root, cache_gb, 0, None, paged=is_paged, kv_bits=eff_kv_bits,
            q8_prefill_mode=q8_prefill_mode if eff_kv_bits == 8 else None,
            q8_q_tile=q8_q_tile, cascade=cascade,
            adaptive_split=adaptive_split, fused_slot_write=fused_slot_write,
            qgroup_override=qgroup_override, simds_override=simds_override,
        )
        q8_page_stats = None
        emit = Row.emit
        grow = PagedWave._grow

        def capture(self, row, token, b, events):
            record(row, token)
            return emit(self, row, token, b, events)

        def capture_growth(arena, required):
            before = arena.capacity
            grow(arena, required)
            if arena.capacity != before:
                page_growth.append(dict(required=required, before=before, capacity=arena.capacity,
                                        seconds=perf_counter() - start))

        try:
            backend.prepare(chats[0])
            slots = backend.model.resident_slot_table()
            h, _ = qwen._extend_resident(backend.model, slots, prefix[-16:])
            mx.eval(h)
            started = perf_counter()
            mx.reset_peak_memory()
            kv = None
            chunks = range(0, len(prefix), prefill_chunk)
            step_log = max(1, len(chunks) // 10)
            for idx, lo in enumerate(chunks):
                if eff_kv_bits == 8:
                    if q8_prefill_mode in ("paged_write", "direct_read"):
                        _, kv = qwen._extend_resident(
                            backend.model, slots, prefix[lo:lo + prefill_chunk], kv,
                            q8_mode=q8_prefill_mode, q8_q_tile=q8_q_tile,
                        )
                    else:
                        _, kv = extend_resident_q8(backend.model, slots, prefix[lo:lo + prefill_chunk], kv)
                else:
                    reclaim = kv is not None and kv.length >= 16384
                    _, kv = qwen._extend_resident(
                        backend.model, slots, prefix[lo:lo + prefill_chunk], kv, reclaim_private=reclaim
                    )
                    mx.eval(*kv.k.values(), *kv.v.values())
                if (idx + 1) % step_log == 0 or idx + 1 == len(chunks):
                    print(
                        f"[{mode}] prefill {min(lo + prefill_chunk, len(prefix))}/{len(prefix)} "
                        f"({perf_counter() - started:.1f}s, peak={mx.get_peak_memory()/2**30:.2f} GiB)",
                        file=sys.stderr,
                        flush=True,
                    )
            backend.session.prefix = prefix.copy()
            backend.session.kv = kv
            if hasattr(kv, "stats"):
                q8_page_stats = kv.stats()
            prep_s = perf_counter() - started
            prep_peak = mx.get_peak_memory()
            mx.clear_cache()
            mx.reset_peak_memory()
            start = perf_counter()
            if is_paged and task == "continuation":
                PagedWave._grow = capture_growth
            if mode == "serial":
                for row, chat in enumerate(chats):
                    suffix = backend.prepare(chat)
                    stream = backend.session.steps(suffix, chat.max_tokens, retain_prompt=True)
                    try:
                        for token in stream:
                            if not results[row]:
                                backend.save_prompt()
                            record(row, token)
                            if token == eos:
                                break
                    finally:
                        stream.close()
            else:
                Row.emit = capture
                list(backend.batch(chats))
            seconds = perf_counter() - start
            shared = backend.peak_shared_pages
            borrowed = backend.peak_borrowed_pages
        finally:
            Row.emit = emit
            PagedWave._grow = grow
            backend.model.close()

    def decode(ids):
        return tokenizer.decode(ids[:ids.index(eos)] if eos in ids else ids)

    answers = [decode(ids) for ids in results]
    correct = (sum(a.split() == b.split() for a, b in zip(answers, expected, strict=True))
               if expected is not None else None)
    emitted = sum(len(ids) for ids in results)
    subsequent = sum(max(0, len(ids)-1) for ids in results)
    start_decode = min((t[0] for t in token_times if t), default=seconds)
    end_decode = max((t[-1] for t in token_times if t), default=start_decode)
    window = end_decode - start_decode
    batch = mlx_width if mode == "mlx-batch" else 1 if mode in ("mlx-single", "serial") else requests
    return dict(mode=mode, rows=rows, task=task, requests=requests, max_batch=batch, kv_bits=kv_bits,
                shared_prefix_tokens=len(prefix), shared_pages=shared, borrowed_pages=borrowed,
                prefill_chunk=prefill_chunk, prefix_build_s=prep_s, prefix_peak_mlx_bytes=prep_peak,
                complete_s=seconds, first_s=first, swap_before=swap_before,
                swap_after=subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip(),
                correct=correct, output=answers, ids=results, peak_mlx_bytes=mx.get_peak_memory(),
                input_ids=prompts, requested_tokens=decode_tokens, generated_tokens=emitted,
                decode_tokens=subsequent, decode_window_s=window,
                decode_tok_s=subsequent / window if subsequent and window > 0 else None,
                token_times_s=token_times, page_growth=page_growth,
                q8_prefill_mode=q8_prefill_mode, q8_q_tile=q8_q_tile, cascade=cascade,
                adaptive_split=adaptive_split, fused_slot_write=fused_slot_write,
                qgroup_override=qgroup_override, simds_override=simds_override,
                q8_page_stats=q8_page_stats,
                cache_gib=None if mode.startswith("mlx-") else cache_gb)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("mlx-batch", "mlx-single", "contiguous", "paged", "paged_q8", "serial"))
    p.add_argument("model", type=Path)
    p.add_argument("--document-rows", type=int, default=480)
    p.add_argument("--mlx-width", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--kv-bits", type=int, choices=(4, 8), help="MLX-LM single-stream KV precision")
    p.add_argument("--prefill-chunk", type=int, default=256)
    p.add_argument("--task", choices=("copy", "lookup", "continuation"), default="copy")
    p.add_argument("--requests", type=int, choices=(4, 8), default=4)
    p.add_argument("--decode-tokens", type=int, default=64)
    p.add_argument("--cache-gb", type=float, default=16)
    p.add_argument("--q8-prefill-mode", choices=("legacy", "paged_write", "direct_read"), default="legacy")
    p.add_argument("--q8-q-tile", type=int, choices=(8, 16, 32), default=8)
    p.add_argument("--cascade", action="store_true", help="Enable shared-prefix Cascade Attention (#08)")
    p.add_argument("--adaptive-split", action="store_true", help="Enable adaptive ragged split-KV (#11)")
    p.add_argument("--fused-slot-write", action="store_true", help="Enable compact Q8 slot packing (#15)")
    p.add_argument("--qgroup", type=int, choices=(1, 2, 4), default=None, help="Override QGROUP (1/2/4; 8 banned)")
    p.add_argument("--simds", type=int, choices=(4, 8), default=None, help="Override SIMDS (4/8)")
    a = p.parse_args()
    if a.kv_bits is not None and a.mode != "mlx-single":
        p.error("--kv-bits requires mlx-single")
    print(json.dumps(run(a.model.expanduser(), a.mode, a.document_rows, a.mlx_width,
                         a.kv_bits, a.prefill_chunk, a.task, a.requests, a.decode_tokens, a.cache_gb,
                         q8_prefill_mode=a.q8_prefill_mode, q8_q_tile=a.q8_q_tile,
                         cascade=a.cascade, adaptive_split=a.adaptive_split,
                         fused_slot_write=a.fused_slot_write,
                         qgroup_override=a.qgroup, simds_override=a.simds)), flush=True)
