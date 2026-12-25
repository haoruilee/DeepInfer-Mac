"""Long-prompt profile for Macs whose RAM is smaller than the model (e.g. 16 GiB with Qwen3-30B-A3B).

Sends one long request through `Backend.generate`, the same entry point the server uses for a single
request, and records what a tight-memory host needs to know about it: time to first token, decode
speed, MLX peak memory for prefill and decode separately, expert bytes read from SSD in each phase,
swap / compressor activity, and the output token IDs. The document and its expected answer come from
`qwen_shared_document_ab.workload` unchanged. Every arm runs in a fresh process with a cold page cache
and ends itself once it starts swapping.

  python experiments/entry_mac_context.py run ~/models/qwen3-30b-a3b-slab --rows 256 --rows 1280 \
      --kv-bits 16 --kv-bits 8 --cache 4 --out experiments/results/entry-mac-context.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from entry_mac_sweep import SWAP_GUARD_EXIT, TTFT_GUARD_EXIT, Guard, diff, environment, system_snapshot


def numeric(stats: dict) -> dict:
    return {k: v for k, v in stats.items() if isinstance(v, (int, float))}


def worker(args) -> None:
    import mlx.core as mx

    from deepinfer_mac.qwen_server import Backend, Chat, Row, qwen as q
    from qwen_shared_document_ab import workload

    def emit(record):
        print(json.dumps(record), flush=True)

    slab = args.slab.expanduser()
    q.flush_apfs_vnode_ubc(slab / "experts")  # Backend loads with cold_start=False
    cache, bits, rows = args.cache[0], args.kv_bits[0], args.rows[0]
    arm = dict(arm=args.arm, cache_gib=cache, kv_bits=bits, rows=rows, task=args.task, query=args.query,
               prefill_chunk=args.prefill_chunk)
    guard = Guard(args.swap_limit_mb, args.first_token_limit_s, emit)
    guard.context = arm
    guard.start()
    mx.set_cache_limit(128 << 20)
    load_start = time.perf_counter()
    backend = Backend(slab, cache, 0, None, kv_bits=bits, prefill_chunk=args.prefill_chunk)
    model, store = backend.model, backend.model.store
    arm.update(keep_warm=getattr(model, "keep_warm", None) is not None, power=subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0])

    tokens, times, marks = [], [], {}

    def record(token):
        now = time.perf_counter()
        if not tokens and "start" in marks:
            guard.waiting_since = None
            marks.update(prefill_peak=mx.get_peak_memory(), first_system=system_snapshot(), first_store=numeric(store.stats))
            mx.reset_peak_memory()
        if "start" in marks:
            tokens.append(int(token))
            times.append(now)

    # Both single-request paths end in one of these two functions; wrap them to see token IDs and times.
    row_emit, greedy = Row.emit, q.slab_greedy_steps

    def capture_emit(self, row, token, b, events):
        record(token)
        return row_emit(self, row, token, b, events)

    def capture_greedy(*a, **k):
        for token, logits in greedy(*a, **k):
            record(token)
            yield token, logits

    Row.emit, q.slab_greedy_steps = capture_emit, capture_greedy
    try:
        list(backend.generate(Chat(messages=[dict(role="user", content="Hello!")], max_tokens=2)))  # compile kernels
        texts, expected = workload(rows, args.task, 4)
        chat = Chat(messages=[dict(role="user", content=texts[args.query])], max_tokens=args.tokens)
        prompt = backend.encode(chat)[1]
        store.clear_cache()
        emit(dict(kind="arm", **arm, prompt_tokens=len(prompt), slots=store.slabs["L00"].slots, resident=backend.resident,
                  load_s=time.perf_counter() - load_start, mlx_active_bytes=mx.get_active_memory(), **system_snapshot()))
        before, store_before = system_snapshot(), numeric(store.stats)
        mx.reset_peak_memory()
        marks["start"] = guard.waiting_since = start = time.perf_counter()
        text = "".join(piece for piece, _ in backend.generate(chat))
        end = time.perf_counter()
        after, store_after = system_snapshot(), numeric(store.stats)
        first, store_first = marks.get("first_system", after), marks.get("first_store", store_after)
        decode_s = times[-1] - times[0] if times else 0.0
        answer = expected[args.query] if expected is not None else None
        emit(dict(kind="run", **arm, prompt_tokens=len(prompt), first_s=times[0] - start if times else None,
                  complete_s=end - start, decode_s=decode_s, decode_tok_s=(len(tokens) - 1) / decode_s if decode_s else None,
                  token_s=[b - a for a, b in zip([start] + times, times)], tokens=tokens, output=text, expected=answer,
                  correct=None if answer is None else text.split() == answer.split(),
                  prefill_peak_mlx_bytes=marks.get("prefill_peak"), decode_peak_mlx_bytes=mx.get_peak_memory(),
                  mlx_active_bytes=mx.get_active_memory(), peak_contiguous_kv_bytes=backend.peak_contiguous_kv_bytes,
                  prefill_store=diff(store_first, store_before), decode_store=diff(store_after, store_first),
                  prefill_system=diff(first, before), system=diff(after, before), footprint_bytes=after.get("footprint_bytes"),
                  peak_footprint_bytes=guard.peak_footprint, pressure_level=after["pressure_level"],
                  load1_before=before["load1"], load1_after=after["load1"]))
    finally:
        Row.emit, q.slab_greedy_steps = row_emit, greedy
        model.close()


def run(args) -> None:
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    configs = [(cache, bits, chunk) for cache in sorted(set(args.cache)) for bits in args.kv_bits
               for chunk in (args.chunk or [None])]
    tripped: dict[tuple, int] = {}
    with out.open("a") as log:
        def write(line: str):
            log.write(line if line.endswith("\n") else line + "\n")
            log.flush()

        args.case, args.persist, args.wired_limit_gib = [args.task], False, None
        write(json.dumps(dict(environment(args), rows=args.rows, kv_bits=args.kv_bits, cache=args.cache, chunks=args.chunk)))
        for repeat in range(args.repeat):
            for rows in sorted(set(args.rows)):
                for config in configs if repeat % 2 == 0 else configs[::-1]:  # A B .. B A across repeats
                    cache, bits, chunk = config
                    if config in tripped and rows >= tripped[config]:
                        continue  # a shorter prompt already swapped or stalled in this configuration
                    arm = f"n{rows}-c{cache:g}-b{bits}" + (f"-p{chunk}" if chunk else "") + f"-r{repeat}"
                    cmd = [sys.executable, __file__, "worker", str(args.slab), "--rows", str(rows), "--cache", str(cache),
                           "--kv-bits", str(bits), "--task", args.task, "--query", str(args.query), "--tokens", str(args.tokens),
                           "--arm", arm, "--swap-limit-mb", str(args.swap_limit_mb),
                           "--first-token-limit-s", str(args.first_token_limit_s)]
                    cmd += ["--prefill-chunk", str(chunk)] if chunk else []
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
                    for line in proc.stdout:
                        if line.startswith("{"):
                            write(line)
                    code = proc.wait()
                    print(f"[context] {arm}: exit {code}", flush=True)
                    if code in (SWAP_GUARD_EXIT, TTFT_GUARD_EXIT):
                        tripped[config] = rows
                    elif code:
                        write(json.dumps(dict(kind="error", arm=arm, rows=rows, cache_gib=cache, kv_bits=bits,
                                              prefill_chunk=chunk, exit=code)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("run", "worker"))
    parser.add_argument("slab", type=Path)
    parser.add_argument("--rows", type=int, action="append", required=True, help="document rows (about 12.7 tokens each); repeat for a sweep")
    parser.add_argument("--kv-bits", type=int, action="append", choices=(8, 16), help="KV precision; repeat to compare (default: 16 and 8)")
    parser.add_argument("--cache", type=float, action="append", help="expert cache in GiB; repeat for a sweep (default: 4)")
    parser.add_argument("--chunk", type=int, action="append", help="--prefill-chunk values to compare (default: the server's own)")
    parser.add_argument("--prefill-chunk", type=int, help="worker: one --prefill-chunk value")
    parser.add_argument("--task", choices=("lookup", "copy", "continuation"), default="lookup")
    parser.add_argument("--query", type=int, choices=range(4), default=1, help="which of the workload's four requests to send")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--swap-limit-mb", type=float, default=2048, help="end an arm once swap grows by this much")
    parser.add_argument("--first-token-limit-s", type=float, default=1800)
    parser.add_argument("--arm", default="")
    parser.add_argument("--out", type=Path, default=Path("experiments/results/entry-mac-context.jsonl"))
    args = parser.parse_args()
    args.kv_bits = args.kv_bits or [16, 8]
    args.cache = args.cache or [4.0]
    worker(args) if args.mode == "worker" else run(args)


if __name__ == "__main__":
    main()
