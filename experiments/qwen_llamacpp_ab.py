"""Run Qwen3-30B GGUF in a local llama.cpp server on matched IDs."""
import argparse
import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import time

import httpx
from tokenizers import Tokenizer

from qwen_shared_document_ab import common_prefix, workload
from qwen_streamed_burst import TOPICS
from qwen_streamed_online import MIXED


@contextmanager
def server(args, rows, capacity):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [str(args.exe.expanduser().resolve()), "-m", str(args.model.expanduser()), "-fa", "on", "-np", str(rows),
           "-c", str(capacity), "-ctk", args.kv, "-ctv", args.kv, "--host", "127.0.0.1",
           "--port", str(port), "-cram", "0", "--no-context-shift",
           "--fit-target", str(args.fit_mib), "--ubatch-size", str(args.ubatch),
           "--load-mode", args.load_mode]
    with args.server_log.expanduser().open("w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            started = time.monotonic()
            with httpx.Client(base_url=url, timeout=3, trust_env=False) as client:
                while time.monotonic() - started < 150:
                    if p.poll() is not None:
                        raise RuntimeError(f"server exited {p.returncode}; see {args.server_log}")
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except (httpx.ConnectError, httpx.TimeoutException):
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError(f"server did not become ready; see {args.server_log}")
            yield url, time.monotonic() - started
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def prompts(tokenizer, texts):
    return [tokenizer.encode(
        f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ).ids for t in texts]


async def generate(client, slot, prompt, limit, *, cache=True, fixed=False):
    payload = dict(id_slot=slot, prompt=prompt, stream=True, n_predict=limit,
                   temperature=0, cache_prompt=cache, return_tokens=True, ignore_eos=fixed)
    now = time.perf_counter()
    first, text, ids, timings = None, [], [], {}
    async with client.stream("POST", "/completion", json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: {"):
                continue
            datum = json.loads(line[6:])
            if "error" in datum:
                raise RuntimeError(datum["error"])
            piece = datum.get("content", "")
            tokens = datum.get("tokens", [])
            if (piece or tokens) and first is None:
                first = time.perf_counter() - now
            text.append(piece)
            ids.extend(tokens)
            timings = datum.get("timings") or timings
    return dict(first_s=first, seconds=time.perf_counter() - now, content="".join(text), ids=ids, timings=timings)


async def run(url, tokenizer, args):
    if args.doc_rows:
        doc, expected = workload(args.doc_rows, args.task)
        inputs = prompts(tokenizer, doc)
        prefix = common_prefix(inputs)
    async with httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(120, connect=3), trust_env=False) as client:
        if args.doc_rows:
            warm_start = time.perf_counter()
            seed = [await generate(client, i, prefix, 1) for i in range(args.slots)]
            prefill_s = time.perf_counter() - warm_start
            started = time.perf_counter()
            if args.slots == 1:
                data = [await generate(client, 0, prompt, 64) for prompt in inputs]
            else:
                data = await asyncio.gather(*(generate(client, i, t, 64) for i, t in enumerate(inputs)))
            wall = time.perf_counter() - started
            return dict(slots=args.slots, task=args.task, context=len(prefix), kv=args.kv,
                        completed_s=wall, prefix_warm_s=prefill_s, seed=seed, results=data,
                        correct=sum(a["content"].split() == b.split() for a, b in zip(data, expected, strict=True)))
        ids = prompts(tokenizer, [f"Explain {topic} in five detailed paragraphs." for topic in TOPICS])
        ids = ids[:args.slots]
        await asyncio.gather(*(generate(client, i, t, 2, cache=False, fixed=True) for i, t in enumerate(ids)))
        started = time.perf_counter()
        data = await asyncio.gather(*(generate(client, i, t, args.tokens, cache=False, fixed=True) for i, t in enumerate(ids)))
        wall = time.perf_counter() - started
        cases = MIXED[:args.slots]
        quality_prompts = prompts(tokenizer, [q + " Return only the answer." for q, _ in cases])
        quality = await asyncio.gather(*(generate(client, i, t, 8, cache=False)
                                         for i, t in enumerate(quality_prompts)))
        counts = [int(row["timings"]["predicted_n"]) for row in data]
        if any(count != args.tokens for count in counts):
            raise RuntimeError(f"incomplete fixed-work rows: {counts}")
        first_all = max(r["first_s"] for r in data)
        return dict(slots=args.slots, task="fixed", kv=args.kv, output_per_row=args.tokens,
                    input_ids=ids, completed_s=wall, first_all_s=first_all, generated_counts=counts,
                    decode_tok_s=(args.tokens - 1) * args.slots / (wall - first_all),
                    results=data, scored=quality,
                    correct=sum(a["content"].strip().casefold() == b.casefold() for a, (_, b) in zip(quality, cases, strict=True)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("server_log", type=Path)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--slots", type=int, choices=(1, 4, 8, 16, 32), default=8)
    p.add_argument("--context-per-slot", type=int, default=512, help="KV capacity for fixed-length runs")
    p.add_argument("--doc-rows", type=int)
    p.add_argument("--task", choices=("copy", "lookup"), default="lookup")
    p.add_argument("--kv", choices=("f16", "q8_0", "q4_0"), default="q8_0")
    p.add_argument("--fit-mib", type=int, default=512, help="llama.cpp automatic-fit margin in MiB")
    p.add_argument("--ubatch", type=int, default=128)
    p.add_argument("--load-mode", choices=("auto", "none", "mmap", "dio"), default="none")
    a = p.parse_args()
    if a.doc_rows and a.slots not in (1, 4):
        p.error("the document workloads are four requests with one or four slots")
    tokenizer = Tokenizer.from_file(str(a.tokenizer.expanduser()))
    ctx = a.context_per_slot
    if a.doc_rows:
        doc, _ = workload(a.doc_rows, a.task)
        longest = max(map(len, prompts(tokenizer, doc)))
        ctx = (longest + 64 + 255) // 256 * 256
    with server(a, a.slots, ctx * a.slots) as (url, load):
        data = asyncio.run(run(url, tokenizer, a))
        data.update(load_s=load, ctx_per_slot=ctx, fit_mib=a.fit_mib, ubatch=a.ubatch, load_mode=a.load_mode)
        print(json.dumps(data, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
