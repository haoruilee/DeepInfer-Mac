"""Measure compact Qwen requests over a real loopback streaming HTTP server."""
import argparse
import asyncio
import json
from pathlib import Path
import socket
from time import perf_counter

import httpx
import mlx.core as mx
import uvicorn

from deepinfer_mac.qwen_server import Chat, Row, create_qwen_app
from qwen_streamed_burst import QUESTIONS, TOPICS


async def replay(model, mode, count, resident_rows, tokens=128, cache_gb=16):
    topics = TOPICS[:count]
    prompts = [f"Explain {topic} in five detailed paragraphs." for topic in topics[:count]]
    answers = []
    if mode == "short":
        prompts = [q + " Return only the answer." for q, _ in QUESTIONS[:count]]
        answers = [a for _, a in QUESTIONS[:count]]
    limit = 8 if mode == "short" else tokens
    work = [(prompt, limit, 0.) for prompt in prompts]
    if mode == "mixed":
        work = [(prompt, (8, 16, 32, 64, 128)[i % 5], 0.) for i, prompt in enumerate(prompts)]
        work += [(f"Describe a useful example involving {topic}.", (8, 16, 32)[i % 3], delay)
                 for delay in (0.25, 2.0) for i, topic in enumerate(topics[:count // 2])]
    mx.set_cache_limit(128 << 20)
    app = create_qwen_app(model, cache_gb, resident_compact_rows=resident_rows)
    # The long benchmark has unique prompts. Capture tokens before text
    # streaming so the comparison uses the actual work, including EOS.
    captures = {prompt: [] for prompt in prompts}
    first_tokens = {}
    emit = Row.emit

    def capture(state, row, token, backend, events):
        prompt = state.chat.messages[-1].content
        if prompt in captures:
            if not captures[prompt]:
                first_tokens[prompt] = perf_counter() - start
            captures[prompt].append(token)
        return emit(state, row, token, backend, events)

    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(64)
        endpoint = f"http://127.0.0.1:{listener.getsockname()[1]}"
        serve = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            while not server.started:
                if serve.done():
                    await serve
                    raise RuntimeError("Qwen HTTP server exited before startup")
                await asyncio.sleep(0.01)
            async with httpx.AsyncClient(base_url=endpoint, timeout=300, trust_env=False) as client:
                async def ask(prompt, limit, delay=0.):
                    if delay:
                        await asyncio.sleep(delay)
                    arrival = perf_counter() - start
                    first = None
                    finish = None
                    pieces = []
                    async with client.stream("POST", "/v1/chat/completions", json={
                        "messages": [dict(role="user", content=prompt)],
                        "max_tokens": limit, "stream": True,
                    }) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            choice = json.loads(line[6:])["choices"][0]
                            piece = choice["delta"]["content"]
                            finish = choice["finish_reason"] or finish
                            if piece:
                                if first is None:
                                    first = perf_counter() - start
                                pieces.append(piece)
                    return dict(text="".join(pieces), first_s=first, arrival_s=arrival,
                                limit=limit, finish=finish, complete_s=perf_counter() - start)

                start = perf_counter()
                await ask("Give the next integer after 1.", 2)
                if mode == "long":
                    inputs = [app.state.backend.encode(Chat(messages=[dict(role="user", content=p)]))[1]
                              for p in prompts]
                    Row.emit = capture
                mx.reset_peak_memory()
                start = perf_counter()
                results = await asyncio.gather(*(ask(*job) for job in work))
                elapsed = perf_counter() - start
                stats = (await client.get("/stats")).json()
                correct = sum(r["text"].strip().casefold() == a.casefold()
                              for r, a in zip(results, answers, strict=True)) if answers else None
                result = dict(mode=mode, requests=len(work), resident_rows=resident_rows, complete_s=elapsed, correct=correct,
                              peak_mlx_bytes=mx.get_peak_memory(), results=results, stats=stats)
                if mode == "long":
                    ids = [captures[p] for p in prompts]
                    if not all(ids):
                        raise RuntimeError("missing emitted IDs in long HTTP workload")
                    first_all = max(first_tokens.values())
                    count_after_first = sum(len(row)-1 for row in ids)
                    result.update(input_ids=inputs, ids=ids, output_per_row=tokens,
                                  generated_counts=list(map(len, ids)), first_all_s=first_all,
                                  completed_s=elapsed,
                                  decode_tok_s=count_after_first/(elapsed-first_all) if elapsed > first_all else None)
                return result
        finally:
            server.should_exit = True
            try:
                await serve
            finally:
                Row.emit = emit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=("short", "long", "mixed"))
    p.add_argument("--requests", type=int, choices=(1, 4, 8, 16, 32), default=16)
    p.add_argument("--resident-rows", type=int, choices=(4, 8, 16, 32), default=4)
    p.add_argument("--tokens", type=int, default=128, help="output limit for long continuations")
    p.add_argument("--cache-gb", type=float, default=16)
    args = p.parse_args()
    print(json.dumps(asyncio.run(replay(args.model.expanduser(), args.mode, args.requests, args.resident_rows,
                                       args.tokens, args.cache_gb))))
