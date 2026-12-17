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

from deepinfer_mac.qwen_server import create_qwen_app
from qwen_streamed_burst import TOPICS
from qwen_streamed_online import MIXED


async def replay(model, mode, count, resident_rows):
    topics = TOPICS[:count]
    prompts = [f"Explain {topic} in five detailed paragraphs." for topic in topics[:count]]
    answers = []
    if mode == "short":
        prompts = [q + " Return only the answer." for q, _ in MIXED[:count]]
        answers = [a for _, a in MIXED[:count]]
    limit = 8 if mode == "short" else 128
    work = [(prompt, limit, 0.) for prompt in prompts]
    if mode == "mixed":
        work = [(prompt, (8, 16, 32, 64, 128)[i % 5], 0.) for i, prompt in enumerate(prompts)]
        work += [(f"Describe a useful example involving {topic}.", (8, 16, 32)[i % 3], delay)
                 for delay in (0.25, 2.0) for i, topic in enumerate(topics[:count // 2])]
    mx.set_cache_limit(128 << 20)
    app = create_qwen_app(model, 16, resident_compact_rows=resident_rows)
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
                mx.reset_peak_memory()
                start = perf_counter()
                results = await asyncio.gather(*(ask(*job) for job in work))
                elapsed = perf_counter() - start
                stats = (await client.get("/stats")).json()
                correct = sum(r["text"].strip().casefold() == a.casefold()
                              for r, a in zip(results, answers, strict=True)) if answers else None
                return dict(mode=mode, requests=len(work), resident_rows=resident_rows, complete_s=elapsed, correct=correct,
                            peak_mlx_bytes=mx.get_peak_memory(), results=results, stats=stats)
        finally:
            server.should_exit = True
            await serve


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=("short", "long", "mixed"))
    p.add_argument("--requests", type=int, choices=(8, 16), default=16)
    p.add_argument("--resident-rows", type=int, choices=(4, 8, 16), default=4)
    args = p.parse_args()
    print(json.dumps(asyncio.run(replay(args.model.expanduser(), args.mode, args.requests, args.resident_rows))))
