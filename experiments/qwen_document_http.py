"""Measure a cold document seed and a concurrent warm Qwen HTTP lookup burst."""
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
from qwen_shared_document_ab import workload


async def replay(model, rows, prefill_chunk):
    prompts, answers = workload(rows, "lookup", 8)
    mx.set_cache_limit(128 << 20)
    app = create_qwen_app(model, 16, paged=True, prefill_chunk=prefill_chunk)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(16)
        endpoint = f"http://127.0.0.1:{listener.getsockname()[1]}"
        serve = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            while not server.started:
                if serve.done():
                    await serve
                    raise RuntimeError("Qwen HTTP server exited before startup")
                await asyncio.sleep(0.01)
            async with httpx.AsyncClient(base_url=endpoint, timeout=300, trust_env=False) as client:
                async def ask(prompt, limit):
                    first = None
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
                            if piece:
                                if first is None:
                                    first = perf_counter() - start
                                pieces.append(piece)
                    return dict(text="".join(pieces), first_s=first, complete_s=perf_counter() - start)

                start = perf_counter()
                await ask("Give the next integer after 1.", 2)
                start = perf_counter()
                seed = await ask(prompts[0], 1)
                mx.reset_peak_memory()
                start = perf_counter()
                results = await asyncio.gather(*(ask(prompt, 64) for prompt in prompts))
                elapsed = perf_counter() - start
                stats = (await client.get("/stats")).json()
                return dict(document_rows=rows, prefill_chunk=prefill_chunk, seed_s=seed["complete_s"],
                            complete_s=elapsed, correct=sum(
                                result["text"].split() == answer.split()
                                for result, answer in zip(results, answers, strict=True)),
                            peak_mlx_bytes=mx.get_peak_memory(), results=results, stats=stats)
        finally:
            server.should_exit = True
            await serve


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--document-rows", type=int, default=960)
    p.add_argument("--prefill-chunk", type=int, default=512)
    args = p.parse_args()
    print(json.dumps(asyncio.run(replay(args.model.expanduser(), args.document_rows, args.prefill_chunk))))
