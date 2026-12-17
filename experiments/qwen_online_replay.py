"""Mixed-length bursts and A/B/A document reuse on one resident Qwen replica.

PYTHONPATH=. python experiments/qwen_online_replay.py ~/models/qwen3-30b-a3b-slab
"""
import asyncio
import json
from pathlib import Path
import sys
from time import perf_counter

import httpx

from deepinfer_mac.qwen_server import create_qwen_app


async def main(root):
    app = create_qwen_app(root, 16)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        async def ask(content, n):
            response = await client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": content}], "max_tokens": n})
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]

        def copy(i, limit):
            return ask("Copy these numbers exactly: " + " ".join(str(x+i) for x in range(26)), limit)

        async def record(name, start, answers):
            elapsed = perf_counter() - start
            stats = (await client.get("/stats")).json()
            print(json.dumps(dict(case=name, seconds=elapsed, answers=answers, **stats)), flush=True)

        await copy(9, 3)
        limits = [6, 12, 18, 48, 10, 16, 22, 8]
        for lengths in ([4, 3, 6, 4, 4], limits, limits):
            start = perf_counter()
            outputs = await asyncio.gather(*(copy(i, n) for i, n in enumerate(lengths)))
            await record("burst", start, outputs)

        for name in "ABA":
            content = f"File {name}. " + "".join(f"Order {j}: {17230+j}.\n" for j in range(30))
            start = perf_counter()
            answer = await ask(content + "Return only the number for order 24.", 8)
            await record(name, start, [answer])
            assert answer.strip() == "17254"


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]).expanduser()))
