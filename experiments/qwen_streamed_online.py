"""Simultaneous Qwen HTTP requests with a 512 MiB expert budget.

Run in a fresh process per revision: PYTHONPATH=. python experiments/qwen_streamed_online.py SLAB
"""
import asyncio
import json
from pathlib import Path
import sys
from time import perf_counter

import httpx

from deepinfer_mac.qwen_server import create_qwen_app


async def replay(root):
    app = create_qwen_app(root, 0.5)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        async def ask(i, count):
            content = "Copy only the following numbers: " + " ".join(str(i + j) for j in range(12))
            response = await client.post("/v1/chat/completions", json={
                "messages": [dict(role="user", content=content)], "max_tokens": count})
            response.raise_for_status()
            choice = response.json()["choices"][0]
            return dict(text=choice["message"]["content"], finish=choice["finish_reason"],
                        seconds=perf_counter() - start)

        start = perf_counter()
        await ask(9, 2)
        store = app.state.backend.model.store
        before = store.stats.copy()
        start = perf_counter()
        results = await asyncio.gather(*(ask(i, n) for i, n in enumerate((6, 8, 10, 12))))
        elapsed = perf_counter() - start
        stats = (await client.get("/stats")).json()
        print(json.dumps(dict(seconds=elapsed, results=results, max_rows=stats["scheduler"]["max_rows"],
                              store_bytes=store.stats["bytes"] - before["bytes"],
                              wait_s=store.stats["wait_s"] - before["wait_s"])), flush=True)


if __name__ == "__main__":
    asyncio.run(replay(Path(sys.argv[1]).expanduser()))
