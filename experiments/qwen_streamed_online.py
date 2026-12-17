"""Simultaneous Qwen HTTP requests with a 512 MiB expert budget.

Run in a fresh process per revision: PYTHONPATH=. python experiments/qwen_streamed_online.py SLAB
"""
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx

from deepinfer_mac.qwen_server import create_qwen_app


MIXED = [
    ("What is the capital of Japan?", "Tokyo"),
    ("What is 17 times 6?", "102"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Translate the Spanish word gato to English.", "cat"),
    ("How many bits are in a byte?", "8"),
    ("Which Python keyword defines a function?", "def"),
    ("Who wrote Hamlet? Give only the surname.", "Shakespeare"),
    ("How many sides does a hexagon have? Answer with a digit.", "6"),
    ("What is 144 divided by 12?", "12"),
    ("What is water's chemical formula?", "H2O"),
    ("Translate the French word rouge to English.", "red"),
    ("How many grams are in one kilogram? Give just the digits.", "1000"),
    ("What is the largest planet in the Solar System?", "Jupiter"),
    ("What is 9 squared?", "81"),
    ("What is the capital of Italy?", "Rome"),
]


async def replay(root, mixed=0):
    app = create_qwen_app(root, 0.5)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        async def ask(i, count):
            content = "Copy only the following numbers: " + " ".join(str(i + j) for j in range(12))
            if i < mixed:
                content = MIXED[i][0] + " Return only the answer."
            response = await client.post("/v1/chat/completions", json={
                "messages": [dict(role="user", content=content)], "max_tokens": count})
            response.raise_for_status()
            choice = response.json()["choices"][0]
            return dict(text=choice["message"]["content"], finish=choice["finish_reason"],
                        seconds=perf_counter() - start)

        start = perf_counter()
        await ask(len(MIXED) + 1 if mixed == 16 else 9, 2)
        store = app.state.backend.model.store
        before = store.stats.copy()
        start = perf_counter()
        lengths = [8] * mixed if mixed else (6, 8, 10, 12)
        results = await asyncio.gather(*(ask(i, n) for i, n in enumerate(lengths)))
        elapsed = perf_counter() - start
        if mixed:
            for result, (_, answer) in zip(results, MIXED):
                result["correct"] = result["text"].strip().casefold() == answer.casefold()
        stats = (await client.get("/stats")).json()
        print(json.dumps(dict(seconds=elapsed, results=results, max_rows=stats["scheduler"]["max_rows"],
                              store_bytes=store.stats["bytes"] - before["bytes"],
                              wait_s=store.stats["wait_s"] - before["wait_s"])), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--mixed", nargs="?", const=8, type=int, choices=(8,16), default=0,
                        help="eight or sixteen short, separately scored topics")
    args = parser.parse_args()
    asyncio.run(replay(args.model.expanduser(), args.mixed))
