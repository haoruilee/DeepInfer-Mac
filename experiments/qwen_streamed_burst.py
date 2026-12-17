"""Replay compact Qwen HTTP bursts with a fixed 512 MiB expert slab."""
import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx
import mlx.core as mx

from deepinfer_mac.qwen_server import create_qwen_app
from qwen_streamed_online import MIXED


QUESTIONS = MIXED + [
    ("What is 31 plus 17?", "48"), ("Translate the French word bleu to English.", "blue"),
    ("What is the capital of Portugal?", "Lisbon"), ("What planet has the Great Red Spot?", "Jupiter"),
    ("How many degrees are in a right angle? Give only digits.", "90"), ("What is 8 cubed?", "512"),
    ("What is the chemical symbol for iron?", "Fe"), ("What is the singular of mice?", "mouse"),
    ("Which programming language uses the keyword fn? Answer Rust or Java.", "Rust"),
    ("What is the capital of Finland?", "Helsinki"),
    ("Convert 1.25 kilometers to meters. Give only digits.", "1250"), ("What is 19 times 4?", "76"),
    ("Which ocean lies between Africa and Australia?", "Indian"),
    ("What is the capital of New Zealand?", "Wellington"),
    ("What Latin numeral represents fifty?", "L"), ("What is 1 divided by 4, as a decimal?", "0.25"),
]
TOPICS = (
    "binary trees", "ocean tides", "photosynthesis", "inflation", "volcanoes", "prime numbers",
    "solar panels", "musical harmony", "database indexes", "thermodynamic equilibrium", "poetic metre",
    "the Euler characteristic", "battery recycling", "shared-nothing databases", "memory bandwidth",
    "TCP congestion control", "propositional logic", "grain milling", "radix sort", "Bayesian priors",
    "finite-state machines", "planetary atmospheres", "bird migration", "jazz improvisation",
    "digital photography", "Roman roads", "sedimentary rocks", "commutative rings",
    "the Silk Road", "thermal expansion", "halftone printing", "radar interferometry",
    "quaternions", "plate tectonics", "protein folding", "organic LEDs",
    "currency pegs", "Roman aqueducts", "amortized cost", "cuckoo hashing",
    "singular value decomposition", "oak ecology", "hexadecimal notation", "phonemes",
    "electrical impedance", "time zones", "silk weaving", "barycentric coordinates",
    "mobile networks", "thermal bridges", "Van der Waals forces", "ceramic glazes",
    "social insect colonies", "electrons", "human circadian rhythm", "map projections",
    "Japanese woodblock prints", "distributed tracing", "TeX typesetting", "line integrals",
    "rocketry", "memory mapping", "quantum dots", "proof by induction",
)


async def replay(root, mode, requests, compact_rows, long_tokens):
    if mode == "short":
        questions = QUESTIONS + [
            (f"What is {a} times {b}?", str(a * b))
            for a, b in zip(range(13, 45), [7, 11, 5, 9] * 8, strict=True)
        ] + [
            (f"What is {a} plus {b}?", str(a + b))
            for a, b in zip(range(121, 185), [24, 95, 64, 57] * 16, strict=True)
        ] + [
            (f"What is {a} minus {b}?", str(a - b))
            for a, b in zip(range(240, 304), [81, 96, 128, 57] * 16, strict=True)
        ] + [
            (f"What is {a} times {b}?", str(a * b))
            for a, b in zip(range(45, 109), [3, 4, 6, 7] * 16, strict=True)
        ]
        if requests > 256:
            questions += [(f"What is {a} plus {b}?", str(a + b))
                          for a, b in zip(range(310, 438), [13, 37, 62, 111] * 32, strict=True)]
            questions += [(f"What is {a} times {b}?", str(a * b))
                          for a, b in zip(range(109, 237), [4, 5, 6, 9] * 32, strict=True)]
        cases = [(q + " Return only the answer.", answer) for q, answer in questions[:requests]]
        limit = 8
    else:
        cases = [(f"Explain {topic} in five detailed paragraphs.", None) for topic in TOPICS]
        cases += [(f"Describe a common misconception about {topic}, then explain the correct idea.", None)
                  for topic in TOPICS]
        cases += [(f"What should a beginner understand about {topic}?", None) for topic in TOPICS]
        cases += [(f"Use a practical example to explain {topic} to a student.", None) for topic in TOPICS]
        if requests > 256:
            variants = ("Summarize {topic} for a general reader.",
                        "Write a concise tutorial on {topic}.",
                        "Give a plain-language introduction to {topic}.",
                        "What makes {topic} useful? Include an example.")
            cases += [(template.format(topic=topic), None) for template in variants for topic in TOPICS]
        cases = cases[:requests]
        limit = long_tokens
    app = create_qwen_app(root, 0.5, compact_rows=compact_rows)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async def ask(prompt, count):
            response = await client.post("/v1/chat/completions", json={
                "messages": [dict(role="user", content=prompt)], "max_tokens": count})
            response.raise_for_status()
            choice = response.json()["choices"][0]
            return dict(text=choice["message"]["content"], finish=choice["finish_reason"],
                        complete_s=perf_counter() - start)

        start = perf_counter()
        await ask("Hello!", 2)
        counters = app.state.backend.model.store.stats
        before = counters.copy()
        mx.reset_peak_memory()
        start = perf_counter()
        results = await asyncio.gather(*(ask(prompt, limit) for prompt, _ in cases))
        elapsed = perf_counter() - start
        for reply, (_, answer) in zip(results, cases, strict=True):
            reply["correct"] = None if answer is None else reply["text"].strip().casefold() == answer.casefold()
        stats = (await client.get("/stats")).json()
        return dict(mode=mode, requests=requests, compact_rows=compact_rows,
                    seconds=elapsed, results=results, bytes=counters["bytes"] - before["bytes"],
                    wait_s=counters["wait_s"] - before["wait_s"], peak_mlx_bytes=mx.get_peak_memory(),
                    scheduler=stats["scheduler"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=("short", "long"))
    p.add_argument("--requests", type=int, choices=(32, 64, 128, 256, 512), default=32)
    p.add_argument("--compact-rows", type=int, choices=(8, 16, 32, 64, 128, 256, 512), default=16,
                   help="include the historical eight-row control")
    p.add_argument("--long-tokens", type=int, default=48)
    args = p.parse_args()
    result = asyncio.run(replay(args.model.expanduser(), args.mode, args.requests, args.compact_rows, args.long_tokens))
    print(json.dumps(result, ensure_ascii=False))
