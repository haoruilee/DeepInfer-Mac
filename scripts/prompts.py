"""A mixed workload for the batched-decode benchmarks: unrelated requests (prose, code, maths,
several languages), cut to one token length so the rows can advance in lockstep."""

PROMPTS = [
    "Write a detailed essay on the history of tea in China, Japan and Britain, covering trade, ceremony and taxation.",
    "Implement a lock-free multi-producer single-consumer queue in Rust and explain the memory ordering of every atomic operation.",
    "请详细介绍唐代长安城的城市规划、坊市制度以及它对后来东亚都城的影响，并举出具体的例子。",
    "Prove that the square root of two is irrational, then generalise the argument to the square root of any prime number.",
    "Explain how a kidney nephron filters blood, step by step, naming each segment and the transporters that act in it.",
    "Write a Python function that parses ISO 8601 durations into seconds, with unit tests covering the awkward cases.",
    "Rédige une lettre de motivation pour un poste d'ingénieur en énergie éolienne en mer, en insistant sur la maintenance.",
    "Compare the monetary policies of the Federal Reserve and the European Central Bank between 2008 and 2015 in detail.",
    "Describe the life cycle of a massive star from molecular cloud to supernova remnant, with the relevant time scales.",
    "写一篇关于深度学习中注意力机制发展历程的综述，从最早的序列到序列模型讲到今天的稀疏注意力与压缩方法。",
    "Draft a SQL schema for a hospital appointment system and write the queries that find double-booked doctors.",
    "Tell a short story about a lighthouse keeper who discovers that the light has been signalling to something offshore.",
    "Explain the CAP theorem to a new backend engineer and work through what happens during a network partition in Raft.",
    "Erkläre ausführlich, wie ein Viertakt-Dieselmotor funktioniert, und vergleiche ihn mit einem Ottomotor im Wirkungsgrad.",
    "Give a recipe for sourdough bread with a schedule for a cold kitchen, and explain what each fold does to the gluten.",
    "Summarise the causes and consequences of the 1997 Asian financial crisis for Thailand, Indonesia and South Korea.",
    "Write a C function that reverses a singly linked list in place, then one that detects a cycle, and analyse both.",
    "日本の江戸時代における参勤交代の制度について、その目的と経済への影響を具体的に詳しく説明してください。",
    "Derive the Black-Scholes equation from a delta-hedged portfolio and state every assumption that the derivation uses.",
    "Explain how mRNA vaccines are manufactured at scale, from plasmid template to lipid nanoparticle fill and finish.",
    "Write a TypeScript React hook that debounces a search box and cancels stale requests, with comments on each effect.",
    "Describe the geology of Iceland: the ridge, the hotspot, the rift zones, and why its volcanoes differ so much.",
    "Explica con detalle las causas de la independencia de México y el papel que tuvieron Hidalgo, Morelos e Iturbide.",
    "Plan a seven-day hiking trip in the Dolomites for two moderately fit people, with huts, distances and bad-weather exits.",
    "Explain how a transformer language model is quantized to four bits, and what error each step of the method introduces.",
    "Write a bash script that rotates log files by size, compresses the old ones and keeps the newest ten, safely.",
    "Discuss the ethical arguments for and against human germline editing, giving the strongest version of each side.",
    "用通俗的语言解释量子纠缠和贝尔不等式，并说明为什么实验结果排除了局域隐变量理论的可能性。",
    "Describe how the Roman Republic's constitution distributed power among consuls, senate, tribunes and assemblies.",
    "Write a Go program that crawls a website concurrently with a bounded worker pool and respects robots.txt rules.",
    "Explain how tides arise from the Moon and the Sun, why there are two a day, and what makes spring and neap tides.",
    "Give a rigorous but readable introduction to Bayesian inference using the example of estimating a coin's bias.",
]


def equal_length_ids(llm, n: int) -> list[list[int]]:
    """Chat prompts for the first n requests, their user text cut to the shortest one's token
    count, so that all n prompts have the same length."""
    ids = [llm.chat_prompt([{"role": "user", "content": p}])[0] for p in PROMPTS[:n]]
    if n == 1:
        return ids
    head = next(i for i in range(min(map(len, ids))) if len({x[i] for x in ids}) > 1)
    tail = next(i for i in range(1, min(map(len, ids))) if len({x[-i] for x in ids}) > 1) - 1
    m = min(len(x) - head - tail for x in ids)
    return [x[: head + m] + x[len(x) - tail:] for x in ids]
