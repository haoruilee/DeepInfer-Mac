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
    "Design a B-tree node layout for 16 KiB NVMe pages in C++ and trace a split from leaf to root with byte offsets.",
    "请比较宋代词人与唐代诗人在意象选择、音乐性与个人情感表达上的核心差异，并结合苏轼与杜甫的作品具体分析。",
    "Derive the Euler-Lagrange equation for a double pendulum and linearise the system around its downward equilibrium.",
    "Explain how CRISPR-Cas9 recognizes a target locus, what role the PAM plays, and why off-target cleavage still occurs.",
    "Write an asynchronous Python HTTP proxy using asyncio streams that pools upstream TCP connections and logs latency.",
    "Exposez les causes économiques et institutionnelles de la Révolution française de 1789 à travers la crise fiscale.",
    "Analyze how BGP route leaks propagate across autonomous systems and compare RPKI route origin validation with BGPSec.",
    "Describe photosynthesis from photon absorption in photosystem II to carbon fixation in the Calvin-Benson cycle.",
    "请推导最小二乘线性回归的闭式解与几何投影解释，并讨论当设计矩阵病态时岭回归如何改善条件数。",
    "Write a Rust iterator adapter that merges k sorted streams with a binary heap and prove its time and space bounds.",
    "Compare the architectural principles of Gothic cathedrals and Song-dynasty timber halls in handling lateral loads.",
    "Erkläre den Beweis des Gödelschen Unvollständigkeitssatzes auf verständliche Weise über die Gödel-Nummerierung.",
    "Explain how lithium-ion batteries degrade over charge cycles, focusing on SEI growth, lithium plating and cathode cracking.",
    "Write a SQL migration and trigger set that maintains a materialized closure table for a directed acyclic category graph.",
    "量子コンピュータにおけるショアのアルゴリズムが素因数分解を高速化できる理由を、量子フーリエ変換の役割を中心に解説してください。",
    "Derive the Navier-Stokes momentum equation for an incompressible Newtonian fluid and interpret the Reynolds number.",
    "Discuss how Byzantine fault-tolerant consensus differs from crash-tolerant Paxos and trace one view change in PBFT.",
    "Write a self-contained C99 arena allocator with alignment support, checkpointing and unit tests for edge alignments.",
    "Describe the Silk Road's monetary and linguistic ecosystems around Dunhuang between the Tang and Yuan dynasties.",
    "Analiza la evolución del realismo mágico en la literatura latinoamericana del siglo XX y su relación con la historia.",
    "Explain how Apple Silicon unified memory differs from discrete PCIe GPU memory for bandwidth, page tables and caching.",
    "Prove the spectral theorem for real symmetric matrices by induction on dimension using the Rayleigh quotient.",
    "Write a Python simulator for an LRU, LIRS and Belady optimal page cache and compare them on a cyclic scan workload.",
    "Explain how cochlear hair cells transduce acoustic pressure waves into neural action potentials across frequencies.",
    "请详细阐述操作系统内核中虚拟内存页表、TLB 击落（shootdown）以及大页（huge pages）对高吞吐数据库的影响。",
    "Compare flash translation layer wear-leveling, garbage collection and write amplification on TLC versus SLC NAND SSDs.",
    "Derive the Shannon-Hartley channel capacity theorem outline and explain why low-density parity-check codes approach it.",
    "Write a TypeScript state machine for WebSocket reconnection with exponential backoff, jitter and replay of queued frames.",
    "Explain the plate-tectonic evolution of the Himalayas, crustal thickening, monsoon coupling and river incision.",
    "Give a step-by-step derivation of backpropagation through a RMSNorm layer and verify it with finite differences.",
    "Compare passive chassis heat dissipation and forced-convection cooling using Newton's law of cooling and thermal resistance.",
    "请写一段结构清晰的现代汉语散文，描写冬夜江边码头的雾气、灯光与远航货轮汽笛声中的时间感。",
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
