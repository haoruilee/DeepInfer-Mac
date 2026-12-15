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

CODE64_PROMPTS = [
    "Implement a lock-free work-stealing Chase-Lev deque in Rust with explicit Acquire/Release/SeqCst fences and prove absence of ABA hazards.",
    "Write a C++20 coroutine-based io_uring TCP echo server supporting fixed buffers, multishot accept, and backpressure cancellation.",
    "Design a PostgreSQL MVCC tuple visibility check in C covering xmin/xmax hint bits, subtransactions, and snapshot isolation edge cases.",
    "Implement an AVX2/NEON-portable SIMD UTF-8 validator in C99 based on lookup-table nibble classification and trace invalid surrogate handling.",
    "Write a Go distributed rate limiter using Redis Lua token-bucket scripts with local burst leasing and clock-skew compensation.",
    "Implement a Python bytecode peephole optimizer pass that folds constant tuples, eliminates dead jumps, and preserves line-number tables.",
    "Write a TypeScript compiler AST transformer that rewrites async generator pipelines into state-machine iterators without closure allocations.",
    "Implement a Metal Shading Language simdgroup matrix-multiply kernel for 8x8 bfloat16 tiles with double-buffered threadgroup staging.",
    "Design a Raft log compaction and chunked snapshot transfer state machine in Rust handling leader step-down mid-transfer.",
    "Write a SQL query planner cost model in Python supporting histograms, block nested-loop joins, hash joins, and merge joins.",
    "Implement a Linux eBPF XDP packet filter in restricted C that parses VLAN/IPv6/TCP headers and drops SYN floods via per-CPU LRU maps.",
    "Write a self-contained C99 slab allocator with magazine-layer per-thread caches, 64-byte cache-line coloring, and fragmentation stats.",
    "Implement Tarjan's strongly connected components and incremental topological cycle detection in Rust without recursion.",
    "Write a Python asyncio HTTP/2 multiplexed framing layer implementing HPACK dynamic table eviction and stream flow-control windows.",
    "Design a LSM-tree compaction scheduler in Go supporting tiered/leveled hybrid policies, bloom filter sizing, and tombstone TTLs.",
    "Implement a WebAssembly linear-memory bump+freelist allocator in Zig with deterministic coalescing and boundary tag invariants.",
    "Write a Swift structured-concurrency actor pool that bounds memory bandwidth across Metal command queues with cancellation propagation.",
    "Implement Myers O(ND) diff and patience diff in Python, then generate unified patch hunks with configurable context lines.",
    "Write a C++17 wait-free single-producer single-consumer ring buffer optimized for false-sharing avoidance and hugepage alignment.",
    "Design a GraphQL DataLoader batching and normalized entity cache layer in TypeScript with cycle-safe cache invalidation.",
    "Implement an IEEE-754 half-to-bfloat16 and FP8 E4M3 software converter in C99 handling subnormals, NaNs, and round-to-nearest-even.",
    "Write a Bash and awk zero-dependency production incident analyzer that reconstructs p50/p99 latency heatmaps from rotated nginx logs.",
    "Implement a persistent red-black tree in Haskell/OCaml-style immutable Python nodes supporting O(log n) snapshots and range sums.",
    "Design a Kubernetes custom controller reconciliation loop in Go with workqueue exponential backoff, finalizers, and optimistic locking.",
    "Write a Rust parser combinator library from scratch supporting zero-copy byte slices, committed cut errors, and line/column spans.",
    "Implement a quantized INT4 groupwise matrix-vector kernel in C++ with scale/zero-point unpacking and register blocking.",
    "Write a SQLite B-tree page overflow chain reader in Python directly decoding raw database file headers, varints, and cell pointers.",
    "Design an OpenTelemetry trace tail-based sampler in Go that buffers spans across consistent-hash rings before error-triggered flush.",
    "Implement a Hindley-Milner type inference engine with Algorithm W, let-polymorphism, and occurs-check diagnostics in Python.",
    "Write a C99 mmap-based write-ahead log with CRC32C framing, torn-write recovery, group commit batching, and fdatasync barriers.",
    "Implement Aho-Corasick multi-pattern string matching in Rust with failure-link compression into a flat deterministic automaton table.",
    "Write a TypeScript CRDT rich-text Peritext/RGA sequence supporting concurrent bold/italic mark splitting and tombstoning.",
    "Design a PCIe/NVMe admin+I/O submission/completion queue simulator in C++ modeling doorbell coalescing and interrupt moderation.",
    "Implement a Python symbolic automatic differentiation micro-engine supporting reverse-mode broadcast reduction and higher-orderhessians.",
    "Write a Go QUIC packet number decoder and ACK-frame range compressor following RFC 9000 sliding largest-acknowledged windows.",
    "Implement a lock-striped concurrent cuckoo hash table in Rust with bounded stash fallback and parallel resize migration.",
    "Write a SQL window-function query suite computing sessionized funnel retention, gap-and-island streaks, and rolling median latency.",
    "Design a register allocator using linear-scan interval splitting and live-range coalescing on SSA basic blocks in Python.",
    "Implement an LZ77 + canonical Huffman DEFLATE block encoder in C99 with hash-chain match finding and bit-stream packing.",
    "Write a C++20 thread-safe hazard-pointer reclamation domain protecting lock-free Treiber stacks and Harris linked lists.",
    "Implement a reactive spreadsheet dependency DAG evaluator in TypeScript with topological dirty-bit propagation and cycle reporting.",
    "Write a Python Triton/MLX-style tiled flash-attention reference loop demonstrating online softmax rescaling across K/V blocks.",
    "Design a Git packfile delta-chain decoder in Go parsing OFS_DELTA/REF_DELTA instructions and reconstructing SHA-1 blob objects.",
    "Implement a skip-list concurrent sorted map in Java/C++ style C++20 using atomic tower linking and logical deletion markers.",
    "Write a Rust Prometheus TSDB Gorilla XOR float64 and delta-of-delta timestamp bit-stream encoder/decoder with property tests.",
    "Implement a deterministic discrete-event network simulator in Python modeling TCP Cubic congestion window evolution over lossy links.",
    "Design a POSIX shell job-control process supervisor in C using sigaction, waitpid, process groups, and self-pipe signal handling.",
    "Write a TypeScript JSON Schema draft-2020-12 validator compiler that emits fast flat boolean validation functions without eval.",
    "Implement Dinic's maximum-flow algorithm with scaling and current-arc optimization in Rust and prove complexity on unit networks.",
    "Write a C99 ELF64 dynamic symbol resolver inspecting PT_DYNAMIC, DT_GNU_HASH buckets, string tables, and RELA relocations.",
    "Design a multi-tenant fair-queuing weighted deficit round-robin packet/request scheduler in Go with active-flow O(1) dequeue.",
    "Implement a Python columnar Parquet/Arrow-style RLE + bit-packing + dictionary encoder for nullable categorical string arrays.",
    "Write a C++17 Robin Hood open-addressing hash map with backward-shift deletion, SIMD probe distances, and load-factor tuning.",
    "Implement an earley parser for ambiguous context-free grammars in Python constructing a shared packed parse forest.",
    "Design a distributed two-phase commit coordinator and participant recovery protocol in Rust surviving coordinator crash before prepare.",
    "Write a SQL + Python migration verification tool that shadow-replays read/write traffic across old normalized and new sharded schemas.",
    "Implement a Reed-Solomon erasure coding encoder/decoder over GF(2^8) Vandermonde/Cauchy matrices in C99 for 4+2 storage stripes.",
    "Write a Go SSH port-forwarding multiplexer supporting keepalive probes, dynamic SOCKS5 upstream routing, and graceful half-close.",
    "Implement a suffix array SA-IS O(n) induced-sorting constructor and Kasai LCP array builder in Rust for genomic byte strings.",
    "Design a browser virtualized 100k-row data grid engine in TypeScript handling variable row heights via Fenwick tree prefix sums.",
    "Write a Python SAT solver implementing CDCL with two-watched literals, VSIDS branching, UIP conflict clause learning, and restarts.",
    "Implement a C++20 buddy memory allocator backed by a flat bitset tree supporting O(log N) split/coalesce and alignment requests.",
    "Write a Rust gRPC/Protobuf wire-format zero-copy varint, length-delimited, and packed-repeated decoder without code generation.",
    "Implement a Python profiler analyzer that merges flamegraph folded stacks, identifies differential regressions, and emits SVG trees.",
]

STEM64_PROMPTS = [
    "Prove the Spectral Theorem for compact self-adjoint operators on a separable Hilbert space via Rayleigh-quotient maximization.",
    "Derive the Boltzmann H-theorem from binary elastic collision invariants and explain Loschmidt's reversibility paradox rigorously.",
    "Prove Cramér's theorem for large deviations of i.i.d. real random variables using the Fenchel-Legendre transform of the cumulant generating function.",
    "Derive the Einstein field equations from the Einstein-Hilbert action via Palatini / metric variation and verify Bianchi identity conservation.",
    "请严格证明有限维实内积空间上的奇异值分解（SVD）存在性定理，并由此推导 Eckart-Young-Mirsky 低秩逼近最优性。",
    "Derive the Fokker-Planck (Kolmogorov forward) equation from an Itô stochastic differential equation using Itô's lemma and integration by parts.",
    "Prove the Prime Number Theorem equivalence between psi(x) ~ x and pi(x) ~ x / ln x via Abel summation by parts.",
    "Analyze the convergence rate of Nesterov accelerated gradient descent on L-smooth mu-strongly convex functions via Lyapunov potentials.",
    "Derive the Onsager reciprocal relations near thermodynamic equilibrium from microscopic time-reversal symmetry of thermal fluctuations.",
    "Prove Arrow's impossibility theorem for three or more alternatives using decisive coalitions and pivotal voter induction.",
    "Derive the Shannon noisy-channel coding theorem achievability and strong/weak converse bounds via joint typicality and Fano's inequality.",
    "请从拉格朗日力学推导刚体定点转动的欧拉方程，并严格分析中间惯量轴旋转的不稳定性（网球拍定理）。",
    "Prove the Brouwer fixed-point theorem on the closed n-ball assuming no smooth retraction exists onto the boundary sphere.",
    "Derive the Kramers-Kronig dispersion relations for complex susceptibility from causal linear response and contour integration.",
    "Prove the Johnson-Lindenstrauss distributional lemma using sub-Gaussian concentration of measure on random orthogonal/Gaussian projections.",
    "Derive the Black-Scholes-Merton PDE and risk-neutral pricing measure via Girsanov's theorem and martingale representation.",
    "Prove the Cook-Levin theorem by encoding deterministic/nondeterministic polynomial-time Turing machine computation tableaux as 3-CNF formulas.",
    "Derive the Bose-Einstein condensation critical temperature for an ideal 3D boson gas and prove why 2D homogeneous gas has T_c = 0.",
    "Montrez rigoureusement le théorème central limite par la méthode des fonctions caractéristiques et le théorème de continuité de Lévy.",
    "Derive the renormalization-group Callan-Symanzik beta-function fixed-point behavior and critical exponents in mean-field Landau theory.",
    "Prove Hall's marriage theorem and König's theorem, then show their equivalence to the max-flow min-cut theorem on bipartite graphs.",
    "Derive the Fisher information matrix Cramér-Rao covariance lower bound for vector estimators and characterize exponential-family attainment.",
    "请推导麦克斯韦方程组在真空与洛伦兹规范下的推迟势解（杰菲缅柯方程），并解释电磁辐射场的远场 1/r 衰减机制。",
    "Prove Banach's contraction mapping theorem and apply it to prove the Picard-Lindelöf local existence and uniqueness theorem for ODEs.",
    "Derive the WKB semiclassical connection formulas across a linear turning point using Airy function asymptotics and quantum tunneling transmission.",
    "Prove the Perron-Frobenius theorem for irreducible aperiodic nonnegative matrices and bound the mixing time of finite Markov chains.",
    "Derive the Pontryagin Maximum Principle necessary conditions for optimal control problems with terminal state constraints.",
    "Prove that every finite field has prime-power order p^n, is unique up to isomorphism, and has a cyclic multiplicative group.",
    "Beweisen Sie den Satz von Gauß-Bonnet für kompakte orientierbare Flächen über Triangulierung und geodätische Krümmung.",
    "Derive the Kalman-Bucy discrete-time filter recursion from recursive Bayesian Gaussian conditioning and prove minimum-variance optimality.",
    "Prove PAC generalization bounds for finite VC-dimension hypothesis classes using symmetrization, ghost samples, and Sauer-Shelah growth.",
    "Derive the Navier-Stokes vorticity transport equation in 3D versus 2D and explain vortex stretching and enstrophy conservation.",
    "量子力学におけるベルの不等式（CHSH不等式）を局所実在論の仮定から導出し、一重項状態の量子相関が最大 2√2 まで破ることを証明せよ。",
    "Prove Noether's theorem for continuous symmetries of field Lagrangian densities and derive the canonical energy-momentum tensor.",
    "Derive the Metropolis-Hastings detailed-balance acceptance rule and compare spectral-gap mixing of Langevin vs Hamiltonian Monte Carlo.",
    "Prove the Hahn-Banach separation theorem for disjoint convex sets in normed spaces and deduce Farkas' lemma for linear programming duality.",
    "Derive the Debye T^3 low-temperature specific heat law of crystalline solids and compare its phonon density of states against Einstein's model.",
    "Prove Chebyshev's, Hoeffding's, and Bernstein's concentration inequalities from exponential moment generating function bounds.",
    "请详细证明群论中的西罗（Sylow）三大定理，并用它们证明任意 15 阶和 35 阶有限群必然是循环群。",
    "Derive the Korteweg-de Vries (KdV) single-soliton solution via traveling-wave integration and outline its Lax-pair conservation laws.",
    "Prove the Riemann-Lebesgue lemma on L^1(R) and Dirichlet's pointwise convergence criterion for Fourier series of piecewise C^1 functions.",
    "Derive the fluctuation-dissipation theorem linking linear mechanical mobility and spontaneous thermal velocity autocorrelation.",
    "Prove Yao's minimax principle via von Neumann zero-sum game duality and apply it to randomized comparison-sorting lower bounds.",
    "Derive the Carnot efficiency limit and Clausius inequality from Kelvin-Planck/Clausius postulates and construct absolute thermodynamic temperature.",
    "Prove that RSA encryption/decryption and Chinese Remainder Theorem CRT-accelerated signing remain valid even when gcd(m, pq) > 1.",
    "Derive the dispersion relation of Rossby planetary waves on a beta-plane from shallow-water potential vorticity conservation.",
    "请从注意力矩阵的谱半径与 Lipschitz 常数出发，推导深层 Transformer 中残差连接与 Pre-RMSNorm 防止梯度消失/爆炸的数学机制。",
    "Prove Cayley-Hamilton theorem over arbitrary commutative rings via the adjugate identity adj(tI - A)(tI - A) = det(tI - A) I.",
    "Derive the Saha ionization equilibrium equation in stellar atmospheres from grand-canonical chemical potential balance.",
    "Prove the Kantorovich-Rubinstein duality between 1-Wasserstein earth-mover optimal transport distance and 1-Lipschitz test functions.",
    "Derive the Nyquist-Shannon baseband sampling reconstruction formula using Poisson summation and analyze aliasing distortion quantitatively.",
    "Prove Ramsey's theorem R(s, t) <= C(s+t-2, s-1) and use the probabilistic method to establish Erdős's exponential lower bound R(k, k) >= 2^(k/2).",
    "Derive the Landau-Lifshitz-Gilbert equation of magnetization precession and damping and solve uniform ferromagnetic resonance.",
    "Prove that the conjugate gradient method terminates in at most n exact-arithmetic steps and bound step-k error via Chebyshev polynomials.",
    "请推导泊松分支过程（Galton-Watson 过程）灭绝概率的不动点方程，并严格证明临界与亚临界情况必然以概率 1 灭绝。",
    "Derive the Chandrasekhar mass limit scaling for relativistic degenerate electron white-dwarf stars from virial hydrostatic equilibrium.",
    "Prove Parseval's identity and Heisenberg-Weyl uncertainty inequality ||x f||_2 ||k f_hat||_2 >= (1/2) ||f||_2^2 via Cauchy-Schwarz integration.",
    "Derive the Expectation-Maximization (EM) ELBO monotonic ascent proof via Jensen's inequality and KL-divergence decomposition.",
    "Prove the Poincare recurrence theorem for measure-preserving dynamical systems on finite-measure spaces and discuss Kac's mean return lemma.",
    "Derive the Turing reaction-diffusion linear stability conditions for activator-inhibitor spatial pattern formation.",
    "Prove Stirling's asymptotic formula n! ~ sqrt(2 pi n) (n/e)^n with explicit remainder bounds using Laplace's method on Gamma(n+1).",
    "Derive the Biot-Savart law from magnetostatic vector potential Poisson equations div B = 0, curl B = mu_0 J under Coulomb gauge.",
    "Prove that the eigenvalues of any symmetric tridiagonal matrix with nonzero off-diagonals are strictly simple and interlace principal minors.",
    "Derive the multi-armed bandit UCB1 logarithmic regret bound O(sum (ln T) / Delta_i) using Hoeffding tail probabilities.",
]

PROMPT_SUITES = {
    "default": PROMPTS,
    "code64": CODE64_PROMPTS,
    "stem64": STEM64_PROMPTS,
}


def equal_length_ids(llm, n: int, suite: str | None = None, offset: int | None = None) -> list[list[int]]:
    """Chat prompts for n requests from `suite`, their user text cut to the shortest one's token
    count (or padded/truncated to `PROMPT_TOKENS` natural corpus tokens when `PROMPT_TOKENS > 0`),
    so that all n prompts have the same length."""
    import os

    suite_name = (suite or os.environ.get("PROMPT_SUITE", "default")).strip().lower()
    off = int(os.environ.get("PROMPT_OFFSET", "0")) if offset is None else int(offset)
    target_toks = int(os.environ.get("PROMPT_TOKENS", "0"))
    pool = PROMPT_SUITES[suite_name]
    if target_toks > 0:
        long_corpus = "\n\n".join(PROMPTS + CODE64_PROMPTS + STEM64_PROMPTS)
        base_body = llm.tokenizer.encode(long_corpus, add_special_tokens=False).ids
        while len(base_body) < target_toks * (n + 4):
            base_body = base_body + base_body
        out_ids = []
        for i in range(n):
            q = pool[(off + i) % len(pool)]
            tpl, _ = llm.chat_prompt([{"role": "user", "content": " placeholder "}])
            q_ids = llm.tokenizer.encode("\n\nTask: " + q, add_special_tokens=False).ids
            need = max(16, target_toks - len(tpl) - len(q_ids) + 3)
            start_idx = (i * 997) % max(1, len(base_body) - need - 1)
            chunk_text = llm.tokenizer.decode(base_body[start_idx : start_idx + need], skip_special_tokens=True)
            full_ids, _ = llm.chat_prompt([{"role": "user", "content": chunk_text + "\n\nTask: " + q}])
            if len(full_ids) < target_toks:
                pad = base_body[: target_toks - len(full_ids)]
                full_ids = full_ids[:4] + pad + full_ids[4:]
            elif len(full_ids) > target_toks:
                trim = len(full_ids) - target_toks
                full_ids = full_ids[:4] + full_ids[4 + trim :]
            out_ids.append(full_ids)
        return out_ids
    chosen = [pool[(off + i) % len(pool)] for i in range(n)]
    ids = [llm.chat_prompt([{"role": "user", "content": p}])[0] for p in chosen]
    if n == 1:
        return ids
    head = next(i for i in range(min(map(len, ids))) if len({x[i] for x in ids}) > 1)
    tail = next(i for i in range(1, min(map(len, ids))) if len({x[-i] for x in ids}) > 1) - 1
    m = min(len(x) - head - tail for x in ids)
    return [x[: head + m] + x[len(x) - tail:] for x in ids]


def variable_length_ids(
    llm,
    n: int,
    suite: str | None = None,
    offset: int | None = None,
    min_len: int | None = None,
    max_len: int | None = None,
) -> list[list[int]]:
    """Deterministic skewed multi-tenant variable-length prompts in [min_len, max_len] tokens,
    spanning all mod-4 compressor phases (0, 1, 2, 3) with log-uniform request lengths."""
    import os
    import numpy as np

    suite_name = (suite or os.environ.get("PROMPT_SUITE", "default")).strip().lower()
    off = int(os.environ.get("PROMPT_OFFSET", "0")) if offset is None else int(offset)
    lo_l = int(os.environ.get("RAGGED_MIN_LEN", "20")) if min_len is None else int(min_len)
    hi_l = int(os.environ.get("RAGGED_MAX_LEN", "192")) if max_len is None else int(max_len)
    assert 12 <= lo_l <= hi_l

    rng = np.random.default_rng(42)
    grid = np.geomspace(lo_l, hi_l, num=max(n, 1)).round().astype(int)
    grid[0], grid[-1] = lo_l, hi_l
    perm = rng.permutation(len(grid))
    targets = [int(grid[perm[i]]) for i in range(n)]

    pool = PROMPT_SUITES[suite_name]
    long_corpus = "\n\n".join(PROMPTS + CODE64_PROMPTS + STEM64_PROMPTS)
    base_body = llm.tokenizer.encode(long_corpus, add_special_tokens=False).ids
    while len(base_body) < hi_l * (n + 4):
        base_body = base_body + base_body

    tpl, _ = llm.chat_prompt([{"role": "user", "content": " placeholder "}])
    out_ids: list[list[int]] = []
    for i, tgt in enumerate(targets):
        q = pool[(off + i) % len(pool)]
        raw_ids, _ = llm.chat_prompt([{"role": "user", "content": q}])
        if len(raw_ids) == tgt:
            out_ids.append(raw_ids)
        elif len(raw_ids) > tgt:
            # Preserve 4-token BOS/user header and 4-token assistant footer
            keep_mid = max(1, tgt - 8)
            trimmed = raw_ids[:4] + raw_ids[4 : 4 + keep_mid] + raw_ids[-4:]
            out_ids.append(trimmed[:tgt])
        else:
            q_ids = llm.tokenizer.encode("\n\nTask: " + q, add_special_tokens=False).ids
            need = max(8, tgt - len(tpl) - len(q_ids) + 3)
            start_idx = (i * 997) % max(1, len(base_body) - need - 1)
            chunk_text = llm.tokenizer.decode(base_body[start_idx : start_idx + need], skip_special_tokens=True)
            full_ids, _ = llm.chat_prompt([{"role": "user", "content": chunk_text + "\n\nTask: " + q}])
            if len(full_ids) < tgt:
                pad = base_body[: tgt - len(full_ids)]
                full_ids = full_ids[:4] + pad + full_ids[4:]
            elif len(full_ids) > tgt:
                trim = len(full_ids) - tgt
                full_ids = full_ids[:4] + full_ids[4 + trim :]
            out_ids.append(full_ids)
    return out_ids


def load_prompt_file(path) -> list[dict]:
    """Records of a JSONL prompt file (experiments/datasets.py): {"id", "messages" | "prompt", ...}."""
    import json
    from pathlib import Path

    recs = []
    with Path(path).expanduser().open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def file_prompt_ids(llm, path, n: int, offset: int = 0, max_tokens: int = 0) -> tuple[list[list[int]], list[dict]]:
    """n intact chat prompts from a JSONL file, starting at record `offset` (no padding, no cutting to a
    common length). max_tokens > 0 truncates each user message to that many tokens before templating,
    for throughput runs that need distinct requests but not complete questions."""
    import os

    recs = load_prompt_file(path)
    if offset + n > len(recs) and os.environ.get("PROMPT_FILE_WRAP", "0") != "1":
        raise ValueError(f"{path}: {len(recs)} records, need {offset + n} (set PROMPT_FILE_WRAP=1 to reuse prompts)")
    chosen = [recs[(offset + i) % len(recs)] for i in range(n)]
    out = []
    for r in chosen:
        msgs = r.get("messages") or [{"role": "user", "content": r["prompt"]}]
        if max_tokens > 0:
            msgs = [dict(m) for m in msgs]
            body = llm.tokenizer.encode(msgs[-1]["content"], add_special_tokens=False).ids
            if len(body) > max_tokens:
                msgs[-1]["content"] = llm.tokenizer.decode(body[:max_tokens], skip_special_tokens=True)
        out.append(list(llm.chat_prompt(msgs, thinking=bool(r.get("thinking", False)))[0]))
    return out, chosen


def pad_prompts_to_max(llm, prompt_list: list[list[int]]) -> list[list[int]]:
    """Pad variable-length chat prompts up to max_len so uniform prefill_equal_prompts + BatchState can run."""
    max_l = max(len(x) for x in prompt_list)
    nl_id = llm.tokenizer.encode("\n", add_special_tokens=False).ids[0]
    out = []
    for x in prompt_list:
        if len(x) >= max_l:
            out.append(list(x[:max_l]))
        else:
            pad = [nl_id] * (max_l - len(x))
            out.append(list(x[:4]) + pad + list(x[4:]))
    return out

