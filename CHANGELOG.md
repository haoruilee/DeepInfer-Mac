# Changelog

## Unreleased — December 17–18, 2026

- **Ordinary SSD decode:** adaptive adjacent-gate prefetch with previous-token
  logit transport and demand-first leases. On the full Qwen3-30B-A3B checkpoint
  at 512 MiB expert capacity, paired explanation and fiction decode rise from
  2.99 to 3.85 and 3.18 to 4.21 tok/s with identical IDs. Optional SSD neural
  drafting shares native Q4 expert tiles across verified positions, selects
  proposal width from confidence and measured sweep cost, and learns cache
  recurrence from committed routes. Cost-paced retries recover predictable code
  spans; at similar peak allocation, the 512 MiB slab with a 0.6B draft reaches
  4.66 tok/s on an explanation versus 4.14 with a 1 GiB direct cache. The service
  exposes `expert_io` and `route_forecast` counters. The [real-model SSD study](paper/logs/dec18-ssd-decode/)
  includes route traces, retention and read-geometry replays, fixed-slab
  direct and draft comparisons, and expert-cache capacity replays.
- **Qwen mixed sweeps and KV slots:** join new prompt tokens and live decode at each streamed
  router, and retain physical KV slots during refill. Full-depth 8 + 2 mixed phases improve
  1.17× with identical IDs; a four-layer staggered replay reduces bind time 3.67× and retained
  KV copies 5.99×. Opt-in packed Q8 contiguous KV uses 56.25% of BF16 storage and improves
  16K four-row decode 1.12× in a real-weight four-layer replay.
- **Qwen single-stream decode:** compile fixed-shape front, post and head graphs; fuse Q/K RMSNorm
  with RoPE, residual add with RMSNorm and FP32 softmax with Top-8. A four-layer pipelined replay
  improves 1.04× with unchanged hidden states and KV. SSD prompt-lookup verification at width 48
  delivers numeric and JSON copying 5.24× and 3.97× faster in decode (3.32× and 2.52× end to end),
  with identical output IDs for all three measured tasks. The [five-optimization replay](paper/logs/dec18-five-optimizations/)
  contains paired runs, task scores, and implementation comparisons.
- **DSpark parity:** initialize the reference Markov embedding and head, and compare draft logits
  and confidence on identical preceding tokens. Resolve genuinely separated greedy rankings
  exactly and check near ties against their measured numerical error.
- **Qwen serving:** fused resident expert reductions, sorted route slots, 8/16/32-row resident
  compact waves and 32–512-row SSD waves with interleaved prefill and live refill. On the same M4
  and checkpoint, 32 resident continuations reached 143.86 versus MLX-LM's 130.07 tok/s.
  With a 512 MiB slab, 128 short requests fell from 99.01 to 17.15 s at width 128; 512 × 32
  output tokens fell from 406.03 to 231.02 s at width 512 versus 256.
- **Document serving:** on-demand private KV page allocation, direct borrowing of full immutable
  pages, layer-local private prefill reclamation, and batched short suffixes of warm documents.
  Four 25,776-token warm queries fell from 12.94 to 3.05–3.22 s. Paged attention stays opt-in;
  the static-YaRN 41K lossless BF16 experiment remains a separate patch.
- **Qwen numerical parity:** share layer-local prefill gather geometry between resident and
  single-group streamed execution, retain the tail and first token of completed prompts in the
  contiguous prompt cache, and use precise inverse-frequency YaRN rotation on Metal.
- **Resident decode:** pack aligned Q4 Q/K/V for a single-row matvec and extend the SIMD
  expert-slot router to 9–32-row decode. Exact live-prompt replay uses the current session's
  KV even for documents larger than the shared prompt-page budget.
- **DeepSeek prefill:** demand-first double buffering, wider prefill blocks and fused mHC mixing.
  The 4,096-token matched TTFT fell from 124.96 to 71.54 s with identical output IDs.
- **Exact indexer:** aligned tiled scoring, cheaper certificate norms and negative-head sign votes,
  parallel HOT key selection, query coherence and survivor-count dispatch. The real 524,288-token
  bounded prefix and three 256-token append paths agree in all eight index layers and final logits
  at 16.52 GiB peak Metal allocation. Real captures supplement the earlier synthetic indexer replays.
- **Physical cluster:** two-wave cohorts, demand-first leases, sharded initial and reserve prefill,
  fixed-stage live replacements, query-axis scoring, and lossless ID and BF16 activation transport.
  Four physical Macs improved late live-refill throughput from 8.95 to 10.74 tok/s with all 1,280 IDs
  and 24 replacements unchanged. Link compression reduces bytes, with throughput depending on the bottleneck.
- **Publication:** [overnight comparisons, raw trial history and actual captures](paper/logs/night18/),
  updated [manuscript and arXiv build](paper/), and bilingual deployment guidance.
- **README figures:** the original weight grid, terminal style, GPU/SSD schematic and timing trace
  accompany new physical four-Mac endurance and weak-scaling curves, recorded multilingual
  generations and matched serving plots. The original single-Mac chat and performance figures
  remain available alongside the [historical protocols](docs/benchmark_history.md).

## v1.0.0

- **Offline batch generation** (`deepinfer-mac batch`, `deepinfer_mac/batch_job.py`): continuous batching on one
  Mac from a JSONL file.
  - Each prompt is prefilled once, in sweeps of up to `--prefill-tokens`. Its samples share that state and are
    swapped into rows as rows free up (`RaggedBatchState.replace_slot`).
  - When nothing is left to start, finished rows are dropped (`RaggedBatchState.select_rows`).
  - Answers are appended as they finish, and rerunning resumes. The available KV memory determines the maximum row count before allocation.
  - Greedy outputs equal each prompt decoded alone (`tests/test_batch_job.py`).
  - Each step logs the expert bytes it read. On a 24 GB M4 Air, 1,024 samples × 32 tokens of one prompt took
    1,110 s (29.5 tok/s end to end); per-step reads grew from 3 GB to 96 GB as the samples diverged
    (`paper/logs/batch_cli_1024x32_m4.log`).
- **Sampling head to head** (`experiments/e5_baselines.sh h2hs`): ours against every engine in `e5_engines.json`
  on `H2HS_PROMPTS` prompts × `H2HS_SAMPLES` samples. Our side runs through the harness's new `ours_batch`
  backend (`deepinfer-mac batch`), which `h2h` now uses for its batched arms too. `analysis/baselines.py` reports
  `head_to_head_sampling`.
- **Multi-Mac batched decoding** (`deepinfer_mac/batch.py`, `deepinfer_mac/pipeline.py`, `deepinfer_mac/store.py`,
  `deepinfer_mac/scaling.py`, `scripts/batch_pipe.py`):
  - `N` lockstep waves of `B` rows circulate through a layer pipeline across `N` Thunderbolt-bridged Macs. Window
    KV lives in FP8 rings (2.79 MB per sequence), keeping per-node window KV memory constant as `N` grows.
  - Ragged variable-length prefill and decode with in-flight EOS replacement.
  - Active-layer cache reservation (`ExpertStore.reserve` / `reserve_add`): 2.65 -> 0.99 reads per use.
  - Loop-cut anchor slabs (`ExpertStore.anchor_cap` / `update_anchors`) keep cross-wave hits when the slab holds
    less than one sweep of the layers.
  - Single-pass multi-request prefill (`prefill_equal_prompts`): 64-prompt prefill on four Macs 1,077 s -> 81.0 s.
    Deferred post-prefill state expansion: peak memory at `B=2560` 20.4 -> 17.2 GiB.
  - Thermal- and SSD-aware stage partitioning by dynamic programming (`plan_thermal_io_stages`, `STAGES=auto`) and
    expert-affinity wave packing (`group_waves_by_affinity`, `PIPE_AFFINITY=1`).
  - On four 24 GB MacBook Airs (3x M4, 1x M3): 103.6 tok/s averaged over a 100-step, 1,024,000-token run with 64
    prompts × 160 samples; 180.6 tok/s over 16 steps with 10,240 rows sampling one prompt. Whole-board energy falls from 11.22 J/token (one Mac, batch 1) to
    0.52–0.61 J/token.
- **Long-context prefill indexer** (`deepinfer_mac/model/flash_indexer_mlx.py`): causal key tiles sized to the
  system-level cache, a two-pass 16-bit radix Top-K, two-level candidate blocks scored with `simdgroup_bfloat8x8`,
  YOCO Layer-20 replay-boundary hoisting, and DoSA-style certified screening ported to Metal (Lemma 2 of the
  report covers the final BF16 rounding under flush-to-zero). Top-K identical to exhaustive indexing in every
  benchmark. End-to-end cold prefill on a 24 GB M4 Air: 568.9 -> 528.1 s at 32K, 2613 -> 2471 s at 128K, same
  greedy output.
- **Qwen3 engine** (`scripts/qwen_slab_engine.py`, `scripts/convert_qwen_slabs.py`): Qwen3-30B-A3B and Qwen3-14B
  on the slab store and the multi-Mac pipeline.
- **Cache-policy baselines**: `DEEPINFER_CACHE_POLICY=lfu` (decayed use rate) and `=partition` (equal per-layer
  share of a slab, LRU within it). `DEEPINFER_LAYOUT_OVERRIDE` converts chosen layers at other expert bit widths.
- **Measurement suite** (`experiments/`): E0–E9 launchers for a cluster of Macs, a trace-calibrated working-set
  model of out-of-core MoE throughput (`experiments/THEORY.md`, `experiments/model/working_set.py`), analysis
  scripts, and a head-to-head harness against other engines (ds4). `scripts/batch_pipe.py` gains real-prompt
  workloads (`PROMPT_FILE`), greedy decoding (`PIPE_TEMP=0`), token dumps and routing traces; new
  `scripts/batch_single.py` and `scripts/routing_trace.py`.
- **Progress figure** (README and paper Figure 5): decode throughput as each optimization is added, in
  matched blocks (M4 0.77 -> 1.11 tok/s, M3 1.05 -> 1.42 tok/s), beside the numbers reported at each
  milestone with their sources (`paper/figures/make_progress.py`, `docs/assets/progress.svg`).
- **Expert replacement follows the layer cycle (`DEEPINFER_CACHE_POLICY=cycle`, default).** Decode
  visits the layers in a fixed order, so LRU evicts the layer that is about to run and collapses
  below one sweep of capacity. The store now replaces the evictable expert with the latest expected
  next use (layers until its layer comes round, plus full sweeps weighted by its decayed use rate).
  Matched decode on an M3 Air with speculation on: 1.33 -> 1.41 tok/s at 4.5 GiB (10% fewer expert
  bytes, faster in 8 of 9 blocks); 0.94 -> 1.28 tok/s at 3.0 GiB (LRU hit rate 6% -> 41%; 9 of 9).
  Outputs identical. `DEEPINFER_CACHE_POLICY=lru` restores LRU.
- **Routing trace and policy replay** in the style of MiniMax's MFlashKV planner study
  (`scripts/expert_trace.py`, `scripts/expert_policies.py`): per-step reuse, per-layer partitions,
  prefill warm-up (no gain on experts), router lookahead recall (73/66/60% at distance 1/2/3) and
  Belady's bound. Supersedes `scripts/trace_policies.py`, which compared LRU only with frequency
  policies.
- **Paper benchmark options**: `--configs`, `--schedule`, `--environment`; matched configs can name
  a replacement rule.
- **Idle-window speculation (on by default, `--spec-k 3`).** After each layer's demand reads land,
  read the next layer's 3 most likely experts (its own router on this layer's input) while the GPU
  computes, and insert them at the cold end of the LRU. Greedy outputs identical. The old
  `--lookahead` queued its guesses ahead of demand reads and evicted used experts.
- **Indexer about 2x faster per prefill block (1.8–3.5x), same scores.** The indexer's queries and keys are fp4 values
  with power-of-two scales, so a bf16 matmul (fp32 accumulation, one rounding) equals the reference's
  fp32 einsum + cast; the ReLU / head-weight / head-sum chain is one Metal pass instead of three over
  the [rows, heads, keys] tensor (5-6x). Checked on 1,078M real scores at 16-32K: zero differences
  (paper/logs/bench_kernels.log).
- **Deterministic Top-K** (#10): higher score first, earlier position on ties, in both indexer levels;
  Selection excludes NaN scores.
- **DoSA study** (#8): exact screening in the style of DoSA (arXiv 2610.13990) measured on real
  V4.1 indexer activations (`scripts/capture_indexer.py`, `scripts/dosa_study.py`). At 16-32K keys a
  sound certificate still costs 74-89% of plain scoring at best (Top-K 512 needs ~20 of 32 heads exact before
  anything can be rejected; the layers after 20 are already restricted to 2048 candidate blocks),
  so it was disabled in this version. Later revisions use the adaptive exact dispatcher described above.

## v0.1.1

Alignment with DeepInfer and deepseek-recipe, and fixes found by reviewing them and peer projects.

- **JSON mode** on the server: `json_object` (no schema) now compiles; in thinking mode the grammar
  starts after `</think>` (DeepInfer's `trigger_token_ids`), so reasoning is no longer forced into JSON.
- **Thinking-mode multi-turn chat** reuses the conversation: a snapshot one token before each prompt's
  end (as DeepInfer stores its cache) survives the API template dropping earlier reasoning. Restoring it
  is bit-exact.
- **Images on the server** go through deepseek-recipe's resolver (the API's preprocessing); image URLs
  may only reach public addresses, and the engine receives image bytes.
- **Sampling** as DeepInfer: top-p before top-k, logprobs of the processed distribution,
  `logprobs`/`top_logprobs` in the server; generation excludes BOS, pad and image specials.
- **DSpark**: drafts ranked by the running product of confidences; a measured throughput chooser falls
  back to plain decoding when speculation loses (here: 1.14 vs. 0.35 tok/s before).
- Bounded replay: replayed decoder queries see the window only from the replay start, as in DeepInfer.
- Measured and rejected on this machine: OS page cache as a second-level expert cache, split reads,
  larger prefill chunks (all documented in the README).
- Prefill expert compute as one quantized matmul per expert (1.67x).


## v0.1.0

First public release: DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) on a single
Apple Silicon Mac, developed and validated on a MacBook Air M4 with 24 GB.

**Model**
- MLX port of the official reference implementation: window + compressed sparse attention with the
  two-level indexer and cross-layer KV sharing, Engram, Hyper-Connections, 384-expert MoE, DSpark
  draft stages, and the training-time fp8/fp4 activation and cache rounding.
- Prefill and decode share one path that runs any chunk at any position (chunked prefill, prefix
  reuse, bounded replay, speculative verification). Indexer scoring is query-blocked, so long
  prompts stay within memory.

**Runtime**
- SSD expert streaming: page-aligned records, `preadv` with `F_NOCACHE` straight into preallocated
  MLX slabs (zero copy), one `gather_qmm` per projection, LRU over slots; resident experts compute
  while misses load. The cache sizes itself from free memory.
- SWA bounded replay (140-token suffix, DeepInfer's default), prefix reuse across chat turns.
- DSpark speculative decoding with confidence-scheduled verification (opt-in).
- Structured outputs (regex / JSON schema / EBNF via xgrammar).
- Image input: MLX ViT + aligner with the official preprocessing, VL routing bias, image tokens
  excluded from Engram; in the Python API, the chat CLI (`/img`) and the server.
- OpenAI Chat Completions / Responses / Anthropic Messages server on deepseek-recipe.
- Opt-in byte savers for SSD-bound machines: `--skip-miss`, `--prefill-topk`, `--lookahead`.

**Conversion**
- Streams the 510 GB release from the Hub without storing it: range reads, GPU requantization,
  resumable per task. ModelScope (byte-identical shards) first, reached directly even behind a TUN
  proxy; Hugging Face as fallback. Stalled transfers resume from the last byte.
- Weights: dense mxfp8 (bit-exact); experts 3-bit in 25 layers (0-3, 8, 14, 20-38), 4-bit in layer 39,
  2/3-bit elsewhere, affine with a clipping search; Engram 4-bit g32. ~340 GB in total.

**Measured on a MacBook Air M4, 24 GB**
- Decode 1.25 tok/s; first token 10 s (short prompt) / ~49 s (1K) / ~8 min (16K).
- Prefill expert compute as one quantized matmul per expert (1.67x over per-pair gather);
  long-prompt prefill is now bound by the GPU's dense throughput (MXFP8 projections take
  ~23% longer than a bf16 GEMM of the same shape).

**Validation**
- Parity against the official PyTorch reference on random configurations covering every mechanism,
  and on the real converted layers (every layer ≥ 0.99997 cosine with activation rounding disabled).
- DSpark drafts identical to the reference; greedy speculative decoding equals greedy decoding.
- Against continuations sampled from the official API: 96.7% top-1 agreement over 17 cases; the
  long-context retrieval answer is correct at every boundary from 127 to 16,385 tokens.
- Vision tower identical to the reference in fp32; converted Engram rows within 0.64% of the originals.
