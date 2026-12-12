# Changelog

## Unreleased

- **Multi-laptop wave-circulating layer pipeline v4, loop-cut anchor-streaming slabs, and coupled passive-thermal / I/O load balancing**
  (`deepinfer_mac/batch.py`, `deepinfer_mac/pipeline.py`, `deepinfer_mac/store.py`, `deepinfer_mac/scaling.py`, paper Section 7):
  - Circulating `N` lockstep waves of `B=2048–3840` rows (up to 13,312 sustained and 15,360 burst concurrent
    sequences) across `N` Thunderbolt-bridged 24 GB MacBook Airs keeps per-node window-KV memory invariant to
    `N` (lossless FP8 window-KV rings, 2.79 MB/sequence) and reduces inter-machine traffic 35–45x vs. expert parallelism.
  - Five lossless runtime mechanisms for multi-prompt SSD streaming and 24 GB unified-memory capacity:
    active-layer cache reservation (`ExpertStore.reserve` / `reserve_add`, 2.65 -> 0.99 reads/use),
    **loop-cut anchor-streaming slabs** (`ExpertStore.anchor_cap` / `update_anchors`, Proposition 1: preventing
    0% cross-wave cyclic hit collapse while protecting a `5 * request_limit` streaming ring, paired with hit-first
    group overlap and double-buffered `mx.async_eval`, cutting 4-Mac NVMe reads by an additional -15.3 GB/wave /
    -9.8% on top of affinity packing), **single-pass multi-request prefill** (`prefill_equal_prompts`, cutting
    64-prompt 4-Mac prefill 13.3x from 1,077 s to 81.0 s) + **deferred post-prefill state expansion** (dropping
    unowned dense weights and replanning per-layout slabs before allocating decode rings, saving 3.2 GiB peak
    memory at `B=2560`: 20.4 -> 17.2 GiB), 360° cross-layer/cross-wave NVMe read-ahead, and **active-key
    sparse-window compaction** + hoisted `wo_b` (1.26x faster batched attention) with 1D-sorted `gather_qmm`.
  - Coupled passive-thermal DVFS ($P \propto f^{1.88}$) and NVMe overlap model solved globally in
    $O(N L^2)$ by bottleneck dynamic programming (`plan_thermal_io_stages`, Proposition 2; `STAGES=auto`, 3.8%
    calibration MAPE on 2–3 Macs and 8.7% zero-refit MAPE across 15 v3 2–4 Mac runs), plus zero-lookahead
    expert-affinity wave packing (`group_waves_by_affinity`, `PIPE_AFFINITY=1`, -17.3% SSD traffic on recorded
    traces; -23.6% compound 4-Mac NVMe traffic vs. conventional LRU+FIFO).
  - Measured across 30 runs on up to four 24 GB MacBook Airs (3x M4 + 1x M3) over a 3-hop Thunderbolt Bridge
    with 27,461 5-second node telemetry records and 18,046 active DVFS burst samples: **165.7 tok/s (130.5x
    single-stream, 160.5 tok/s steady-state; 192.4 tok/s 3-step cold burst)** on shared-prompt batches (**+37.8%**
    over 4-Mac expert parallelism at 120.2 tok/s) and **130.7 tok/s sustained (102.9x, 124.2 tok/s steady-state;
    174.7 tok/s / 137.6x 4-step burst at 15,360 sequences)** across 64 distinct prompts — beating an Exo-style
    1-wave ring (33.1 tok/s) by **3.95x sustained / 5.28x burst**, a FlexGen 4-stage weight-major sweep (48.9 tok/s,
    75.0% barrier idle bubble) by **2.67x sustained / 3.57x burst**, and conventional LRU+FIFO MoE offloading
    (88.8 tok/s, 81.5 tok/s steady, 183.3 GB/wave) by **+52.3% steady-state**.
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
  computes, and insert them at the cold end of the LRU. Decode +11–27% at every cache size from
  2.5 to 6.5 GB (up to 1.35 tok/s, interleaved measurements); greedy outputs identical. An ablation
  shows waiting for the demand reads gives most of the gain. The old `--lookahead` was 6% slower
  because its guesses queued ahead of demand reads and evicted used experts.
- **Indexer about 2x faster per prefill block (1.8–3.5x), same scores.** The indexer's queries and keys are fp4 values
  with power-of-two scales, so a bf16 matmul (fp32 accumulation, one rounding) equals the reference's
  fp32 einsum + cast; the ReLU / head-weight / head-sum chain is one Metal pass instead of three over
  the [rows, heads, keys] tensor (5-6x). Checked on 1,078M real scores at 16-32K: zero differences
  (paper/logs/bench_kernels.log).
- **Deterministic Top-K** (#10): higher score first, earlier position on ties, in both indexer levels;
  NaN scores are never selected.
- **DoSA study** (#8): exact screening in the style of DoSA (arXiv 2610.13990) measured on real
  V4.1 indexer activations (`scripts/capture_indexer.py`, `scripts/dosa_study.py`). At 16-32K keys a
  sound certificate still costs 74-89% of plain scoring at best (Top-K 512 needs ~20 of 32 heads exact before
  anything can be rejected; the layers after 20 are already restricted to 2048 candidate blocks),
  so it is not enabled. Worth revisiting at >=128K keys.

## v0.1.1

Alignment with DeepInfer and deepseek-recipe, and fixes found by reviewing them and peer projects.

- **JSON mode** on the server: `json_object` (no schema) now compiles; in thinking mode the grammar
  starts after `</think>` (DeepInfer's `trigger_token_ids`), so reasoning is no longer forced into JSON.
- **Thinking-mode multi-turn chat** reuses the conversation: a snapshot one token before each prompt's
  end (as DeepInfer stores its cache) survives the API template dropping earlier reasoning. Restoring it
  is bit-exact.
- **Images on the server** go through deepseek-recipe's resolver (the API's preprocessing); image URLs
  may only reach public addresses, and the engine receives bytes, never paths.
- **Sampling** as DeepInfer: top-p before top-k, logprobs of the processed distribution,
  `logprobs`/`top_logprobs` in the server; BOS, pad and image specials are never generated.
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
