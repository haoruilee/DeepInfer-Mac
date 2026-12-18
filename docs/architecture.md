# Architecture

DeepInfer-Mac has two model paths on the same unified-memory expert store. DeepSeek-V4.1-Flash
has 748.5B text weights in a 338 GiB converted checkpoint; only 7.6 GiB of weights need to stay
resident on a 24 GB MacBook Air. Qwen3-30B-A3B can instead keep every expert resident or use the
same SSD store with a much smaller slab. Use resident execution for interactive generation,
streamed waves for queued requests, and a physical layer pipeline for large offline workloads.
See the [execution overview](assets/architecture.svg) for the GPU/SSD dataflow, demand leases and physical cohorts.

```mermaid
flowchart LR
    subgraph RAM["Unified memory (24 GB)"]
        D["Dense weights · 6.9 GiB<br/>attention, shared experts, routers,<br/>mHC, Engram projections (mxfp8)"]
        H["Output head and globals · 0.7 GiB"]
        S["Expert slabs · auto-sized<br/>expected-next-use replacement, per layout"]
        KV["KV caches<br/>window rings + compressed + index keys"]
    end
    subgraph SSD["Internal SSD (338 GiB checkpoint)"]
        E["Routed experts<br/>40 × 384 records"]
        G["Engram tables<br/>2 × 384M rows"]
        EM["Embedding (mmap)"]
    end
    E -- "preadv · F_NOCACHE<br/>zero-copy into slots" --> S
    G -- "24 rows / layer / token" --> D
    EM --> D
```

## One DeepSeek streamed decode step

```mermaid
sequenceDiagram
    participant H as Host (Python)
    participant G as GPU (MLX)
    participant IO as IO threads
    loop 40 layers
        H->>G: mHC mix · attention (window + compressed sparse) · router
        G-->>H: routed expert ids (the one sync per layer)
        H->>IO: lease demand slots and preadv misses
        H->>G: gather_qmm over the resident experts (async)
        IO-->>H: misses landed
        H->>G: gather_qmm over the misses · shared expert · mHC post
        H->>IO: optional next use, only after reserving demand
    end
    H->>G: head → logits → sample
```

For wide prefill, demand leases permit one expert group to compute while the next required group
loads. The same 4,096-token prompt fell from 124.96 to 71.54 s to first token, with expert reads
reduced from 207.37 to 115.66 GB and the output IDs unchanged. The subsequent decode rate stays essentially unchanged. The mHC mix also avoids materializing a full FP32 pair tensor. See the
[matched prefill records](../paper/logs/night18/#deepseek-demand-first-double-buffered-prefill).

## Where the model's structure helps

* **Cross-layer KV (the "encoder/decoder" split).** Layers 2, 8, 14 and 20 own compressors and
  index keys; every other layer reads the most recent owner's cache, and layer 20 serves layers
  21–39. The decoder half therefore sees the prompt only through layer 20's compressed KV plus its
  own 128-token window — which is what lets **SWA bounded replay** run the decoder on just the last
  140 prompt tokens.
* **Engram uses hashed row lookup.** Its 196B parameters are addressed by n-gram hashes of the
  tokens, so each position needs 48 rows of 160 bytes — a few random SSD reads.
* **6 of 384 experts per token** is what makes streaming viable: ~2 GB of expert reads per token,
  minus cache hits.

## Qwen execution and shared KV

The model in `scripts/qwen_slab_engine.py` converts local MLX 4-bit weights without requantizing
them. With Qwen3-30B-A3B and a 16 GiB expert budget, routed experts remain in the GPU-visible slab.
Resident MoE sorts expert slots, fuses the weighted output reduction and tiles wide down projections.
Single-row Qwen decode packs aligned Q4 query, key and value weights into one projection;
wider GEMMs retain the original three views and reduction geometry. The single-row compiled
front fuses Q/K RMSNorm with RoPE, and the compiled post-attention block combines residual
addition and RMSNorm. The SIMD router reads logits directly and emits normalized Top-8 weights
and physical expert slots in one pass. Fixed-shape front, post and head graphs keep the active
attention interval independent of compilation.
When weights stream, wide BF16 expert pairs with FP32 weighted reduction amortize SSD reads across
many independent rows. Each row retains its own causal attention history.

The worker in `deepinfer_mac/qwen_server.py` combines SSD-backed prefill chunks and live decode tokens
in a single expert sweep. Their separate attention histories meet at the layer router, where each
shared expert can serve both kinds of work from one slab lease. The default contiguous arena keeps
surviving physical slots, fills vacancies and expands the time dimension as generation proceeds.
Native GQA reads consecutive live spans, so a departure can release a slot without rebuilding
every other request.
Resident compact waves default to four rows and can grow to 32; streamed compact waves default to 16
and can grow to 512. A compact request is one message of at most 256 UTF-8 bytes, with an output cap
of 128 tokens. The streamed 128-request study finished in 17.15 s rather than 99.01 s at width 16.
At width 512, first completion arrives later even though the whole burst finishes sooner.

`deepinfer_mac/qwen_pages.py` keeps up to 256 MiB of immutable 64-token prompt pages. For contiguous
resident serving, a completed prompt that fits this cache shares those pages and retains its final
tail and first greedy token. An exact repeat can enter decode at once, with its original prompt KV.
The live session also retains its first token, allowing direct replay of a repeated large document
when its full KV exceeds the shared-page budget.
The opt-in
`--paged-attention` path in `deepinfer_mac/paged_attention.py` borrows full contiguous prefix pages
and allocates only the private tails, on demand. It can release long private prefill layers after
using them. Up to eight short suffixes of one already-warm long document can prefill together.
The four-query, 25,776-token warm lookup took 3.05–3.22 s with page borrowing versus 12.94 s before it.
Paged attention remains off by default; changing reduction order can change tokens. The static-YaRN
41K BF16 prefix compression is a separate [experimental patch](../paper/logs/night18/#qwen-41k-context),
while the released cache supports the contiguous and shared-page paths.
With `--kv-bits 8`, the contiguous live arena packs each 32 BF16 channels into eight Q8 code
words plus a BF16 scale/bias word. A single SIMD dispatch packs K and V; the split-context
attention reads the packed physical slots and reuses each affine decode across four query heads
when the GQA geometry allows it. Prefill and the prompt page cache retain BF16. The
[real-weight serving follow-up](../paper/logs/dec18-five-optimizations/) measures the mixed sweeps,
rolling arena, Q8 decode tradeoff and compiled normalization path.

The SSD prompt-lookup path (`--spec --spec-k 48`) reuses an incremental two-token posting index
over the request's history. Each verification writes the tentative inputs into free positions of
the existing contiguous BF16 arena. Causal attention sees the original prefix plus those positions;
the streamed router then leases the union of required experts for the block. Only accepted inputs
advance the cursor. The bonus or correction token anchors the next proposal, and a fully verified
copy span expands the window. The [full-depth A/B](../paper/logs/dec18-five-optimizations/#5-prompt-lookup-verification-on-ssd)
measures 5.24× numeric-copy and 3.97× JSON-copy decode at a 512 MiB expert budget.
This opt-in serial path and the default multi-request waves share the same expert store.

For ordinary one-row SSD-backed Qwen3-30B-A3B decode, the adjacent-layer gate
predicts expert IDs on the current normalized activation. Rescaling by the
destination RMSNorm and adding half the preceding token's gate-logit
displacement improves the forecast. The adaptive score margin admits four to
eight reads behind exact demand and reserves likely next-layer hits. The true
router still selects eight experts at every layer. The store distinguishes
completed prefetch hits, later-demanded prefetched bytes, unused bytes and
physical read submissions; completed compute pins retire at the evaluated
target output. The service exposes cumulative counter values in
`/stats` under `expert_io`, and single-row forecast accuracy under
`route_forecast` (`matched / predicted`).

With `--draft-model PATH --spec-k 8` and a small same-vocabulary MLX-LM
draft, the SSD verifier instead shares the union of required experts across
tentative positions. It keeps the native one-row Qwen3 Q4 attention, routing,
and reduction order; shared gate/up/down tiles produce multiple positions per
lease. Its cost model calibrates proposal confidence and measured time per
expert sweep. Only accepted input positions update the cache's logical
cycle and anchor statistics. See the [full-depth ordinary generation
measurements](../paper/logs/dec18-ssd-decode/) for direct, neural and
memory-budget controls.

Static YaRN uses the shared inverse-frequency table with precise Metal sine and cosine reduction for
long positions, including ragged batches.

## Exact sparse indexing

DeepSeek's indexer tiles visible keys, uses exact radix Top-K selection, and reuses the Layer-20
candidate blocks. The certified DoSA path combines anchor-selected HOT keys with finite-precision
screening, exact survivor scoring and exact recovery of overflow rows. A coherence statistic and a
small survivor-count pilot choose between two exact scorers. Low
coherence selects tiled exhaustive scoring. The real 524,288-token model append agrees in all eight
index layers and final logits; the separate two-million-token benchmark replays index inputs only.
Actual captures and component harnesses are in the [frontier bundle](../paper/logs/night18/captures/).

## Distributed execution

Choose the topology by the work that can be shared:

| Topology | Execution | Entry point |
|---|---|---|
| Replicas | Independent requests on complete checkpoints, session-affine routing | `deepinfer-mac gateway` |
| Distributed index | Full replicas; query-sharded wide causal prefill or key-sharded narrow decode | `python -m deepinfer_mac.distributed_index --help` |
| Layer pipeline | Disjoint contiguous layer stages, circulating waves, shared expert reads within a cohort | `scripts/batch_pipe.py` |
| Experimental expert parallel | Expert partitions with a per-layer exchange | `scripts/batch_ep.py` |

All ranks in the distributed-index mode have the complete checkpoint. `--shard-kv --packed-kv`
partitions compressed values and transports original FP4 codes (9 rather than 32 bytes per 16 channels);
weights, index keys and window rings remain replicated. `DEEPINFER_PACK_INDEX_IDS=1` losslessly
delta-codes the sorted index IDs when the link is limiting. The physical two- and three-Mac query-axis
trials preserve greedy IDs and reduce index payload.

In the layer pipeline, `PIPE_SHARDED_PREFILL=1` distributes independent prompts and reserve prompts
before exchanging their stage KV. `PIPE_SCHEDULE=cohort PIPE_COHORT=2` processes two waves per expert
sweep with their own positions and replacement slots; this requires fixed layer cuts and a wave count
divisible by the cohort size. On four physical Macs, live replacements reach 10.74 rather than 8.95
tok/s over the last half, with 24 replacements and 1,280 identical output IDs. On Wi-Fi,
`PIPE_PACK_ACTIVATIONS=1` reduces lossless BF16 stage payload by 26.6% in the 512-row replay without a
material throughput gain. See the [physical trials](../paper/logs/night18/) for link and workload details.

## Correctness strategy

1. Port `inference/model.py` op for op; keep every quantization point (fp8 activations before fp8
   GEMMs, fp4 index/compressed-KV caches, bf16 index scores).
2. Run the official PyTorch code as the oracle, with CPU emulations of its TileLang kernels, on
   small random configurations (`tests/test_parity.py`) and on the real converted layers
   (`scripts/real_check.py`).
3. Score the full model against continuations sampled from the official API
   (`scripts/score_api.py`). The published API vectors predate the converted checkpoint revision.
4. Compare matched real forward passes, tokens and task answers, including independent Qwen
   MLX-LM and llama.cpp controls. Different batch shapes may change floating-point order;
   same-shape exact selection and fixed-work generation are reported separately.

## Replacement follows the layer cycle

Decode visits layers 0..39 once per token, so an expert of layer `l` can next be used only when `l`
comes round again: in `d = (l - current) mod 40` layers, and then with probability `p`, its decayed
use rate (half-life 4 sweeps, prior 6/384). `ExpertStore` replaces the evictable slot with the
largest expected next use `d + 40 (1 - p) / p`. LRU, the previous rule, evicts the entry touched
longest ago -- the layer about to run -- and collapses once capacity drops below one sweep's
experts: on an M3 Air at 3.0 GiB its decode hit rate falls to 6% (cycle: 41%, +36% tok/s); at
4.5 GiB cycle reads 10% fewer bytes (+6% tok/s). Unused speculative reads keep the prior, so they
are still replaced before any expert a request used. `DEEPINFER_CACHE_POLICY=lru` restores LRU.
`scripts/expert_trace.py` records routing and `scripts/expert_policies.py` replays it against
LRU, per-layer partitions, 2Q, decayed LFU, this rule and Belady's optimum (paper, Sec. 6).

## A global budget and reserved demand capacity

`cache_plan.plan_cache` plans all precision layouts together before allocating MLX arrays.
If a layout uses `c` bytes per aligned record and the largest decode request has `D` experts,
it first reserves `4D` slots. The remaining bytes are divided by layer count and record size;
integer rounding keeps the total within `--cache-gb`. A budget below the minimum is
rejected before allocation. The cap covers expert slabs. Dense weights, KV, process RSS and allocator overhead are accounted for separately. `ExpertStore.used` reports reserved record bytes; `array_bytes` reports
the array payloads.

For a slab of `C` slots the request limit is `B = max(D, min(16, floor(C/4)))`. Prefill batches
shrink to this limit. At most `2B` slots belong to the previous two lazy-compute pin sets. Optional
reads may occupy at most `C - 3B` unfinished, unleased slots, and each admission must leave `B`
free or immediately evictable slots. These rules reserve capacity even at cold start, before the
pin sets fill. They guarantee slot availability for a demand request of at most `B` experts under
the single-compute-thread protocol. SSD latency depends on device service time and in-flight reads.

A demand lease starts reads and pins existing hits under the same lock. Decode holds the lease
across both its resident and missing expert groups. `get_slots` transfers protection to the lazy
pin sets before releasing its nested lease. Failed reads release their leases and can be retried;
a failed split read retains its slot until all writers stop.

Following established demand-first prefetching and low-priority insertion, the implementation couples scheduling to heterogeneous slab capacity. The contribution here is
the joint byte and slot invariants for mixed precision slabs, adaptive batches, and direct writes
into lazy MLX buffers. Performance benefits require matched measurements.

Reproduce the allocation audit without loading a model:

```bash
python scripts/cache_budget_study.py --layout ~/models/dsv41-mac/layout.json --out audit.json
```

The production manifest gives 2.493 GiB reserved for a 2.5 GiB request, versus 4.458 GiB under
the former per-layout minimum of 96 slots. The calculation measures reserved expert records; RSS and throughput use model benchmarks. The saved audit is `paper/logs/cache_budget_audit.json`.

`scripts/spec_ablation.py` now restores the same prompt snapshot, clears slab residency, replays
an identical serial warmup, and feeds identical continuation tokens for every schedule. It checks
cache fingerprints and output tokens and saves actual byte counts and a source hash. The historical logs advanced one generation across configurations. The matched replay supplies the equal-work timing and actual cache-capacity measurements.
