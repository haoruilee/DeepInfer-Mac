# Architecture

DeepSeek-V4.1-Flash has 748.5B text weights; a MacBook Air has 24 GB of memory. DeepInfer-Mac makes
that fit by keeping only what every token needs in memory and streaming the rest from the SSD.

```mermaid
flowchart LR
    subgraph RAM["Unified memory (24 GB)"]
        D["Dense weights · 7.7 GB<br/>attention, shared experts, routers,<br/>mHC, Engram projections (mxfp8)"]
        H["Output head · 0.7 GB"]
        S["Expert slabs · auto-sized<br/>expected-next-use replacement, per layout"]
        KV["KV caches · ~1 KB / token<br/>window ring + compressed + index keys"]
    end
    subgraph SSD["Internal SSD (~345 GB)"]
        E["Routed experts<br/>40 × 384 records"]
        G["Engram tables<br/>2 × 384M rows"]
        EM["Embedding (mmap)"]
    end
    E -- "preadv · F_NOCACHE<br/>zero-copy into slots" --> S
    G -- "24 rows / layer / token" --> D
    EM --> D
```

## One decode step

```mermaid
sequenceDiagram
    participant H as Host (Python)
    participant G as GPU (MLX)
    participant IO as IO threads
    loop 40 layers
        H->>G: mHC mix · attention (window + compressed sparse) · router
        G-->>H: routed expert ids (the one sync per layer)
        H->>IO: preadv the misses into free slab slots
        H->>G: gather_qmm over the resident experts (async)
        IO-->>H: misses landed
        H->>G: gather_qmm over the misses · shared expert · mHC post
    end
    H->>G: head → logits → sample
```

## Where the model's structure helps

* **Cross-layer KV (the "encoder/decoder" split).** Layers 2, 8, 14 and 20 own compressors and
  index keys; every other layer reads the most recent owner's cache, and layer 20 serves layers
  21–39. The decoder half therefore sees the prompt only through layer 20's compressed KV plus its
  own 128-token window — which is what lets **SWA bounded replay** run the decoder on just the last
  140 prompt tokens.
* **Engram is a lookup, not a matmul.** Its 196B parameters are addressed by n-gram hashes of the
  tokens, so each position needs 48 rows of 160 bytes — a few random SSD reads.
* **6 of 384 experts per token** is what makes streaming viable: ~2 GB of expert reads per token,
  minus cache hits.

## Correctness strategy

1. Port `inference/model.py` op for op; keep every quantization point (fp8 activations before fp8
   GEMMs, fp4 index/compressed-KV caches, bf16 index scores).
2. Run the official PyTorch code as the oracle, with CPU emulations of its TileLang kernels, on
   small random configurations (`tests/test_parity.py`) and on the real converted layers
   (`scripts/real_check.py`).
3. Score the full model against continuations sampled from the official API
   (`scripts/score_api.py`).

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
integer rounding never increases the total beyond `--cache-gb`. A budget below the minimum is
rejected before allocation. The cap covers expert slabs, not dense weights, KV, process RSS,
or allocator overhead. `ExpertStore.used` reports reserved record bytes; `array_bytes` reports
the array payloads.

For a slab of `C` slots the request limit is `B = max(D, min(16, floor(C/4)))`. Prefill batches
shrink to this limit. At most `2B` slots belong to the previous two lazy-compute pin sets. Optional
reads may occupy at most `C - 3B` unfinished, unleased slots, and each admission must leave `B`
free or immediately evictable slots. These rules reserve capacity even at cold start, before the
pin sets fill. They guarantee slot availability for a demand request of at most `B` experts under
the single-compute-thread protocol; they do not bound SSD latency or preempt an in-flight read.

A demand lease starts reads and pins existing hits under the same lock. Decode holds the lease
across both its resident and missing expert groups. `get_slots` transfers protection to the lazy
pin sets before releasing its nested lease. Failed reads release their leases and can be retried;
a failed split read is not evictable until every writer has stopped.

These are new mechanisms in this implementation. Demand-first prefetching and low-priority
insertion have prior work; we do not claim either as a new algorithm. The contribution here is
the joint byte and slot invariants for mixed precision slabs, adaptive batches, and direct writes
into lazy MLX buffers. Performance benefits require matched measurements.

Reproduce the allocation audit without loading a model:

```bash
python scripts/cache_budget_study.py --layout ~/models/dsv41-mac/layout.json --out audit.json
```

The production manifest gives 2.493 GiB reserved for a 2.5 GiB request, versus 4.458 GiB under
the former per-layout minimum of 96 slots. This is an allocation calculation, not an RSS or
throughput measurement. The saved audit is `paper/logs/cache_budget_audit.json`.

`scripts/spec_ablation.py` now restores the same prompt snapshot, clears slab residency, replays
an identical serial warmup, and feeds identical continuation tokens for every schedule. It checks
cache fingerprints and output tokens and saves actual byte counts and a source hash. The old
logs advanced one shared generation across configurations, so they cannot establish a speedup
at equal token work or at the formerly reported cache sizes.
