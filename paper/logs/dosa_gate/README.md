# When does certified DoSA screening pay?

This study calibrates the dispatcher. The later [real 524,288-token prefix and append](../night18/#real-half-million-token-deepseek-prefix) and [actual capture bundle](../night18/captures/) extend the tests to measured key histories, rather than synthesized histories.

On the M4 Air, a selective screen helped highly correlated queries.
Forcing it on every long query was slower than the tiled dense kernel.
We estimate **which exact path to run**; exact screening determines key admission.

For a sample of queries, flatten each query after scaling its heads by
their positive weights and normalize to unit vectors u. Compute mean
pairwise cosine as (||sum u||² − n)/(n(n−1)) for nonzero rows. This
takes linear work in the sample size. Low overlap predicts weak reuse
of the hot keys selected by anchor queries. For large scans the current
policy uses thresholds 0.60 below 524,288 keys and 0.50 above or at
that size. These are empirical dispatch thresholds. A second check
counts survivors on 4,096 keys. If more than one eighth of rows exceed
the proportional budget we run dense. Otherwise the complete screen
still runs and overflow rows are recomputed exactly. The pilot selects a scorer; the finite-precision certificate controls pruning. The host reads two small vectors together
for recovery and launch sizing.

## Isolating screening

[Controlled test](held.json): synthetic 256-query slabs, 262,144 keys,
32 heads, shared random weights, seed 73. Queries combine a common
Gaussian component and independent noise before quantization. One
warmup then two timed runs, opposite order. Each run checks all 512
selected positions per query against tiled dense scoring. The ratio
is summed dense time divided by summed adaptive time.

| Input correlation | Ratio | Path |
|---:|---:|---|
| 0 | 1.005x | dense |
| 0.50 | 0.993x | dense |
| 0.70 | 1.067x | screen, three overflow rows recovered |
| 0.85 | 1.244x | screen |
| 0.95 | 1.331x | screen |

## Trace-based eight-layer replay

The [compact trace](../real_indexer_subspace_compact.npz) supplies
64 captured query and weight rows per layer, repeated twice before
position encoding, plus sink keys, means and Cholesky factors. Keys
are synthesized separately for layers 2, 8, 14 and 20; the last four
layers share layer 20's keys. This is a **128-query indexer component replay**. The two timing repeats use the same inputs and informed policy tuning.

| Context | Adaptive total ms | Screening off, same tiling and candidate gathering, ms | Exhaustive ms in adaptive process |
|---:|---:|---:|---:|
| 524,288 | 634.7 / 649.6 | 643.8 / 650.5 | 3485.6 / 3528.9 |
| 1,048,576 | 1199.1 / 1209.6 | 1219.3 / 1217.8 | 7478.2 / 7435.1 |

Order: [adaptive](final1.json), [off](tiled3.json), [off](tiled4.json),
[adaptive](final2.json). Zero mismatched positions across all eight
layers in each comparison. At 512K no layer passed the screen gate;
the small timing difference is noise. At 1M, L08 and L14 screened.
L14 fell from 234.66 / 233.45 to 205.94 / 206.17 ms. L08 was roughly
flat. The incremental eight-layer gain was **1.2%**. The **6.19x**
ratio against exhaustive scoring includes tiling, radix selection and
candidate gathering. Nominal effective FLOPs in JSON count skipped
work in dense-equivalent units.

Earlier long-context replay code filled some unmeasured baselines
from other layers and assigned zero mismatches. The revised benchmark
executes all eight exhaustive comparisons. A 1M run also exposed a
multi-row selection failure at layer 20 (49,152 mismatched positions).
The shared reference now partitions such wide rows independently.
The same correction previously existed only in the extreme benchmark.

## Reproduce

Run from the repository root with the converted DeepSeek checkpoint.
For the tiled control set `DEEPINFER_DOSA_MIN_KEYS=99999999` on the
second command; leave the variable unset for the adaptive runs.

```bash
PYTHONPATH=. python experiments/dosa_crossover.py held.json
python scripts/bench_flash_indexer.py --contexts 524288,1048576 --chunk 128 \
  --capture paper/logs/real_indexer_subspace_compact.npz --out replay.json
```

### Pilot reuse vs 1991425

The midpoint pilot now counts set bits directly and reuses its 4,096
decisions per row in the full screen. Exact gathered refinement remains a
separate kernel: it needs the complete survivor counts and overflow flags.
On the 1M trace-derived replay above (128 rows), alternating old/new/new/old
after warming both paths gave L08 220/218/217/220 ms and L14
208/205/208/209 ms. Summed times: 857 vs 848 ms (1.011×); too close to
infer a robust gain. All selections matched tiled dense. A separate
[all-layer replay](pilot_reuse.json) matched exhaustive Top-K in every
layer, 7500.2 vs 1185.0 ms. This 6.33× includes candidate pruning, radix selection and the pilot change.

### Fusing ballot expansion and exact refinement under memory pressure

After screening, count set bits per 4,096 keys and prefix-sum the counts
per query. Each threadgroup expands one tile into local 16-bit offsets,
gathers those keys and writes the ordered ID and BF16 score together.
The group computes each survivor ID locally. The prefix sums also let
us allocate the output arrays at the peak non-overflow count rather than
the configured cap. Screening GEMM and final Top-K remain separate.

1M trace replay, 256 queries, M4 Air, same input generation as above.
Forced kernel comparison against a3b1c04, warmup then A/B/B/A, milliseconds.
All selections matched tiled dense. Sizes measure the ID and score arrays. The fused path also uses a 128 KiB tile-end array.

| Layer | Fixed / fused / fused / fixed | Fixed scratch | Fused scratch |
|---|---|---:|---:|
| L08 | 359 / 370 / 374 / 362 | 107.63 MiB | 105.09 MiB |
| L14 | 356 / 363 / 364 / 353 | 107.63 MiB | 76.63 MiB |

The fixed groups balance work better. Fusion cost 2.5–3.2% on these
slabs, so only use it if active MLX allocations plus the fixed scratch
would exceed Metal's recommended working set. We tested dispatch with
a simulated memory limit to evaluate scorer selection.

### Re-entry and sharded Top-K

A dense decision now drops only that slab's carried votes. Every subsequent
large slab rechecks coherence, even after a successful screen. In the
48-query regression with 131,072 keys and three 16-row slabs, low/high/low
coherence switched dense → certified → dense with identical indices to
tiled dense throughout. This checks path selection and exactness.

`distributed_index_topk` in `deepinfer_mac/model/flash_indexer_mlx.py` is
an explicit collective for independent 32×128 index layers. Each participant
holds identical projected queries and one disjoint contiguous key shard.
Local selection uses the same adaptive indexer. A winner must appear in
its shard's Top-K, because K better local keys would also beat it globally.
Rescore the winners and merge in ascending shard-offset order to preserve
lower-position tie breaks. This collective distributes index scoring; attention values and the layer placement stay unchanged.

The four-rank TCP loopback test uses six queries, 8,195 keys, K=64,
out-of-order shards, empty and partial visibility, and cross-shard ties.
Every rank matched the unsharded indices. Each rank sent 4,608 bytes of
tensor payload (3 peers × 6 queries × 64 × 4 bytes), excluding headers.
Local IDs use 16 bits for shards with at most 65,535 keys, with zero
reserved for padding. The receiver adds the shard offset before merging.
Larger shards use 32-bit IDs. The previous global-ID format required 6,912
bytes for this case.
All-gathering all local BF16 scores instead would send at least 73,728
bytes per rank. This is a tensor-payload calculation.

<a id="replicated-deepseek-generation-with-key-sharded-index-scoring"></a>

### Replicated DeepSeek generation with hybrid index scoring

On a trusted private network, run the following on both hosts with the
same model, raw prompt and generation settings. Set rank to 0 on the
first machine and 1 on the second. The ordered host list is identical
on both machines; each listener uses the base port plus its rank.

```sh
python -m deepinfer_mac.distributed_index --model ~/models/dsv41-mac \
    --hosts mac0.local,mac1.local --rank 0 --port 5600 --max-tokens 32 \
    'Explain why a rainbow forms.'
```

For Python, pass a `deepinfer_mac.batch.Mesh(rank, hosts, port)` as
`LLM(..., index_mesh=mesh, speculative=False)` on each rank. All ranks
call `generate` with identical inputs in order. Rank 0 samples and
broadcasts the next token. The reported index payload measures array bytes. Independent 32×128 index layers split
wide prefills into contiguous query ranges, balanced by the number of
visible query–key pairs. Every assigned query scores its full key
history, so only the final global IDs cross the wire. With fewer than
eight queries per rank, including single-token decode, ranks keep the
key-sharded selection and merge. Set `--index-axis key` on all ranks
to measure the key-only policy.

In [physical Mac replays](../night18/deepseek-query-axis.jsonl), query
sharding replaced key sharding on the wide prefill steps. At 4K on two
Macs, total index payload fell from 50.52 to 12.78 MB and mean first
token from 83.37 to 73.21 s. At 8K on three Macs, it fell from 302.40
to 50.77 MB and 135.28 to 125.00 s. All output IDs agreed on every
rank. This change reduces prefill traffic; it leaves narrow decode's
key-sharded algorithm unchanged.

Prefixes where all keys fit in Top-K,
prefixes with fewer keys than ranks and candidate-producing/consuming
layers stay local. By default all KV storage is replicated. Each rank needs
the same checkpoint. Two and four local TCP processes generating from a tiny
converted model matched single-process greedy IDs in
`tests/test_distributed_index.py`.

For long contexts, add `--shard-kv` on every rank (Python: `shard_kv=True`).
Ranks stripe compressed values in 16-row pages. Every chunk uses
its newly computed values locally, and requests only selected older rows
from their owners. The worker restores Top-K order and reuses the result
across layers sharing a single block. Add `--packed-kv` to every rank to
store and send the original FP4 codes and scales rather than BF16.
`kv_payload_bytes` counts outbound
slot IDs and values separately from index scoring. When all ranks share the global Top-K,
owners push selected rows in one exchange. Candidate-dependent selections
still use two exchanges (request then reply). Long single-token index
scans with at least 4,096 keys per rank piggyback measured key rates on
the existing winner exchange. Each rank updates its scoring boundaries
with 25% weight on the latest rate shares. KV page ownership stays fixed. Weights, index
keys and sliding windows remain replicated.

In the four-rank loopback test with 8,192 rows of width 128, each value
buffer holds 2,048 rows (512 KiB instead of 2 MiB). For four distinct
selections spanning all owners plus a duplicate and padding, each rank
sends 12 bytes of requests and 768 bytes of responses.

### Low-memory dense scoring

The dense fallback can reduce heads inside the Metal group instead of
retaining the GEMM's row-by-head score tiles. It uses this path when
the estimated temporary plus active MLX allocations would exceed the
recommended working set. [M3 capture replay](../night18/deepseek-low-memory-index.jsonl):
on 256 real queries with 65,664 compressed keys (a 131K input), the
same indices take 75.23 ms instead of 67.91 ms, but peak Metal
allocation falls from 1,163 to 53 MB. Repeating the captured keys four
times tests a larger, trace-derived input: 4,482 becomes 221 MB and
250.76 becomes 299.11 ms, with no mismatched positions in either case.
Use ordinary tiled scoring when that working set fits.
