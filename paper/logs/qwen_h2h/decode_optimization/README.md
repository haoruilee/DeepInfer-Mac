# Decode and expert traffic on a 24 GiB M4 Air

Earlier implementation comparison. [Night 18](../../night18/) contains completed same-checkpoint MLX-LM controls and the latest resident and streamed decode results.

Baseline A is 063950c. B uses the new engine. All comparisons here
are against DeepInfer itself. A fresh MLX-LM trial was stopped after
more than 75 seconds without a first output under swap pressure.

## Qwen3-30B-A3B 4-bit

Run each revision in a separate process with the same converted slab:

```sh
PYTHONPATH=. python experiments/qwen_head_to_head.py slab-resident "$SLAB" run.json --cache-gb 16 --decode-tokens 128
PYTHONPATH=. python experiments/qwen_decode_profile.py "$SLAB"
PYTHONPATH=. python experiments/qwen_head_to_head.py slab "$SLAB" small.json --cache-gb 0.5
```

Resident: one pair (before.json, after.json), two warmup tokens,
three 128-token completions. All 384 measured IDs matched. Dividing
381 by summed time after the first tokens gives 48.42 vs 48.58 tok/s.
The difference is too small to establish a speedup. In profile.json,
the same eight decode IDs were checked with and without stage fences.
The synchronized phase times include a host wait at each boundary and characterize isolated phases. Pipelined latency and utilization use separate measurements.
For a native Metal capture use MTL_CAPTURE_ENABLED=1 and --trace FILE.gputrace.

Streaming: stream.json uses the same inputs as before.json, with output
lengths 2/8/8/8. Each entry gives request seconds, token IDs, cumulative
ExpertStore bytes and cumulative demand wait seconds. Subtract the first
entry for counters; exclude it from timings. Order A, early_only, B, B, A.
Issuing recurrent experts earlier alone left traffic unchanged. Filtering
single-use predictions as well reduced mean requested bytes from 47.27 to
42.94 GB and mean wait from 12.49 to 11.67 s. Three-request elapsed time
fell from 16.52 to 15.90 s. All IDs matched. The counters measure requested expert bytes. At 4 GiB the early-only trial saw the same
29.70 GB total as A and took 13.49 vs 13.30 s including warmup. The
two-step predictor now runs only when one sweep can exceed the slab.

## Long-context index path

Run B's experiments/dosa_decode.py against each revision using PYTHONPATH.
index.jsonl contains four fresh processes in ABBA order, each reporting
131072 then 524288 synthetic FP4 keys, one query, Top-512, one untimed
warmup and eight timed calls. One local rank exercises scoring, selection,
packing and merge without network transfer. All IDs matched. Per-process
median milliseconds:

| Keys | A | B | B | A |
|---:|---:|---:|---:|---:|
| 131072 | 10.54 | 2.70 | 2.60 | 6.93 |
| 524288 | 11.86 | 5.76 | 5.65 | 11.83 |

The single-query path uses full scoring and partitioned exact selection. The multi-query DoSA certificate batches coherence decisions across long slabs. Both are component timings.

## Expert parallelism

Two, three and four loopback processes exercise concurrent shared-expert
compute and TCP exchange. Four ranks with rows 2/2/2/3 passed the
whole-batch cosine threshold of 0.9999. For 1/2/1/2 the whole-batch cosine
was 0.999816, also reproduced without TCP by splitting the local run into
those same sizes. The partition-matched comparison passed 0.9999.
Singleton versus batched numerical differences remain unresolved.

## Follow-up against 8fa3733

The exact selector now scans descending 32-bin histogram stripes and
compacts strict winners and ties with a packed SIMD prefix sum.
The same ordered compaction handles the two certified DoSA streams.
A tile has at most 128 elements, leaving each count within its 16-bit field. Strict winners consume no tie budget. Each stream
can discard ties past the global budget before merging by global ID.

[index_followup.jsonl](index_followup.jsonl) uses the same local
experiments/dosa_decode.py protocol, in A / prefix-only / B / B /
prefix-only / A order. A is 8fa3733. Each pair of lines contains
131072 then 524288 keys. All 512 IDs matched in each comparison.

| Keys | A medians (ms) | B medians (ms) | Ratio of means |
|---:|---:|---:|---:|
| 131072 | 4.497 / 2.682 | 1.291 / 1.259 | 2.81x |
| 524288 | 5.780 / 5.778 | 2.965 / 2.984 | 1.94x |

[stream_followup.json](stream_followup.json) uses the same 512 MiB
streaming protocol above. A / B / B / A compares 8fa3733 with direct
router-order Q4 mixing and no speculative reads after only one observation.
Mean ExpertStore requests fell from 42.94 to 41.97 GB; three-request time
was 15.97 vs 15.85 s. The time ranges overlap. All output IDs matched.
C additionally issued demand reads before anchor updates; D disabled
lookahead altogether. B remained the fastest measured configuration. D requested
only 40.67 GB but spent more time waiting. We kept B.
