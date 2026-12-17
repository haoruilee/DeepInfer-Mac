# Decode and expert traffic on a 24 GiB M4 Air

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
The synchronized phase times include a host wait at every boundary;
they cannot be added to estimate pipelined latency or hardware utilization.
For a native Metal capture use MTL_CAPTURE_ENABLED=1 and --trace FILE.gputrace.

Streaming: stream.json uses the same inputs as before.json, with output
lengths 2/8/8/8. Each entry gives request seconds, token IDs, cumulative
ExpertStore bytes and cumulative demand wait seconds. Subtract the first
entry for counters; exclude it from timings. Order A, early_only, B, B, A.
Issuing recurrent experts earlier alone did not reduce traffic. Filtering
single-use predictions as well reduced mean requested bytes from 47.27 to
42.94 GB and mean wait from 12.49 to 11.67 s. Three-request elapsed time
fell from 16.52 to 15.90 s. All IDs matched. These are logical reads,
not physical SSD counters. At 4 GiB the early-only trial saw the same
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

The single-query path uses full scoring and partitioned exact selection,
not the multi-query DoSA certificate. The latter batches coherence
decisions across long slabs. Neither timing measures complete generation.

## Expert parallelism

Two, three and four loopback processes exercise concurrent shared-expert
compute and TCP exchange. Four ranks with rows 2/2/2/3 passed the
whole-batch cosine threshold of 0.9999. For 1/2/1/2 the whole-batch cosine
was 0.999816, also reproduced without TCP by splitting the local run into
those same sizes. The partition-matched comparison passed 0.9999.
Singleton versus batched numerical differences remain unresolved.
