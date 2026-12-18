# Overnight experiments, December 17–18

This study ran from 23:34 to 07:34 local time on one M3 and three
M4 MacBook Airs. The principal comparisons below use real checkpoints;
component replays and fixture tests are identified separately. The
[current manuscript](../../main.pdf) summarizes the matched results.

The named JSONL files below are the selected, labeled experiment records.
For the complete structured run history, including unsuccessful and
superseded candidates, see [all overnight records](overnight-run-records.jsonl.gz)
and the [run inventory](overnight-run-inventory.json). The archive
contains one JSON object per observation with its original run filename
and record; network endpoints are pseudonymized. The archive records structured observations; hourly host diagnostics are summarized separately. The
[hourly inspections](overnight-health.jsonl) record eight completed checks
after the initial check. Actual indexer and stage-activation arrays are
in the [losslessly stored capture bundle](captures/README.md).

Latest results to reproduce:

| Workload | Matched result | Scope |
|---|---|---|
| [32 resident continuations vs. MLX-LM](#a-32-row-resident-wave-with-smaller-down-projection-tiles) | 143.86 vs. 130.07 tok/s | Same Qwen checkpoint and M4 |
| [32 streaming HTTP requests vs. llama.cpp](#same-m4-qwen3-30b-check-against-llamacpp) | 30.05–30.20 vs. 46.67–50.21 s | 4,096 output tokens; different weight quantizations |
| [128 queued questions](#one-hundred-twenty-eight-compact-requests-share-a-streamed-wave) | 99.01 → 17.15 s | 512 MiB slab; current 16-row default vs. opt-in 128 |
| [512 queued continuations](#512-streamed-qwen-requests) | 406.03 → 231.02 s | 16,384 output tokens at widths 256 and 512 |
| [25,776-token cached document](#read-qwen-prefix-pages-in-place) | 12.94 → 3.05–3.22 s | Four warm questions; identical IDs |
| [41,904-token cached document](#qwen-41k-context) | 83.44 → 14.17 s | Eight warm questions, lossless BF16 experiment; identical IDs |
| [Four-Mac live replacements](#four-physical-macs-with-live-slot-replacements) | 8.95 → 10.74 tok/s | Last-half throughput; identical 1,280 IDs |
| [Real half-million-token prefix](#real-half-million-token-deepseek-prefix) | 524,288 tokens; 16.52 GiB peak Metal | Bounded old-token replay; exact append audit |

## Qwen3-30B-A3B: warm decode against MLX-LM

Both engines ran on the same 24 GiB M4 Air, from the same 4-bit Qwen
checkpoint (the slab conversion preserves its weights). Both used MLX
0.32.4; the competitor used MLX-LM 0.32.2. Each trial used a fresh
process and excluded model loading and one warmup from its decode rate.
A separate attempt on the development M4 was stopped under heavy swap
before first output. The paired measurements use the completed M4 trials.

[Single-stream ABBA](qwen30-resident-single.jsonl): three matched prompts
per trial, 128 fixed greedy output tokens. Rates use subsequent tokens
after the first result.

| Path | Decode tokens/s (two runs) | Mean warm first token |
|---|---:|---:|
| MLX-LM | 50.33 / 50.52 | 236 ms |
| DeepInfer resident (d83dfeb) | 53.18 / 53.10 | 215 ms |

The resident path led by 5.4% on pooled decode time. Only 110 of 384
measured output IDs agreed across engines, so the timing compares fixed token work; generated sequences differ.

[Eight-stream replay](qwen30-resident-batch8.jsonl): eight different
explanation prompts, 128 output tokens each. The MLX-LM arm uses
`BatchGenerator` with both batch caps set to eight. Decode rates exclude
time until all rows first emit. A separate eight-question exact-answer
check uses each engine at the same width.

| Path | Decode tokens/s (two runs) | Exact short answers |
|---|---:|---:|
| MLX-LM | 94.32 / 93.96 | 8/8 |
| DeepInfer resident (d83dfeb) | 80.91 / 80.47 | 8/8 |
| Sort expert slots at 64 routes | 91.32 / 89.92 | 8/8 |
| Also fuse sorted output reduction and reuse ragged cursor | 92.54 / 92.59 | 8/8 |

All 1,024 generation IDs agreed across the three DeepInfer variants.
The final path improved by 14.7% over DeepInfer's baseline and is
still 1.7% slower than MLX-LM at this width. MLX-LM and DeepInfer agreed
on 505 of 1,024 generation IDs; the eight short questions measure this task-specific accuracy.

```sh
PYTHONPATH=. python experiments/qwen_resident_batch_ab.py resident "$SLAB"
PYTHONPATH=. python experiments/qwen_resident_batch_ab.py mlx-lm "$RAW"
```

## Four long requests with a shared prefix

[30B shared-prefix replay](qwen30-paged-6k.jsonl) on the 24 GiB M4 Air:
four copy tasks shared a roughly 6.1K-token document. Both paths used the
same resident 4-bit Qwen3-30B-A3B weights, 256-token prefill chunks and a
64-token output limit; each request emitted EOS before that limit.
ABABBA ran in one process, resetting the prompt cache before each arm.
The first A and B exercised compilation; the remaining runs were:

| Resident decode | After first response (s) | All requests (s) | Peak MLX (GiB) |
|---|---:|---:|---:|
| A: contiguous | 14.54 / 18.12 | 61.80 / 66.70 | 20.82 |
| B: paged, shared prefix + grouped GQA | 3.41 / 3.49 | 50.68 / 51.48 | 18.73 |

Reduced duplicate allocation by 285 pages at peak. From the mean times,
the post-first phase was **4.73× faster** and the whole burst **1.26×
faster**. Every generated ID matched in all six runs. The raw samples also report host-wide swap at the start and end of each arm. Paging remains opt-in because prompt shapes can affect greedy output.

```sh
PYTHONPATH=. python experiments/qwen_paged_replay.py "$SLAB" --document-rows 480 --max-tokens 64
```

## Streaming 30B with a 512 MiB expert cache

[Sixteen-request HTTP workload through ASGI](qwen30-streamed-http.jsonl)
on a separate 24 GiB M4 Air: 16 different short questions arrive together,
up to eight output tokens each. Two fresh runs each of the original
eight-row scheduler and the new 16-row scheduler in ABBA order.

| Maximum compact wave | Burst completion (s) | Expert-store bytes (GB) |
|---|---:|---:|
| 8 | 19.05 / 18.99 | 47.36 |
| 16 | 9.61 / 9.21 | 23.27 |

The wider wave cut mean completion time **2.02×** and expert bytes by
**50.9%**. The earliest completed request moved from roughly 6.04 s to
6.75 s. All texts and finish reasons agreed. The strict check scores
15/16 in both arms because it expects ASCII `H2O` and both return `H₂O`.

[Sustained generation](qwen30-streamed-sustained.jsonl) measured the
same snapshot at width eight and 16 via the rolling worker: 16 different
prompts, 64 greedy tokens each. The mean wall time moved from 223.63 s
to 154.13 s (**1.45×**), with 587.34 to 412.39 GB of expert-store
requests, and the mean demand wait from 170.20 s to 108.54 s. Each
width reproduced all its IDs on repeat; across widths, 750/1,024
matched. The comparison measures fixed-output throughput with the reported degree of ID agreement.

```sh
PYTHONPATH=. python experiments/qwen_streamed_online.py "$SLAB" --mixed 16
PYTHONPATH=. python experiments/qwen_wide_replay.py "$SLAB" --width 8
PYTHONPATH=. python experiments/qwen_wide_replay.py "$SLAB" --width 16
```

## Four physical Macs: split the slow stage before changing the schedule

[Layer layout and schedule replay](deepseek-pipeline-layout.jsonl) used
a 748.5B, 338 GiB SSD checkpoint, one M3 and three M4 Airs over the
same local Wi-Fi network, and a 3 GiB expert budget per rank.
The four 32-row waves duplicate four distinct prompts and generate
16 tokens each. The rates time generation after the first wave or
weight-major sweep; startup and prefill are separate. Greedy decoding
used the same checkpoints and first inputs in all arms. All four
processes completed each arm with the per-link shutdown fix.

| Schedule and layer ranges | Subsequent tokens/s | Last half tokens/s | IDs matching original |
|---|---:|---:|---:|
| Circulating waves: 0–9 / 10–19 / 20–29 / 30–39 | 18.90 | 18.67 | 2,048/2,048 |
| Circulating waves: 0–11 / 12–22 / 23–32 / 33–39 | 22.33 | 22.30 | 2,048/2,048 |
| Weight-major synchronized: same balanced stages | 17.90 | 17.57 | 1,504/2,048 |

Balancing improved throughput **18.1%**. The slowest mean stage in the
last half fell from 1.71 s on the final rank to 1.38 s on the first.
Weight-major grouping reduced the reported expert payload per wave, but
waiting for the preceding stages took longer than the saved reads. This
is a fixed-work ablation of two in-engine schedules using the same shared-prompt workload.

## Lossless stage activations on Wi-Fi

In the [three-M4 replay](deepseek-activation-wire.jsonl), four waves
of 512 rows circulated through ranges 0–13, 14–27 and 28–39 for
ten decode steps. Each wave had four distinct prompts with repeated
greedy rows. The optional codec encodes each BF16 exponent as a
three-bit offset, retaining an exact byte for outliers and preserving
the sign and mantissa.

| Transport | Activation payload | Total decode payload | Decode tok/s |
|---|---:|---:|---:|
| Raw BF16 | 1.678 GB | 1.809 GB | 104.55 |
| Packed BF16 | 1.197 GB | 1.328 GB | 103.68 |

All 20,480 IDs agree. Activation bytes fall 28.6%, total payload
26.6%, and throughput is about 0.8% lower in the packed run. Use
`PIPE_PACK_ACTIVATIONS=1` on all ranks when link traffic is the
constraint; raw BF16 is the default.

On an M4–M3 pair with both links available, the
[full-duplex wire replay](mesh-wifi-bridge-link.jsonl) measured about
42 MB/s per direction over Wi-Fi and 2.19 GB/s over the Thunderbolt
bridge for 8 MiB payloads. A 4 KiB exchange fell from about 5.5 to
0.13 ms. This isolated link probe measures communication time. Use the
same command on both ranks, changing the rank number and selecting
the addresses for the link being measured:

```sh
PYTHONPATH=. python experiments/mesh_exchange.py 5667 --rank "$RANK" --hosts "$RANK0,$RANK1"
```

## Give current expert reads priority in the pipeline

The [matched demand-first replay](deepseek-pipeline-demand.jsonl)
reuses the raw BF16 control above. Both schedules run the same three
stages and 20,480 greedy IDs. Leasing the current expert group before
issuing optional reads raises whole decode from 104.55 to 123.24
tokens/s and the second half from 100.86 to 120.95. Mean foreground
SSD wait per stage and wave-step in the second half falls from 1.74
to 0.89 seconds. The summed requested expert payload changes from
17.50 to 17.37 GB per wave-step. The stage's two GPU pin windows
and its read-ahead budget are unchanged.

## Lossless index ID packets

Two physical 24 GiB M4 Airs ran the same 16,384-token DeepSeek prompt
with packed replicated KV over direct Wi-Fi. The prefill query shard
sends each sorted Top-K row as half-width unsigned gaps, with full-width
entries for outliers when that packet is smaller. Both ranks returned
the same twelve greedy IDs in both [runs](deepseek-query-id-packets.jsonl).
Aggregate index payload fell from 50.48 to 25.31 MB. Mean time to the
first token was 222.36 seconds raw and 224.08 seconds packed. The
next eleven tokens took about 11 seconds with either wire format.

## The warm document comparison uses the fastest viable MLX-LM path

[Matched cached prefixes](qwen30-warm-document.jsonl): 6,140 prefix
tokens are built before timing responses; every successful arm produced
all 158 identical token IDs, including EOS, and all four copy answers.
On the same M4, contiguous DeepInfer completed in 14.91–17.87 s, paged
DeepInfer in 5.52–5.56 s, and MLX-LM's serial `generate_step` in
6.14–6.15 s (8-bit KV: 7.17 s). MLX-LM's stock `BatchGenerator` hit the
Metal memory limit even when holding just one completion slot; the
serial API fit without truncating or quantizing the prefix. Paged
DeepInfer used more peak MLX memory than the viable serial alternative
(19.27 versus 17.22 GiB), and built the prefix more slowly (44–46 s versus
20–21 s). The matched speedup is **1.11× for warm completion** using the successful arms.

```sh
PYTHONPATH=. python experiments/qwen_shared_document_ab.py paged "$SLAB"
PYTHONPATH=. python experiments/qwen_shared_document_ab.py mlx-single "$RAW"
```

## Separate index arithmetic from the shape of decoder replay

On a real 8K M4 prefix, [three appended turns](deepseek-8k-index-parity.jsonl)
restored the same sequence snapshot. With the same query shapes, exhaustive
and Flash scoring gave identical Top-512 at all eight sites and zero
maximum logit difference. The then-current partial Layer-20 hoist changed
256 query rows to 140 at the source; one source row changed its selection
and most downstream rows then differed (largest logit delta 1.039).

[Replaying a complete non-final chunk](deepseek-8k-source-replay.jsonl)
kept the window and both compressed caches bit-for-bit equal and saved
7.89 s (107.58 → 99.69 s) and 13.13 GB of expert requests on that chunk.
Subsequent greedy first IDs matched; the largest appended logit delta was
0.344 across the two real prefill executions. The isolated scorer result
above is stronger than the whole-prefill numerical guarantee.

## Four Macs: packed compressed KV

[Matched 8,192-token replay](deepseek-8k-mesh.jsonl), same four physical
MacBooks on Wi-Fi, 3 GiB expert cache per rank, 12 greedy output
tokens. Both arms used identical current-chunk reuse and index scoring;
only the stored and transmitted value representation changed.

| Rank 0 | Striped BF16 | Striped FP4 |
|---|---:|---:|
| First token (s) | 332.66 | 257.02 |
| Time for the next eleven tokens (s) | 25.41 | 21.41 |
| KV payload sent (GB) | 1.050 | 0.296 |
| Compressed value capacity (MiB) | 6.00 | 1.69 |
| Index payload sent (GB) | 0.151 | 0.151 |

All 12 IDs agreed on all four ranks in both arms. The number of BF16
values is the same: 16 E2M1 nibbles and one E4M3 scale byte represent
16 channels, replacing 32 BF16 bytes with 9. Storage decreased by 71.9%
and KV wire bytes by 71.8%. First output was 1.29× faster and
post-first generation 1.19× faster on rank 0 in this pair.
Index bytes remain unchanged.

Run `PYTHONPATH=. python experiments/deepseek_mesh_replay.py --context 8192
--tokens 12 --hosts HOST0,HOST1,HOST2,HOST3 --rank RANK --shard-kv` on each
rank with the same ordered host list and `--packed-kv` only for the second
arm. The exact source-cache replay above uses
`PYTHONPATH=. python experiments/deepseek_source_replay.py --context 8192`.

The third arm replicated the values and kept the same sharded index.
Rank 0 returned the first token in 204.40 s and the next eleven in
16.04 s, faster than either striped arm at 8K. The 12 IDs again agreed,
with 24.00 MiB of compressed value capacity on each rank. Packing
improves the capacity trade; replication is faster at this length.

## Circulating cohorts share reads and keep the stages busy

[Four-rank replay](deepseek-pipeline-cohorts.jsonl), same balanced ranges
and model as the earlier pipeline table. Eight logical waves had 16 rows
per wave. A cohort of two waves makes one joint expert pass at each
stage while four independent cohorts circulate. There is no global
per-token barrier.

| Schedule | Tokens/s | Last half tokens/s | Expert payload per logical wave-step (GB) |
|---|---:|---:|---:|
| Circulate each 16-row wave | 12.00 | 11.82 | 10.55 |
| Circulate four two-wave cohorts | 23.72 | 24.02 | 4.85 |

Both ran 2,048 output tokens and every ID agreed. At the same total
128 in-flight rows, the earlier four 32-row waves gave 22.33 tokens/s
and the same IDs after lining up the repeated prompt rows. The traffic
column is the sum across ranks of last-half mean expert-store requests
per logical wave-step, using expert-store counters.

Set `PIPE_SCHEDULE=cohort PIPE_COHORT=2` on all ranks for the
equal-length fixed-stage runner; keep eight waves and the same cut
points (0–11 / 12–22 / 23–32 / 33–39). For mixed prompts, see the
[ragged cohort and stage balance replay](ragged-cohort.md).
Dynamic stage migration still uses the ordinary wave schedule.

## Four physical Macs with live slot replacements

[The matched Wi-Fi runs](deepseek-four-live-refills.jsonl) use the same
338 GiB checkpoint and balanced stage cuts. They prepare 32 initial
prompts and 24 reserves across the four machines, with four greedy
rows per prompt. The initial prompts range from 24 to 192 tokens.
Both arms assign every replacement to the same wave, slot and step.

| Schedule | Subsequent tok/s | Last half tok/s | Expert GB per logical wave-step |
|---|---:|---:|---:|
| Eight individual waves | 9.91 | 8.95 | 15.30 |
| Four two-wave cohorts | 11.18 | 10.74 | 13.48 |

Each arm makes all 24 replacements and returns the same 1,280 IDs.
The timed decode links carry 170.90 MB across all ranks in both arms.
Use `PIPE_RAGGED=1 PIPE_DISTINCT_WAVES=1 PIPE_CONTINUOUS_EOS=1
PIPE_SHARDED_PREFILL=1 PIPE_FIXED_REFILLS=1` with 16 rows, eight
waves, four prompts per wave and ten decode steps; change only
`PIPE_SCHEDULE=wave` versus `PIPE_SCHEDULE=cohort PIPE_COHORT=2`.

Giving current expert reads priority during live replacement raises
last-half decode to 13.96 tok/s on the four-Mac setup, with 28 different
IDs. In a separate [two-M4 replay](deepseek-stable-group-lease.jsonl)
with fixed expert groups and a FP32 router-order reduction, both arms
perform 24 replacements and return the same 1,152 IDs. Demand-first
raises last-half decode from 6.45 to 6.62 tok/s; both whole runs take 333 s. Live-queue gains are smaller than the fixed-wave gains.

## Resident Qwen: route order and prompt reduction

An [eight-row resident replay](qwen30-router8.jsonl) fused physical
slot ordering and inverse-map construction into routing, and fused the
residual add into the ordered mixture. The two new runs gave
93.18 and 93.11 tok/s, up from about 92.6 tok/s without either fusion.
All 1,024 IDs matched the existing DeepInfer route. A repeat of the
same MLX-LM geometry reached 94.19 tok/s; the remaining gap is about 1.1%.

For [building the shared document](qwen30-prefill-reduction.jsonl),
fusing SwiGLU and directly gathering the ordered mixture instead of
scattering FP32 pairs reduced 6,140-token prefix build time from
44.96/45.15 s to 43.28/43.36 s on the same M4 Air (about 3.9%).
All four tasks and 158 generated IDs agreed across both arms. The layer-local changes measured below supersede these timings.

## Layer-local views restore resident prefill's matrix path

[Qwen same-M4 replay](qwen30-layer-view.jsonl): the weights of each
layer are a contiguous interval in the expert slab. A view of that
interval exposes 128 experts to the matrix kernel instead of all
6,144 physical slots. No weights are moved or copied. At a 256-token
chunk there are 2,048 routes: the routes-per-expert ratio becomes
16 rather than one third. MLX 0.32.4 uses its sorted matrix path
when that ratio is at least four.

On 6,140 cached-prefix tokens, the earlier fused prefill took 43.23 s;
the layer-local view took 19.77/20.30 s (**2.16×**), preserving all
158 IDs and all four answers. At the same 256-token chunk size,
MLX-LM had taken 20.16/20.76 s. This isolates the view change at a fixed 256-token chunk size.

On a separate 12,376-token randomized table, both engines returned
the same IDs and answered three of four retrieval questions correctly.
At 512-token chunks DeepInfer built the prefix in 49.79 s versus
51.46 s for MLX-LM, but the warmed four short replies took 4.89 s
in DeepInfer versus 2.27 s in the serial MLX-LM path. Long-document
copying and brief retrieval therefore favor different schedules.

## DeepSeek: demand-first double-buffered prefill

[Real 748.5B DeepSeek replay](deepseek-prefill-demand.jsonl), local 24 GiB
M4 Air, 3 GiB expert cache and original packed KV. Reproduce each arm
from its code revision with:

```sh
PYTHONPATH=. python experiments/deepseek_mesh_replay.py --context 4096 \
  --tokens 16 --cache-gb 3 --packed-kv
```

With the same read order, using the sorted grouped kernel for batches
averaging at least 32 routes per expert reduced first-token latency from
127.95/131.07 s to 123.43/125.21 s. With that kernel held fixed, leasing
the current expert group before reading ahead, and keeping two compute
groups in flight, reduced it from 124.30/125.62 s to 69.85/73.22 s
(**1.75×**). The store requested 115.66 GB instead of 207.37 GB of
expert payload during prefill (44.2% fewer bytes). Decode after the first
token was essentially unchanged (14.71 s mean vs. 14.76 s on the control).
All 16 greedy IDs matched across both ABBA trials.

## Segmented prefix retention during a paged request

[Same-M4 segment replay](qwen30-segmented-prefix.jsonl): keep the
pre-existing prefix immutable when extending a warmed request. Native
prefill still reads contiguous per-layer attention inputs. Only each new
suffix is retained, and paged decode reads the pieces directly when it
uploads new pages to the arena. This avoids retaining an entire copy of
the long prefix for every pending branch.

The four warm replies on the 12,376-token random table went from
4.57 s to 2.46/2.47 s, and peak Metal allocation from 22.21 to 18.80 GiB.
All 24 IDs matched and all runs answered three of four lookups
correctly. At the same context, warmed MLX-LM remained faster (2.27 s).
For the 6,140-token copying workload with 1,024-token chunks, DeepInfer
built the prefix in 18.55 s and completed four warm replies in 5.41 s.
MLX-LM built it in 19.09 s at chunk size 1,024 and 18.84 s at 2,048;
warm serial completion took 6.16 s at either size. All 158 IDs matched
the 2,048-token run; the 1,024-token run produced different spaces in
one answer and still scored four of four.

```sh
PYTHONPATH=. python experiments/qwen_shared_document_ab.py paged "$SLAB" \
  --document-rows 960 --task lookup --prefill-chunk 512
PYTHONPATH=. python experiments/qwen_shared_document_ab.py mlx-single "$RAW" \
  --document-rows 480 --prefill-chunk 2048
```

## Batched suffixes of a warmed document

[Four-way document replay](qwen30-forked-documents.jsonl), same M4
and Qwen3-30B-A3B 4-bit weights. The paged engine groups four short
suffixes on their already-retained common prefix into one causal prefill;
right padding is discarded and only each branch's own KV is stored.

At 12,376 tokens and 512-token prefix chunks, four warmed lookups
completed in 1.88/1.90 s versus 2.17/2.17 s with serial MLX-LM
(**1.15×**). All 24 IDs matched in each repeat; both paths scored 3/4.
All four DeepInfer TTFTs came at about 0.96 s. MLX-LM emitted its first
answer sooner (0.37–0.39 s), and took about 2.00 s to start the fourth.
The warmed runs peaked at 18.80 versus 17.19 GiB. Prefix construction
took 48.83/50.72 s versus 51.12/51.60 s.

In the 6,140-token copying workload, the four paged replies completed
in 4.56 s versus 6.16 s on the faster feasible serial configuration
(**1.35×**); all 158 IDs matched. Prefix build time was about 18.9 s on
both paths. The copying arm has one repeat for the new path. These results measure matched warm-document bursts.

## Resident eight-way decode: reuse weight loads within a SIMD group

[Same-checkpoint ABBA](qwen30-shared-eight.jsonl). Each Q4 expert's
gate/up and down tiles are loaded once for all rows in an eight-request
wave that routed to it. Two 32-lane votes locate those rows without
sorting or changing router-order accumulation. The sorted before
arm measured 92.64/92.98 tok/s; the new path reached 96.80/96.44 tok/s
with the same 1,024 generated IDs. An interleaved same-M4 MLX-LM
repeat reached 94.21 tok/s (about 2.6% behind the new path). Both
engines scored 8/8 on the short questions, but they produced the
same ID in only 500 of the 1,024 continuation positions.

## Prefill width on a 16K DeepSeek prompt

[Real DeepSeek replay](deepseek-prefill-width.jsonl) on a 24 GiB M4 Air,
3.4 GiB expert slab, packed KV and the same bounded replay policy.
All arms use the same natural corpus and produce the same 16 IDs.

| Chunk tokens | First token (s) | Expert payload (GB) | Peak MLX (GiB) |
|---|---:|---:|---:|
| 4,096 | 267.93 | 414.95 | 17.78 |
| 8,192 | 237.00 / 247.03 | 248.14 | 19.11 |
| 16,384 | 261.50 | 158.05 | 23.89 |

The wider 16,384-token chunk saves more I/O but pushes the working
set against physical memory. The 8,192-token setting is the useful
first choice for prompts of this size on a 24 GiB Mac that can
spare the extra prefill memory. The default remains 4,096. Set
`--prefill-chunk 8192` for single-request DeepSeek chat or serving.
The raw replay used `experiments/deepseek_prefill_width.py` with the
corpus and model code from revision `1797bcc`.

## Read Qwen prefix pages in place

[Shared-document replay](qwen30-borrowed-prefix.jsonl), same Qwen3-30B
weights and 24 GiB M4 Air as the previous document experiments.
For long shared prompts, the suffix prefill packs branches along the
query dimension and masks the other branches' private suffixes. This
avoids replicating prefix KV while constructing the short suffixes.
At decode, the page table reads full prefix pages directly from the
contiguous prefill arrays. Only writable tails enter the growing arena.

For the 25,776-token random table, this reduces the four-request warm
completion time from 12.94 to 3.05–3.22 s and peak Metal allocation from
21.36 to 19.06 GiB. All 22 IDs agree and the engine answers three of
four lookups correctly. MLX-LM's serial cached path on the same M4
takes 8.68 s at unquantized KV or 4.46 s at 8-bit KV. Both stock
configurations score two of four; the 8-bit configuration matches
21 of 22 IDs and uses 17.45 GiB at peak. All four DeepInfer replies
start by 1.33 s, versus the first stock 8-bit reply at 0.82 s and the
fourth at 4.01 s. Building the prefix at 1,024-token chunks takes about
149 s, 152 s and 297 s respectively, outside the warm burst.

With the release selector, the 12,376-token lookups take 1.60 s with
193 borrowed prefix pages and all 24 IDs matching the prior engines.
The 6,140-token copying workload retains native batched prefill and
arena pages, finishing in 4.53 s with all 158 IDs matching. Host swap use stayed flat in both runs. The borrowed and copied page kernels also
produce bit-identical attention outputs on the same K/V and queries
in the grouped and ordinary GQA regression tests.

## Cached documents over the HTTP service

[Localhost HTTP replay](qwen30-document-http.jsonl) on the same M4 uses
real streaming requests rather than pre-inserting a flat prefix. One
cold seed request warms the document, then eight requests ask distinct
questions. The seed leaves a segmented KV tail. The paged decoder
borrows complete pages from the contiguous root and allocates only the
rest. The scheduler groups eight requests when they are waiting on the
same long cached prefix and need only short new suffixes.

On the 960-row table, two four-row bursts take 3.72 s; one eight-row
burst takes 2.52–2.57 s, with all eight texts identical and 7/8 correct.
Peak Metal allocation drops from 19.90 to 17.83 GiB. The first reply
starts at 1.21–1.22 s instead of 0.79–0.80 s, and the last starts at
1.22 instead of 2.46–2.57 s. The cold seed takes about 51 s either way.

On the 1,920-row table the new eight-request service completes in
4.98 s, with 400 borrowed pages, peak 19.02 GiB, and 7/8 correct.
The pre-fix staggered run left the width at four, borrowed no pages
and took 122.72 s under memory pressure. Both emitted the same eight
texts; the 122.72 s staggered run records a stall under memory pressure.

```sh
PYTHONPATH=.:experiments python experiments/qwen_document_http.py "$SLAB"
```

## Opt-in 32- and 64-row SSD waves

[Compact burst replay](qwen30-streamed-32-64.jsonl) keeps a 512 MiB
expert slab on the same M4 and drives the HTTP handler through ASGI.
At 32 distinct short requests, width 16 takes 24.75 s and requests
67.02 GB of expert weights; width 32 takes 11.15 s and 28.47 GB
(**2.22×** faster, all 32 texts and finish reasons equal, 29/32 exact
short answers at both widths). The earliest full reply moves from
6.26 to 7.42 s. At 32 different explanation prompts, each reaches its
48-token limit. Width 32 takes 139.40 rather than 219.80 s
(**1.58×**), requests 392.18 instead of 612.33 GB, and reproduces
18 of 32 full texts.

In the separate 64-question ABBA, two 32-row waves take 24.84/26.38 s
and 59.24 GB. One 64-row wave takes 14.11/13.76 s and 29.30 GB
(**1.84×** at the mean). All 64 texts agree and all arms score 61/64.
The earliest full reply moves from about 7.63 to 8.76–9.48 s.
Using 1,024 instead of 2,048 prompt tokens per wide prefill sweep
increases completion time to 16.81 s. Larger waves are opt-in
because wider numerical kernels can change greedy continuations and
because short jobs trade first-reply latency for higher burst throughput.

```sh
PYTHONPATH=. python experiments/qwen_streamed_burst.py "$SLAB" short --requests 64 --compact-rows 64
```

## One hundred twenty-eight compact requests share a streamed wave

The [128-request replay](qwen30-streamed-128.jsonl) used the same 24 GiB
M4 Air, Qwen3-30B-A3B checkpoint and 512 MiB expert cache throughout.
The table times the HTTP workload through ASGI, after model load and
one warmup. The eight-row arm is the old wave limit; the current
default is 16. All arms returned the same 128 texts and finish reasons,
with 125/128 exact answers.

| Compact cap | First completed request (s) | All requests (s) | Expert payload (GB) |
|---|---:|---:|---:|
| 8 | 5.85 | 176.99 | 457.00 |
| 16 | 6.48 | 99.01 | 242.06 |
| 64 | 8.45 | 32.30 | 71.98 |
| 128, per-prompt attention | 13.06–13.11 | 18.06–18.09 | 29.86 |
| 128, grouped prompt attention | 12.15 | 17.15 | 29.86 |

The wide prefill runs equal-length fresh prompts together through QKV
and output projections, with a separate causal sequence and KV cache
for each prompt. The whole burst was **5.77× faster** than the current
default and **10.32× faster** than the measured eight-row control.
Grouped attention alone reduced 128-row completion time about 5%; its
two interleaved prototype runs took 17.25 and 17.28 s.

For 128 explanations with 32 greedy output tokens each, per-prompt
attention at width 128 beat width 64 by **1.45×** (200.05 → 137.67 s;
537.76 → 338.98 GB). All requests generated 32 tokens and 88/128 full
texts agreed. Grouped attention measured 131.29–132.07 s and 335.26 GB,
with 86/128 full texts matching the per-prompt 128-row arm and 81/128
matching the 64-row arm.
Opt in to larger waves when full-burst throughput matters more than
serving the first client.

```sh
PYTHONPATH=. python experiments/qwen_streamed_burst.py "$SLAB" short --requests 128 --compact-rows 128
PYTHONPATH=. python experiments/qwen_streamed_burst.py "$SLAB" long --requests 128 --compact-rows 128 --long-tokens 32
```

## Four residual outputs from one Metal pass

[Long-prefill replay](deepseek-mhc-prefill.jsonl) on a 24 GiB M4 Air,
using the 338 GiB DeepSeek checkpoint, a 3.4 GiB slab, packed KV and the
same bounded-replay 16,384-token corpus. The original mHC post-mix forms
a temporary tensor with axes for input and output streams. The fused
kernel keeps ordered FP32 products in registers and writes the four
results once. At 16,384 rows and 5,120 channels, its isolated operator
takes 17.1–18.2 ms instead of 44.6–48.5 ms in the first fused version;
both match the original BF16 outputs bit for bit. The new kernel
acts only on wide blocks.

With a 16,384-token chunk, the production path takes 227.25 s to first
token instead of 261.50 s, peaks at 22.30 instead of 23.89 GiB, requests
the same 158.05 GB of expert payload and generates all 16 reference IDs.
With 8,192-token chunks the first fused version measured 222.58 s and
17.24 GiB (legacy 237.00/247.03 s and 19.11 GiB). Each chunk configuration has its own paired comparison.

Use `--corpus-root` on `experiments/deepseek_prefill_width.py` to keep
the source text fixed when comparing versions of the execution code.

[Tiled coefficient projection](deepseek-mhc-mix-tiled.jsonl) splits
the preceding FP32 residual conversion and mHC coefficient projection
into 2,048-row tiles. The same 16,384-token replay falls from 22.30 to
20.89 GiB at peak, with 226.42 versus 227.25 s to first output and
all 16 IDs unchanged. The 8,192-chunk control peaks at 17.24 GiB in both
arms; the gain comes from the larger live projection temporary on wide
prefills. A single 24,576-token tile run reaches the first output but
peaks above the machine's 24 GiB physical RAM.

## Resident 16-row decode: plan expert reads once per layer

[Same-checkpoint M4 replay](qwen30-resident-batch16.jsonl) compares
16 inputs and 128 fixed output tokens per input. The resident decoder
builds a small route plan once and reuses it in both Q4 projections.
At most four routed rows share a tile. The output preserves their
original router order. Recomputing votes per tile was only about
0.5% faster; sharing the plan improves 104.68–105.01 to 111.11 tok/s,
with all 2,048 IDs identical. MLX-LM 0.32.2 reaches 107.49 tok/s on
the same 4-bit checkpoint. Each engine answers 15/16 short
questions correctly; output sequences differ across engines.

At the default resident prefill limit, time until all sixteen start
is 2.63 s versus MLX-LM's 1.19 s. With the explicit 512-token
resident prefill limit, DeepInfer starts all sixteen by 1.03 s and
delivers 110.83 tok/s. That prefill uses a different grouped matrix
path: short-answer accuracy remains 15/16, but only 956/2,048 IDs
match the default prefill. The existing 256-token limit is unchanged.

```sh
PYTHONPATH=. python experiments/qwen_resident_batch_ab.py resident "$SLAB" --rows 16
PYTHONPATH=. python experiments/qwen_resident_batch_ab.py resident "$SLAB" --rows 16 --resident-prefill-tokens 512
```

## Resident compact waves over streaming HTTP

The [loopback HTTP runs](qwen30-resident-http-bursts.jsonl) used the
same resident 4-bit Qwen3-30B-A3B checkpoint on one 24 GiB M4. Requests
shared no document. The server combined up to 512 prompt tokens per
prefill batch, reused vacant decode slots, and kept the four-row
default. With `--resident-compact-rows 16`:

| Workload | Default 4 rows (s) | Up to 16 rows (s) | Matching full texts |
|---|---:|---:|---:|
| 16 short questions | 3.54 | 1.84 | 16/16; both 15 correct |
| 16 explanations × 128 tokens | 25.93 | 19.22 | 5/16 |
| 32 staggered requests, 8–128 tokens | 17.60 | 14.66–15.11 | 22/32 in each run |

All explanation and staggered rows reached their own output cap.
Sixteen staggered requests entered live slots in each 16-row run.
Peak Metal memory was 16.41 versus 16.11 GiB on that workload.
The first full short reply took 1.39 versus 0.79 s in the wider and
four-row runs, respectively.

The [fixed-work resident decode replay](qwen30-resident-ragged-widths.jsonl)
isolates the weight-plan change when queues shrink to non-power-of-two
widths. The new kernel returns the same IDs as the previous DeepInfer
kernel at every tested width (128 output tokens per row). On the same
laptop and same-weight MLX-LM 0.32.2:

| Rows | Previous DeepInfer tok/s | New DeepInfer tok/s | MLX-LM tok/s | Each engine's short-answer score |
|---:|---:|---:|---:|---:|
| 6 | 78.88 | 93.01 | 78.79 | 6/6 |
| 12 | 97.26 | 103.88 | 100.36 | 11/12 |
| 15 | 102.60 | 108.45 | 104.84 | 14/15 |

At 16 rows, the repeated control remains near 110.7 tok/s with or
without the change. The application-level comparison above includes
prefill and admission policy; the table here times subsequent tokens.

```sh
PYTHONPATH=. python experiments/qwen_resident_http_burst.py "$SLAB" mixed --resident-rows 16
PYTHONPATH=. python experiments/qwen_resident_batch_ab.py resident "$SLAB" --rows 6
```

## A 32-row resident wave with smaller down-projection tiles

In the [same-checkpoint M4 replay](qwen30-resident-32.jsonl), DeepInfer
increases 32 concurrent 128-token continuations from 127.12 to
143.86 tokens/s. The previous DeepInfer path and the new kernel return
all 4,096 IDs in common. MLX-LM 0.32.2 reaches 130.07 tokens/s;
both engines answer 15 of the 16 short questions. Peak Metal use is
16.57 versus 17.20 GiB. The faster path shares Q4 weight reads in
groups of four routed rows and uses four output columns per down tile.

On streaming HTTP, raising the resident compact limit from 16 to 32
finishes 32 short requests in 3.50 versus 4.06 s (all replies match,
29 correct). For 32 fixed 128-token continuations, the whole burst
falls from 38.84 to 30.84 s, and 20 full texts match. For 64 staggered
requests with 8–128 output tokens, the wide path finishes in 26.65
instead of 33.70 s, with 56 admissions into live waves and 50 matching
texts. All rows in the latter two workloads reach their output caps.

```sh
PYTHONPATH=. python experiments/qwen_resident_http_burst.py "$SLAB" mixed --requests 32 --resident-rows 32
```

## Aligned exact index tiles

[Real-input replay](deepseek-aligned-score.jsonl): a 24 GiB M3 scores
256 queries from the M4's 262K-token checkpoint. For histories aligned
to eight compressed keys, the low-memory scorer omits the tail tile
and its threadgroup scratch. At 65,664 keys, that moves the fused score
from 72.15 to 61.74 ms (dense tiled: 70.65 ms); at 131,200 keys it
moves 143.73 to 122.70 ms (dense tiled: 130.39 ms).
All score bits match at both lengths. Short partial tiles still use
the existing masked path. The DoSA planner now specializes its anchor
storage to the selected screen width, so each certified screen uses arrays sized for its selected width.

## Parallel DoSA seed selection on a real index trace

The [matched seed and scan replays](deepseek-parallel-hot-seed.jsonl)
use 196,736 compressed keys from the Layer-2 append at a real
393,216-token DeepSeek prefix. The parallel selector accumulates a
vote histogram on Metal, caps each key's votes at 64 as before, and
breaks ties by the lower key position. It returns exactly the same
sorted HOT keys and bitmask. On an M4 an eight-anchor seed fell from
16.63 to 0.70–0.76 ms; carry votes from 8.49–8.51 to 0.68–0.80 ms.

In interleaved forced screening runs with 256 queries, P=22 and eight
anchors, the entire index slab fell from 154.08 to 144.78 ms with zero
Top-K differences. A separate, coherent 16-query group drawn from the
same capture (mean cosine 0.641) fell from 23.44 to 15.87 ms with the
default screen width and four anchors; aligned dense scoring still
took 11.19 ms. The default admission geometry is unchanged. The full
256-query slab has mean cosine 0.361 and normally bypasses screening;
forced default-width runs incur dense recovery.

## Real half-million-token DeepSeek prefix

[The prefix and append trace](deepseek-real-long-frontier.jsonl) replays
one technical corpus through the 338 GiB model on a 24 GiB M4 Air.
It uses 4,096-token blocks, original packed FP4 KV, and bounded replay
for older tokens. At 524,288 tokens it restores the same prefix and
appends the same 256 tokens three times (tiled, a reduced minimum key
count for screening, and the default dispatcher). All eight index layers return
the same Top-K positions, and the final logit vectors agree exactly.
Peak Metal memory over the run is 16.52 GiB. Reaching the prefix
took about 3.9 hours including the intermediate append checks. The query groups at the
early index layers have low coherence, so the normal policy selects
dense tiles for this append.

[A component sweep on captured Layer-2 queries](deepseek-real-hot-seed-sweep.jsonl)
compares the strongest exact dense path with forced certified scoring,
using the same queries, visible positions and keys. At 196,736 keys,
the 20-head plus two-term screen, eight anchor queries and 4,096 HOT
keys reduce a slab from 173.76 to 158.66 ms. At 262,272 keys the same
geometry goes from 226.31 to 193.03 ms, with no changed Top-K IDs in
either trace. Four anchors and the default 2,048-key seed take 264.90 ms
at the latter length.

The [capture bundle](captures/README.md) includes the actual inputs,
their reference selections and the saved component-sweep harnesses.
Reconstruct them without repeating the multi-hour prefill.

The corpus's seven source files and prompt suite match revision
`440e54f`. Use a checkout of that revision for `$FROZEN_CHECKOUT`.

```sh
PYTHONPATH=. python experiments/deepseek_long_frontier.py --context 524288 \
  --checkpoints 32768 131072 262144 393216 524288 --packed-kv \
  --corpus-root "$FROZEN_CHECKOUT" --capture results/frontier
```

## Same-M4 Qwen3-30B check against llama.cpp

[Raw fixed-work and cached-document runs](qwen30-llamacpp.jsonl) use
[llama.cpp b13418](https://github.com/ggml-org/llama.cpp/releases/tag/b13418)
and the [official Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/blob/dae61f032d7880e6effe712505db4de5d06d6549/Qwen3-30B-A3B-Q4_K_M.gguf).
Both paths receive the same Qwen3-30B-A3B input IDs. Q4_K_M and the
4-bit MLX weights have different representations.

Eight 128-token continuations take 11.22 s with DeepInfer and
14.33–14.92 s in the best repeated llama.cpp configuration:
95.38 versus 73.60–75.09 tokens/s after all rows begin, 8/8 short
answers in both. The fastest native settings use automatic device
fitting, a zero-MiB fitting margin, buffered loading, flash attention,
128-token physical batches and Q8 KV. An earlier forced-GPU attempt with
mmap hit Metal's memory limit and is excluded from the performance ratio.
The native server timings provide the complete generated token counts, including events with partial UTF-8 text.

With a cached 6,140-token document, the fastest measured llama.cpp
configuration (one slot, Q8 KV) finishes four copy requests in 8.57 s
after building the prefix in 26.31 s. DeepInfer finishes in 6.27 s
after building the prefix in 18.93 s. Both answer all four correctly.
The four-slot native run preloads a separate prefix in every slot.

At [sixteen independent requests](qwen30-llamacpp-b16.jsonl), grouped
512-token prefill delivers 110.81 tokens/s and finishes 2,048 output
tokens in 19.36 s. Native llama.cpp peaks at 72.15 tokens/s with Q8 KV
and a 64-token physical batch. Its fastest whole burst uses a 128-token
physical batch and takes 31.10 s. Those two native configurations and
DeepInfer each answer 15/16 short questions; Q4 KV scores 16/16 at
70.02 tokens/s. The two engines use different weight quantizations.

With [32 requests](qwen30-llamacpp-b32.jsonl) on the same M4, both
engines stream 4,096 generated tokens over loopback HTTP. DeepInfer
completes in 30.05–30.20 s across two runs, with all 32 texts matching.
With Q4 KV, a 256-token microbatch, 256 KV positions per slot and
a zero-MiB fitting margin, the fastest native configuration repeats
at 46.67–50.21 s. From the last row's first event to burst completion,
the rates are 145.96–146.37 and 87.12–94.28 tokens/s, respectively.
Both native runs score 16/16 on the separate short-answer test versus
15/16 for DeepInfer. The repeated native run records all 32 input
ID sequences; they agree with DeepInfer's. The F16 KV attempt timed out at 155 seconds.

```sh
PYTHONPATH=. python experiments/qwen_llamacpp_ab.py "$LLAMA_SERVER" "$GGUF" "$SLAB/tokenizer.json" llama.log --slots 8 --fit-mib 0
PYTHONPATH=. python experiments/qwen_llamacpp_ab.py "$LLAMA_SERVER" "$GGUF" "$SLAB/tokenizer.json" llama32.log --slots 32 --context-per-slot 256 --ubatch 256 --kv q4_0 --fit-mib 0
PYTHONPATH=. python experiments/qwen_resident_http_burst.py "$SLAB" long --requests 32 --resident-rows 32
```

The [December 18 follow-up](../dec18-metal-followup/) measures packed QKV
and SIMD routing on actual Qwen layers, with full-depth streamed parity
and an explicit active-weight bandwidth budget.

## Qwen 41K context

On a single 24 GiB M4 Air, a 3,072-row table produced a common prefix
of 41,904 tokens. The [raw measurements](qwen30-long-prefill.jsonl)
time a cold seed and eight warm lookups separately. Reclaiming private
KV one layer at a time lets the seed complete at 20.11 GiB peak Metal
allocation. With no RoPE scaling, the lookups take 164.19 s and score
2/8. The same engine with static YaRN factor 2 and original context
32,768 takes 83.44 s and scores 4/8; both cold seeds take about 369 s.

With the same YaRN configuration, group-64 and group-32 8-bit KV
shorten the warm burst to 10.55 and 10.21 s, respectively, and both
score 3/8. A lossless BF16 prototype codes exponents without dropping
any mantissa or sign bits. It retains 2.73 GiB of packed root
KV and reconstructs up to two layers at a time. It completes the
warm burst in 14.17 s at 19.67 GiB, versus 83.44 s and 20.60 GiB
unpacked, with all 48 IDs unchanged and the same 4/8 score. The
cold seed including packing takes 387.50 s instead of 368.62 s.
Doubling the prototype's prefill chunk from 1,024 to 2,048 tokens
reduces seed and warm times to 380.20 and 11.67 s, but changes one
lookup and scores 3/8 instead of 4/8. The comparisons here use the
1,024-token setting.
The [lossless experiment patch](qwen-lossless-kv-experiment.patch)
reproduces the packed-root path in a temporary checkout:

```sh
git worktree add --detach "$TRIAL" 31b6374
git -C "$TRIAL" apply "$PWD/paper/logs/night18/qwen-lossless-kv-experiment.patch"
cd "$TRIAL"
PYTHONPATH=scripts:. python experiments/qwen_document_http.py "$YARN2_SLAB" --document-rows 3072 --prefill-chunk 1024 --timeout 730
```

Use a copy of the slab config with static YaRN `factor: 2` and
`original_max_position_embeddings: 32768`. The patch exercises a
single retained document root, rather than the release cache lifecycle.

On the same M4 and 4-bit checkpoint, MLX-LM 0.32.2 with 8-bit KV
and the same static YaRN configuration builds the shared prefix in
879.02 s and answers the eight lookups serially in 24.78 s, with
1/8 correct. Its first response begins at 7.97 s versus 8.96 s with
the lossless HTTP prototype. Without scaling, MLX-LM takes 820.17 s
to build and 23.17 s to complete the same queries, also scoring 1/8.
The MLX-LM timings use its generation library.

At 25,776 tokens with the original RoPE configuration, the updated
server repeats its earlier warm result: 4.98 s, 19.02 GiB peak Metal
allocation and the same eight texts (7/8 correct). The 25K seed peaks at
18.63 GiB. Reproduce either HTTP workload via
`PYTHONPATH=. python experiments/qwen_document_http.py "$SLAB" --document-rows 3072 --prefill-chunk 1024 --timeout 585`;
use `--document-rows 1920` for the 25K table.

## 256 streamed Qwen requests

The [matched ASGI replays](qwen30-streamed-256.jsonl) use one 24 GiB
M4 Air and a 512 MiB expert slab. Width 128 runs two waves; width 256
runs one. All results below cover the complete burst.

| Requests | Completion, 128 → 256 | Expert traffic, 128 → 256 | Peak Metal, 128 → 256 |
|---|---:|---:|---:|
| 256 questions, up to 8 tokens | 71.49 → 50.88 s | 74.76 → 30.51 GB | 2.62 → 3.34 GiB |
| 256 explanations, 32 tokens | 326.34 → 192.16 s | 658.10 → 374.26 GB | 3.06 → 3.37 GiB |

All short texts and finish reasons agree; both runs score 251/256.
The earliest complete short reply goes from 23.29 to 41.16 s. All
explanations reach 32 tokens; 165 full texts agree across widths.

At width 256, [keeping each routed projection in BF16](qwen30-streamed-pair-reduction.jsonl)
until the final FP32 weighted reduction further improves the short
burst from 50.88 to 43.64 s and the 32-token burst from 192.16 to
187.22 s. Expert bytes, all 256 texts and finish reasons agree
with the previous 256-row path in each burst. Peak Metal allocation
of the short burst falls from 3.34 to 3.25 GiB.

```sh
PYTHONPATH=. python experiments/qwen_streamed_burst.py "$SLAB" short --requests 256 --compact-rows 256
PYTHONPATH=. python experiments/qwen_streamed_burst.py "$SLAB" long --requests 256 --compact-rows 256 --long-tokens 32
```

## 512 streamed Qwen requests

The [512-request replay](qwen30-streamed-512.jsonl) extends that workload
with 256 additional prompts for each task. It keeps the same 512 MiB
expert cache, BF16 routed projections and ASGI entry point. The 256-row
limit allows live refills in the short burst; the 512-row limit admits
the burst in one wave.

| Requests | Completion, 256 → 512 | Expert traffic, 256 → 512 | Peak Metal, 256 → 512 |
|---|---:|---:|---:|
| 512 questions, up to 8 tokens | 116.52 → 92.45 s | 81.10 → 32.60 GB | 3.64 → 5.21 GiB |
| 512 explanations, 32 tokens | 406.03 → 231.02 s | 756.67 → 406.43 GB | 4.73 → 5.39 GiB |

The first complete short reply takes 36.97 versus 79.45 s; 511 texts and
finish reasons agree, and exact answers move from 506 to 505. Every
explanation reaches 32 output tokens, and 351 full texts agree. The
first complete explanation takes 188.35 versus 230.98 s.

A follow-up at width 512 lets each explanation generate 64 tokens.
All 512 reach the limit (32,768 tokens in 440.71 s), with peak Metal
allocation of 6.89 GiB. This run extends the sustained workload at
width 512; the width comparison above uses 32 tokens.

```sh
PYTHONPATH=. python experiments/qwen_streamed_burst.py "$SLAB" long --requests 512 --compact-rows 512 --long-tokens 32
```
