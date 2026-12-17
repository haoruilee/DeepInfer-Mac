# Overnight experiments, December 17–18

## Qwen3-30B-A3B: warm decode against MLX-LM

Both engines ran on the same 24 GiB M4 Air, from the same 4-bit Qwen
checkpoint (the slab conversion does not requantize). Both used MLX
0.32.4; the competitor used MLX-LM 0.32.2. Each trial used a fresh
process and excluded model loading and one warmup from its decode rate.
A separate attempt on the development M4 was stopped under heavy swap
before first output; it is not part of the comparison.

[Single-stream ABBA](qwen30-resident-single.jsonl): three matched prompts
per trial, 128 fixed greedy output tokens. Rates use subsequent tokens
after the first result.

| Path | Decode tokens/s (two runs) | Mean warm first token |
|---|---:|---:|
| MLX-LM | 50.33 / 50.52 | 236 ms |
| DeepInfer resident (d83dfeb) | 53.18 / 53.10 | 215 ms |

The resident path led by 5.4% on pooled decode time. Only 110 of 384
measured output IDs agreed across engines, so this is a fixed-work
timing comparison; it does not establish output equivalence.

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
on 505 of 1,024 generation IDs; the short-answer scores are not a
general quality evaluation.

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
faster**. Every generated ID matched in all six runs. The raw samples
also report system-wide swap at the start and end of each arm. These are
not per-process swap bytes. Paging remains opt-in; other prompts and
shapes need not produce identical greedy output.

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
matched. This is a fixed-output throughput comparison, not an
output-equivalence result for arbitrary requests.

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
is a fixed-work ablation against two schedules of the same engine, not
a comparison to another vendor or to 128 independent requests.
