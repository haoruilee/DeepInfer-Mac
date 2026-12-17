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
