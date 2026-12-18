# Qwen serving: five targeted optimizations

All hardware measurements in this directory use a 24 GiB Apple M4 Air,
the local converted Qwen3-30B-A3B affine-Q4 checkpoint, and MLX 0.32.5.
Each comparison states its execution scope.

## 1. Mixed prompt and decode expert sweeps

[llama.cpp's server batches](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md)
combine decoding and prompt work. The streamed MoE implementation here
takes their expert union per layer, while attention retains each request's
separate causal history. New requests emit their first token in the mixed
sweep and join the following decode step. The normal prefill and decode
paths remain available for homogeneous batches.

For prompt routes (P_l) and decode routes (D_l) at layer (l), a
cold streamed pass over disjoint cache leases saves up to
(b_l |P_l \cap D_l|) bytes, where (b_l) is the stored size of one
expert. Actual traffic depends on slab hits and read-ahead.

The paired ABBA replay uses all 48 layers, a 512 MiB expert slab, equal
admission cycles, output limits and output-head batching. Model loading
and warm-up precede measurement. Each arm starts with an empty expert
slab. The split control runs separate prefill and decode stage traversals.

| Live rows + arrivals | Split / mixed phase | Speedup | Phase SSD reads | Whole request group |
|---|---:|---:|---:|---:|
| 3 + 2 | 3.683 / 3.308 s | 1.11× | 9.614 / 8.894 GB | 9.833 / 9.499 s |
| 8 + 2 | 3.894 / 3.340 s | 1.17× | 9.765 / 8.967 GB | 13.000 / 12.512 s |

Both arms emitted identical token IDs for every request across both
repetitions. The copy prompts intentionally stop at the fixed output
budget (5–9 tokens); the two factual answers are Au and Tokyo in every
run. The mixed-sweep traffic reduction is 7.5–8.2%; whole-group latency
improves by 3.4–3.8%. The common decode tail limits the whole-group gain.

Sources: [3 + 2 replay](mixed.jsonl), [8 + 2 replay](mixed-wide.jsonl).
Reproduce with `PYTHONPATH=. python experiments/qwen_mixed_sweep_ab.py "$SLAB"`
and add `--wide` for the second case. The online regression suite also
checks independent prompt histories, chunked arrivals, slot reuse, mixed
request completion and waves up to 512 rows.
