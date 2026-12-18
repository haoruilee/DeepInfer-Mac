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

For prompt routes $P_l$ and decode routes $D_l$ at layer $l$, a
cold streamed pass over disjoint cache leases saves up to
$b_l |P_l \cap D_l|$ bytes, where $b_l$ is the stored size of one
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

## 2. Persistent rolling KV slots

[MLX-LM's batched cache](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py)
motivates keeping generation state across admissions. The contiguous Qwen
arena now preserves physical rows, fills freed slots, stores only a
32-token write reserve, and expands the time dimension geometrically as
generation progresses. Native GQA reads consecutive active slot ranges.
Compaction occurs at dimension growth, after the arena becomes mostly
empty, or when fragmentation would create more than four attention
launches per layer.

A paired ABBA replay constructs 4,096 tokens of KV using actual
Qwen3-30B layers 0–3. It performs 12 identical admission, departure,
replacement and decode cycles per arm, including ragged long documents.
The previous allocator reserves the longest generation budget for all
rows and rebuilds their KV on membership changes. The new arena transfers
only committed live histories during resize.

| Metric (four layers, 12 cycles) | Previous | Persistent slots | Improvement |
|---|---:|---:|---:|
| Admission/bind time | 73.24 ms | 19.93 ms | 3.67× |
| Bind + decode time | 137.92 ms | 80.94 ms | 1.70× |
| Explicit retained KV copies | 391.20 MiB | 65.31 MiB | 5.99× less |
| Peak arena tensor size | 256.13 MiB | 130.00 MiB | 1.97× smaller |
| Peak Metal allocation above initial active memory | 450.60 MiB | 178.53 MiB | 2.52× smaller |

The real-weight hidden states and all sampled live KV values agree
exactly across all four trials. The growth-boundary regression compares
the complete committed KV against the fixed arena. A full 48-layer
8 + 2 mixed-request [replay with persistent slots](mixed-wide-rolling.jsonl)
also reproduces every previous output token and SSD byte count.

The first compact-and-gather [screening](rolling-kv-screening.jsonl)
increased survivor transfer volume because ragged padded rows were
gathered at every admission. Mapping native attention to physical spans
eliminated that extra movement. See [accepted paired replay](rolling-kv.jsonl);
reproduce with `PYTHONPATH=. python experiments/qwen_rolling_kv_ab.py "$SLAB"`.
Copy counts describe explicit live-history transfers, while the Metal
peak includes transient allocations and active model buffers.

## 3. Packed Q8 KV

Both [MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py)
and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
support quantized KV. The Qwen worker exposes affine Q8 through
`--kv-bits 8`. The implementation uses MLX's affine zero-point rule and
places 32 quantized channels and their two BF16 parameters in nine
consecutive uint32 words. One SIMD dispatch creates the final K and V
records. A split-context Metal kernel consumes physical slots, shares
each dequantized vector across up to four query heads in registers, and
merges partial softmax statistics.

For $H_{kv}$ KV heads, head dimension $d$, and $L$ layers, the
decode arena occupies $4LH_{kv}d$ BF16 bytes per input token and
$9LH_{kv}d/4$ Q8 bytes. Qwen3-30B has 98,304 BF16 versus 55,296
Q8 bytes/token. Four 16,384-token histories therefore require 6.00
versus 3.375 GiB for their valid KV, before write reserves. Prefill and
persistent prompt snapshots retain BF16.

### Real-weight decode

Four actual resident layers, teacher-forced IDs, 24 measured steps per
arm after eight warmup steps, two repetitions in ABBA order:

| Context | Rows | BF16 ms/step | Packed Q8 ms/step | BF16/Q8 |
|---|---:|---:|---:|---:|
| 2,048 | 1 | 2.253 | 2.138 | 1.05× |
| 2,048 | 4 | 5.343 | 5.224 | 1.02× |
| 8,192 | 1 | 2.642 | 2.855 | 0.93× |
| 8,192 | 4 | 7.872 | 7.982 | 0.99× |
| 16,384 | 1 | 3.325 | 3.734 | 0.89× |
| 16,384 | 4 | 12.596 | 11.291 | 1.12× |

The live arena uses 56.25% of the BF16 storage in every case. At four
rows and 16K, peak Metal allocation above initial active memory falls
from 528.11 to 361.06 MiB; admission/upload increases from 29.1 to
49.0 ms. At the measured decode speed, about 16 subsequent decode steps
amortize that upload. Hidden-state cosine similarity exceeds 0.9992
through all six configurations. These are four-layer component results.

### Full-depth task replay

The full 48-layer model uses a 512 MiB expert slab and the same BF16
prompt snapshot in both precision arms. The measured interval begins
after building that snapshot. Decode and KV upload are reported separately.

| Four requests | BF16 / Q8 decode | BF16 / Q8 peak Metal | BF16 / Q8 answers |
|---|---:|---:|---:|
| 3,243–3,244-token document lookup | 2.999 / 2.980 s | 3.710 / 3.192 GiB | 2/4 / 2/4 |
| 1,610–1,613-token document plus 16-number copy | 33.926 / 33.528 s | 2.515 / 2.251 GiB | 4/4 / 4/4 |

Every generated token ID agrees across precisions and repetitions in
both workloads. The copy answers are scored as whitespace-separated
number sequences; the raw `correct` field in this run counts exact text
(two answers use newlines). The replay script now records both scores.

The tuple-based Q8 [screening](q8-tuple-screening.jsonl) used separate
packed, scale and bias arrays with quantized matmuls or fused attention.
Its four-row upload had excessive transient allocation. The packed
record and layerwise upload eliminate that peak; the next
[screening](q8-packed-screening.jsonl) identified costly scalar index
arithmetic during packing. Dispatching by head and token cuts the final
four-row 16K upload to 49 ms. The packed quantizer agrees with MLX's
affine format in the numerical regression, and the streamed refill
regression compares logits on equal token histories (including a
synthetic near-tied BF16 argmax).

Use BF16 for precision-sensitive serving and Q8 for KV-capacity-bound
workloads. On resident long-context batches Q8 can also improve decode
speed. The code keeps each row's partition geometry tied to its own
length.

Data: [final stage](q8-stage.jsonl), [lookup](q8-retrieval.jsonl),
[copy](q8-copy.jsonl). Reproduce with
`PYTHONPATH=. python experiments/qwen_q8_kv_ab.py "$SLAB" --context 16384`,
`--retrieval 256`, or `--retrieval 128 --task copy`.
