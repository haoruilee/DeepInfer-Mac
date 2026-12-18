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

## 4. Fixed-shape decode graphs and normalization fusion

The resident single-row path compiles its projection/attention front,
post-attention MoE block and output head separately from the context
length. The Q/K kernel uses one SIMD group per 128-channel head and
fuses RMSNorm with split-half RoPE, preserving BF16 intermediate
rounding. Post-attention residual addition and RMSNorm share one
reduction. The SIMD Top-8 selector now computes the FP32 softmax in the
same dispatch, using MLX's four consecutive values per lane; probabilities
retain the original normalization and tie order.

The kernels keep the existing native Q4 projections. Measured with the
actual layer-0 inputs and affine-Q4 tensors:

| Component | Previous (µs) | Fused (µs) | Speedup |
|---|---:|---:|---:|
| Q/K normalization + RoPE | 230.70 | 183.48 | 1.26× |
| Fixed projection/attention front | 556.09 | 512.08 | 1.09× |
| Residual addition + RMSNorm | 296.59 | 277.90 | 1.07× |
| FP32 softmax + Top-8 | 210.46 | 167.83 | 1.25× |
| Post-attention MoE block | 450.98 | 439.86 | 1.03× |
| Final head and greedy selection | 2,381.53 | 2,199.17 | 1.08× |

The [four-layer replay](decode-graph.jsonl) uses the real checkpoint's
first 128 recorded continuation tokens, discards eight warmup steps,
and measures four interleaved repetitions of each arm. In the
one-token-overlap pipeline, the median step falls from 1.589 to
1.526 ms (1.04×); the synchronous median falls from 1.827 to 1.789 ms
(1.02×). Every component, hidden state and committed KV value agrees
exactly. A [48-layer streamed replay](decode-graph-full-streamed.jsonl)
also produces identical IDs and logits in all trials. Its elapsed
time is essentially the same because expert reads dominate.

A capacity-masked four-layer [compiled-block screen](decode-graph-compact-screening.jsonl)
has exact arithmetic but gains little over the independently compiled
front/post blocks at the tested bucket size. Fixed-capacity graphs also
pay additional initial compilation and attend over their full bucket.
The adopted path retains native attention over the actual context with
fixed-shape front, router, post block and head. This concentrates fusion
on small operations while preserving bandwidth-efficient weight reads.

Accumulator and normalization order follow
[MLX's native RMSNorm](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/rms_norm.metal),
[RoPE](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/rope.metal)
and [softmax](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/softmax.h).
Reproduce with `PYTHONPATH=. python experiments/qwen_decode_graph_ab.py "$SLAB"`
and `--streamed` for the full-depth parity replay.

## 5. Prompt-lookup verification on SSD

[llama.cpp prompt lookup](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
motivates a draft with zero extra model weights. The streamed Qwen path
finds a matching n-gram in the request's token history, evaluates the
last emitted token and its proposed continuation together, then commits
the verified prefix of the existing BF16 KV arena. The next input is the
target's correction or bonus token. One expert lease per layer serves
the entire tentative block.

The first proposal has at most four tokens. A fully verified proposal
whose bonus also matches the copy source expands the next window to its
configured maximum. Short matches reduce the window, and ordinary
single-token steps look for new anchors. This reduces the number of
dependent layer sweeps without requiring a resident draft model.

The final ABBA comparison uses all 48 layers, the same 512 MiB slab,
empty expert residency at the start of each trial, and a warmed process.
Both arms use greedy decoding and stop at EOS or the identical token
cap. Times are two-trial means; first-token latency includes prefill.

| Workload | Generated IDs | Full time, plain / lookup | Decode, plain / lookup | Decode speedup | Decode expert reads |
|---|---:|---:|---:|---:|---:|
| Copy 24 numbers | 72 | 28.070 / 8.449 s | 24.284 / 4.638 s | 5.24× | 54.456 / 11.038 GB |
| Copy JSON record | 46 | 20.121 / 7.999 s | 16.219 / 4.084 s | 3.97× | 37.208 / 10.186 GB |
| Open-ended explanation | 32 | 13.926 / 13.695 s | 10.943 / 10.526 s | 1.04× | 24.752 / 24.332 GB |

All 150 output IDs agree across arms and repetitions, including the
terminators in both copy workloads. The numeric sequence and JSON
record are reproduced exactly. The number copy emits 70 tokens in
three verification blocks (67 accepted proposals and three bonus
tokens), and the JSON emits 44 in two blocks (42 accepted proposals).
Each uses one ordinary decode step after prefill to find a copy anchor.
In the explanation, two blocks accept four of six proposals and serve
six output tokens; 25 direct steps serve the rest. The first-token mean
is 3.785/3.812 s for numbers, 3.902/3.916 s for JSON, and 2.983/3.169 s
for the explanation. The 5.24× and 3.97× decode improvements therefore
become 3.32× and 2.52× whole-request speedups, respectively.

Earlier [width-12](streamed-lookup.jsonl) and [width-24](streamed-lookup-wide.jsonl)
screens reached 2.61× and 3.31× numeric-copy decode speedups; the latter
also reached 2.30× on JSON. The final [width-48 replay](streamed-lookup-final.jsonl)
uses bonus-confirmed width expansion and ends proposals before EOS.
The older width-12 `accepted` counter includes a verified suffix beyond
an emitted EOS; the current `accepted` and `block_tokens` count yielded
tokens, while `verified` counts proposals actually evaluated.

For serial-copy or extraction service, use `--spec --spec-k 48` with
the SSD slab. Direct decode and compact multi-request waves remain the
ordinary serving modes. The regression suite compares the continuation
after full, partial and zero acceptance with plain greedy decoding in
both the MoE and dense engines.

Reproduce with `PYTHONPATH=. python experiments/qwen_streamed_lookup_ab.py "$SLAB" --width 48 --case copy --case structured --case explain`.
