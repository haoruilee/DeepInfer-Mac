# Same-M4 llama.cpp follow-up: reduce resident Metal dispatch and weight traffic

December 18, 2026. The [previous same-machine comparisons](../night18/#same-m4-qwen3-30b-check-against-llamacpp)
establish a throughput lead for concurrent Qwen3-30B-A3B serving. This
follow-up targets single-row decode and uneven resident waves, using the
actual 4-bit Qwen weights on an M4 Air with 24 GB unified memory.

## Where the engines stand

The existing Qwen3-30B comparisons use fixed token work and identical
input IDs on an M4. DeepInfer uses MLX affine 4-bit weights; llama.cpp
b13418 uses the official GGUF Q4_K_M. Times are the best observed
complete workloads, with repeats in the linked records.

| Workload | DeepInfer (s) | llama.cpp (s) | Speed ratio |
|---|---:|---:|---:|
| 8 × 128-token continuations | 11.22 | 14.33 | 1.28× |
| 16 × 128-token continuations | 19.36 | 31.10 | 1.61× |
| 32 × 128-token loopback HTTP streams | 30.05 | 46.67 | 1.55× |
| Four warm queries over a 6,140-token document | 6.27 | 8.57 | 1.37× |

At 32 streams, the measured late rates were 145.96–146.37 versus
87.12–94.28 tokens/s. Separate short-answer accuracy was 15/16 versus
16/16. At one stream the same-checkpoint MLX-LM control reached about
50.4 tokens/s compared with DeepInfer's 53.1–53.2 tokens/s. A matched
one-slot llama.cpp result remains the next direct comparison.

## The single-row bandwidth budget

The converted checkpoint has 48 MoE layers, eight selected experts per
token, and 2,654,208 stored bytes per expert. An accounting of its actual
tensor payload ([full-depth record](full-streamed-parity.jsonl)) gives:

| Payload for one generated token | Bytes |
|---|---:|
| Selected experts, 48 × 8 × 2,654,208 | 1,019,215,872 |
| Layer-local dense tensors, including projections and router | 517,103,616 |
| Final head and norm | 175,034,368 |
| One embedding row | 1,152 |
| Total logical active weights | 1,711,355,008 |

Apple specifies [120 GB/s for this M4](https://support.apple.com/zh-cn/122209).
Reading that payload once at the advertised bandwidth corresponds to
14.26 ms per token (70.12 tokens/s). The measured 53.2 tokens/s
corresponds to roughly 91 GB/s of logical payload. This is a weight-only
reference: caches, traffic amplification, kernel dispatch, KV reads and
compute determine the actual elapsed time. Reducing launches is worthwhile
at small batch sizes; large additional gains call for weight reuse across
multiple tokens or requests.

The 48-layer BF16 GQA cache uses 98,304 bytes per sequence token
(48 layers × 4 KV heads × 128 dimensions × 2 tensors × 2 bytes).
Thirty-two 256-position sequences therefore use 0.75 GiB for their KV
values; at 8,192 positions they use 24 GiB. llama.cpp's tuned 32-slot
run used Q4 KV, while this engine used BF16. Shared document pages and
quantized or compressed KV are important for longer concurrent contexts,
which should be compared separately from short-context generation.

llama.cpp exposes fused Q/K/V conversion in its
[converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/base.py),
[grouped Metal MoE multiplication](https://github.com/ggml-org/llama.cpp/pull/13388),
and mixed prompt/decode scheduling in its
[server batching design](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md).
The implementation below applies the first idea to the existing affine-Q4
storage and reduces wide-wave routing dispatch while retaining the
quantized weight representation.

## Implemented and measured

[Resident component A/B](resident-four-layer-ab.jsonl) uses MLX 0.32.5,
layers 0–3 of the real checkpoint, the recorded prompts and teacher-forced
output IDs from the published 32-row experiment, and 88 timed decode
steps after eight warmup steps. Both arms share the resident expert slab.
The baseline uses independent original Q/K/V buffers and the earlier
generic wide Top-8 selector. Each arm is timed twice in ABBA order.
The audit compares hidden states and KV values along 96 steps.

| Rows | Baseline four-layer step (ms, two runs) | Updated (ms, two runs) | Mean speed ratio |
|---|---:|---:|---:|
| 1 | 2.249 / 1.819 | 1.774 / 1.774 | 1.15× |
| 16 | 11.011 / 11.088 | 10.966 / 10.983 | 1.007× |
| 24 | 15.746 / 15.552 | 15.699 / 15.696 | 0.997× |
| 32 | 18.462 / 18.642 | 18.413 / 18.422 | 1.007× |

All audited hidden and KV values agree exactly. A preceding four-layer
QKV screen measured 2.014/1.960 ms versus 1.763/1.765 ms at one row.
The single-row path packs the three aligned affine projections into
one weight buffer and uses one quantized matvec instead of three.
The wider matrix path keeps the individual projection views and original
reduction geometry.

The wide resident path now reuses the SIMD Top-8 slot selector at
9–32 rows. The real layer-0 route plus read-plan times were:

| Rows | Generic selector + plan (mean µs) | SIMD selector + plan (mean µs) |
|---|---:|---:|
| 16 | 227.92 | 181.24 |
| 24 | 226.61 | 179.58 |
| 32 | 247.68 | 188.08 |

Physical slots, normalized weights and plans all agree exactly.
The 16–32-row four-layer step times change by less than 1%;
the route-plan gain applies to that component.

The [full-depth streamed parity smoke](full-streamed-parity.jsonl) uses
all 48 actual layers with a 512 MiB expert slab and one cache-cleared
pass per arm. Both generate the IDs 32, 7868, 4916, 374, 264 with zero
maximum logit difference. The resident contiguous prompt cache now
also retains the final tail and first greedy token of a completed
prompt. An exact repeat of the live prompt can enter decode directly,
including when the live document exceeds the 256 MiB page-cache budget.
The regression test verifies this path with a one-byte shared-cache
budget and identical responses.

## Screening slower alternatives

The screening files preserve the component measurements used to select
the implementation. The expert tests reuse actual L00 weights and the
same layer's routes from the recorded first output tokens.

- [Packed QKV over wider matrix rows](screen-qkv-projection.jsonl):
  the one-row projection matches exactly; 32–512 flattened rows use a
  different matrix kernel with small BF16 changes. The optimized
  dispatch limits packing to the single-row decode operation.
- [Eight-row expert tile sharing](screen-expert-fanout.jsonl):
  for 32 requests, the real router selected 39 experts and the
  longest fan-out was 31 rows. Groups of four require 79 weight
  groups versus 54 with groups of eight. The wider fan-out took about
  4.12 ms per FFN versus 3.72 ms. The additional live accumulators
  increase register demand, a plausible explanation for the tradeoff.
  Groups of four with four down columns remain the faster observed configuration.
- [Native sorted and broadcast QMM](screen-native-gather.jsonl):
  at 32 rows the shared custom Q4 FFN measured about 3.74 ms,
  compared with 4.40 ms for sorted native gather and 6.73 ms for
  broadcast gather. All compared outputs agree. Sharing the
  expert weight tiles pays off for this route distribution.
- [Fusing the route plan into one workgroup](screen-fused-router-plan.jsonl):
  the candidate reproduces the four-route plans; the larger threadgroup
  and per-expert scans take longer than the SIMD selector
  followed by the existing separate plan. The production path keeps
  those two small kernels.

These component tests were run on the development M4 under its existing
desktop workload. New whole-model resident and llama.cpp timings belong
to the dedicated-machine replay; the other three lab SSH endpoints were
closed during this follow-up.

## Reproduce

```sh
PYTHONPATH=. python experiments/qwen_metal_decode_ab.py "$SLAB"
PYTHONPATH=. python experiments/qwen_streamed_qkv_parity.py "$SLAB"
```

For the next same-device single-stream measurement, use the same fixed
continuation and short-answer set in fresh processes:

```sh
PYTHONPATH=. python experiments/qwen_resident_batch_ab.py resident "$SLAB" --rows 1
PYTHONPATH=. python experiments/qwen_llamacpp_ab.py "$LLAMA_SERVER" "$GGUF" "$SLAB/tokenizer.json" llama-single.log --slots 1 --context-per-slot 256 --kv q8_0 --fit-mib 0
```

Repeat at 4, 8, 16 and 32 rows with matched prompts, KV capacity and
fixed output lengths, recording first-token time, later decode rate,
complete burst time, peak memory and the separate exact-answer checks.
