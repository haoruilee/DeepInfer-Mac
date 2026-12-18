# Qwen3-30B-A3B: ordered streaming and packed expert loads

Earlier serial streamed-expert experiments. See [the 512 MiB multi-request study](../../night18/#streaming-30b-with-a-512-mib-expert-cache) for current wide-wave serving.

One 24 GiB M4 Air, unchanged 4-bit slab. Four input lists and output
lengths are from [the previous 4 GiB run](../session/new.json).
Fresh processes used 4 GiB, order old1 / new1 / new2 / old2 / packed1 /
packed2. Each row records the increase in ExpertStore bytes. Timers cover generation from IDs after model construction.

| Path | Seconds, including first prompt | Store bytes | Identical repeats |
|---|---:|---:|---:|
| c75f14e | 13.327 / 13.170 | 29,793,484,800 / 29,655,465,984 | 3/4 |
| Ordered reduction and retained lookahead | 13.291 / 13.280 | 29,700,587,520 / 29,700,587,520 | 4/4 |
| Also pack gate/up on read | 13.245 / 13.232 | 29,700,587,520 / 29,700,587,520 | 4/4 |

The old third prompt diverged, so there is no controlled evidence here
for fewer reads. All four updated runs agreed on every token. Disk
records remain separate gate/up/down components; one preadv writes
gate and up into adjacent rows of the same quantized projection.
This saves one gather per equal-bit expert group. Activation and down
projection remain separate. Resident [128-token replay](long.json):
47.62 decode tokens/s with all 384 measured IDs matching the previous
[Metal run](../session/metal.json). This is a single timing.

## Neural draft: negative result

Install the draft extra. Run
`python experiments/qwen_draft_replay.py SLAB DRAFT out.json` with
mlx-community/Qwen3-0.6B-4bit revision 73e3e38d981303bc594367cd910ea6eb48349da8.
The draft and target must have identical vocabularies. The [raw run](draft.json)
records [accepted, proposed, verification blocks] per request. Prompt
zero warms both paths. Same three 64-token requests: 5.00 s direct,
5.53 s with a four-token maximum draft. Only 96/192 token positions
matched across modes. Block verification changes BF16 rounding order; measured decode favors the default
direct. Lookup and neural drafts reduce the window on rejection and
return to pipelined decoding after three consecutive zero-accept blocks.

## Serving

A real 30B FastAPI TestClient replay (16 GiB, lookup depth 12) returned
18236 and 73294 for Alice and Bob, including the second response over
SSE, with 29 shared system tokens reused. The installed wheel also ran
four local tiny-model processes behind one HTTP gateway: all 24 requests
completed at concurrency 12, all four replicas served traffic and their
outstanding work returned to zero. This checks request routing and queue completion across four replicas.

## Document lookup with the packed engine

Run `python experiments/qwen_session_replay.py SLAB lookup.json`.
The [four-receipt replay](lookup.json) took 17.569 s without a session,
2.987 s reusing the prefix and 2.710 s with reuse plus lookup. All three
modes scored 4/4. With 3.130 s to build the session, the combined ratio
was 3.01x; warm-only 6.48x. A rejected field can immediately re-anchor
a long copy, so indexed lookup keeps the full window until three misses.
Only the neural draft pays a model pass for every additional candidate.

### Shared user document, Qwen3-30B-A3B (M4 Air, 16 GiB expert budget)

[Replay](../../../../experiments/qwen_prompt_reuse.py) sends a 96-order list
in a user message with a different question at the end. No system prompt,
draft or HTTP transport. Each hit follows a different question; each reset
clears prompt KV only, keeping weights resident. Times in seconds:

| Order | Reused tokens | First visible text | Completion | Answer |
|---|---:|---:|---:|---:|
| 11 (warmup) | 0 | 16.7997 | 17.0535 | 17241 |
| 25 | 1152 | 0.1473 | 0.3107 | 17255 |
| 25 | 0 | 7.8917 | 8.1251 | 17255 |
| 52 | 1152 | 0.1412 | 0.2904 | 17282 |
| 52 | 0 | 7.8129 | 8.0715 | 17282 |
| 83 | 1152 | 0.1326 | 0.2781 | 17313 |
| 83 | 0 | 7.9037 | 8.1490 | 17313 |

Summed reset / hit time across three pairs: 56.06× to first visible
text and 27.69× to completion. Counting the initial warmup once on both
sides gives 2.31× for four answers. The ratio measures avoided prefill within one engine.

### Resident decode and request batching vs serial execution

M4 Air, same 16 GiB slab budget. [Batch replay](../../../../experiments/qwen_batch_replay.py):
four different 24-token copy requests through the in-process chat endpoint
after warmup. Each row is one process; times in seconds. Concurrent clients
use the same replica as serial requests. Completions matched across modes.

| Serial | Concurrent | Concurrent | Serial | Throughput ratio |
|---:|---:|---:|---:|---:|
| 3.204 | 2.478 | 2.599 | 3.249 | 1.27× |
| 3.093 | 2.457 | 2.608 | 3.049 | 1.21× |

The last concurrent group split into two batches; the other three each
ran as one batch. The pooled speedup is 1.24×. This measures four-request
makespan. Run from the repository root:

    PYTHONPATH=. python experiments/qwen_batch_replay.py ~/models/qwen3-30b-a3b-slab

Separately, alternating the compiled resident decode function from 1991425
(A) and fused Top-8/slot mapping (B) on the same loaded model gave the
following post-first-token seconds for the three 128-token timed prompts
in experiments/qwen_head_to_head.py. The four complete passes preceded
a separate workload; later overlapping runs are excluded.

| Pass | Math | Chinese | Hash table |
|---|---:|---:|---:|
| A | 2.7757 | 2.7408 | 2.7710 |
| B | 2.6934 | 2.7646 | 2.9079 |
| B | 2.7064 | 2.9092 | 2.7722 |
| A | 2.7544 | 2.9088 | 2.9141 |

All outputs matched the original. 762 timed tokens per implementation
gave 45.18 vs 45.48 tok/s, within run variation. A separate packed QKV
trial fell to 42.92 tok/s and matched only 182/384 tokens; it was discarded.

### Shared Q4 Gate/Up + SiLU vs a3b1c04

On the same M4 Air, Qwen3-30B-A3B 4-bit, 16 GiB expert budget, four
concurrent rows were decoded with the same resident weights. Each user
prompt was "Copy the following numbers exactly, without explanation: "
followed by 18 consecutive integers separated by spaces, starting at
0, 1, 2 or 3. Each row generated 32 tokens. The timer starts after the
first visible token and includes the remaining 31 steps and text decoding.
The metric is aggregate decode throughput.

Alternate only the compiled resident FFN in the same process. A is
a3b1c04 and B shares Gate/Up weights across requests in Metal.
After one warmup each, the A/B/B/A times were 1.6852, 1.5951, 1.5869,
1.6627 seconds. Across 248 timed tokens per path, **74.08 → 77.94 tok/s**
(1.052×). All four strings matched across the six runs.

Each SIMD group ballots the physical slots for up to 32 routed pairs.
Only the earliest pair for a given expert computes its output channels.
It loads two 4-bit projection rows per channel, reusing them for each
matching request. A 128 KiB table maps rounded BF16 gates to MLX BF16
SiLU results. The down projection remains gather-QMM. This sharing
depends on overlap: with four rows on synthetic 2048→768 inputs, the
isolated gate/up stage took 557 → 449 µs for identical sets but
560 → 592 µs for disjoint sets. Weight sharing requires multiple routed rows; a 3 × 128-token A/B/B/A trial stayed level, favoring the existing MLX path.

### Extending sharing through Down and reducing Q4 unpack work

Compare against b97f264 on the same 24 GiB M4 Air. The Q4 kernels
multiply four activation lanes by 1, 1/16, 1/256 and 1/4096 once,
then mask corresponding nibbles in place. The bias still uses the
unscaled sum. Four-row Down reuses each physical slot across matches
and emits route-weighted FP32 partials for reduction. Single-row
Down reduces eight experts inside the threadgroup, avoiding the
global [8,2048] BF16 intermediate (32 KiB write and read per layer).
The calculation counts logical traffic.

Same four copy requests and timing boundary as above. With one warmup
per path, A/B/B/A gave 1.5983, 1.3212, 1.3243, 1.5978 seconds:
**77.60 → 93.74 aggregate tok/s (1.208×)** with identical decoded strings.
The first shared Down implementation, before rescaling activations,
was essentially flat (3.3222 vs 3.3246 s across the two measured passes).

For a single request, three timed 128-token prompts from
experiments/qwen_head_to_head.py, A/B/B/A excluding first tokens,
gave 48.17 vs 48.54 tok/s (762 timed tokens each). All token IDs
matched. The difference is too small to establish a single-stream win.

A second four-row test batched all four different-length prompts from
experiments/qwen_head_to_head.py together via slab_greedy_batch_steps,
64 tokens each. Only the compiled resident decode FFN changed. After
one warmup per path, A/B/B/A took 3.4624, 3.1893, 3.1241, 3.4336 s
after the first tokens (504 timed tokens per path). Aggregate decode
rose **73.09 → 79.83 tok/s (1.092×)**. All 256 IDs in every pass
matched the first batch.
