# Expert dispatch on one M4 Air

Earlier component study. For matched real-model demand leasing and streamed request measurements, see [the December 17–18 results](../night18/).

These are separate small benchmarks. Each benchmark measures a different path under its own conditions.

## Full slab, synthetic reads

[Store timings](store.json) cover 128 synchronous `get_slots` requests per
width on a full 1,536-slot cache. The 16 layers each have 192 synthetic
16 KiB expert records. Misses cause real reads; this small record size
emphasizes host overhead. No transformer evaluation is timed. Each sweep
samples without replacement within a request. The default cycle policy
runs on the same access sequence in both versions.

| Experts requested together | Misses | Before, ms | Group selection, ms | Ratio of summed times |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 69 | 32.04 / 31.64 | 32.02 / 30.91 | 1.01x |
| 8 | 516 | 234.89 / 237.47 | 68.04 / 67.84 | 3.48x |
| 16 | 1,025 | 473.78 / 473.09 | 76.92 / 77.90 | 6.12x |

The old allocator ranked candidates after each miss. In a group, the sweep
position and reuse rates are fixed. The new allocator ranks once per eligibility
tier, retaining LRU tie order. It still recomputes partition quotas after each
replacement. All 3,200 returned slot IDs, miss counts and final LRU lists
matched across the four replays. This checks deterministic demand with separate asynchronous completion timing.

Run from the repository root with the project environment activated:

```bash
d=$(mktemp -d)
git archive 492af60 deepinfer_mac | tar -xf - -C "$d"
for run in old1 new1 new2 old2; do
    case "$run" in old*) src="$d";; *) src="$PWD";; esac
    PYTHONPATH="$src" python experiments/store_replay.py "$d/$run.json"
done
```

## Fully resident Qwen MoE, synthetic weights

`python experiments/resident_replay.py` runs the same seven-layer test model
with 112 cached experts and no timed reads. The control uses the ordinary
host router with every expert already cached. The candidate routes and
groups on the GPU. Each mode runs eight times in alternating ABBA blocks
after warmup. All 32 generated token IDs match on each repetition. The
[raw samples](resident.jsonl) give first token, remaining 31 tokens and
total in seconds. Medians are computed independently.

| Mode | First token | Next 31 | Total |
| --- | ---: | ---: | ---: |
| Host | 5.50 ms | 107.78 ms | 113.56 ms |
| Device | 1.79 ms | 37.76 ms | 39.45 ms |

This small fixture isolates CPU dispatch costs. On a separate tiny six-layer DeepSeek fixture, eight warm
32-input/16-output requests took 1.56–1.59 s before and 1.56–1.57 s after
the host changes; no material end-to-end gain was observed there.

## Pipelined generation and greedy serving

[Paired runs](pipeline.json) compare commit `7ab328a` against the next
revision on the same M4 Air, in old/new/new/old process order. Each speedup
is the sum of the two old times divided by the sum of the two new times.

| Workload | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Resident Qwen, 32 tokens, median ms | 37.26 / 40.93 | 25.10 / 24.84 | 1.57x |
| DeepSeek scheduler, eight four-row batches, total s | 1.460 / 1.424 | 1.145 / 1.208 | 1.23x |

The Qwen fixture above now compiles the single-row routed feed-forward
operation. After the first token, the GPU consumes its own greedy IDs one
step ahead of the host. Closing a stream early waits for that pending step.
The timing includes prefill and decode on a warm slab. Each run checks
generated IDs against the ordinary host router.

The DeepSeek fixture measures the scheduler from admission through the last
token, including model execution but excluding HTTP. Each batch uses four
different prompts of 12–15 tokens and generates 12 tokens per row. All 384
measured token IDs matched across runs. The online sampler returns only IDs
for batches with greedy decoding, the default blacklist and no logprob request.
Other batches retain the per-request CPU sampler. The comparisons measure small-model dispatch.

To reproduce, use the same project Python environment for both revisions:

```bash
d=$(mktemp -d)
git archive 7ab328a scripts deepinfer_mac tests experiments/resident_replay.py | tar -xf - -C "$d"
python experiments/tests/make_tiny.py "$d/tiny"
for tag in old1 new1 new2 old2; do
    case "$tag" in old*) src="$d";; *) src="$PWD";; esac
    python "$src/experiments/resident_replay.py" > "$d/$tag.log"
    PYTHONPATH="$src" python experiments/greedy_replay.py "$d/tiny" > "$d/$tag.json"
done
```

For Qwen use the line with `resident: true`; for DeepSeek exclude the
`warmup` row, compare each token list and sum the `seconds` fields.

## Joint Qwen replay: separate the engine change from batching

On the M4 Air, switching from host routing at 492af60 to resident routing
cut elapsed time **5.26x at batch eight**. Moving from the old serial loop
to the new batch API cut time **38.34x** for the same number of requests
and output tokens. That second comparison changes the batch width. It
measures throughput with eight ready requests.

[Raw times and generated IDs](joint/) cover two processes per engine,
each with one untimed warm-up pair and four measured pairs, alternating
serial and batch order. Each trial uses eight independent 30-token inputs
and 32 greedy output steps per input. Both processes replay the same seed.
Rates divide 2,048 output tokens by summed seconds including prefill, KV
setup and delivery of IDs to Python. No tokenization, loading or server
queueing is timed. Both slabs remained fully resident after warm-up.

| Path | Serial seconds (runs 1 / 2) | Batch seconds (runs 1 / 2) | Serial tok/s | Batch tok/s |
|---|---:|---:|---:|---:|
| Host, 492af60 | 4.3971 / 3.9737 | 0.6377 / 0.5103 | 245 | 1,784 |
| Resident, direct small-group decode | 0.8722 / 0.8266 | 0.1096 / 0.1087 | 1,206 | 9,381 |
| MLX-LM 0.32.2 | 1.1018 / 1.1614 | 0.1615 / 0.1818 | 905 | 5,965 |

At each fixed width the two DeepInfer versions matched on all 1,024
generated IDs per replay. Across widths only 23/32 sequences matched
(972/1,024 IDs). MLX-LM and resident DeepInfer matched on 19/32 batched
sequences (965/1,024 IDs). All paths repeated their own IDs in run two.
The 1.57x batched rate ratio against MLX-LM is a timing comparison on
a synthetic seven-layer 4-bit MoE with all 112 experts in memory. The [30B comparisons](../qwen_h2h/) use the actual checkpoint.
MLX-LM uses its model and prompt cache with a one-step-ahead greedy loop.

Use `slab_greedy_batch_steps(model, prompts, count, resident=True)` for
fixed-length output. Each step returns IDs in input order and device
logits shaped [batch, vocabulary]. Keep enough cache for every expert.
Up to 64 routed pairs per resident prefill or decode step, each row directly indexes its
experts and reduces locally. Larger waves retain slot sorting. Equal
prompts by length (at least 16 tokens each, at most 256 tokens total)
share projections but keep independent causal attention. Shorter or
unequal lengths keep per-sequence projections to avoid changing the
quantized kernel for short rows. Beyond 256 input tokens the bounded
prefill path feeds the same resident decode.

Reproduce with MLX 0.32.4 and MLX-LM 0.32.2 in the project environment:

```bash
d=$(mktemp -d)
git archive 492af60 scripts deepinfer_mac tests | tar -xf - -C "$d"
for key in host1 resident1 mlx-lm1 mlx-lm2 resident2 host2; do
    engine=${key%?}
    src=.
    if [ "$engine" = host ]; then src="$d"; fi
    python experiments/joint_replay.py "$src" "$d/$key.json" --engine "$engine"
done
```
