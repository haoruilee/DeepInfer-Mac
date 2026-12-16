# Expert dispatch on one M4 Air

These are two separate small benchmarks. They measure different paths and
their speedups do not multiply.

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
matched across the four replays. This checks deterministic demand, not the
relative timing of asynchronous speculative completions.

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

This fixture is sensitive to CPU dispatch. It does not measure 30B or 750B
throughput. On a separate tiny six-layer DeepSeek fixture, eight warm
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
Other batches retain the per-request CPU sampler. These small-model comparisons
do not establish throughput at 30B or 750B.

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
