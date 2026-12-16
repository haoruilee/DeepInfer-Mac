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
