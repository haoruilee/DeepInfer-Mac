# Dense indexer memory on a 16 GB MacBook Air M4

Five released Layer 2 captures from [the frontier bundle](../night18/captures/). Both arms run this patch. The baseline sets `DEEPINFER_INDEXER_QUEUE=0`, which leaves the previous dispatch intact.

The opt-in path scores groups of 32 queries (33 for a singleton tail) and keeps at most two groups pending. A full 32 × 32 × 131072 BF16 product is 256 MiB. The reduced score matrix survives until the existing radix pass. This keeps visibility, padding, ordering and tie handling in the same place. It limits outstanding work. MLX does not have a hard byte ceiling here. The original pressure fallback has priority. Candidate and short paths are unchanged.

## After merging [b98c68e](https://github.com/haoruilee/DeepInfer-Mac/tree/b98c68eb9761816d86ec96eee6cb270190164e0f)

On the 524288-prefix capture, peak MLX allocation fell **52.5%** in both runs.
The new dispatch keeps the existing block fallback, explicit dense modes, candidate
layers, M5 overrides and block pre-screening ahead of the opt-in queue. Nothing
changes unless `DEEPINFER_INDEXER_QUEUE=1` is set. Unset it to revert.

- Base M4 MacBook Air, 16 GB; Python 3.12.13, MLX 0.32.5, NumPy 2.3.5.
- One profiled warmup per arm identifies its route. Flag-off warmups all took
  `tiled`. Flag-on warmups are shown below. Timed calls do not collect profiles.
  No forced dense path or other scorer override was used.
- Four AB/BA pairs per capture at 128 MiB and eight at 512 MiB. The **120**
  measured calls returned **12,779,520** Top-512 positions; none differed from
  the published IDs or the flag-off reference. [Raw measurements](replay-b98c68e.jsonl).
- These were not idle runs: concurrent CPU work and variable system memory
  pressure. Even the two negative controls changed in median time with the
  same route. **Do not interpret the timings as a speedup.** Peak is the
  largest MLX allocation during a measured call including inputs, not system
  RAM, swap or full-model memory. This is a Layer 2 replay, not a decode test.

| Prefix | Rows | Cache MiB | On (warmup) | MLX peak MiB off → on | Peak Δ | Median ms off → on |
|---|---:|---:|---|---:|---:|---:|
| 32768 | 256 | 128 | tiled | 281.67 → 281.67 | +0.0% | 82.27 → 94.07 |
| 262144 | 256 | 128 | queued | 2213.78 → 1220.52 | -44.9% | 637.09 → 583.07 |
| 393216 | 256 | 128 | queued | 3205.11 → 1432.03 | -55.3% | 1000.63 → 835.89 |
| 393216 | 16 | 128 | tiled | 252.36 → 252.36 | +0.0% | 50.49 → 35.17 |
| 524288 | 256 | 128 | queued | 4253.11 → 2019.93 | -52.5% | 1484.86 → 1351.53 |
| 32768 | 256 | 512 | tiled | 281.67 → 281.67 | +0.0% | 37.77 → 47.46 |
| 262144 | 256 | 512 | queued | 2213.78 → 1660.73 | -25.0% | 880.19 → 747.63 |
| 393216 | 256 | 512 | queued | 3213.11 → 1555.92 | -51.6% | 1251.70 → 734.55 |
| 393216 | 16 | 512 | tiled | 252.36 → 252.36 | +0.0% | 179.56 → 109.37 |
| 524288 | 256 | 512 | queued | 4253.11 → 2019.93 | -52.5% | 2608.83 → 1179.27 |

Run from the repository root in an MLX environment with no dispatch overrides:

```sh
PYTHONPATH=. python experiments/queued_indexer_ab.py --repeats 4 --cache-mib 128
PYTHONPATH=. python experiments/queued_indexer_ab.py --repeats 8 --cache-mib 512
python -m pytest -q tests/test_queued_scores.py tests/test_flash_indexer.py
```

The optional `--dense-only` switch raises the sparse admission threshold in
both arms for a diagnostic run. It was **not** used for the table above.

## Historical results only — before the upstream dispatch changes

[Original patch d5e5ef3](https://github.com/windsup516/DeepInfer-Mac/tree/d5e5ef3f55fa486921e44dd34d9de65e46ef5222)
on [b0653c3](https://github.com/haoruilee/DeepInfer-Mac/tree/b0653c3b161e29311e22c81afa910d25062961f4).
These numbers and cache settings should not be pooled with the new runs.

- Apple M4, 10 GPU cores, 16 GB unified memory, internal SSD with a 494.4 GB system container, external power attached. macOS 27.2 (26B123), Python 3.12.13, MLX 0.32.5, NumPy 2.3.5.
- Use one warmup per arm per capture and eight measured calls per arm. Alternate AB and BA pairs. Time from entry to `run_flash_indexer` through evaluation of its result. Compare every Top-512 position to both the published index array and the flag-off reference after timing.
- Peak is the largest reported MLX allocation in the measured calls, including live inputs, in MiB. It does not measure OS residency, SSD traffic, or swap. The time column reports medians in ms. Input materialization and verification are outside the timer.
- Both cache settings together cover 160 measured calls and 17,039,360 returned indices. All agreed. The short and coherent controls show timing variation even without a path change. The machine was under variable background load and had limited power input. Treat the peak reductions as the main result. A speedup did not reproduce across cache settings at the longest prefix.
- An earlier 16-row, four-group prototype using 16,384-key tiles had a 22.9% slowdown at 524288 with a concurrent CPU simulation. It was discarded. The final paired measurements below exclude that workload. No full checkpoint was loaded and no end-to-end throughput gain is claimed.

### Original measurements

| Prefix | Rows | Cache MiB | Median ms off → on | Time Δ | MLX peak MiB off → on | Peak Δ |
|---|---:|---:|---:|---:|---:|---:|
| 32768 | 256 | 512 | 65.73 → 65.49 | -0.4% | 281.67 → 281.67 | +0.0% |
| 262144 | 256 | 512 | 556.64 → 503.13 | -9.6% | 2213.78 → 692.27 | -68.7% |
| 393216 | 256 | 512 | 928.99 → 880.22 | -5.2% | 3213.11 → 1291.92 | -59.8% |
| 393216 | 16 | 512 | 85.07 → 73.54 | -13.6% | 252.36 → 252.36 | +0.0% |
| 524288 | 256 | 512 | 1486.36 → 1147.55 | -22.8% | 4253.11 → 1380.25 | -67.5% |
| 32768 | 256 | 1024 | 64.59 → 62.99 | -2.5% | 281.67 → 281.67 | +0.0% |
| 262144 | 256 | 1024 | 615.05 → 562.49 | -8.5% | 2213.77 → 700.26 | -68.4% |
| 393216 | 256 | 1024 | 1144.62 → 1032.50 | -9.8% | 3213.11 → 1315.95 | -59.0% |
| 393216 | 16 | 1024 | 69.11 → 72.93 | +5.5% | 252.36 → 252.36 | +0.0% |
| 524288 | 256 | 1024 | 1680.50 → 1729.29 | +2.9% | 4253.11 → 1396.26 | -67.2% |

### Reproduce on d5e5ef3

Run from the repository root in an MLX environment. The script unpacks the bundled captures to a temporary directory. Raw measurements are in [comparison512.jsonl](comparison512.jsonl) and [comparison1024.jsonl](comparison1024.jsonl).

```sh
PYTHONPATH=. python experiments/queued_indexer_ab.py --repeats 8 --cache-mib 512
PYTHONPATH=. python experiments/queued_indexer_ab.py --repeats 8 --cache-mib 1024
python -m pytest -q tests/test_queued_scores.py tests/test_flash_indexer.py
```

To opt in outside the replay, set `DEEPINFER_INDEXER_QUEUE=1`. Unset it to restore normal dispatch. Eligibility is restricted to standard BF16 dense scores with 32 heads of width 128, more than 33 rows and a projected score allocation of at least 1 GiB.
