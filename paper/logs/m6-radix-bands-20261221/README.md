# M6 banded BF16 selection replay

Tier 1 for #12 at `c33b5669` plus this patch, 2026-12-21. Apple M6, 16 GiB
unified memory, internal 245 GB SSD, AC power, macOS 27.2.1, Python 3.13,
MLX 0.33.0, NumPy 2.5.5. A single machine, with no checkpoint or SSD
streaming in the timed region.

## Result

All returned positions matched the five published reference arrays (1,040
queries × 512 positions) in every measured run. The 16-query capture had
the clearest dispatcher improvement. Selection got faster on all five,
but scoring dominates most full replays. On the largest capture the default
dispatcher was essentially flat. Leave the option off by default.

Each cell shows median ms off → on, change in median time and the number
of pairs in which on took less time. Lower times are better. Capture names
give the context length, not the number of keys.

| Capture | Queries | Keys | Selection | Tiled dispatcher | Auto dispatcher |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32768 | 256 | 16512 | 0.373 → 0.274 (-26.6%, 19/20) | 6.353 → 6.244 (-1.7%, 17/20) | 6.267 → 6.181 (-1.4%, 14/20) |
| 262144 | 256 | 131200 | 2.080 → 1.337 (-35.7%, 20/20) | 70.494 → 70.389 (-0.1%, 12/20) | 70.671 → 69.924 (-1.1%, 15/20) |
| 393216 | 256 | 196736 | 3.055 → 1.892 (-38.1%, 20/20) | 114.060 → 113.138 (-0.8%, 13/20) | 112.047 → 109.934 (-1.9%, 13/20) |
| 393216-coherent16 | 16 | 196736 | 0.746 → 0.400 (-46.3%, 20/20) | 5.364 → 4.997 (-6.8%, 19/20) | 5.361 → 4.998 (-6.8%, 20/20) |
| 524288 | 256 | 262272 | 3.968 → 2.427 (-38.8%, 20/20) | 149.787 → 149.420 (-0.2%, 13/20) | 148.325 → 148.419 (+0.1%, 11/20) |

[Raw JSONL](raw.jsonl) includes individual times and mismatch counts.
Each dispatcher pair also agreed on peak MLX bytes, at most 4,460,233,732.
The banded kernel uses an extra 4 KiB of threadgroup histogram storage
and four uint2 ranges. MLX allocation counts do not measure occupancy.

## Reproduce

From the repo root in the project environment, with no other DeepInfer
overrides set:

```sh
PYTHONPATH=. python experiments/radix_bands_ab.py --reps 20 > replay.jsonl
python -m pytest -q tests/test_radix_bands.py
```

* `select` calls `radix_topk_sorted` on the same precomputed BF16 scores,
  with two warm-ups per arm. The scores are materialized in 8-row chunks.
* `tiled` and `default` each use the existing `dosa_captured_ab.measure`
  harness, one warm-up per arm. These include the profiled indexer call,
  score generation and selection. They exclude file loading.
* Each pair alternates order every repeat. The timed call ends after
  `mx.eval`. Comparisons to the saved IDs happen after timing. The only
  switch within a pair is `DEEPINFER_RADIX_BANDS=0` vs `1`. Small differences
  can reflect timing noise. This measures neither decode nor model throughput.

## Why the output order is unchanged

Each SIMD group owns one contiguous, ordered range. At the cutoff, the
group knows its strict winner count from the high and low histograms and
its tie count from the cutoff bin. The starting offset is the number of
earlier strict winners plus earlier ties capped at the row's tie budget.
Ties within the group consume the remaining budget in position order.

The low pass reuses the second histogram bank to store the maximum key of
each complete 128-key tile, up to 512 tiles per group. Only maxima strictly
below the cutoff permit a skip. Later tiles and partial tails are scanned.
A negative-infinity cutoff keeps the original padding scan. Only rows in
batches of at least 16, widths 16,384–524,288 and effective k ≤ 512 are
eligible. Smaller decode requests retain the existing partition policy.
