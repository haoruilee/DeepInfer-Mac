# Exact BF16 selection on M6

Tier 1 replay for [issue #12](https://github.com/haoruilee/DeepInfer-Mac/issues/12).
Apple M6, 16 GiB unified memory, internal 245 GB SSD, AC power, macOS 27.2.1,
Python 3.13, MLX 0.33.0, NumPy 2.5.5. Baseline `b98c68eb` plus this patch.
All runs use the five published captures on one machine.

Selection took 20.6%–47.1% less time than the default selector and
24.3%–34.6% less than the upstream scan4 option. Scoring dominates the
full indexer on the 256-row inputs. The clearest full-indexer gain is on the
16-row coherent input, where the auto indexer took 7.3% less time
than default (20/20 pairs) and 3.7% less than scan4 (19/20).

All measured runs matched every saved ID. Each pass across the five
captures includes 1,040 rows × 512 output positions. Peak MLX allocation
matched within each dispatcher pair, at most 4,460,233,732 bytes. MLX
allocation counters do not measure occupancy. Bands add 4 KiB of
threadgroup histogram storage and four `uint2` ranges.

## Reading the timings

Each cell gives control → bands in median milliseconds. Parentheses show
the relative change in medians, the number of pairs where bands finished
sooner and the median paired difference in milliseconds (bands minus
control). Treat small mixed changes as timing noise. A context label is
the length in the capture name. The Keys column gives the selection width.

### Default versus bands

| Context | Rows | Keys | Selection | Tiled indexer | Auto indexer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32768 | 256 | 16512 | 0.380 → 0.302 (-20.6%, 20/20, -0.109) | 5.861 → 5.756 (-1.8%, 18/20, -0.107) | 5.834 → 5.771 (-1.1%, 16/20, -0.085) |
| 262144 | 256 | 131200 | 2.015 → 1.277 (-36.6%, 20/20, -0.756) | 65.226 → 64.467 (-1.2%, 17/20, -0.859) | 65.559 → 65.137 (-0.6%, 12/20, -0.672) |
| 393216 | 256 | 196736 | 2.970 → 1.763 (-40.6%, 20/20, -1.195) | 103.702 → 102.909 (-0.8%, 12/20, -0.508) | 103.846 → 102.531 (-1.3%, 11/20, -0.603) |
| 393216-coherent16 | 16 | 196736 | 0.754 → 0.399 (-47.1%, 20/20, -0.351) | 5.168 → 4.818 (-6.8%, 20/20, -0.353) | 5.177 → 4.801 (-7.3%, 20/20, -0.356) |
| 524288 | 256 | 262272 | 3.922 → 2.275 (-42.0%, 20/20, -1.645) | 142.508 → 138.359 (-2.9%, 13/20, -2.149) | 141.561 → 139.863 (-1.2%, 14/20, -1.248) |

[Raw paired trials](raw.jsonl)

### Upstream scan4 versus bands

| Context | Rows | Keys | Selection | Tiled indexer | Auto indexer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32768 | 256 | 16512 | 0.915 → 0.692 (-24.3%, 19/20, -0.214) | 5.861 → 5.759 (-1.7%, 17/20, -0.065) | 5.845 → 5.783 (-1.0%, 17/20, -0.089) |
| 262144 | 256 | 131200 | 1.823 → 1.280 (-29.8%, 20/20, -0.545) | 68.102 → 66.798 (-1.9%, 12/20, -1.296) | 67.493 → 67.707 (+0.3%, 9/20, +0.164) |
| 393216 | 256 | 196736 | 2.678 → 1.791 (-33.1%, 20/20, -0.878) | 106.251 → 105.368 (-0.8%, 11/20, -0.208) | 103.822 → 102.598 (-1.2%, 15/20, -1.296) |
| 393216-coherent16 | 16 | 196736 | 0.579 → 0.403 (-30.5%, 20/20, -0.174) | 5.021 → 4.831 (-3.8%, 20/20, -0.182) | 5.018 → 4.830 (-3.7%, 19/20, -0.185) |
| 524288 | 256 | 262272 | 3.511 → 2.297 (-34.6%, 20/20, -1.214) | 141.141 → 139.793 (-1.0%, 11/20, -0.297) | 139.190 → 137.676 (-1.1%, 13/20, -1.461) |

[Raw scan4 pairs](scan4.jsonl). These are separate runs, so compare
within a pair. The first capture in particular has different absolute
selection times across the two runs.

## Reproduce

Run from the repository root in the project environment with no other
DeepInfer overrides set.

```sh
PYTHONPATH=. python experiments/radix_bands_ab.py --scan4 --reps 20 > scan4.jsonl
PYTHONPATH=. python experiments/radix_bands_ab.py --reps 20 > raw.jsonl
python -m pytest -q tests/test_radix_bands.py
```

Each pair alternates order after warm-up. The timer ends after `mx.eval`.
ID checks occur outside the measured region.

* `select` calls `radix_topk_sorted` on precomputed BF16 scores, with two
  warm-ups per arm. The script materializes scores in eight-row chunks.
* `tiled` and `default` call `dosa_captured_ab.measure` with one warm-up
  per arm. Timings include profiled scoring and selection. They exclude
  file loading. This replay does not measure decode or model throughput.
* `--scan4` uses `DEEPINFER_RADIX_SCAN4=1` for the control. The candidate
  sets `DEEPINFER_RADIX_BANDS=1` alone. In the dispatcher, an explicit
  scan4 request wins if both are set.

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
