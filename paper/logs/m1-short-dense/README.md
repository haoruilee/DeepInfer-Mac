# One visible row on base M1

This is an isolated, exact Layer 2 replay for [#12](https://github.com/haoruilee/DeepInfer-Mac/issues/12).
It measures one query at a time on an Apple M1 with 8 GPU cores, 8 GiB unified memory and
a 251 GB internal SSD on AC power. macOS 27.2.1, Python 3.12.14, MLX/MLX Metal 0.32.4,
NumPy 2.6.0. The inputs came from the project's [M4 captures](../night18/captures/).
The M1 did no checkpoint inference. No tokens/s or SSD result is implied.

## Two independent changes

* The block scorer used a `uint4` load to stage Q. An otherwise contiguous BF16 view
  starting at byte 2 need not satisfy that alignment. For a one-hot query at 65,537 keys
  with just the last key nonzero, the original score for that key went from 1 to 0
  and ID 511 replaced 65,536. Both logs record the original failure as
  `event=offset, arm=stock, layout=view, exact=false`. Loading the eight BF16 elements
  directly fixes that case. This fix applies to the shared `_score_blocks_kernel`
  even with the new flag off. Other kernels have separate staging code.
* `DEEPINFER_M1_SHORT_DENSE=1` is opt-in on the base M1 only. It reuses the dense32
  scorer from #26/#31 with one SIMD group per tile and no query packing. For
  `n = 32m + r`, a partial final tile reads the last 32 keys and writes only the
  last r scores. There is one writer per key, no padding, second kernel or score
  concatenation. The existing radix selector runs unchanged. The gate requires
  one unmasked BF16 row, 32 heads of width 128, Top-512, auto dense mode, Metal
  GPU and 65,536–262,272 **visible** keys. The default dispatch is unchanged.

## Measurements

Each of the 256 rows at each prefix was replayed separately in the forward run.
For all 768 calls we compared all 151,044,096 visible BF16 score words against
the original scorer and all 393,216 ordered IDs against both the original
indexer and the published IDs. All matched on stock inputs, including every
residue modulo 32. The run checks the actual dispatcher via its profile outside
the timed section. The second process reverses prefix, selected row and initial
A/B order. It checks the nine timed rows again.

The nine measurements use zero-based rows 255, 253 and 238 at each prefix.
All arms use identical evaluated inputs, six warm-up pairs and 32 measured
pairs per shape. Each pair alternates AB or BA. The timer covers invocation
through `mx.eval`, excluding input construction, environment changes and result
checks. Every timed result was checked. The figures are the median across
shapes of the median paired wall-time reduction `100 * (1 - B/A)`.
Positive values favor B. Times vary substantially on this shared host.

| Compared work | A | B | Forward | Reverse | B wins out of 288, F / R |
|---|---|---|---:|---:|---:|
| Scoring | Original | M1 | 47.99% | 48.54% | 263 / 270 |
| Full indexer | Original | M1 | 42.71% | 40.81% | 262 / 252 |
| Full indexer | Original with #36 wide reduction | M1 | 29.61% | 26.09% | 241 / 228 |
| Full indexer | Fixed default | M1 | 31.60% | 38.75% | 256 / 255 |
| Scoring | Original | Fixed default | −0.96% | −0.21% | 149 / 139 |
| Full indexer | Original | Fixed default | 1.45% | −2.03% | 146 / 130 |
| Scoring | Original dense32 helper with separate tail | M1 | 6.41% | 4.22% | 177 / 172 |

The last comparison calls the original unpacked short-row helper directly as
an ablation. It never pretends the device is an M4. The tail change alone
was as low as −0.64% on one reverse-run shape. The default-path change has
mixed timing and is justified by correctness. No default speedup is claimed.

| Prefix | Visible keys | Full indexer forward, ms (stock / M1) | Reverse, ms (stock / M1) | Peak reduction |
|---:|---:|---:|---:|---:|
| 262144 | 131191 | 2.73 / 1.45 | 3.41 / 2.30 | 80 KiB |
| 262144 | 131199 | 2.83 / 1.46 | 2.73 / 1.54 | 80 KiB |
| 262144 | 131200 | 2.01 / 1.50 | 2.00 / 1.60 | 80 KiB |
| 393216 | 196727 | 4.14 / 2.47 | 3.70 / 2.05 | 112 KiB |
| 393216 | 196735 | 4.05 / 2.11 | 3.71 / 2.18 | 112 KiB |
| 393216 | 196736 | 4.37 / 3.09 | 3.75 / 2.77 | 112 KiB |
| 524288 | 262263 | 4.93 / 2.78 | 5.86 / 3.30 | 144 KiB |
| 524288 | 262271 | 5.48 / 3.28 | 5.13 / 2.65 | 144 KiB |
| 524288 | 262272 | 4.18 / 3.36 | 3.57 / 2.72 | 144 KiB |

Times here are per-arm medians. Peak reduction is the difference of the
maximum per-arm extra MLX bytes after subtracting live memory just before
each call. The MLX allocator cache limit was 96 MiB. System RAM is separate.
Five other rows in each timing series have `cropped=true`. They use synthetic
visibility limits of 65,536, 65,537, 81,919, 98,304 and 114,703 on row 255 of
the smallest M4 prefix and compare to stock only for their expected IDs.
Their full-indexer paired medians were 29.90% and 29.02% against stock.
They are excluded from both tables and from the published-ID count.

## Reproduce

Run from the repository root with its dependencies installed, on an actual
base M1 with no DEEPINFER overrides. The script verifies the baseline digest.
Tests exercise the scorer on Metal even where production dispatch stays off.

```sh
baseline=$(mktemp -d)
git show 13205ab504733acaede645abb7767fc522b23395:deepinfer_mac/model/flash_indexer_mlx.py > "$baseline/original.py"
PYTHONPATH=. python experiments/m1_short_dense_ab.py "$baseline/original.py" --pairs 32 --warmup 6 --all-rows > forward.jsonl
PYTHONPATH=. python experiments/m1_short_dense_ab.py "$baseline/original.py" --pairs 32 --warmup 6 --reverse > reverse.jsonl
python -m pytest -q tests/test_m1_short.py tests/test_flash_indexer.py -k 'm1 or two_byte_offset_q or offset_queries'
```

The [forward](forward.jsonl) and [reverse](reverse.jsonl) files contain the
configuration, one-hot controls, per-pair times in microseconds and peak
deltas in bytes, win counts, per-shape medians and verification totals.
