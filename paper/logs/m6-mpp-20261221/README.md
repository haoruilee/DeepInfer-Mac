# Prefill on the base Apple M6

On this 16 GiB Mac, the largest Tier 1 indexer replay took 26.584 ms with `DEEPINFER_M6_MPP=1` and 142.711 ms by default. All 532,480 ordered positions across the five captures matched the stored IDs and the default replay in every measured round. The switch defaults to off.

This uses [darkfulqy's fused MPP scorer](https://github.com/haoruilee/DeepInfer-Mac/pull/16) and [Rienzi0's exact tiles](https://github.com/haoruilee/DeepInfer-Mac/pull/20) from `b98c68eb`. The contribution here is the base M6 dispatch, measurements, and parity coverage. Both Metal kernels and the M5 gates are unchanged.

## Full indexer replay

Each arrow goes from the default auto policy to the same policy with M6 MPP enabled. The timer covers `run_flash_indexer` through `mx.eval`. Each capture has one warm-up per arm and 20 pairs with alternating order. The memory column reports the maximum of the per-call MLX peak counters. This includes live inputs and reference arrays. It measures neither process RSS nor the footprint of a loaded model.

| Capture | Queries × keys | MPP path | Median ms | Time saved | Pairs faster | Peak MLX MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| m3-layer2-32768 | 256 × 16,512 | dense | 6.352 → 2.191 | 65.5% | 20/20 | 282.2 → 16.2 |
| m4-layer2-262144 | 256 × 131,200 | tiles | 66.245 → 14.438 | 78.2% | 20/20 | 2,214.2 → 49.3 |
| m4-layer2-393216 | 256 × 196,736 | tiles | 103.199 → 20.281 | 80.3% | 20/20 | 3,213.6 → 67.3 |
| m4-layer2-393216-coherent16 | 16 × 196,736 | dense | 5.173 → 2.194 | 57.6% | 20/20 | 252.4 → 54.3 |
| m4-layer2-524288 | 256 × 262,272 | tiles | 142.711 → 26.584 | 81.4% | 20/20 | 4,253.6 → 88.7 |

The first, untimed correctness check compares the **dense MPP scorer** against `_dense_slc_scores` in chunks of eight query rows, including invisible keys. All 158,468,096 BF16 payloads matched as unsigned 16-bit integers. For **exact tiles**, the check covers the final ordered Top-512 IDs. There is no intermediate score comparison inside that kernel. Each recorded trial includes mismatch counts against both the captured IDs and the first default run in [replay.jsonl](replay.jsonl).

## Choosing between dense MPP and exact tiles

The small batch matters. On a 16-row prefix with 196,736 keys, exact tiles took 33.0% longer than dense MPP plus radix. With 256 rows at the same width, tiles saved 17.8%. The table shows change in median time from dense MPP to tiles. Negative values favor tiles. **Bold** marks shapes routed to tiles by this patch.

| Rows | 16,512 | 32,768 | 65,536 | 98,304 | 131,200 | 196,736 | 262,272 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | +152.5% | +88.2% | +53.3% | +51.1% | +38.5% | +33.0% | +29.9% |
| 32 | +120.4% | +66.5% | +31.8% | +28.0% | +13.6% | +7.4% | +0.6% |
| 64 | +101.7% | +45.5% | +13.2% | +4.5% | -3.1% | **-7.7%** | **-11.1%** |
| 128 | +92.0% | +38.2% | +6.2% | -1.9% | **-8.9%** | **-14.4%** | **-17.2%** |
| 256 | +81.7% | +32.9% | +1.8% | -7.6% | **-13.0%** | **-17.8%** | **-19.8%** |

These are leading rows and key prefixes from `m4-layer2-524288.npz`. Visibility is capped at the prefix width. Both arms run directly with two warm-ups and 11 measured pairs, alternating first position. Every result is synchronized and checked against ordered dense MPP IDs outside the timer. [crossover.jsonl](crossover.jsonl) contains the timings. Prefixes share data, so this sweep describes a workload on one machine. The boundaries below are conservative heuristics.

- From 128 through 256 rows, switch to tiles at 131,072 keys.
- From 64 through 127 rows, switch at 196,608 keys.
- Use dense MPP for other eligible shapes. This leaves a small win at 64 × 131,200 and a larger one at 256 × 98,304 on the table in exchange for keeping the existing lower bound for the long tile path.

## Scope and reproduction

This requires the GPU reported as `Apple M6`, `auto` or `tiled` mode, BF16 inputs with 32 heads of width 128, Top-512, 16–256 rows, and 16,384–262,272 keys. Candidate passes, block prescreening, and slabs under memory pressure keep their existing dispatch. Look for `m6_mpp_dense` or `m6_mpp_tiles` in `profile["dense_mode"]`. Unset the flag to restore the default.

I used AC power, macOS 27.2.1, Python 3.13, MLX 0.33.0, NumPy 2.5.5, and a 512 MiB MLX cache limit. Run from the repository root with the checkout on this branch, the test dependencies installed, and all `DEEPINFER_` overrides unset. The replay reads the repository's captures without model weights.

```sh
PYTHONPATH=. python experiments/m6_mpp_ab.py --reps 20 > replay.jsonl
PYTHONPATH=. python experiments/m6_mpp_ab.py --crossover --reps 11 > crossover.jsonl
PYTHONPATH=. python -m pytest -q tests/test_m6_mpp.py
```

Only the base M6 was measured. The results quantify indexer latency for captured inputs. End-to-end throughput, pressure behavior with a resident model, and other devices need separate measurements.
