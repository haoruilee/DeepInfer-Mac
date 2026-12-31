# A bounded dense Top-512 for the 8 GiB M1

This is a Tier 1 experiment for [#12](https://github.com/haoruilee/DeepInfer-Mac/issues/12) based on `13205ab`. The question is how much scratch space the dense prefill indexer can save by carrying its 512 winners between panels. The answer depends heavily on the last panel.

On the three eligible captures, the new path used at most **30.16 MiB** above the live MLX inputs. At 262,272 keys, the best of the four timed in-tree controls took 527.58 / 537.60 ms and used 957.32 MiB. Streaming took **408.98 / 386.21 ms**. Directly calling the unmerged M1 Pro whole-prefix scorer on this chip was faster still, at a higher peak. See the separate dense-stage comparison below.

## Scope and algorithm

Set `DEEPINFER_M1_STREAM_TOPK=1` to opt in. The gate targets Metal on a base Apple M1, 256 query rows with 32 heads of width 128, BF16 operands, Top-512 and 65,536 through 262,272 keys in ordinary dense auto mode. The flag leaves the existing high-pressure fallback, explicit dense modes, queue, candidate paths and DoSA selection intact. There is no default change.

- Use Metal's native 8 by 8 fragment ownership, following the MMA order in [#26](https://github.com/haoruilee/DeepInfer-Mac/pull/26) and the prepacking idea in [#82](https://github.com/haoruilee/DeepInfer-Mac/pull/82). Store the four pairs for one lane next to each other. Q stays in BF16 until consumption. Only K for the current 16,384-key panel is widened to FP32. Typed BF16 input loads allow a two-byte offset.
- The first panel runs the existing radix selection. Subsequent full panels write the previous 512 scores into a prefix of the new score buffer. One radix call handles both the old winners and the current panel. Selected prefix slots map through the previous global IDs, and new slots get their global offset.
- The old winners are in increasing source position, and all precede the new keys. A discarded key already has at least 512 preferred keys in the earlier prefix. Appending a panel cannot rescue it, even on a cutoff tie. Rows with fewer than 512 visible old keys have no visible new keys. Padding IDs stay at `-1`.
- Explicit evaluation releases packed K before selection. A slab with P panels has `2P - 1` internal evaluation points. A partial last panel uses the original MLX dimensions, even at a multiple of 32, since the GEMM shape can affect cancellation at the cutoff. Its temporary products can dominate the peak.

## Full indexer replay

Base Apple M1, 8 GPU cores, 8 GiB unified memory, 251 GB internal SSD. macOS 27.2.1, Python 3.12.14, NumPy 2.6.0, MLX 0.32.4. One machine, two new processes. No model weights or SSD throughput test.

Times are median milliseconds from `run_flash_indexer` through `mx.eval(ids)`, including packing, all selections and remapping. Each arm has one warm-up per shape followed by 10 timed calls. The five arms occupy each position twice in a balanced order. The second process reverses capture, round and within-round order. Percent reduction is `100 * (1 - stream_median / best_control_median)` per row.

| Keys | Run | Block | Wide block | Queued | Chunked | Stream | Reduction |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 131,200 | Forward | 340.77 | 294.13 | 320.09 | 265.50 | 203.96 | 23.18% |
| 131,200 | Reverse | 341.35 | 293.21 | 342.74 | 266.80 | 198.85 | 25.47% |
| 196,736 | Forward | 509.66 | 436.85 | 472.31 | 403.02 | 299.63 | 25.65% |
| 196,736 | Reverse | 510.52 | 439.83 | 499.51 | 408.86 | 293.26 | 28.27% |
| 262,272 | Forward | 681.46 | 584.56 | 629.57 | 527.58 | 408.98 | 22.48% |
| 262,272 | Reverse | 680.99 | 582.72 | 669.43 | 537.60 | 386.21 | 28.16% |

The controls are `block`, `block` with `DEEPINFER_BLOCK_WIDE_REDUCE=1`, auto with `DEEPINFER_INDEXER_QUEUE=1`, and `chunked` with the default 4,096-key chunks. Chunked was the fastest control in all six rows. The stream was faster in all 60 same-round comparisons against chunked.

The harness sets `DEEPINFER_DOSA_MIN_KEYS=1073741824` in every arm to isolate dense work. The largest shape can meet the normal DoSA threshold. The unbounded tiled graph can hold about 4 GiB of BF16 dots at the largest size, so it is excluded from the timing controls on this 8 GiB machine. These measurements establish neither a speedup over automatic routing nor generation throughput.

Maximum extra MLX allocation across both runs, in MiB

| Keys | Block / wide | Queued | Chunked | Stream |
|---:|---:|---:|---:|---:|
| 131,200 | 64.56 | 1,121.16 | 899.98 | 30.16 |
| 196,736 | 96.56 | 1,276.92 | 948.48 | 30.16 |
| 262,272 | 128.56 | 1,664.85 | 957.32 | 30.16 |

Each trial records peak active MLX bytes since reset minus pre-call active bytes, with a 64 MiB allocator cache limit. Synchronization and Python garbage collection precede the snapshot outside the timer. The baseline was identical across all measured calls within each shape and process. These are allocator observations, excluding cache, system memory and unrelated processes. An earlier pilot without those steps had unsettled starting allocations, including seven negative deltas, and a smaller 18.23–20.22% timing advantage over chunked. Only the synchronized reruns are tabulated.

## Correctness and tail sensitivity

- Each primary process checks **150,994,944 full-panel BF16 words** against the original tiled scorer, executing its original einsums separately. The remaining 128 keys on each eligible capture share the original tail operation. The full references match the published Top-512 arrays.
- The three eligible captures have 393,216 output positions. Across the two runs the 60 timed stream calls match all **7,864,320** comparisons. Each in-tree control also matches. The 16-row and 16,512-key controls each run the flag once after warm-up per process, with `profile.dense_mode` asserted to be `tiled`.
- The secondary sweep crops the largest capture to 65,536 plus each of 16 remainders from 0 to 16,383, shifting visibility by the amount removed. These are derived inputs. Each has freshly computed tiled truth. Four timed calls per arm and process, with alternating order, compare only against queued. The second process reverses the length sweep and swaps the starting arm. All 128 stream calls matched and were faster than the paired queued call. Median reductions across lengths were 37.76% and 37.38%.
- At 81,919 keys the observed peak reached **275.02 MiB**. A large partial GEMM prevents treating 30.16 MiB as a bound across shapes. Only the three captured shapes get the full five-arm comparison.

## Isolating the cost of streaming

[packing.py](packing.py) times the dense stage through evaluated IDs separately. It omits outer dispatch. All arms have one warm-up and eight measured calls per shape per process. The whole-prefix controls use one radix call after scoring. The direct M1 Pro call deliberately bypasses that PR's device gate for measurement on this base M1.

- **Serial tiles** materializes each original MLX tile before concatenation to limit memory. This changes the evaluation schedule.
- **Pro direct** calls `_m1_pro_fragment_scores` from [the pinned #82 module](https://github.com/WNDDD/DeepInfer-Mac/blob/125c234fbd7740d1ec4c94156cede2bf55df9a6f/deepinfer_mac/model/flash_indexer_mlx.py) directly.
- **Mixed flat** applies this PR's layout to the entire full-panel prefix with a single Top-512 at the end. Both whole-prefix scorers are checked bitwise against serial tiles including the tail.
- **Stream** uses this PR's running Top-512 unchanged.

| Keys | Run | Serial tiles, ms | Pro direct, ms | Mixed flat, ms | Stream, ms |
|---:|:---|---:|---:|---:|---:|
| 131,200 | Forward | 423.25 | 180.69 | 177.63 | 201.62 |
| 131,200 | Reverse | 409.32 | 180.43 | 178.83 | 215.11 |
| 196,736 | Forward | 611.21 | 275.28 | 275.03 | 322.12 |
| 196,736 | Reverse | 448.65 | 276.86 | 276.39 | 290.92 |
| 262,272 | Forward | 801.52 | 364.28 | 365.48 | 421.71 |
| 262,272 | Reverse | 599.83 | 365.28 | 364.38 | 386.34 |

Peak extra MiB across the three lengths was 198.66 / 294.66 / 390.66 for Pro direct, 196.66 / 292.66 / 388.66 for Mixed flat and 30.16 for Stream in both runs. Relative to Pro direct, streaming traded **5.08–19.22% more time for 84.82–92.28% less peak extra MLX memory**. The two whole-prefix implementations are close in time. The extra selection and synchronization cost matters. The variation between processes also argues against a universal latency claim.

## Reproduce

Run from the repository root on a base M1 with the project dependencies. Leave `DEEPINFER_*` unset and run Python without `-O`. The benchmark unpacks the existing Layer 2 captures in a temporary directory.

```sh
PYTHONPATH=. python -m pytest -q tests/test_m1_stream.py
PYTHONPATH=. python experiments/m1_stream_ab.py > forward.jsonl
PYTHONPATH=. python experiments/m1_stream_ab.py --reverse > reverse.jsonl
PYTHONPATH=. python experiments/m1_stream_ab.py --tail-sweep > tails.jsonl
PYTHONPATH=. python experiments/m1_stream_ab.py --tail-sweep --reverse > tails-reverse.jsonl
```

The optional ablation requires the reviewed upstream PR module. It is outside the production dependency graph. The script checks the exact SHA-256 before import. Inspect the pinned change before running.

```sh
refdir=$(mktemp -d)
sha=125c234fbd7740d1ec4c94156cede2bf55df9a6f
git fetch --no-tags https://github.com/haoruilee/DeepInfer-Mac.git refs/pull/82/head
git show "$sha:deepinfer_mac/model/flash_indexer_mlx.py" > "$refdir/ref82.py"
probe=paper/logs/m1-bounded-panels/packing.py
PYTHONPATH=.:experiments python "$probe" "$refdir/ref82.py" > packing.jsonl
PYTHONPATH=.:experiments python "$probe" "$refdir/ref82.py" --reverse > packing-reverse.jsonl
```

Each JSONL starts with a configuration record and source hashes. Each result includes the trial order, elapsed nanoseconds, active and peak bytes, checked ID count and mismatch count. The full-indexer files also include the actual dispatch profile.

Local verification with the reference fixtures gave 665 passed, 17 skipped for other chips and two warnings. Earlier full runs hit transient loopback port collisions in unrelated multiprocessing tests. Both passed individually and the complete suite passed on retry with `pytest --ff -q -rs tests/`. The 13 focused tests also passed after isolating dispatch environment variables. Pyflakes passed on `deepinfer_mac`, `scripts`, the new tests and both probes.
