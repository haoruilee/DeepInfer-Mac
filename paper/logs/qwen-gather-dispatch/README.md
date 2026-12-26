# Sorted `gather_qmm` over a slab: the kernel MLX picks follows the cache size

Qwen3-30B-A3B, 256 rows, greedy, MLX 0.33.0, base `cfabcb3`. M1 MacBook Pro (13-inch, fan, 16 GiB) and M4 MacBook Pro
(fan, 24 GB), 2026-12-26. The tables cited below (`tables.md`, every run), the logs, IOReport traces, token arrays,
kernel timings and checks are on the fork branch
[`gather-dispatch-data`](https://github.com/kangtegong/DeepInfer-Mac/tree/gather-dispatch-data/paper/logs/qwen-gather-dispatch).

## Mechanism

`GatherQMM::eval_gpu` (MLX 0.33.0, `mlx/backend/metal/quantized.cpp`) gives a launch with one row per pair the batched
kernel `gather_qmm_rhs` only when it has at least 16 pairs, sorted indices and `B / E >= 4`, where `B` is the number of
pairs and `E` the number of matrices in the weight array. Otherwise every pair is its own vector product (`gather_qmv`).
The source marks both thresholds as still to be tuned.

The streamed group loop (`QwenSlabLayer.ffn_forward`) passes `slab.moe_projections()`, the whole slab, so `E` is the
cache's slot count: 121 at 0.3 GiB, 242 at 0.6, 809 at 2. A group of up to 16 experts on a 256-row wave carries
224 / 480 / 701 pairs (p10 / p50 / p90 at 0.6 GiB), so the batched kernel is lost as the cache grows. The engine already
handles this for resident prefill (`resident_projections` exposes the layer's run of slots for that reason) and for a
single-group streamed prefill; streamed groups in general and wide resident decode pass the whole slab.

## The option

`DEEPINFER_QWEN_GATHER_WINDOW=1` (default off). In a wave of 64 rows or more, the width from which resident prefill
already takes its window, every streamed group hands MLX a launch it batches: the group's slot span as a view when that
satisfies the rule, otherwise its distinct slots gathered into a compact array; a group with under 16 pairs or under
four pairs per slot repeats its pairs and keeps one copy of each result. Resident decode of that width takes the layer's
window as resident prefill does. Narrower waves are untouched.

The batched kernel gives a (row, slot) pair the same bits whatever else is in the launch: repeated, alone, or with only
its own slot (`no_model_checks.py` on both Macs, and `tests/test_qwen_gather_window.py`). So with the option the result of
a wide wave does not depend on the cache size. In the 7-layer test model the logits at three cache sizes are
bit-identical with the option and equal those the smallest cache gives as is; as is they differ between cache sizes.

`pytest -q`: 422 passed, 11 skipped with the option unset and with it exported (the 11 need the DeepSeek reference, which is
not installed here).

## What was measured

**Kernel alone** (`scripts/bench_gather_dispatch.py`, table 1). One Qwen projection, 256 pairs over 16 experts: 64 → 65
slots takes 1.65 → 5.03 ms on the M1 and 1.01 → 2.32 ms on the M4; at 1024 pairs, 256 → 257 slots takes 6.5 → 19.1 ms
and 2.6 → 8.0 ms. A 16-slot view of the same array stays at the batched time whatever the slab size; gathering 16 slots
spread over the array, copy included, takes 2.6 / 3.9 / 6.6 ms on the M1 and 1.4 / 1.9 / 2.9 ms on the M4 at
256 / 512 / 1024 pairs. The two kernels round differently (bfloat16): the results differ by up to 0.6 % of the largest
value. For one fixed input each kernel gives the same bits on the M1 and on the M4.

**Launches in the engine** (M1, tables 2 and 2b). As is, the share of (row, expert) pairs on the batched kernel is
97.5 % at 0.15 GiB, 62–63 % at 0.3, 10 % at 0.45, 1.3–1.7 % at 0.6, 0 % at 0.9 and 2 GiB. From 0.3 GiB up a group's slots
are spread over most of the slab (span p50 199 of 242 at 0.6 GiB), so a view alone would recover 5–24 % more. With the
option every launch is batched: 5,274 of 5,274 at 0.15 GiB, 4,966 of 4,966 at 0.6 and at 4 GiB, with 58–114 repeated
pairs among 2.36 million.

**One Mac** (table 3). M1 rows are 10-step runs of the committed file, M4 rows the second half of 24-step runs.

| | cache GiB | tok/s as is | tok/s on | GPU J/step as is → on | GPU MHz while busy as is → on | expert reads GB/s as is → on |
|---|---|---|---|---|---|---|
| M1 | 0.15 | 54.7–57.8 | 58.7 | 14.4–14.8 → 13.5 | 1038–1053 → 1025 | 1.85–1.95 → 1.96 |
| M1 | 0.3 | 60.0–62.5 | 66.2–66.5 | 28.1–29.1 → 14.4–14.6 | 1274–1275 → 1062–1085 | 1.98–2.06 → 2.19–2.20 |
| M1 | 0.6 | 51.2–53.8 | 69.0–69.2 | 39.6–41.4 → 14.9–15.4 | 1276–1277 → 1120–1150 | 1.61–1.69 → 2.20 |
| M1 | 2 | 55.8–58.1 | 78.5–80.7 | 40.4–41.1 → 16.1–16.7 | 1277 → 1209–1224 | 1.47–1.54 → 2.08–2.12 |
| M1 | 4 | 60.4–60.6 | 98.8–99.4 | 39.5–40.8 → 17.0–17.5 | 1277 → 1275 | 1.16 → 1.87–1.88 |
| M4 | 0.6 | 66.5 | 63.3 | 12.7 → 4.9 | 929 → 453 | 2.09 → 1.97 |
| M4 | 4 | 122.3 | 105.2 | 25.9 → 5.8 | 1571 → 785 | 2.29 → 1.90 |

As is, the M1 is fastest at 0.3 GiB among 0.15–2 GiB (the non-monotonic curve in PR #39): above it the GPU does 1.4
times the work per step (29 → 40 J) on the per-pair kernel. With the option the curve is monotonic and every cache size gives the same tokens (below).

What a Mac gains is set by how far it is from its expert read rate. No run on either Mac read experts faster than
2.2 GB/s (M1) and 2.5 GB/s (M4). As is the M1 waits for its GPU, 87–99 % busy at its top clock from 0.45 GiB up, and
reads at 1.2–1.7 GB/s; with the option it reaches 2.2 GB/s at 0.3 and 0.6 GiB, where its GPU clock starts to fall
(1062–1150 MHz), and at 4 GiB it is still on its GPU (+64 %). The M4 as is already reads at 2.1–2.3 GB/s. There the
saving does not become time: the GPU's busy time per step stays where it was (3.21 → 3.18 s at 0.6 GiB, 1.89 → 1.97 s
at 4 GiB) while its clock halves, the blocking read wait grows by 0.21 and 0.39 s a step, and the run is 5–14 % slower
for 2.6–4.5 times less GPU energy (table 3b). Before the clock falls the windowed run is the faster one: at 4 GiB its
second and third steps take 1.53 and 1.59 s against 1.75 and 1.79 s as is.

**Two Macs** (M4 rank 0, M1 rank 1, table 5; 14 steps, mean ± sd over n runs). `net` is stage time minus read wait.

| cache GiB M4 / M1 | mode | layers M4 / M1 | n | tok/s | M4 net ms/layer | M1 net ms/layer | M4 GPU MHz | M4 idle s/wave | GPU J/wave, both |
|---|---|---|---|---|---|---|---|---|---|
| 0.6 / 0.6 | as is | 29 / 19 | 4 | 126.3 ± 6.4 | 28.0 | 79.9 | 1415–1511 | 0.20 | 25.0 |
| 0.6 / 0.6 | on | 29 / 19 | 3 | 132.4 ± 16.3 | 35.4 | 45.5 | 386–649 | 0.02 | 8.8 |
| 0.6 / 0.6 | on | 25 / 23 | 4 | 148.0 ± 5.5 | 24.2 | 43.1 | 899–983 | 0.27 | 10.4 |
| 4 / 0.6 | as is | 35 / 13 | 4 | 185.9 ± 3.6 | 35.1 | 83.8 | 1564–1575 | 0.12 | 29.9 |
| 4 / 0.6 | on | 35 / 13 | 3 | 217.6 ± 16.5 | 21.0 | 48.0 | 1028–1503 | 0.10 | 10.1 |
| 4 / 0.6 | on | 33 / 15 | 4 | 217.2 ± 2.5 | 20.1 | 46.8 | 1419–1463 | 0.27 | 11.5 |

The M1's compute per layer falls 43–46 % in every run with the option. At the as-is split that leaves the M4 almost no
idle (0.02 and 0.10 s a wave) and its clock differs from run to run (386–649 and 1028–1503 MHz), so the rate does too
(113.5–142.4 and 202.0–234.8 tok/s). With two to four layers moved to the M1 the M4 idles 0.27 s a wave, its clock
stays in a narrow band and the rate repeats: +17 % at both cache sizes. PR #39's logs read 126.6 ± 8.4 (n = 5) and
186.8 ± 5.0 (n = 4) for the two as-is cells. At 4 GiB the M4's compute per layer falls 40–43 %; the reads it used to
hide behind that compute now show as waits (0.03 → 0.25–0.37 s per wave), which is the read-overlap term of
`scaling.stage_time`. With the option on the M1 only, 4 / 0.6 at 32 / 16 gives 201.3 tok/s against 209.9 with both
(one run each).

**Generated tokens** (table 4). As is, the output depends on `--cache-gb`: three different outputs at 0.3, 0.6 and
2–4 GiB on the M1 (`u01`–`u03` are `cfabcb3` itself), two on the M4; between 0.6 and 2 GiB on the M1, 12 of 16 prompts
agree on all 10 tokens. With the option the 17 M1 runs at 0.15, 0.3, 0.6, 2 and 4 GiB give one output. The two Macs
do not give each other's tokens in either mode (79–88 % equal), although each `gather_qmm` kernel gives the same bits on
both for a fixed input (`checks/kernel_outputs.m1_vs_m4.json`): that difference comes from other operators.

**DeepSeek** (no engine change here; no DeepSeek slab on these Macs). `MoE._experts_into` gives a prefill group one
sorted launch over `slab.proj(...)`, the whole slab, once it has 32 rows per expert. With 384 experts, top-6 and
16-expert groups a `P`-token chunk gives a group `P / 4` pairs on average, so the launch is batched only while the slab
has at most `P / 16` slots: 256 slots (4.75 GiB) for the default 4096-token chunk. The engine's own `_slab_ffn` on random
weights of the model's shapes (`bench_gather_dispatch.py --model deepseek --ffn`): 1024 pairs, 256 → 257 slots takes
26.8 → 135.3 ms on the M4, against 25.2 ms with the 16 slots as a view and 31.0 ms with them gathered; 512 pairs,
128 → 129 slots takes 13.1 → 68.5 ms on the M4 and 33.3 → 104.5 ms on the M1 (view 32.0, gathered 43.1).
`python scripts/gather_dispatch_count.py -m deepinfer_mac …` reports, for a real run, how many pairs miss the batched
kernel and how many a view or a gather would recover.

## Scope

- The option's M1 numbers are the committed file (`z` runs). The M4-alone and two-Mac runs with the option (`m`, `L`,
  `p`, `r`) used the previous revision, which left launches under 16 pairs or under four pairs per slot on the per-pair
  kernel: 114 repeated pairs among 2,359,296 per run. On the M1 the two revisions read 66.9–68.9 and 69.0–69.2 tok/s at
  0.6 GiB, 99.3–99.5 and 98.8–99.4 at 4 GiB.
- Two-Mac runs are 14 steps (29–55 s of decode), three or four per cell; the splits were moved by hand, not by the
  planner. The `L` runs are a local merge with PR #39's `PIPE_GPU_IDLE_GAP_MS`.
- Background load: Spotlight indexing, about one core on the M1 throughout; on the M4 a macOS security scan, 0.7–0.9
  of a core during the two-Mac runs from `p02` on, and media analysis plus Spotlight, about 1.2 cores during the `L`
  runs. During the `r` runs the M1 had media analysis and Spotlight at about 1.2 cores.
- Run ids: `s`, `u` = `cfabcb3`; `g` = `cfabcb3` under an `mx.gather_qmm` wrapper (`run_gq.py`); `w` = first revision;
  `x`, `y`, `m`, `p`, `r`, `L` = second revision; `z` = the committed file.
