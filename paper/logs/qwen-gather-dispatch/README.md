# Sorted `gather_qmm` over a slab: the kernel MLX picks follows the cache size

Qwen3-30B-A3B, 256 rows, greedy, MLX 0.33.0, engine `cfabcb3`. M1 MacBook Pro (13-inch, fan, 16 GiB) and M4 MacBook Pro (fan, 24 GB),
2026-12-26.
All numbers are in `tables.md`; `python make_tables.py > tables.md` rebuilds it from `runs.json`, `bench/` and `tokens/`.

## Mechanism

`GatherQMM::eval_gpu` (MLX 0.33.0, `mlx/backend/metal/quantized.cpp`) gives a launch with one row per pair the batched
kernel `gather_qmm_rhs` only when it has at least 16 pairs, sorted indices and `B / E >= 4`, where `B` is the number of
pairs and `E` the number of matrices in the weight array. Otherwise every pair is its own vector product (`gather_qmv`).
The source marks both thresholds as still to be tuned.

The streamed group loop (`QwenSlabLayer.ffn_forward`) passes `slab.moe_projections()`, the whole slab, so `E` is the
cache's slot count: 121 at 0.3 GiB, 242 at 0.6, 809 at 2. A group of up to 16 experts on a 256-row wave carries
224 / 480 / 701 pairs (p10 / p50 / p90 at 0.6 GiB), so the batched kernel is lost as the cache grows. The engine already handles
this for resident prefill (`resident_projections` exposes the layer's run of slots for that reason) and for a
single-group streamed prefill; streamed groups in general and wide resident decode pass the whole slab.

## What was measured

**Kernel alone** (`scripts/bench_gather_dispatch.py`, table 1). One Qwen projection, 256 pairs over 16 experts: 64 → 65
slots takes 1.65 → 5.04 ms on the M1 and 0.95 → 2.39 ms on the M4; at 1024 pairs, 256 → 257 slots takes 6.5 → 19.2 ms
and 2.6 → 8.2 ms. A 16-slot view of the same array stays at the batched time whatever the slab size. The two kernels
round differently (bfloat16): the results differ by up to 0.6 % of the largest value.

**Launches in the engine** (M1, table 2). Share of (row, expert) pairs on the batched kernel: 97.5 % at 0.15 GiB,
62–63 % at 0.3, 10 % at 0.45, 1.3–1.7 % at 0.6, 0 % at 0.9 and 2 GiB. From 0.3 GiB up, passing the group's slot span as
a view would recover only 5–24 % more, because a group's slots are spread over most of the slab (span p50 199 of 242 at 0.6 GiB);
gathering the group's distinct slots recovers the rest.

**One Mac** (table 3). `on` is the option below. M1 rows are 10-step runs, M4 rows the second half of 24-step runs.

| | cache GiB | tok/s as is | tok/s on | GPU J/step as is → on | GPU MHz while busy as is → on |
|---|---|---|---|---|---|
| M1 | 0.3 | 60.2–62.5 | 65.9–66.6 | 28.2–29.1 → 14.6–14.8 | 1274–1275 → 1059–1080 |
| M1 | 0.6 | 51.2–53.8 | 66.9–69.1 | 39.6–41.4 → 14.6–15.9 | 1276–1277 → 1113–1155 |
| M1 | 2 | 55.8–58.1 | 79.6–80.2 | 40.4–41.1 → 16.6–17.0 | 1277 → 1222–1225 |
| M1 | 4 | 60.4 | 95.5–99.5 | 40.8 → 17.1–17.8 | 1277 → 1274–1275 |
| M4 | 0.6 | 66.5 | 63.3 | 12.7 → 4.9 | 929 → 453 |
| M4 | 4 | 122.3 | 105.2 | 25.9 → 5.8 | 1571 → 785 |

As is, the M1 is fastest at 0.3 GiB among 0.15–2 GiB (the non-monotonic curve in PR #39): above it the GPU does 1.4
times the work per step (29 → 40 J) on the per-pair kernel. With the option the curve is monotonic.

On the M4 alone the saving does not become time. The GPU's busy time per step stays where it was (3.21 → 3.18 s at
0.6 GiB, 1.89 → 1.97 s at 4 GiB) and its clock halves (929 → 453 and 1571 → 785 MHz): half the GPU cycles, 2.6–4.5
times less GPU energy per step, and a run 5–14 % slower, by about the growth of its read wait (+0.21 and +0.39 s a
step; table 3b). Before the clock falls the
windowed run is the faster one: at 4 GiB its second and third steps take 1.53 and 1.59 s against 1.75 and 1.79 s as is.
PR #39's 200 ms idle gap holds 1533 MHz for the engine as is (76.2 tok/s at 0.6 GiB) but only 935 and 1155 MHz for the
windowed engine (72.2 and 102.4 tok/s at 0.6 and 4 GiB). The 10-step M4 runs in table 3 read −21, −16 and −4 %.

**Two Macs** (M4 rank 0, M1 rank 1, table 5; one run per cell). `net` is stage time minus read wait.

| cache GiB M4 / M1 | mode | layers M4 / M1 | tok/s | M4 net ms/layer | M1 net ms/layer | GPU J/wave, both |
|---|---|---|---|---|---|---|
| 0.6 / 0.6 | as is | 29 / 19 | 118.7 | 29.2 | 80.1 | 25.2 |
| 0.6 / 0.6 | on | 29 / 19 | 141.2 | 28.3 | 45.4 | 8.5 |
| 0.6 / 0.6 | on | 25 / 23 | 152.3 | 24.0 | 42.8 | 10.5 |
| 4 / 0.6 | as is | 35 / 13 | 188.1 | 35.1 | 84.0 | 30.2 |
| 4 / 0.6 | on | 35 / 13 | 202.0 | 20.5 | 48.4 | 10.1 |
| 4 / 0.6 | on | 33 / 15 | 217.0 | 20.3 | 46.7 | 11.5 |

The same two as-is cells read 126.6 ± 8.4 (n = 5) and 186.8 ± 5.0 (n = 4) in PR #39's logs. In the pipeline the M4 keeps
1379–1435 MHz at 4 GiB through the 31–33 s of decode (632–959 MHz at 0.6 GiB) and its compute per layer falls 42 %;
the reads it used to hide behind that compute now show as waits (0.03 → 0.21–0.51 s per wave), which is the
read-overlap term of `scaling.stage_time`. With the option on the M1
only, 4 / 0.6 at 32 / 16 gives 201.3 tok/s against 209.9 with both.

**Generated tokens** (table 4). As is, the output depends on `--cache-gb`: three different outputs at 0.3, 0.6 and
2–4 GiB on the M1 (`u01`–`u03` are `cfabcb3` itself; 4 GiB is this branch with the option unset), two on the M4. Between 0.6 and 2 GiB on the M1, 12 of 16 prompts
agree on all 10 tokens. With the option every cache size gives one output on each Mac.

**DeepSeek** (not run here: no DeepSeek slab on these Macs). `Block._experts_into` gives a prefill group one sorted
launch over `slab.proj(...)`, the whole slab, once it has 32 rows per expert. With 384 experts, top-6 and 16-expert
groups a `P`-token chunk gives a group about `P / 4` pairs, so under even routing the launch is sorted from 2048 tokens
and batched only while the slab has at most `P / 16` slots: 256 slots (4.75 GiB) for the default 4096-token chunk. The
engine's own `_slab_ffn` on random weights of the model's shapes, 512 pairs: 128 → 129 slots takes 13.2 → 67.6 ms on the
M4 and 33.4 → 104.6 ms on the M1 (`bench_gather_dispatch.py --model deepseek --ffn`).
`python scripts/gather_dispatch_count.py -m deepinfer_mac …` counts the launches of a real run.

## The option

`DEEPINFER_QWEN_GATHER_WINDOW=1` (default off). For a wave wide enough that the layer as one launch over its own experts
would be batched (`rows × top_k // n_experts >= 4`: 64 rows for this model), each streamed group passes its slot span as
a view when that satisfies MLX's rule and otherwise its distinct slots gathered into a compact array (16 × 2.65 MB per
group). The resident path applies the same rule to decode as well as prefill, so streamed and resident stay on one
kernel.

## Limits

- Default off because the kernels round differently: outputs change (table 4), and with the option on one test fails,
  `test_online_refill_preserves_independent_streams[False-True-16]`, which expects a request to get the same tokens
  alone and inside a 16-row wave (16 rows cross the rule's threshold in the 16-expert test model). The other 419 pass.
- The gather copies each group's slots. A store that gave a group adjacent slots would make it a view; not attempted.
- Why the M4 keeps its clock in the two-Mac runs at 4 GiB (there it idles 0.08–0.38 s a wave waiting for the M1) and
  not alone, even with the 200 ms gap, is not established. One M4, with a fan.
- Two-Mac runs are 14 steps (31–55 s of decode), one run per cell; longer ones were not taken with the option.
- Background load: Spotlight indexing, about one core on the M1 throughout; on the M4 a macOS security scan, 0.7–0.9
  of a core during the two-Mac runs from `p02` on, and media analysis plus Spotlight, about 1.2 cores during the `L` runs.
- The two Macs do not produce the same tokens as each other in either mode (table 4); not looked into.
- Wide resident decode with the option is covered by the tests only, not timed.

## Files

`runs.json` (69 runs), `logs/`, `traces/` (IOReport samples every 0.25 s, gzip), `tokens/` (token arrays), `bench/`
(kernel timings), `run_gq.py` (the `mx.gather_qmm` wrapper behind the `g` runs: `count`, `slice` = span view only,
`take` = span or gather). Run ids: `s`, `u` = `cfabcb3`; `g` = `cfabcb3` under the wrapper; `w` = first revision of this
branch (rule per group; same launches at 256 rows); `x`, `m`, `p` = this branch one cleanup before the commit; `y` =
the committed file; `L` = this branch merged locally with PR #39's `PIPE_GPU_IDLE_GAP_MS`.
