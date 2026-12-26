# A base M4 lowers its GPU clock under streamed decode; a 200 ms idle gap restores it

December 26. One base M4 MacBook Pro (14-inch, fan, 24 GiB) and one base M1
MacBook Pro (13-inch, fan, 16 GiB), Qwen3-30B-A3B slab, engine at `cfabcb3`,
Wi-Fi between the two. Every number below is in [tables.md](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md), which
[make_tables.py](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/make_tables.py) rebuilds from the raw files; all of these are on the fork branch `gpu-idle-gap-data` (see Files).

GPU clock, power and temperature come from [`scripts/soc_trace.py`](../../../scripts/soc_trace.py),
which reads the IOReport performance-state and energy counters without root,
four samples a second, beside every run. "GPU MHz" is the residency-weighted
frequency over the time the GPU was powered on.

## What the M4 does

**GPU work with short waits in it is down-clocked about 20 s after it starts.**
[`scripts/bench_gpu_idle_gap.py`](../../../scripts/bench_gpu_idle_gap.py) needs
no model: one 3072×3072 fp16 matmul per unit, in several pacing patterns, 40 s
each after 15 s of idle.

| pattern on the M4 | ms per unit, seconds 2–8 | after second 25 | GPU MHz | GPU W after | max °C |
|---|---|---|---|---|---|
| units back to back | 16.4 | 16.4 | 1578 → 1578 | 18.6 | 78 |
| 8 ms sleep after every unit | 16.9 | 49.5 | 1557 → 540 | 1.9 | 63 |
| 20 ms sleep after every unit | 17.0 | 69.3 | 1539 → 388 | 1.1 | 54 |
| 8 ms sleeps, plus 200 ms every 3 s | 17.0 | 17.3 | 1555 → 1564 | 10.5 | 68 |
| 8 ms sleeps, plus 100 ms every 3 s | 17.1 | 47.7 | 1558 → 557 | 1.9 | 60 |

The same work with no waits holds the top state at 18.6 W and 78 °C, so the
drop is neither a thermal nor a power limit. (Repeated at the end of the day on
a warm M4, the no-wait pattern settled one state lower, 1475 MHz at 82 °C and
7 % slower; the patterns with waits fell 2.9–4.1× again.) The thermal pressure
level is 0 in all 189 traces in this folder.

**One contiguous idle of 200 ms returns the GPU to its top state for about
20 s, and gaps inside those 20 s do not extend it.** With one 200 ms gap every
15 s the unit time per second reads

`17 ×19, 20 38 48 47 50 49 46 47 46 46 33, 17 ×19, 24 40 50 45 48 49 46 46 46 50 27, 17 ×18`

The gaps at 15 s and 45 s change nothing; the clock falls at 20 s and 50 s and
comes back at the gaps at 30 s and 60 s. A 30 s period gives the same trace.
With a period of 3, 6 or 10 s the low spell lasts only until the next gap
(2, 5 and 0 s). A 100 ms gap every 3 s does nothing. With 20 and 40 ms waits
the 200 ms gap every 3 s holds 1494–1540 MHz in the same way.

**The base M1 does not do this.** It stays at 1268–1278 MHz and 24.4–25.4 ms
per unit in all eighteen pattern runs. With 20 ms waits the M4 therefore runs
each unit 2.7× slower than the M1 (69.3 against 25.3 ms), although it is 1.5×
faster at full clock (16.4 against 25.0 ms).

## Streamed decode is such a workload

A stage alternates GPU bursts with blocking expert reads. M4 alone, 256 rows,
0.6 GiB slab, no gap ([step table](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md#step-by-step-where-the-clock-goes-first-run-without-a-gap)):
steps 0–3 run at 1555–1559 MHz and 6.0–7.2 W with 1.26–1.36 s of compute; from
step 5 the clock is 930–1040 MHz and later 710–890 MHz, GPU power 2.3–4.2 W,
compute 2.1–3.1 s. Compute time × clock stays within 1964–2309 across all 24
steps: the extra time is the clock. The die stays at 53–68 °C.

`PIPE_GPU_IDLE_GAP_MS` (this PR, off by default) sleeps before a step until the
GPU has been idle that long; `PIPE_GPU_IDLE_GAP_EVERY_S` makes it due at most
once per period. Second half of each run, gap included in the step time:

| gap | 24 steps, tok/s | GPU MHz | GPU W | 64 steps, tok/s |
|---|---|---|---|---|
| off | 65.9 ± 3.5 (n=4) | 912 | 3.37 | 64.7 |
| 25, 50, 100 ms every step | 62.1, 65.0, 64.0 | 869–905 | 3.1–3.4 | |
| 150 ms every step | 68.3 | 1101 | 3.61 | |
| 200 ms every step | 75.2 ± 0.8 (n=3) | 1487 | 4.57 | |
| 200 ms once per 3 s | | 1434 (64 steps) | 4.50 | 70.9 |
| 200 ms once per 21 s | 79.4, 69.5 | 1465, 1354 | 4.56, 3.78 | 69.6 |

The slow state draws less GPU power than the fast one at the same die
temperature. The threshold sits between 100 and 200 ms as in the probe:
nothing up to 100 ms, partial at 150 ms, full at 200 ms. The gain is smaller
than the clock ratio because at
the top clock the M4 spends about half of each step blocked on reads
(1.65–1.78 s of 3.4–3.6 s).

The engine shows the same 20 s rule
([table](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md#after-each-gap-how-long-the-top-state-lasted-m4-alone-one-200-ms-gap-per-21-s)).
A gap taken while the clock was still high did not extend the hold: in the
three runs the clock fell 20.4–20.7 s after the run's first GPU work, 11.9–12.2 s
after that gap (a fourth such gap ran into the end of its run). A gap taken at
the low clock brought the top state back within 0.5–1.5 s, and the clock fell
20.0–21.0 s after the gap in 12 of 12 cases (two more ran into the end of
their run). Inside those 20 s the clock follows how busy the GPU is in the
step
([table](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md#inside-the-20-s-after-a-gap-the-clock-follows-the-gpus-busy-share)):
with the GPU on for 68–73 % of the step the top state takes 88 % of the
on-time, at 64–68 % it takes 68 %, and under 64 % (steps whose reads slowed)
34 %, at 1308–1414 MHz. An earlier version of the table read those dips as a
hold that ended after 4.5–13.4 s. With one gap per 21 s the step that
straddles the end of the 20 s runs at the low clock, one step in six or seven
here, which is why a gap every few seconds is steadier.

## What it does to an M4 + M1 pipeline

256 rows × 2 waves, 0.6 GiB slab on each Mac, M4 first. Sweeping the split
with `python -m experiments.four_mac` (14 steps, no gap):

| M4 / M1 layers | 24 / 24 | 26 / 22 | 27 / 21 | 28 / 20 | 29 / 19 | 30 / 18 | 31 / 17 | 32 / 16 | 34 / 14 |
|---|---|---|---|---|---|---|---|---|---|
| tok/s | 106.8–108.0 | 117.7, 117.8 | 122.8, 123.0 | 129.5, 127.0 | 133.9, 132.1 | 120.0, 134.6 | 114.6, 115.5 | 113.7, 111.1 | 105.6–107.3 |
| M4 stage, ms per layer | 58 | 58 | 58–59 | 60–63 | 59 | 71, 61 | 72 | 71–73 | 71 |
| M4 idle per step, s | 0.98 | 0.65 | 0.50 | 0.29 | 0.23 | 0.01, 0.10 | 0.00 | 0.00 | 0.00 |

The M1 costs 98–101 ms per layer at every split. The M4 costs 58–63 ms per
layer while the pipeline leaves it 0.1–0.2 s or more of idle per step, and
71–73 ms once it does not. Equalising stage times with the fast costs (58 and 99 ms)
asks for 30.3 layers on the M4, which is where the cliff is: 30 / 18 lands on
either side of it, and 31 / 17 is 14 % below 29 / 19.

The state also locks itself in. A slow M4 stage is the longest stage, so the
pipeline leaves it no idle, so nothing brings the top state back. Over 32
steps the best 14-step split does not last (later steps read more per step, so
these are not comparable with the 14-step numbers):

| M4 / M1 layers | gap on the M4 | tok/s | M4 steps at the low clock |
|---|---|---|---|
| 29 / 19 | off | 116.8, 114.1 | 21 and 9 of 33 |
| 29 / 19 | 200 ms once per 3 s | 124.7, 120.0† | 1 and 1 of 33 |
| 29 / 19 | 200 ms once per 21 s | 123.0 | 4 of 33 |
| 31 / 17 | off | 102.7 | 27 of 33 |
| 31 / 17 | 200 ms once per 3 s | 123.6 | 2 of 33 |
| 31 / 17 | 200 ms once per 21 s | 125.6† | 3 of 33 |

14 steps, gap on the M4 only (`*`: earlier period rule, see below; †: slow reads, see below):

| M4 / M1 layers | off | 200 ms every step | 200 ms once per 3–10 s | 200 ms once per 21 s |
|---|---|---|---|---|
| 29 / 19 | 134.2, 128.2 | | 128.8* | |
| 30 / 18 | 130.6 | 127.6 | 133.7*, 109.4*† | 114.7† |
| 31 / 17 | 100.6, 106.6 | 123.3, 122.7 | 130.8, 125.5, 128.3*, 129.6*, 132.1* | 109.9†, 132.5 |
| 32 / 16 | | 120.0 | 127.5* | 128.7 |
| 34 / 14 | 101.2 | 102.2† | | |

At 31 / 17 eight of the nine runs with the gap (122.7–132.5) are faster than
all four without it (100.6–115.5, counting the untraced sweep); the ninth,
109.9, is a slow-read run. The gap creates no new optimum; it
removes the cliff and the lock-in. A stage with no idle pays 0.2 s for every
gap, which is why one gap per few seconds does better there than one per step.
The M1 stays at 1266–1277 MHz in every run above.

## Per-node cache budgets on the same pair

`docs/hotos2027_story_zh.md` lists heterogeneous memory budgets on real
machines (the per-node `qwen_cache_gib` of #17) as still to be measured. This
is a two-Mac instance: same workload, `--cache-gb` set per rank, no gap, 14
steps, two sessions (14:26–14:58 and 15:29–15:54), the second interleaved
([all 46 runs](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md#5-per-node-cache-budgets-on-the-m4--m1-pair---cache-gb-per-rank-the-pr-17-schema)).

| cache GiB, M4 / M1 | 29 / 19 | after moving the split |
|---|---|---|
| 0.6 / 0.6 | 126.6 ± 8.4 (n=5) | (29 / 19 is the best split, see above) |
| 2 / 0.6 | 135.5 | 32 / 16: 153.5 ± 4.4 (n=3) |
| 4 / 0.6 | 135.3 | 33 / 15: 167.5 · 35 / 13: 186.8 ± 5.0 (n=4) · 36 / 12: 186.2 ± 6.9 (n=4) |
| 4 / 0.3 | | 34 / 14: 191.3 |
| 0.6 / 2 | 136.1 | |
| 0.6 / 4 | 130.8 ± 2.3 (n=4) | 30 / 18: 110.3 |

**The same 3.4 GiB is worth +47 % on the M4 and nothing on the M1.** Round by
round, 35 / 13 with 4 / 0.6 is 38–61 % above the uniform run beside it
(193.4 / 133.3, 182.6 / 113.2, 183.4 / 133.3, 187.6 / 128.8). Over 32 steps it
is 176.7 ± 5.5 (n=3) against 123.3 ± 6.5 (n=2). On the M4 the cache is worth
nothing until the split moves: at 29 / 19 its stage falls from 1.79 to 1.04 s
and the pipeline still waits for the M1's 1.89 s.

**This is the read-overlap term of the repository's own stage model**
(`deepinfer_mac.scaling.stage_time`): reads cost
`read / ssd_gbs − overlap × t_cmp`, floored at a small start-up term, so they
are free while they fit under compute
([table](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md#the-read-overlap-term-of-deepinfer_macscalingstage_time-against-these-runs)).

| per step at 0.6 GiB, 29 / 19 | M4 (29 layers) | M1 (19 layers) |
|---|---|---|
| compute: the stage at 4 GiB, no blocking reads | 1.03 s | 1.90 s |
| reads at the SSD's rate (3.0–3.4 GB/s on both) | 1.26–1.42 s | 0.87–0.90 s |
| stall, model with the preset overlap 0.78 | 0.45–0.62 s | 0.07 s |
| stall, measured (stage minus compute) | 0.66–0.78 s | −0.01 to +0.08 s |

The M1 computes for longer than its reads take, so they hide, as the model
says: over 27 runs from 0.15 to 0.9 GiB its stall is −0.24 to +0.08 s. The
M4's reads outlast its compute, and it hides less of them than the presets
assume: solving the formula for the measured stall gives an overlap of
0.49–0.62 (median 0.61) in 17 runs from 0.6 to 2 GiB, where every preset has
0.76–0.80. At 2 GiB that is 0.24–0.30 s of stall where the model gives
0.08–0.11. The model's planner (`plan_thermal_io_stages`) takes one `cache_gb`
for all nodes; these runs are what a per-node one would be checked against.

This also ties back to the clock. With 4 GiB the M4 has no short waits left,
and it holds 1570–1575 MHz at 34–36 layers with 0.04–0.18 s of idle per step
and no gap: the engine's version of the probe's back-to-back pattern. Over
32 steps the mean is 1472–1561 MHz at 80–83 °C, toward the state the warm
probe settled in (1475 MHz, 82 °C).
The other way round, 0.6 / 4 at 30 / 18 takes the M4's idle away while its
waits are still there, and it is the cliff again (853 MHz, 110.3 tok/s).

## The next-start planner (roadmap item 28) on these runs

`plan_next_start_stages` has only synthetic samples behind it in the test
suite, and `docs/optimization_roadmap_acceptance_zh.md` lists its
real-machine check as pending. [Section 6 of the tables](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md#6-the-next-start-planner-deepinfer_macscalingplan_next_start_stages-roadmap-item-28-on-these-runs)
gives it each of the 60 no-gap 14-step runs here as two rank records and
compares its pick with the runs measured at that pick.

| calibrated at | planner picks | predicted tok/s | measured there |
|---|---|---|---|
| 0.6 / 0.6, 24 / 24 (4 runs) | 29 / 19 | 134.9–135.7 | 113.2–134.2 (9 runs), mean −4.6 % |
| 2 / 0.6, 29 / 19 | 32 / 16 | 161.0 | 158.5, 150.4, 151.6 |
| 4 / 0.6, 29 / 19 | 33 / 15 | 171.4 | 167.5 |
| 4 / 0.6, 33 / 15 | 35 / 13, then 35 or 36 | 182.4 | 182.6–193.4 (4 runs) |
| 0.6 / 0.6, 29 / 19 (5 of 9 runs) | 30 / 18 | 135.9–140.0 | 130.6, 120.0, 134.6 |
| 0.6 / 4, 29 / 19 (4 runs) | 30 / 18 | 135.3–138.4 | 110.3 (−19.5 %) |

Of the 19 calibrate-and-pick pairs that have a run at the pick, the planner is
optimistic in 16: by under 5 % in eight, by 5–8 % in six, and by 11.9 and
19.5 % in two (in the 11.9 % run the M4's read wait rose from 1.0 to 1.5 s for
three steps). From an equal split it finds 29 / 19, and on 4 / 0.6 it reaches
35 / 13 in two steps and stays at 35–36, which measure the same. Two things
follow from how it calibrates:

- **It has no node term.** `comp_s_per_unit` is a rank's compute over the sum
  of its layers' weights, and a layer's weight is its time over the mean, so
  the quotient is the mean layer time on every rank (60 of 60 calibrations
  here). A slow Mac is read as heavy layers, and a layer that changes Mac
  keeps the price it had: sending five to seven layers to the M1 (32 / 16 and
  34 / 14 → 27 / 21) is 6.6–7.1 % optimistic, and the first step from 4 / 0.6
  stops at 33 rather than 35–36.
- **It prices the M4's layers at the cost they had with idle.** All three
  picks of 30 / 18 are optimistic, by 6.1, 7.4 and 19.5 %, and near the optimum
  on 0.6 / 0.6 it does not settle: from 29 / 19 it stays, goes to 30 / 18 or
  back to 28 / 20 depending on the run, and from a slow 30 / 18 or 31 / 17 it
  jumps back to 26–27.

Two guards would cover the second point on a base M4: a floor on that rank's
predicted idle (0.1–0.2 s here), or `PIPE_GPU_IDLE_GAP_MS`, which removes the
cliff (previous section). Neither is implemented or tried with the planner in
the loop here.

## Why this may matter for §scaling

`paper/sections/scaling.tex` reports that removing rank 0's idle cushion
(u 0.68 → 1.0) lowers an M4 Air's clock from 1196 to 888 MHz, and reads that
as the passive chassis ceiling. On this fan-cooled M4 the same clock appears
at 53–68 °C and thermal pressure 0, at lower average GPU power than the fast
state, and a 200 ms pause removes it. The two explanations predict different
things on an Air, and five minutes tell them apart:

```bash
python scripts/bench_gpu_idle_gap.py
PIPE_GPU_IDLE_GAP_MS=200 PIPE_GPU_IDLE_GAP_EVERY_S=3 python scripts/qwen_slab_engine.py single <slab> --rows 256 --prompts 16 --steps 24 --cache-gb 0.6
```

If `dense` collapses like `io8` on an Air, the chassis limit is real there and
the gap will not help. If `dense` stays near the top state while `io8` falls
near second 20 and `io8+gap200` does not, the tight state is this governor and
the gap is worth a matched run on the four-Mac pipeline. This folder cannot
say which: neither Mac here is fanless.

## Conditions and limits

- One M4 and one M1; macOS 15; AC power; Low Power Mode off. Qwen only, one
  slab size: the DeepSeek stage loop (`scripts/batch_pipe.py`) and the block
  schedule (`--schedule flexgen`) are untouched.
- The M4 is a daily-use laptop. A chat client, a notes app, an editor and an
  antivirus stayed open; 4.0 GB of swap was in use throughout, with no
  swap-outs during any run. Spotlight indexing and media analysis were seen
  running on it at 11:44.
- † In six two-Mac runs the M4's reads slowed for two to six stage steps while
  its GPU was at the top state (blocked-read rate about 3 GB/s instead of
  4.5–4.9). Over all traced runs there are 57 such steps, and the traces rule
  out four causes
  ([table](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md#m4-steps-with-slow-reads-what-the-trace-shows-in-the-same-steps)).
  SSD temperature: the slow steps start at 40 °C NAND, and 89 % of the steps
  at 55–60 °C are not slow. CPU clock: the P cores run at 4.33 GHz in the slow
  steps and 4.32 GHz in the others. A process that uses CPU: in three runs
  whose E cores drew 0.05 W, the slow steps drew the same 0.05 W and the P
  cores were no busier. The prompt: seven runs of one setting read the same
  bytes at every step; three have no slow step and four have them (step 9;
  6–7; 6–7; 6, 13, 14). What these traces do not see is the storage path
  itself (SSD controller, file system, page cache). The runs are kept and
  marked.
- `*` Period runs before 12:05 used an earlier rule (first gap one period
  after the start; a natural wait of 200 ms restarted the period). Every-step
  runs are identical under both rules.
- The 20 s hold and the 100–200 ms threshold are measured on this one M4 and
  this macOS.
- Runs are 50 s to 4 min. Nothing here shows what an hour does.
- The budget section is two sessions; cells without a spread are one run.
  Two of the five uniform runs (124.3 and 113.2) are lock-in runs (M4 at
  854–988 MHz from its ninth step in the first). macOS media analysis was
  running during the second session, on the M4 until 15:37 (0.6–0.9 cores)
  and on the M1 throughout (0.9–1.8 cores), and on the M1 at 14:25. The M1's
  stage is about 5 % longer in most runs of that session (104–106 ms per
  layer against 99–100), which accounts for 35 / 13 reading 183 there against
  193.4 before; the one run of it without the longer stage reads 187.6. Peak
  engine memory with the 4 GiB slab was 6.0–7.0 GB on the M4 and
  5.4–5.5 GB on the M1.
- The SSD rate in the overlap table is taken from the blocking reads of each
  run, not measured separately; a higher true rate would lower the fitted
  overlap further.
- The M1's stage per layer is not monotonic in its own cache: 93.7 ms at
  0.15 GiB, 87.4–87.7 at 0.3 (three runs at 19 layers), 97.3 at 0.45,
  99.2–100.2 at 0.6 in the first session, 95.5 at 0.9, 92.5 at 2, 96.8 and
  99.8 at 4. The 0.3 GiB dip is why 0.9 / 0.3
  measured 145.2 and 136.0 at 29 / 19. Its cause is MLX's `gather_qmm`
  dispatch (PR #41, `paper/logs/qwen-gather-dispatch/`): at 0.3 GiB 62–63 % of
  the (row, expert) pairs still get the batched kernel, from 0.6 GiB up under
  2 %. Nothing above rests on it.
- With 0.3 GiB on the M4, and with 0.15 GiB on the M1, the powered-time clock
  is low from the first step (second-half means 1077–1159 MHz on the M4, 1078
  on the M1) and a gap does not change it (one run). Stage minus read wait
  stays at 27–29 ms per layer on the M4 there, as at the top clock, so this is
  not the slowdown described above; it suggests the mean is pulled down by
  low-state time between reads.
- The first single-Mac run (`e1-m4-single-a`) predates the temperature sensor
  in the trace.

## Files

On the fork branch [`gpu-idle-gap-data`](https://github.com/kangtegong/DeepInfer-Mac/tree/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap), not in this PR:

- [tables.md](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/tables.md), [make_tables.py](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/make_tables.py), [runs.json](https://github.com/kangtegong/DeepInfer-Mac/blob/gpu-idle-gap-data/paper/logs/m4-m1-gpu-idle-gap/runs.json): every run with its setting and start time.
- `probe/`: per-second unit times (`*.bench.jsonl`) and traces for both Macs; `bench_gpu_idle_gap.*` is the script as shipped.
- `single/`: engine output and trace for each M4-alone run.
- `pipe/`: both ranks' engine output and both Macs' traces for each two-Mac run; ids starting `m` or `n` are the budget runs (`study` in `runs.json`).
- `sweep/untraced.json`: the `experiments.four_mac` cases, with per-step lines.

Traces are gzip'd JSON lines; host names, addresses and home paths are replaced.
