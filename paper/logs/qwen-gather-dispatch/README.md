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
window as resident prefill does. A resident layer whose slots are interleaved with other layers' has no run to expose
(`prefill_slots` is `None`); with the option its slots are bound in slot order and gathered into a compact array for a
wide wave, as for a scattered streamed group. Narrower waves are untouched.

The batched kernel gives a (row, slot) pair the same bits whatever else is in the launch: repeated, alone, or with only
its own slot (`no_model_checks.py` on both Macs, and `tests/test_qwen_gather_window.py`). So with the option the result of
a wide wave does not depend on the cache size. In the 7-layer test model the logits at three cache sizes are
bit-identical with the option and equal those the smallest cache gives as is; as is they differ between cache sizes.

Nor does it depend on where the experts sit in the slab (December 28, after the second review). With the 112 experts of
the test model loaded expert-major into a 0.5 GiB cache, so that no layer has a contiguous run, the resident path at
`bc31fe9` still launched 70-row decode over all 112 slots: against a contiguous resident model, and against the stream
on the same layout, 0 / 2 / 1 token IDs and 0 / 13,565 / 13,805 logit elements differed over three steps. With the
compact binding the three are bit-identical (`test_resident_layers_interleaved_in_the_slab_give_the_contiguous_bits`),
and so are three other interleaved layouts on six prompt shapes (`checks/resident_layouts.py`). Without the option `main` (`f22774e`) has the same
dependency in resident prefill of 64 rows or more, which windows a contiguous layer only: 17 prompts of 4 tokens give
1 different token ID and 10,584 different logit elements on the expert-major layout.

`pytest -q` with DeepSeek's reference code and tokenizer (CONTRIBUTING.md): 504 passed, 1 failed with the option unset and with it exported,
`tests/test_parity.py` 6 passed. The one failure, `test_batch.py::test_prefill_equal_prompts_and_flexgen_schedule`, fails the same way on
unmodified `cfabcb3` on this M4 (#16 lists it among its four on `b0653c3`).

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

**One Mac** (tables 3 and 3b), committed file. M1 rows are 10-step runs, M4 rows the second half of 24-step runs, two per cell
in mirrored order.

| | cache GiB | tok/s as is | tok/s on | GPU J/step as is → on | GPU MHz while busy as is → on | expert reads GB/s as is → on |
|---|---|---|---|---|---|---|
| M1 | 0.15 | 54.7–57.8 | 58.7 | 14.4–14.8 → 13.5 | 1038–1053 → 1025 | 1.85–1.95 → 1.96 |
| M1 | 0.3 | 60.0–62.5 | 66.2–66.5 | 28.1–29.1 → 14.4–14.6 | 1274–1275 → 1062–1085 | 1.98–2.06 → 2.19–2.20 |
| M1 | 0.6 | 51.2–53.8 | 69.0–69.2 | 39.6–41.4 → 14.9–15.4 | 1276–1277 → 1120–1150 | 1.61–1.69 → 2.20 |
| M1 | 2 | 55.8–58.1 | 78.5–80.7 | 40.4–41.1 → 16.1–16.7 | 1277 → 1209–1224 | 1.47–1.54 → 2.08–2.12 |
| M1 | 4 | 60.4–60.6 | 98.8–99.4 | 39.5–40.8 → 17.0–17.5 | 1277 → 1275 | 1.16 → 1.87–1.88 |
| M4 | 0.6 | 69.2–69.5 | 61.5–61.6 | 13.0–13.7 → 5.0–5.1 | 974–977 → 440 | 2.18 → 1.92 |
| M4 | 4 | 122.2–122.5 | 93.3–114.8 | 24.5–25.0 → 5.6–6.0 | 1570 → 687–874 | 2.29–2.30 → 1.67–2.06 |

As is, the M1 is fastest at 0.3 GiB among 0.15–2 GiB (the non-monotonic curve in PR #39): above it the GPU does 1.4
times the work per step (29 → 40 J) on the per-pair kernel. With the option the curve is monotonic and every cache size gives the same tokens (below).

What a Mac gains is set by how far it is from its expert read rate. No run on either Mac read experts faster than
2.2 GB/s (M1) and 2.5 GB/s (M4). As is the M1 waits for its GPU, 87–99 % busy at its top clock from 0.45 GiB up, and
reads at 1.2–1.7 GB/s; with the option it reaches 2.2 GB/s at 0.3 and 0.6 GiB, where its GPU clock starts to fall
(1062–1150 MHz), and at 4 GiB it is still on its GPU (+64 %). The M4 as is already reads at 2.1–2.5 GB/s. There the
saving does not become time: the GPU is busy as long per step as before or longer (3.07 → 3.27 s at 0.6 GiB,
1.89 → 1.79–2.20 s at 4 GiB) while its clock halves (975 → 440 and 1570 → 687–874 MHz), the blocking read wait grows
by 0.30 and 0.32–0.51 s a step, and the run is 11 % slower at 0.6 GiB and 6 and 24 % slower at 4 GiB, for 2.5–4.5
times less GPU energy. Before the clock falls the windowed run is the faster one: at 4 GiB its second and third steps
take 1.54–1.59 and 1.59–1.70 s against 1.73 and 1.77–1.78 s as is.

**The M4 at 256 rows, counted** (December 28, after review; [m4-256/tables.md](https://github.com/kangtegong/DeepInfer-Mac/blob/gather-dispatch-data/paper/logs/qwen-gather-dispatch/m4-256/tables.md)).
`tools/window_count.py` wraps `_gather_window` and counts what it returns. Greedy, 24 steps, mean of steps 12–23; a decode step is 98,304
(row, expert) pairs.

| cache GiB | launches per step: as is / view / gathered | distinct slots gathered per step | weight GB gathered per step | pairs added by repeating | s per step: option unset | on |
|---|---|---|---|---|---|---|
| 0.6 | 0 / 6.8 / 214.2 | 3,121 | 8.28 | 0 | 3.69, 3.83 | 3.93, 4.09 |
| 4 | 0 / 3.3 / 217.6 | 3,162 | 8.39 | 0 | 2.10, 2.11 | 2.32, 2.37 |

No pair is repeated in steps 1–23; 27 are, in two launches before the end of step 0 (the prefill of the 16 prompts
and the first step). Almost every launch takes the gathered
branch: a step copies 8.3–8.4 GB of expert weights (2,654,208 B a slot over the three projections) in about 215
gathers. The step is 0.10–0.40 s longer with the option at 0.6 GiB and 0.21–0.27 s longer at 4 GiB. These runs do not
split that time between the copy and the kernel. Four of them (`WINDOW_COUNT_TIME=1`) evaluated every gathered copy
before its launch and waited 0.41–0.42 s a step in those `mx.eval` calls, but such a call also waits for whatever the
GPU had queued before it, so that is not the time of the copy and it does not give the speed of the batched kernel.
The kernel alone is the first paragraph of this section, where every input is evaluated before the timed call.
The eight runs without those calls give
62.6–65.2 against 66.8–69.4 tok/s at 0.6 GiB and 108.0–110.4 against 121.6–121.7 at 4 GiB.

**The M4 alone with its GPU clock held** (December 27, [m4-clock/tables.md](https://github.com/kangtegong/DeepInfer-Mac/blob/gather-dispatch-data/paper/logs/qwen-gather-dispatch/m4-clock/tables.md)). PR #39's
log shows that a second process which wakes on a performance core every 20 µs keeps the M4's GPU from being
down-clocked. Beside such a process, at 0.6 GiB (second half of 24 steps):

| | tok/s as is | tok/s on | GPU MHz as is → on | GPU W as is → on |
|---|---|---|---|---|
| nothing beside the engine (one run each) | 68.1 | 64.9 | 951 → 467 | 3.5 → 1.3 |
| beside the waking process (4 runs as is, 3 on) | 72.7–79.7 | 71.9–80.4 | 1371–1404 → 1022–1070 | 4.6–5.3 → 1.6–2.1 |

With the clock held the option is level with the engine as is, at a third of the GPU power: the weight copy
counted above is then not a net loss.

**Two Macs** (M4 rank 0, M1 rank 1, table 5; 14 steps, mean ± sd over n runs), committed file on both. `net` is stage
time minus read wait. The option-on cells are one interleaved session; the as-is cells pool its three runs with the
four earlier ones.

| cache GiB M4 / M1 | mode | layers M4 / M1 | n | tok/s | M4 net ms/layer | M1 net ms/layer | M4 GPU MHz | M4 idle s/wave | GPU J/wave, both |
|---|---|---|---|---|---|---|---|---|---|
| 0.6 / 0.6 | as is | 29 / 19 | 7 | 125.9 ± 4.7 | 27.8 | 81.9 | 1415–1511 | 0.23 | 25.5 |
| 0.6 / 0.6 | on | 29 / 19 | 2 | 118.3 ± 9.9 | 40.2 | 46.7 | 364–460 | 0.02 | 7.8 |
| 0.6 / 0.6 | on | 25 / 23 | 3 | 148.6 ± 3.9 | 23.9 | 43.5 | 924–980 | 0.23 | 10.7 |
| 4 / 0.6 | as is | 35 / 13 | 7 | 184.7 ± 3.8 | 35.0 | 84.4 | 1564–1575 | 0.13 | 29.7 |
| 4 / 0.6 | on | 35 / 13 | 2 | 229.6 ± 1.4 | 19.8 | 48.8 | 1472–1484 | 0.13 | 11.0 |
| 4 / 0.6 | on | 33 / 15 | 3 | 216.4 ± 1.8 | 19.9 | 47.4 | 1442–1450 | 0.28 | 12.2 |

The M1's compute per layer falls 42–47 % in every cell with the option. At 0.6 / 0.6 the as-is split then leaves the
M4 almost no idle (0.02 s a wave): its GPU clock falls to 364–460 MHz, its compute per layer rises (27.8 → 40.2 ms)
and the pair is no faster than as is (111.3 and 125.3 tok/s). With four layers moved to the M1 the M4 idles 0.23 s a
wave, holds 924–980 MHz and the rate repeats: +18 %. At 4 / 0.6 the M4's compute per layer falls 43 % and it holds
1442–1484 MHz at either split: +24 % at the as-is split (two runs) and +17 % with two layers moved (three runs). The
reads it used to hide behind that compute now show as waits (0.02 → 0.25–0.31 s per wave), which is the read-overlap
term of `scaling.stage_time`. The second revision's runs of the moved splits read 148.0 ± 5.5 and 217.2 ± 2.5 (n = 4
each); with the option on the M1 only it gave 201.3 tok/s at 4 / 0.6, 32 / 16, against 209.9 with both (one run each).
PR #39's logs read 126.6 ± 8.4 (n = 5) and 186.8 ± 5.0 (n = 4) for the two as-is cells.

**Generated tokens** (table 4). As is, the output depends on `--cache-gb`: three different outputs at 0.3, 0.6 and
2–4 GiB on the M1 (`u01`–`u03` are `cfabcb3` itself), two on the M4; between 0.6 and 2 GiB on the M1, 12 of 16 prompts
agree on all 10 tokens. With the option the 17 M1 runs at 0.15, 0.3, 0.6, 2 and 4 GiB give one output, and the M4's runs at
0.6, 2 and 4 GiB give one. The two Macs do not give each other's tokens in either mode (79–86 % equal), although each `gather_qmm` kernel gives the same bits on
both for a fixed input (`checks/kernel_outputs.m1_vs_m4.json`): that difference comes from other operators.

**Against the unmodified engine at the same budget** (table 4; the 24-step rows are `m4-256/`). The option's tokens
are not the as-is tokens of the same `--cache-gb`: launches that went out per pair are batched, and the two kernels
round differently.

| | cache GiB | steps | tokens equal %, as is vs on | prompts with every token equal, of 16 | first step that differs |
|---|---|---|---|---|---|
| M1 | 0.3 | 10 | 82.50 | 10 | 1 |
| M1 | 0.6 | 10 | 80.00 | 10 | 1 |
| M1 | 2 | 10 | 88.12 | 12 | 1 |
| M1 | 4 | 10 | 88.12 | 12 | 1 |
| M4 | 0.6 | 10 | 73.75 | 8 | 0 |
| M4 | 2 | 10 | 79.38 | 10 | 1 |
| M4 | 4 | 10 | 79.38 | 10 | 1 |
| M4 | 0.6 | 24 | 59.11 | 7 | 0 |
| M4 | 4 | 24 | 63.02 | 6 | 1 |

For scale, the unmodified engine against itself at another cache size: 80.00 % (9 prompts) between 0.3 and 0.6 GiB
and 88.75 % (12) between 0.6 and 2 GiB on the M1; 83.12 % (12) between 0.6 and 4 GiB on the M4 at 10 steps and
77.60 % (9) at 24. With the option every pair of cache sizes is 100 %. The first difference is at step 0 or 1 and a
prompt that has diverged stays diverged, so the percentage falls with the length of the run.

**DeepSeek** (no engine change here). `MoE._experts_into` gives a prefill group one
sorted launch over `slab.proj(...)`, the whole slab, once it has 32 rows per expert. With 384 experts, top-6 and
16-expert groups a `P`-token chunk gives a group `P / 4` pairs on average, so the launch is batched only while the slab
has at most `P / 16` slots: 256 slots for the default 4096-token chunk.

On the real weights (added Dec 27): layers 0–9 of DeepSeek-V4.1-Flash on the M4, engine at `cfabcb3`, one 4,096-token
chunk of this repository's README and docs, Engram rows zero as in `scripts/decode_speed.py` ([deepseek/tables.md](https://github.com/kangtegong/DeepInfer-Mac/blob/gather-dispatch-data/paper/logs/qwen-gather-dispatch/deepseek/tables.md); `ds_prefill.py` there wraps
`_slab_ffn` from outside the engine and can hand a launch its slot span or its slots gathered):

| `--cache-gb` | slots per layer | pairs that miss the batched kernel | chunk as is, s | chunk with every launch batched, s |
|---|---|---:|---|---|
| 4 | 151 / 110 | 1.3 % of 238,477 | 24.4–25.6 | 24.2–25.7 |
| 8 | 323 / 228 | 37.2 % of 239,773 | 27.6–30.8 | 24.6–25.6 |

The larger cache is the slower one, although both read the same 46.7 GB of experts. By layer the miss share at 8 GiB is
44–68 % in the five layers with 323 slots and 16–30 % in the five with 228, on either side of the 256 above. As is the
logits of the two cache sizes differ in bits (same argmax); with every launch batched they are bit-identical. Batched,
the chunk waits for the SSD for 12.1–12.6 of its 24–26 s.

The engine's own `_slab_ffn` on random
weights of the model's shapes (`bench_gather_dispatch.py --model deepseek --ffn`): 1024 pairs, 256 → 257 slots takes
26.8 → 135.3 ms on the M4, against 25.2 ms with the 16 slots as a view and 31.0 ms with them gathered; 512 pairs,
128 → 129 slots takes 13.1 → 68.5 ms on the M4 and 33.3 → 104.5 ms on the M1 (view 32.0, gathered 43.1).
`python scripts/gather_dispatch_count.py -m deepinfer_mac …` reports, for a real run, how many pairs miss the batched
kernel and how many a view or a gather would recover.

## Scope

- Every number above is the committed file (`z`, `n`, `K`, `q` runs for the option). Runs of the two earlier revisions
  (`w`, `x`, `y`, `m`, `L`, `p`, `r`) are in the tables under their revision; the second left launches under 16 pairs or
  under four pairs per slot on the per-pair kernel (114 repeated pairs among 2,359,296 per run).
- Two-Mac runs are 14 steps (29–55 s of decode); the splits were moved by hand, not by the planner.
- Background load: Spotlight indexing, about one core on the M1 throughout. During the `q` runs both Macs ran macOS
  media analysis or Spotlight indexing, 0.6–1.2 cores on the M4 and 0.8–1.8 on the M1; on the M4 it started with `K08`,
  the slower of the two option-on runs at 4 GiB. Earlier sessions: a macOS security scan on the M4, 0.7–0.9 of a core
  from `p02` on; media analysis plus Spotlight, about 1.2 cores, on the M4 during the `L` runs and on the M1 during
  the `r` runs.
- Run ids: `s`, `u` = `cfabcb3`; `g` = `cfabcb3` under an `mx.gather_qmm` wrapper (`run_gq.py`); `w` = first revision;
  `x`, `y`, `m`, `p`, `r`, `L` = second revision (`L`: merged locally with PR #39's `PIPE_GPU_IDLE_GAP_MS`);
  `z`, `n`, `K`, `q` = the committed file.
