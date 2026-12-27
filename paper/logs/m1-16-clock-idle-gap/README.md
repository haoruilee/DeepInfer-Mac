# M1 16 GiB: streamed decode loses the P-core clock once the P cluster idles for 0.2 ms

MacBook Pro M1 (MacBookPro17,1), 16 GiB, macOS 15.6.1, MLX 0.33.0, commit `cfabcb3` plus the keep-warm
patch, Qwen3-30B-A3B slab (48 layers × 128 experts), AC power and lid open in every run.
December 25 to 28, 2026. One base M1; the model-free check and the engine A/B were also run on a base M4.
DeepSeek-V4.1-Flash is measured on its real weights (section "DeepSeek-V4.1-Flash on the real weights").
The tables (`tables.md`), the raw JSONL and the probes and scripts cited below are on the fork branch [`keep-warm-data`](https://github.com/kangtegong/DeepInfer-Mac/tree/keep-warm-data/paper/logs/m1-16-clock-idle-gap).

## Finding

[`m1-16-keep-warm`](https://github.com/kangtegong/DeepInfer-Mac/tree/keep-warm-data/paper/logs/m1-16-keep-warm) showed that decode on this Mac stops getting faster between 4 and
9 GiB of expert cache because the compute thread's clock falls from 3.1 to 1.3 GHz, and that a helper
thread reading the SSD brings the clock back. It could not say which rule ties the clock to reads. There
is no such rule. The clock follows how long the performance (P) cores are left idle.

1. **The rule, measured without a model.** A thread that works 0.3 ms at a time runs at 3.1 GHz while it
   sleeps up to 0.15 ms between two stretches of work. With 0.24 ms of idle the same work runs at 1.2 GHz,
   and from 0.3 ms on it runs on efficiency (E) cores and takes 3 to 7 times as long. Work in stretches of
   10 ms keeps the full clock at any idle time.
2. **Anything that wakes a P core often enough removes it.** A second thread that does nothing but sleep
   50 µs at a time (a wake every 78 µs) holds 3.1 GHz at every idle time, from a child process as well.
   A wake every 0.22 ms or slower does not, and neither does the same thread at utility or background QoS.
3. **Streamed decode sits in that pattern.** In every layer the compute thread works about 0.5 ms and then
   waits about 1 ms for Metal, 48 times per token. At 9 GiB the cache has removed most reads and the
   clock is 1.2 GHz. At 4 GiB the waits are the same and the clock is 3.0 GHz with no helper, because the
   engine's read-ahead threads wake a P core during the waits. With read-ahead off the 4 GiB clock is
   1.46 GHz, although the compute thread then reads more experts on demand (82 per token against 53).
   Decode stopped improving between 4 and 9 GiB because the larger cache took those wakes away.
4. **The remedy needs no I/O.** `DEEPINFER_KEEP_WARM=1` runs the sleeping helper for exactly as long as
   the compute thread is blocked on Metal. With sleeps of 20 µs it is as fast as the
   reader of `m1-16-keep-warm` and reads nothing: with the shipped driver decode goes from 7.59 to 12.12 tok/s
   at 9 GiB (+60%, reader 12.13) and from 7.31 to 7.80 at 4 GiB (+7%, reader 7.68), with identical token IDs.
5. **How the process was started matters for the same reason.** Started from Terminal.app with its window
   frontmost, the same command runs at 2.2 GHz and 9.4 tok/s. With another app in front it runs at
   1.3 GHz and 7.7 tok/s, the same as over ssh. With the helper all three agree.
6. **It is a second mechanism beside the GPU ramp of `cor:dvfs-inversion`, not the same one.** In the
   micro-burst bench the gain of keep-warm work is the GPU's: a Metal job with the CPU asleep recovers 93%
   of it. In decode it is the other way round: keeping the GPU busy changes nothing, because the GPU never
   idles for more than the 0.5 ms of CPU work between two waits, while those 1 ms waits are five times the
   CPU cluster's 0.2 ms.
7. **A base M4 has the same threshold and loses far less to it.** Its decode has the same 48 waits per
   token (0.69 ms each at 9 GiB), but without a helper its compute thread comes back at 3.3–3.9 GHz of
   4.0–4.1, where the M1's comes back at 1.2–1.3 of 3.1. The option gives +1 to +2% at 9 GiB and +8 to +18%
   at 4 GiB on the M4, against +56 to +60% at 9 GiB on the M1.

## Check a Mac without a model

    python scripts/bench_cpu_idle_gap.py                # about 45 s
    python scripts/bench_cpu_idle_gap.py --tick 50      # the same with the sleeping helper
    python scripts/bench_cpu_idle_gap.py --grid         # work per burst against sleep, about 2 minutes

One thread runs a fixed amount of interpreter work, sleeps, and repeats. The clock is the thread's cycles
divided by its CPU seconds on P cores, read with `thread_selfcounts` (no sudo). No model, no GPU, standard
library only. Each row is measured for 2 s after 0.8 s of the same pattern.

Each cell below gives the clock while working, the share of the thread's CPU time on P cores when that is
neither all nor nothing, and how much longer one stretch of work took than with no sleep. Work per burst is
0.3 ms at the full clock. `ssh-*` runs were started over ssh with `nohup`, so their parent is `launchd`.
`term-*` runs were started from Terminal.app with its window frontmost (`front`) or with Finder frontmost
(`back`).

| run | launched from | helper | main thread QoS | runs |
|---|---|---|---|---:|
| ssh-none | launchd | none | 0x15 | 2 |
| ssh-tick50 | launchd | sleeps of 50 us in a thread | 0x15 | 1 |
| ssh-tick100 | launchd | sleeps of 100 us in a thread | 0x15 | 1 |
| ssh-tick150 | launchd | sleeps of 150 us in a thread | 0x15 | 1 |
| ssh-tick200 | launchd | sleeps of 200 us in a thread | 0x15 | 1 |
| ssh-tick50-process | launchd | sleeps of 50 us in a child process | 0x15 | 1 |
| ssh-tick50-utility | launchd | sleeps of 50 us in a thread at utility QoS | 0x15 | 1 |
| ssh-tick50-background | launchd | sleeps of 50 us in a thread at background QoS | 0x15 | 1 |
| term-front | Terminal | none | 0x21 | 2 |
| term-back | Terminal | none | 0x21 | 2 |

| sleep asked, µs | idle per cycle, µs | ssh-none | ssh-tick50 | ssh-tick100 | ssh-tick150 | ssh-tick200 | ssh-tick50-process | ssh-tick50-utility | ssh-tick50-background | term-front | term-back |
|---:|---:|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 3.16 GHz, ×1.00 | 3.12 GHz, ×1.00 | 3.12 GHz, ×1.00 | 3.11 GHz, ×1.00 | 3.12 GHz, ×1.00 | 3.07 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.17 GHz, ×1.00 | 3.16 GHz, ×1.00 | 3.17 GHz, ×1.00 |
| 20 | 32 | 3.16 GHz, ×1.00 | 3.09 GHz, ×1.02 | 3.09 GHz, ×1.02 | 3.07 GHz, ×1.02 | 3.11 GHz, ×1.01 | 3.07 GHz, ×1.00 | 3.14 GHz, ×0.99 | 3.19 GHz, ×0.99 | 3.18 GHz, ×1.00 | 3.17 GHz, ×1.00 |
| 50 | 79 | 3.13 GHz, ×1.01 | 3.09 GHz, ×1.01 | 3.08 GHz, ×1.02 | 3.07 GHz, ×1.02 | 3.10 GHz, ×1.01 | 3.08 GHz, ×1.00 | 3.13 GHz, ×1.00 | 3.20 GHz, ×0.99 | 3.19 GHz, ×0.99 | 3.16 GHz, ×1.00 |
| 100 | 154 | 3.15 GHz, ×1.01 | 3.12 GHz, ×1.01 | 3.10 GHz, ×1.01 | 3.10 GHz, ×1.01 | 3.09 GHz, ×1.02 | 3.07 GHz, ×1.00 | 3.11 GHz, ×1.01 | 3.19 GHz, ×0.99 | 3.16 GHz, ×1.00 | 3.17 GHz, ×1.00 |
| 150 | 235 | 1.23 GHz, 54% on P, ×3.05 | 3.09 GHz, ×1.01 | 3.07 GHz, ×1.02 | 1.23 GHz, 59% on P, ×2.95 | 1.24 GHz, 57% on P, ×2.98 | 3.07 GHz, ×1.00 | 1.18 GHz, 74% on P, ×2.87 | 1.23 GHz, 56% on P, ×3.04 | 1.36 GHz, ×2.32 | 1.23 GHz, 56% on P, ×2.86 |
| 200 | 319 | E cores, ×6.31 | 3.10 GHz, ×1.01 | 3.13 GHz, ×1.00 | E cores, ×4.40 | E cores, ×6.70 | 3.07 GHz, ×1.00 | E cores, ×6.30 | E cores, ×6.93 | 0.85 GHz, 29% on P, ×3.85 | E cores, ×3.29 |
| 300 | 469 | E cores, ×6.32 | 3.09 GHz, ×1.01 | 3.07 GHz, ×1.02 | E cores, ×5.57 | E cores, ×6.82 | 3.08 GHz, ×1.00 | E cores, ×6.83 | E cores, ×6.99 | E cores, ×4.75 | E cores, ×3.29 |
| 400 | 619 | E cores, ×6.36 | 3.08 GHz, ×1.02 | 3.11 GHz, ×1.01 | E cores, ×6.78 | E cores, ×6.83 | 3.08 GHz, ×1.00 | E cores, ×6.72 | E cores, ×6.39 | 1.03 GHz, 3% on P, ×4.76 | E cores, ×3.31 |
| 500 | 769 | E cores, ×6.40 | 3.10 GHz, ×1.01 | 3.09 GHz, ×1.01 | E cores, ×6.80 | E cores, ×6.84 | 3.07 GHz, ×1.00 | E cores, ×6.82 | E cores, ×6.91 | E cores, ×5.01 | E cores, ×3.30 |
| 750 | 1144 | E cores, ×6.53 | 3.11 GHz, ×1.01 | 3.11 GHz, ×1.01 | E cores, ×6.80 | E cores, ×6.82 | 3.08 GHz, ×1.00 | E cores, ×6.84 | E cores, ×6.93 | E cores, ×5.70 | E cores, ×4.83 |
| 1000 | 1516 | E cores, ×6.05 | 3.08 GHz, ×1.02 | 3.11 GHz, ×1.01 | E cores, ×6.78 | E cores, ×6.76 | 3.08 GHz, ×1.00 | E cores, ×6.81 | E cores, ×6.92 | E cores, ×5.49 | E cores, ×4.85 |
| 2000 | 2991 | E cores, ×5.15 | 3.07 GHz, ×1.02 | 3.10 GHz, ×1.01 | E cores, ×6.86 | E cores, ×6.83 | 3.08 GHz, ×1.00 | E cores, ×6.81 | E cores, ×6.95 | E cores, ×5.84 | E cores, ×4.67 |
| 5000 | 7359 | E cores, ×5.14 | 3.08 GHz, ×1.02 | 3.11 GHz, ×1.01 | E cores, ×6.79 | E cores, ×6.84 | 3.07 GHz, ×1.00 | E cores, ×6.81 | E cores, ×6.94 | E cores, ×6.06 | E cores, ×4.91 |
| 20000 | 27453 | E cores, ×5.18 | 3.06 GHz, ×1.02 | 3.09 GHz, ×1.01 | E cores, ×6.90 | E cores, ×6.88 | 3.06 GHz, ×1.00 | E cores, ×6.83 | E cores, ×6.95 | E cores, ×6.19 | E cores, ×4.98 |

Grid `ssh-grid-tick50`: launched from launchd, helper: sleeps of 50 us in a thread.

| work per burst | no sleep | sleep 50 µs | sleep 200 µs | sleep 500 µs | sleep 1000 µs | sleep 5000 µs |
|---:|---|---|---|---|---|---|
| 0.03 ms | 3.15 GHz, ×1.00 | 3.06 GHz, ×1.04 | 3.03 GHz, ×1.05 | 3.05 GHz, ×1.04 | 3.06 GHz, ×1.04 | 3.03 GHz, ×1.05 |
| 0.1 ms | 3.15 GHz, ×1.00 | 3.12 GHz, ×1.01 | 3.11 GHz, ×1.02 | 3.10 GHz, ×1.02 | 3.10 GHz, ×1.02 | 3.05 GHz, ×1.04 |
| 0.3 ms | 3.15 GHz, ×1.00 | 3.15 GHz, ×1.00 | 3.15 GHz, ×1.00 | 3.15 GHz, ×1.00 | 3.15 GHz, ×1.00 | 3.15 GHz, ×1.00 |
| 1 ms | 3.15 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.18 GHz, ×0.99 | 3.18 GHz, ×0.98 | 3.18 GHz, ×0.99 | 3.18 GHz, ×0.99 |
| 3 ms | 3.14 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.18 GHz, ×0.99 |
| 10 ms | 3.14 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.14 GHz, ×1.00 | 3.18 GHz, ×0.99 |

Grid `ssh-grid`: launched from launchd, helper: none.

| work per burst | no sleep | sleep 50 µs | sleep 200 µs | sleep 500 µs | sleep 1000 µs | sleep 5000 µs |
|---:|---|---|---|---|---|---|
| 0.03 ms | 3.14 GHz, ×1.00 | 3.20 GHz, ×0.99 | E cores, ×6.68 | E cores, ×6.93 | E cores, ×6.93 | E cores, ×6.95 |
| 0.1 ms | 3.20 GHz, ×1.00 | 3.18 GHz, ×1.01 | E cores, ×7.01 | E cores, ×7.02 | E cores, ×7.04 | E cores, ×7.05 |
| 0.3 ms | 3.19 GHz, ×1.00 | 3.19 GHz, ×1.00 | 0.94 GHz, 8% on P, ×5.87 | E cores, ×7.01 | E cores, ×7.02 | E cores, ×7.05 |
| 1 ms | 3.18 GHz, ×1.00 | 3.20 GHz, ×0.99 | 2.23 GHz, 82% on P, ×1.60 | E cores, ×4.26 | E cores, ×4.55 | E cores, ×6.66 |
| 3 ms | 3.17 GHz, ×1.00 | 3.17 GHz, ×1.00 | 2.73 GHz, ×1.16 | 2.26 GHz, ×1.40 | 2.11 GHz, ×1.50 | 1.07 GHz, 89% on P, ×3.04 |
| 10 ms | 3.20 GHz, ×1.00 | 3.15 GHz, ×1.02 | 3.15 GHz, ×1.02 | 3.16 GHz, ×1.01 | 3.18 GHz, ×1.00 | 3.13 GHz, ×1.02 |

The slowdown on E cores ranges from 3.3 to 7.0 across runs because the E cores' own clock does: 0.97 GHz
in the runs that show ×6.9 and 2.06 GHz in the runs that show ×3.3 (`e_ghz` in each JSON row).

### The same check on a base M4

MacBook Pro M4 (Mac16,1, 4P+6E), 24 GB, macOS 15.7.9, AC power, December 27. Two runs with no helper and one
with `--tick 50` between them (`probe/m4/`). The Mac was in use (a remote-desktop session and the usual apps,
load average 2.0 to 3.0, 3.0 GB of swap in use). The script was started from a desktop app and its main thread ran
at user-interactive QoS (0x21). The sleep overshoots by different amounts from run to run, so each cell is given
with its own idle time.

| sleep asked, µs | no helper, run 1: idle µs | no helper, run 1 | no helper, run 2: idle µs | no helper, run 2 | 50 µs helper: idle µs | 50 µs helper |
|---:|---:|---|---:|---|---:|---|
| 0 | 0 | 4.03 GHz, ×1.00 | 0 | 4.02 GHz, ×1.00 | 0 | 4.01 GHz, ×1.00 |
| 100 | 156 | 4.06 GHz, ×0.99 | 131 | 4.02 GHz, ×1.00 | 132 | 3.98 GHz, ×1.02 |
| 150 | 232 | 2.74 GHz, 90% on P, ×1.55 | 194 | 4.02 GHz, ×1.00 | 193 | 3.98 GHz, ×1.01 |
| 200 | 310 | 3.34 GHz, 6% on P, ×3.45 | 259 | 2.67 GHz, 51% on P, ×2.03 | 233 | 4.10 GHz, ×0.98 |
| 300 | 465 | E cores, ×4.33 | 385 | 2.44 GHz, 19% on P, ×3.10 | 345 | 4.15 GHz, 98% on P, ×0.99 |
| 400 | 530 | E cores, ×4.03 | 511 | E cores, ×4.37 | 435 | 4.23 GHz, ×0.95 |
| 1000 | 1261 | 3.05 GHz, 13% on P, ×3.43 | 1262 | E cores, ×4.77 | 1046 | 4.29 GHz, ×0.93 |
| 5000 | 6119 | E cores, ×4.58 | 6126 | E cores, ×5.40 | 5259 | 4.24 GHz, ×0.95 |
| 20000 | 23167 | E cores, ×4.69 | 23502 | E cores, ×5.51 | 21157 | 4.30 GHz, ×0.94 |

The threshold is where the M1's is. Up to 0.19 ms of idle per cycle the work runs at 4.0 GHz. At 0.23 to 0.26 ms
it runs at 2.7 GHz and takes 1.55 to 2.03 times as long. From 0.31 ms on, 81 to 100% of it runs on E cores and it
takes 3.1 to 5.5 times as long. With the helper it runs at 3.94 to 4.32 GHz at every sleep length. `tables.md` has
all 14 sleep lengths.

## With the model

`tools/decode_sections_ctl.py` replays one prompt (63 decoded tokens) at 9 GiB with a helper thread of a
chosen kind, and reads the compute thread's cycles and CPU time by core type. Unless a row says otherwise
the helper runs only while the compute thread is blocked in `np.array(...)` on a lazy MLX array. Every arm
ran in two blocks in mirrored order, two repeats per process, launched over ssh.

### What the helper does

| helper | runs | decode tok/s | compute thread on P cores, GHz | its CPU time on E cores | its CPU s | helper wakes per s | process system CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 20 | 7.59 (7.23–7.87) | 1.30 (1.23–1.37) | 7% | 3.87 | - | 0.83 |
| SSD reads of an expert file, while waiting for Metal | 4 | 10.34 (10.24–10.40) | 3.00 (2.98–3.01) | 0% | 1.68 | 17,496 | 0.87 |
| SSD reads of a file that is not part of the model, while waiting for Metal | 4 | 10.36 (10.29–10.42) | 2.99 (2.97–3.01) | 0% | 1.70 | 26,301 | 1.04 |
| page-cache reads, each followed by a 50 µs sleep, while waiting for Metal | 4 | 10.30 (10.29–10.33) | 3.05 (3.05–3.05) | 0% | 1.69 | 12,137 | 0.69 |
| sleeps of 50 µs, helper at background QoS, while waiting for Metal | 4 | 7.88 (7.69–7.99) | 1.38 (1.30–1.43) | 5% | 3.61 | 607 | 0.85 |
| SSD reads of an expert file, helper at background QoS, while waiting for Metal | 4 | 7.61 (7.46–7.81) | 1.35 (1.30–1.41) | 4% | 3.83 | 5,937 | 1.93 |
| reads from a RAM disk, while waiting for Metal | 4 | 10.09 (9.83–10.43) | 2.96 (2.93–2.99) | 0% | 1.76 | 78,545 | 1.67 |
| SSD reads of an expert file, all the time | 4 | 10.45 (10.27–10.56) | 2.98 (2.97–2.98) | 0% | 1.70 | 12,785 | 0.99 |
| SSD reads in a child process, all the time | 4 | 10.62 (10.59–10.65) | 2.97 (2.97–2.97) | 0% | 1.70 | - | 0.48 |
| SSD reads in a process started from Terminal.app, all the time | 4 | 8.85 (8.68–9.04) | 2.96 (2.94–2.98) | 55% | 2.96 | - | 0.77 |
| sleeps of 50 µs, all the time | 4 | 10.46 (10.20–10.71) | 3.06 (3.02–3.08) | 0% | 1.65 | 9,933 | 0.56 |

Reads from the SSD, reads from a RAM disk, reads from the page cache and plain sleeps all hold the clock.
The same helpers on the E cores do not. A reader in another process holds it too. When that process belongs
to the frontmost app, the compute thread keeps the clock but spends half of its CPU time on E cores.

### How often the helper wakes

| helper sleeps, µs | its period, µs | runs | decode tok/s | compute thread on P cores, GHz | its CPU s |
|---:|---:|---:|---:|---:|---:|
| 50 | 79 | 4 | 10.56 (10.43–10.71) | 3.07 (3.05–3.08) | 1.65 |
| 100 | 150 | 4 | 10.32 (10.25–10.35) | 3.06 (3.05–3.06) | 1.65 |
| 150 | 219 | 4 | 9.80 (9.71–9.90) | 2.57 (2.53–2.63) | 1.95 |
| 200 | 274 | 4 | 9.59 (9.37–9.71) | 2.36 (2.19–2.62) | 2.10 |
| 300 | 375 | 4 | 8.49 (8.38–8.55) | 1.63 (1.58–1.65) | 3.02 |
| 500 | 570 | 4 | 7.99 (7.69–8.23) | 1.43 (1.36–1.49) | 3.44 |
| 1000 | 1094 | 4 | 7.75 (7.67–7.80) | 1.33 (1.28–1.36) | 3.75 |
| no helper | - | 20 | 7.59 (7.23–7.87) | 1.30 (1.23–1.37) | 3.87 |

The clock holds while the helper's period is 0.15 ms or shorter and falls between 0.15 and 0.22 ms, the
same place as in the model-free table.

### How the process was launched

| launched from | runs | decode tok/s | compute thread on P cores, GHz | its CPU time on E cores | its CPU s |
|---|---:|---:|---:|---:|---:|
| Terminal.app, its window frontmost | 8 | 9.43 (9.33–9.46) | 2.21 (2.19–2.24) | 0% | 2.19 |
| Terminal.app, Finder frontmost | 8 | 7.68 (7.41–7.89) | 1.31 (1.24–1.38) | 6% | 3.79 |
| ssh | 20 | 7.59 (7.23–7.87) | 1.30 (1.23–1.37) | 7% | 3.87 |

XNU sets `THREAD_GROUP_FLAGS_UI_APP` on the thread group of a coalition that holds a foreground application
and clears it when it holds none (`osfmk/kern/coalition.c`, `task_coalition_thread_group_focal_update`,
lines 1787–1798 in `xnu-11215.1.10`). A shell started from Terminal.app is in Terminal's coalition. A
shell started by `sshd` is not in any app's coalition.

Every run in these three tables produced the same token sequence (1 distinct).

## Where decode sits

`tools/decode_sections_op.py` is the same probe and also records the start and end of every wait for
Metal. Half of the 95 waits per token return within a few microseconds because the array was already
evaluated. The other half, one per layer, are the real ones.

| cache GiB | helper | runs | decode tok/s | compute thread on P cores, GHz | waits for Metal over 0.2 ms, per token | their median, ms | compute-thread CPU per such wait, ms | experts read on demand, per token | read ahead in background threads, GiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | none | 4 | 6.88 | 1.22 | 48 | 1.21 | 1.40 | 10.6 | 1.0 |
| 9 | sleeps of 50 µs | 4 | 10.76 | 3.11 | 48 | 1.04 | 0.54 | 11.1 | 1.0 |
| 6 | none | 4 | 7.18 | 2.26 | 48 | 1.13 | 1.02 | 27.8 | 3.3 |
| 6 | sleeps of 50 µs | 4 | 8.18 | 3.12 | 48 | 1.05 | 0.74 | 29.0 | 3.3 |
| 4 | none | 4 | 6.67 | 3.04 | 48 | 1.11 | 0.77 | 53.3 | 6.8 |
| 4 | sleeps of 50 µs | 4 | 6.81 | 3.11 | 48 | 1.06 | 0.76 | 54.4 | 6.8 |

The waits are the same at every cache size: 48 per token, 1.0 to 1.2 ms each. What changes is the compute
thread's CPU time between two waits, 0.54 ms at the full clock and 1.40 ms once it has decayed. The wait
itself is also 0.05 to 0.17 ms shorter with the helper.

The process blocks 69, 189 and 358 times per token at 9, 6 and 4 GiB (`ru_nvcsw`), about 6.7 times per
expert read on demand.

### Read-ahead off

| cache GiB | read-ahead | helper | runs | decode tok/s | compute thread on P cores, GHz | its CPU time on E cores | experts read on demand, per token | read ahead in background threads, GiB |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 4 | engine default | none | 4 | 6.35 (6.26–6.42) | 2.89 (2.84–2.95) | 0% | 52.7 | 6.8 |
| 4 | off | none | 4 | 4.95 (4.91–4.99) | 1.46 (1.42–1.51) | 7% | 82.1 | 0.0 |
| 4 | off | sleeps of 50 µs | 4 | 5.97 (5.77–6.10) | 3.08 (3.06–3.10) | 0% | 82.1 | 0.0 |
| 9 | off | none | 4 | 7.12 (7.05–7.19) | 1.08 (1.06–1.11) | 21% | 16.1 | 0.0 |

distinct output token sequences over ctlE–ctlH: 1

`--readahead 0` sets `layer.readahead = 0` on every layer and `model.activation_readahead = 0`. Four runs
per row in two mirrored blocks (`ctlG`, `ctlH`), one prompt, 63 decoded tokens.

Reads on demand do not hold the clock: the compute thread and the reader threads are blocked while they
run, and the P cores sit idle. Read-ahead does, because its completions wake threads while the compute
thread waits for Metal. Of the 1.40 tok/s between read-ahead off and on at 4 GiB (4.95 and 6.35), the
sleeping helper recovers 1.02 with read-ahead still off (5.97). On this Mac an A/B of an I/O policy for
streamed decode therefore also measures how often that policy wakes a P core.

## The option

`DEEPINFER_KEEP_WARM=1` starts the sleeping helper and nothing else. The reading helper of `m1-16-keep-warm` and
the spinning one are diagnostic variants in `experiments/keep_warm_variants.py`, which installs one into the driver
it runs; no value of the option selects them (changed on December 28 after review: until then `tick` named the
sleeping helper and `1` the reader, which is how the runs below were launched; `tick` is still accepted, and in the
tables below `tick` is the sleeping helper and `read` the reading one). The shipped driver, four prompts × 64 tokens per command, each arm twice in mirrored
order, launched over ssh (`engine/final`):

    python experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9
    DEEPINFER_KEEP_WARM=1 python experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9
    python experiments/keep_warm_variants.py read experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9   # diagnostic

| cache GiB | decode tok/s: unset | the option (sleeping helper) | reading helper (diagnostic) | requests per arm |
|---:|---:|---:|---:|---:|
| 4 | 7.31 | 7.80 (+7%) | 7.68 (+5%) | 8 |
| 9 | 7.59 | 12.12 (+60%) | 12.13 (+60%) | 8 |

distinct output token sequences per prompt: {'code': 1, 'explain': 1, 'story': 1, 'zh': 1}

All 48 requests gave one token sequence per prompt. `tick` is ahead of unset in 16 of 16 prompt-and-command
pairs. Against the reader it is +0.1% at 9 GiB (ahead in 3 of 8 pairs) and +1.6% at 4 GiB (6 of 8). Swap in use
was 733 MB at the start and 725 MB at the end. The load average was 6.9 at the end of the first 4 GiB unset
command and between 2.3 and 4.8 otherwise.

### How long the helper sleeps

`tools/cpu_warm_tickexp.py` is the helper with its sleep length taken from an environment variable, used
only for this table. Two commands per arm in mirrored order, 9 GiB. Python's `time.sleep` overshoots:
sleeps of 50, 20 and 5 µs wake every 78, 32 and 10 µs.

| helper | requests | decode tok/s | against unset |
|---|---:|---:|---:|
| unset | 8 | 7.80 (7.39–8.19) | 0% |
| tick, sleeps of 50 µs (wakes every 78 µs) | 8 | 11.75 (10.30–13.07) | +51% |
| tick, sleeps of 20 µs (every 32 µs) | 8 | 11.99 (10.47–13.20) | +54% |
| tick, sleeps of 5 µs (every 10 µs) | 8 | 12.03 (10.38–13.21) | +54% |
| reading helper (diagnostic), 16 KiB reads (every 57 µs) | 8 | 11.95 (10.43–13.24) | +53% |

distinct output token sequences per prompt: {'code': 1, 'explain': 1, 'story': 1, 'zh': 1}

Paired by prompt and command, sleeps of 20 µs beat 50 µs in 8 of 8 pairs (+2.0% on average) and equal the
reader (−0.4%, ahead in 4 of 8). Sleeps of 5 µs add nothing (+0.4%, ahead in 3 of 8). The helper
therefore sleeps 20 µs. A status query of mine ran a one-second Python process on this Mac during the
first tick-5 command.

The first session with the shipped driver, when the helper still slept 50 µs (`engine/repro`):

| cache GiB | decode tok/s: unset | the option (sleeping helper) | reading helper (diagnostic) | requests per arm |
|---:|---:|---:|---:|---:|
| 4 | 7.17 | 7.97 (+11%) | 7.99 (+11%) | 8 |
| 9 | 6.97 | 11.78 (+69%) | 12.60 (+81%) | 8 |

distinct output token sequences per prompt: {'code': 1, 'explain': 1, 'story': 1, 'zh': 1}

### What the helper costs in power

`DEEPINFER_KEEP_WARM=1` against unset, December 28 (`power-1228/`). One fresh process per arm at a 9 GiB cache: a
fill round of the six prompts, then 300 s timed, 256 tokens per request, board power from the PMU's one-minute
means. Two passes in the two orders (unset then the option, the option then unset), with 180 s of rest before
every arm.

| | decode tok/s, pass 1 / 2 | board W, pass 1 / 2 | J per token, pass 1 / 2 | both passes: decode tok/s | board W | J per token |
|---|---|---|---|---:|---:|---:|
| unset | 7.46 / 7.52 | 6.8 / 6.5 | 0.95 / 0.89 | 7.49 | 6.65 | 0.92 |
| `DEEPINFER_KEEP_WARM=1` | 12.51 / 12.42 | 10.8 / 10.9 | 0.91 / 0.93 | 12.47 (+66%) | 10.84 (+63%) | 0.92 (0%) |

The conditions of the four arms, in the order they ran:

| pass | arm | timed s | tokens | board W in the 180 s before | chassis °C, start → end | thermal state | compute thread GHz | macOS media analysis, % of one core |
|---|---|---:|---:|---|---|---|---:|---:|
| 1 | unset | 321 | 2,304 | 2.8, 2.8 | 25.9 → 26.5 | Nominal | 1.27 | 92 |
| 1 | the option | 303 | 3,584 | 2.9, 2.7 | 26.6 → 28.0 | Nominal | 3.09 | 85 |
| 2 | the option | 305 | 3,584 | 2.9, 2.8 | 27.9 → 29.1 | Nominal | 3.09 | 83 |
| 2 | unset | 317 | 2,304 | 2.8, 2.8 | 28.6 → 28.6 | Nominal | 1.27 | 80 |

70 requests, one token sequence per prompt across the four arms, and swap did not grow. The helper draws 4.2 W
more at the board and decodes 66% faster, so a token costs the same energy, 0.92 J with and without it: the
option is the lower one in pass 1 (0.91 against 0.95) and the higher one in pass 2 (0.93 against 0.89). The timed
phase ends with the request in flight, which is why its length differs between arms. The process is busy on 0.37
cores with the helper against 0.62 without it: at 3.1 GHz the same work takes fewer CPU-seconds than at 1.27 GHz.
macOS media analysis ran throughout, at 0.8 to 0.9 of a core in every arm.

An earlier run with the reading helper as a third arm (December 27, `power/`): unset, `tick`, `read`, then
`read`, `tick`, unset, without rests between the arms, and with macOS media analysis and Spotlight at 0.6 to
1.0 cores at the arm boundaries of pass 1 and 1.6 cores between the `tick` and unset arms of pass 2.

| helper | decode tok/s, pass 1 / 2 | board W, pass 1 / 2 | J per token, pass 1 / 2 | both passes: decode tok/s | board W | J per token |
|---|---|---|---|---:|---:|---:|
| unset | 7.45 / 8.24 | 6.4 / 8.6 | 0.89 / 1.08 | 7.84 | 7.5 | 0.99 |
| the option (sleeping helper) | 12.57 / 12.09 | 10.9 / 12.5 | 0.91 / 1.09 | 12.33 (+57%) | 11.7 | 1.00 (+1%) |
| reading helper (diagnostic) | 12.51 / 12.52 | 13.7 / 12.8 | 1.16 / 1.08 | 12.51 (+60%) | 13.2 | 1.12 (+13%) |

111 requests, one token sequence per prompt across every arm and pass. The reading helper reaches the same speed
for 1.5 W more than the sleeping one. An earlier pair of runs with the reading helper alone gave 7% more energy
per token at 9 GiB and 11% more at 4 GiB (`m1-16gb-keep-warm-power-e7f636a` and `-4gib-`).

### The engine on a base M4

The M4 of the model-free check above (MacBook Pro, 4P+6E, 24 GB, macOS 15.7.9, AC power), December 27, nobody at
the keyboard, 2.1 to 2.2 GB of swap in use and not growing. The shipped driver, the two commands of "The option"
and the reader, each arm twice in mirrored order (`engine/m4`):

| cache GiB | decode tok/s: unset | the option (sleeping helper) | reading helper (diagnostic) | requests per arm |
|---:|---:|---:|---:|---:|
| 4 | 7.19 | 7.76 (+8%) | 7.81 (+9%) | 8 |
| 9 | 17.39 | 17.63 (+1%) | 17.73 (+2%) | 8 |

All 48 requests gave one token sequence per prompt.

`kw_power.py` keeps the expert cache across requests and reads the compute thread's cycle counters. 60 s per arm
after a fill round of the six prompts, two passes in mirrored order (`engine/m4-clock`):

| cache GiB | helper | requests | decode tok/s, pass 1 / 2 | compute thread on P cores, GHz, pass 1 / 2 | its CPU per token, ms | process busy cores | P-cluster W |
|---:|---|---:|---|---|---:|---:|---:|
| 9 | unset | 16 | 17.94 / 18.07 | 3.86 / 3.86 | 18.1 | 0.38 | 2.0 |
| 9 | the option (sleeping helper) | 16 | 18.39 / 18.47 (+2%) | 3.96 / 3.97 | 18.0 | 0.44 | 2.9 |
| 4 | unset | 11 | 6.30 / 6.62 | 3.48 / 3.35 | 30.7 | 0.26 | 1.2 |
| 4 | the option (sleeping helper) | 12 | 7.70 / 7.54 (+18%) | 4.03 / 4.01 | 25.9 | 0.28 | 2.4 |

One token sequence per prompt at each cache size; the compute thread spent none of its CPU time on E cores.

The waits, with `tools/decode_sections_op.py` as in "Where decode sits" (`model/m4E`; one prompt, the cache
cleared before each repeat; macOS media analysis and Spotlight indexing were running, load average 2.7 to 3.6):

| cache GiB | helper | runs | decode tok/s | compute thread on P cores, GHz | waits for Metal over 0.2 ms, per token | their median, ms | compute-thread CPU per such wait, ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 9 | none | 4 | 12.97 | 3.31 | 48 | 0.69 | 0.46 |
| 9 | sleeps of 50 µs | 4 | 13.86 (+7%) | 4.10 | 48 | 0.74 | 0.39 |
| 4 | none | 4 | 6.18 | 3.72 | 48 | 1.57 | 0.60 |
| 4 | sleeps of 50 µs | 4 | 6.80 (+10%) | 4.10 | 48 | 1.39 | 0.54 |

The M4's decode has the same 48 waits per token, every one longer than the threshold (0.69 ms at 9 GiB), and the
helper brings the compute thread to 4.0–4.1 GHz in every row. What differs between the chips is how far the clock
falls without it: to 3.3–3.9 GHz on the M4, 81 to 97% of the clock with the helper, and to 1.2–1.3 GHz on the M1,
39 to 42%. The model-free check shows the same difference one step earlier: after a gap of 0.23 to 0.26 ms the
M4's work ran at 2.7 GHz, 67% of its full clock, and the M1's at 1.23 GHz, 39%.

On both Macs the helper leaves the compute thread's work as it is and changes only how long it takes
(9 GiB, 63 decoded tokens, 4 runs per row, `model/ctlE`, `ctlF`, `m4E`):

| Mac | helper | compute thread: billion cycles | its CPU s | decode s |
|---|---|---:|---:|---:|
| M1 | none | 5.50 | 4.23 | 9.16 |
| M1 | sleeps of 50 µs | 5.05 | 1.62 | 5.86 |
| base M4 | none | 4.65 | 1.41 | 4.86 |
| base M4 | sleeps of 50 µs | 4.81 | 1.17 | 4.54 |

The M1 gets back 2.61 s of compute-thread time and 3.30 s of decode, the M4 0.24 s and 0.32 s. Decode therefore
gains 1 to 18% on the M4 where the M1 gains 56 to 60% at 9 GiB. The helper costs 0.9 to 1.2 W in the P cluster
of the M4.

## DeepSeek-V4.1-Flash on the real weights

December 27 ([deepseek/tables.md](https://github.com/kangtegong/DeepInfer-Mac/blob/keep-warm-data/paper/logs/m1-16-clock-idle-gap/deepseek/tables.md)). Layers 0–2 of the converted checkpoint on
this M1, engine at `cfabcb3` and not changed: `ds_layers.py` builds the layers as `scripts/real_check.py`
does and routes the model module's `np.array`, the one host sync per layer, through
`KeepWarm().array` of this PR. Batch-1 decode of one fixed text after a 22-token prompt, several
passes in a row, two runs per row in mirrored order.

| what decode reads from the SSD | helper | ms per token | compute thread, CPU ms per token on P / E cores | GHz on P cores | median wait for Metal, ms |
|---|---|---|---|---|---|
| nothing (16 tokens per pass, 8 GiB cache, passes 2–6) | none | 46.8–50.9 | 0.0–2.3 / 20.5–27.6 | on the E cores | 4.01–4.59 |
| nothing | `tick` | 35.0–36.3 | 4.8–5.0 / 0.0 | 2.81–2.92 | 3.07–3.15 |
| nothing | a second process that sleeps 20 µs at a time | 34.7–35.6 | 4.6–4.8 / 0.0 | 2.99–3.01 | 3.07–3.13 |
| nothing; speculative reads off | none | 44.6–47.8 | 0.0–1.6 / 19.9–25.7 | on the E cores | 4.64–5.30 |
| nothing; speculative reads off | `tick` | 34.2–34.4 | 4.5–4.7 / 0.0 | 2.82–2.94 | 3.17–3.21 |
| 27 % of the routed experts (pass 1 of the same runs) | none | 57.2–58.1 | 6.4–6.6 / 0.0 | 2.96–3.01 | 3.26–3.29 |
| 27 % | `tick` | 56.8–57.5 | 6.6 / 0.0 | 2.97–3.02 | 3.15–3.18 |
| 18–20 % (64 tokens per pass, 8 GiB) | none | 49.2–53.5 | 6.0–6.5 / 0.0 | 2.71–2.84 | 3.29–3.36 |
| 18–20 % | `tick` | 50.9–54.6 | 6.0–6.3 / 0.0 | 2.88–2.92 | 3.21–3.36 |
| 37–39 % (64 tokens per pass, 4 GiB) | none | 64.3–66.1 | 6.2–6.5 / 0.0 | 2.90–2.92 | 3.33–3.38 |
| 37–39 % | `tick` | 64.6–65.8 | 6.4–6.6 / 0.0 | 2.87–2.89 | 3.28–3.33 |

Once every routed expert is in the cache the compute thread leaves the performance cores. It runs on the
efficiency cores at 1.3–1.5 GHz, uses four to six times the CPU time, and a token takes 46.8–50.9 ms.
With the helper it stays on a performance core at 2.8–2.9 GHz and a token takes 35.0–36.3 ms, 27–28 %
less in both run pairs. A second process that only sleeps 20 µs at a time does the same, so it is the
wakes and nothing the helper computes. The wait for Metal is three times Qwen's here (3.1 ms against
1.08 ms), and where Qwen's thread is slowed on its performance core, this one is moved off it.

Speculative reads (`--spec-k`, on by default) do not supply the wakes once what they predict is cached:
with them off the rows read the same. Expert reads do. With 18–39 % of the routed experts coming from
the SSD the thread holds 2.7–3.0 GHz with no helper and the helper changes nothing, as with Qwen at
4 GiB. So on DeepSeek the option matters in the same place as on Qwen: where the cache is large enough
that decode stops reading.

All 84 passes pick the same experts per text (`picks_sha`). macOS indexing (`mds_stores`,
`mediaanalysisd`) ran on the efficiency cores during the three chains: the E cluster was 80–100 % busy
in most passes and 50–62 % in one unhelped run, which read 45.5–47.8 ms per token, so the unhelped
time is not the daemons' share of those cores. The performance cluster was idle before each chain.

**Base M4**, layers 0–9, 8 GiB cache, 16 tokens per pass (`d7`): the compute thread is on performance
cores at 3.75–3.84 GHz in all 36 passes, with or without the helper, at 15.6–17.9 ms of CPU per token.
There is no CPU clock to recover on the M4 on this model, as on Qwen. A token's time there follows the
GPU's clock: 95.0–97.2 ms at 1048–1168 MHz, 92.2–92.7 ms at 1446–1508 MHz beside a process that sleeps
20 µs at a time, 135.6 ms once it has fallen to 443 MHz. That clock is the subject of #39.

The option of this PR is wired into the Qwen slab layer. On DeepSeek the same call is applied from
outside the engine, at the one line it would change: `np.array` → `KeepWarm.array` at the host sync in
`deepinfer_mac/model/model.py`.

## The micro-burst of `bench_keepwarm_vs_slack.py`: CPU or GPU

`cor:dvfs-inversion` (`paper/sections/scaling.tex`) attributes the gain of keep-warm work between
micro-bursts to the GPU's frequency ramp after an idle gap. In `scripts/bench_keepwarm_vs_slack.py` the
keep-warm arm is the main thread submitting Metal jobs through the whole gap, so the CPU is not left alone
in that arm either. After the finding above I could not tell which of the two the gain belonged to.
`tools/microburst_cpu_gpu.py` runs the same burst with three more arms: the sleeping helper with the GPU
idle, a spinning main thread with the GPU idle, and one Metal job queued with `mx.async_eval` for 80% of
the gap while the main thread sleeps. Process CPU time by core type is from `proc_pid_rusage`.

Gap 20 ms. 3 processes × 3 rounds × 60 bursts per arm.

| in the gap | CPU | GPU | burst ms (range of round means) | process CPU per burst, ms | of it on P cores | P clock, GHz | against the baseline |
|---|---|---|---:|---:|---:|---:|---:|
| main thread sleeps (upstream baseline) | idle | idle | 7.22 (7.19–7.27) | 1.03 | 0% | - | ×1.00 |
| main thread submits Metal jobs back to back (upstream keep-warm) | waits on Metal | busy | 5.44 (5.32–5.53) | 0.84 | 0% | - | ×1.33 |
| main thread sleeps, a helper sleeps 50 µs at a time | woken every 78 µs | idle | 6.90 (6.86–6.96) | 0.32 | 100% | 2.96 | ×1.05 |
| main thread spins on the clock | spinning | idle | 6.89 (6.81–7.09) | 0.11 | 100% | 2.99 | ×1.05 |
| one Metal job for 80% of the gap, main thread sleeps | idle | busy | 5.57 (5.45–5.63) | 0.95 | 0% | - | ×1.30 |

Gap 2 ms. 3 processes × 3 rounds × 60 bursts per arm.

| in the gap | CPU | GPU | burst ms (range of round means) | process CPU per burst, ms | of it on P cores | P clock, GHz | against the baseline |
|---|---|---|---:|---:|---:|---:|---:|
| main thread sleeps (upstream baseline) | idle | idle | 7.09 (7.02–7.17) | 0.88 | 0% | - | ×1.00 |
| main thread submits Metal jobs back to back (upstream keep-warm) | waits on Metal | busy | 5.17 (4.84–5.33) | 0.82 | 0% | - | ×1.37 |
| main thread sleeps, a helper sleeps 50 µs at a time | woken every 78 µs | idle | 6.73 (6.66–6.81) | 0.31 | 100% | 2.99 | ×1.05 |
| main thread spins on the clock | spinning | idle | 7.00 (6.93–7.04) | 0.86 | 0% | - | ×1.01 |
| one Metal job for 80% of the gap, main thread sleeps | idle | busy | 6.10 (5.75–6.32) | 0.79 | 0% | - | ×1.16 |

The gain belongs to the GPU, as the paper says. With the CPU idle, the GPU-only arm recovers 1.65 of the
1.78 ms that upstream keep-warm saves at a 20 ms gap (93%). Waking the P cores with the GPU idle saves
0.32 ms (18%), which is the burst's own CPU work moving from E cores to P cores. In the upstream keep-warm
arm the process never leaves the E cores, so that arm contains none of the CPU effect. I did not measure
the two together.

On this M1 the idle burst is as slow after a 2 ms gap as after 20 ms (7.09 and 7.22 ms), and a Metal job
that covers 1.6 ms of a 2 ms gap recovers half of the gain (0.99 of 1.92 ms). The published log has
10.77 ms idle and 3.51 ms warm on an M4 Air at 20 ms; this Mac has 7.22 and 5.44.

### Does the GPU ramp matter in decode?

`tools/gpuwarm.sh` runs the 9 GiB decode of the tables above while a second process (`tools/gpu_warm.py`)
submits small Metal jobs back to back. Four runs per row in two mirrored blocks, one prompt, 63 decoded tokens.

| helper in the engine | second process runs on the GPU | one job every, ms | runs | decode tok/s | compute thread on P cores, GHz | median wait for Metal, ms |
|---|---|---:|---:|---:|---:|---:|
| none | nothing | - | 4 | 7.72 (7.50–7.98) | 1.33 | 1.08 |
| none | 256×256 matmuls back to back | 0.33 | 4 | 9.29 (9.09–9.57) | 2.34 | 1.10 |
| sleeps of 50 µs | nothing | - | 4 | 10.47 (10.19–10.74) | 3.05 | 1.08 |
| sleeps of 50 µs | 256×256 matmuls back to back | 0.33 | 4 | 10.35 (10.12–10.58) | 2.95 | 1.06 |
| sleeps of 50 µs | 256×256 matmuls, 200 µs sleep after each | 0.65 | 4 | 10.16 (9.79–10.43) | 2.99 | 1.12 |
| sleeps of 50 µs | 1024×1024 matmuls back to back | 1.68 | 4 | 7.23 (7.08–7.37) | 3.00 | 1.76 |

distinct output token sequences: 1

With the GPU kept busy by a 256×256 matmul every 0.33 ms, the wait for Metal stays at 1.06 ms against 1.08
and decode at 10.35 tok/s against 10.47. In decode the GPU is never idle for longer than the CPU stretch
between two waits, 0.5 ms with the helper and 1.4 ms without, and in this session the wait is 1.08 ms in
both cases. The GPU
ramp of the corollary does not come into play here. The CPU threshold of 0.2 ms does.

The second row is the CPU rule once more, from another process: with no helper in the engine, the CPU thread
of the second process wakes on a P core every 0.33 ms, and the compute thread runs at 2.34 GHz instead of
1.33. In the table of helper periods a wake every 0.27 to 0.38 ms gives 2.36 to 1.63 GHz. Larger jobs
compete for the GPU: 1024×1024 matmuls lengthen the wait to 1.76 ms.

## What the open kernel source says

Read in `xnu-11215.1.10` (macOS 15.0). The performance controller itself is closed.

- The scheduler tells the controller when a thread goes on and off a core. `struct going_off_core`
  (`osfmk/arm/machine_routines.h`, line 858) carries the thread, its thread group and a timestamp, and no
  reason for the block. A thread blocked on a disk read, on a timer and on Metal look the same there, which
  fits a timer wake doing as much as a read.
- Frontmost state reaches the controller as a thread-group flag (see "How the process was launched").

The 0.2 ms threshold, the move to E cores and the time a long burst needs to regain the clock are
measurements on this Mac. The source does not give them.

## Conditions

- The engine and the probe are measured on one base M1 and one base M4; the probe gives the same table
  on any other Apple-silicon Mac in under a minute.
- Streamed paths only. Resident layers do not wait for Metal per layer and never start the helper. Qwen
  is measured through the shipped driver with the option of this PR; DeepSeek-V4.1-Flash on its real
  weights with the same call applied from outside the engine (layers 0–2 on the M1, 0–9 on the M4, see
  "DeepSeek-V4.1-Flash on the real weights").
- The helper thresholds come from Python's `time.sleep`, which overshoots: a 50 µs sleep wakes every 78 µs.
- The tick-period, read-ahead and micro-burst runs followed two 34.8K-token prefill runs, with 520 to
  600 MB of swap in use and falling. The GPU and final-driver runs followed index replays that held
  9.6 GiB, with 829 MB falling to 725 MB. The earlier runs had 270 MB; the DeepSeek chains 264 MB. Swap
  did not grow during any run.

## Files

On the data branch, not in this PR:

    make_tables.py     prints every table above from the files below
    tables.md          its output
    probe/             bench_cpu_idle_gap.py --json, one file per run; probe.log
    probe/m4/          the same check on the base M4, three runs; probe.log
    model/             ctlA–D, S: helper kinds and sleep lengths (ssh); ctlT–W: Terminal.app; ctlE–F: waits;
                       ctlG–H: read-ahead off; m4E: the waits on the base M4
    model/gpuwarm/     decode with a second process keeping the GPU busy
    engine/final/      the shipped driver with the helper as shipped (sleeps of 20 µs), unset / tick / read
    engine/tickperiod/ the shipped driver, tick with 50, 20 and 5 µs sleeps
    engine/repro/      the shipped driver in the first session (sleeps of 50 µs)
    engine/smoke/      kw_power.py, 40 s per arm, unset / tick / read
    engine/m4/         the shipped driver on the base M4, unset / tick / read at 9 and 4 GiB; the runner scripts; run.log
                       (its four `kw_power ... exit 1` lines at 03:27 are a wrong import path, rerun from 03:29)
    engine/m4-clock/   kw_power.py on the base M4, 60 s per arm, unset / tick at 9 and 4 GiB, two passes; SoC traces
    power/             kw_power.py, 300 s per arm, unset / tick / read at 9 GiB, two passes; telemetry, tables, tools
    power-1228/        kw_power.py, 300 s per arm, unset / the option at 9 GiB, both orders, 180 s of rest before
                       every arm; telemetry, 15-second samples of the other processes, tables, tools
    microburst/        microburst_cpu_gpu.py, three processes
    deepseek/          DeepSeek-V4.1-Flash, real weights: decode on layers 0–2 (M1) and 0–9 (M4) with and without the helper;
                       ds_layers.py, the chain scripts, SoC traces, tables.py and its output tables.md
    tools/             the probes, plans and runner scripts as they ran
