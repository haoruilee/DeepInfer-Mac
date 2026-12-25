# M1 16 GiB: decode clock vs expert cache, and `DEEPINFER_KEEP_WARM`

MacBook Pro M1 (MacBookPro17,1), 16 GiB, macOS 15.6.1, MLX 0.33.0, commit `cfabcb3`, Qwen3-30B-A3B slab
(48 layers × 128 experts), AC power in every run. December 25, 2026. One machine.

> **Superseded on December 26 by [`m1-16-clock-idle-gap`](../m1-16-clock-idle-gap/).** The measurements below stand.
> The explanation does not: the clock follows how often a performance core is woken, not SSD reads. Reads were
> one way of waking it.

## Finding

On this machine decode throughput stops rising between 4 and 9 GiB of expert cache, although misses and
SSD wait keep falling. In streamed decode the router's output has to come back to the CPU in every layer
before the expert rows can be picked, so the compute thread runs in sub-millisecond bursts between Metal
waits. macOS keeps that thread near 3.1 GHz while the SSD is being read and lets it fall to 1.4 GHz once
a large cache has removed most reads. The thread then executes fewer instructions but needs more CPU time.

A helper thread that only reads an expert file with `F_NOCACHE` brings the clock back, using about 0.1 s
of CPU over a 63-token decode. `DEEPINFER_KEEP_WARM=1` runs that helper for exactly as long as the compute
thread is blocked in `np.array(...)` on a lazy MLX array. `DEEPINFER_KEEP_WARM=spin` spins instead of
reading. The option is off by default. The resident path (`resident_ffn`) does not go through these call
sites, so a resident model never starts the helper.

## Reproduce with the shipped driver

    SLAB=~/models/qwen3-30b-a3b-slab
    python experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9
    DEEPINFER_KEEP_WARM=1 python experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 9

Four prompts × 64 tokens per command. Each pair was run twice in alternation, launched over ssh
(`repro/`, log in `repro/repro.log`):

| cache GiB | decode tok/s: unset | `DEEPINFER_KEEP_WARM=1` | change | requests per arm |
|---:|---:|---:|---:|---:|
| 4 | 7.15 | 7.90 | +10% | 8 |
| 9 | 7.00 | 12.61 | +80% | 8 |

Each prompt produced one token sequence across the 16 runs.

## Sweep: off / read / spin

`tools/entry_mac_sweep.py` wraps `qwen_ssd_decode_ab.replay` unchanged. 6 prompts × 64 tokens, a fresh
process with the slab's page cache dropped for each size. Decode tok/s; `read` is `DEEPINFER_KEEP_WARM=1`,
`spin` is `DEEPINFER_KEEP_WARM=spin`.

| cache GiB | ssh: off | read | spin | Terminal: off | read | spin | clock GHz ssh: off / read / spin | Terminal: off / read / spin |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2 | 5.68 | 5.67 (0%) | 5.45 (-4%) | 5.68 | 5.69 (0%) | 5.59 (-2%) | 3.04 / 2.99 / 2.97 | 2.97 / 2.98 / 3.00 |
| 4 | 7.38 | 7.81 (+6%) | 7.55 (+2%) | 7.44 | 7.77 (+4%) | 7.75 (+4%) | 2.69 / 2.99 / 3.00 | 2.78 / 3.00 / 3.02 |
| 6 | 8.09 | 9.71 (+20%) | 9.35 (+16%) | 8.76 | 9.74 (+11%) | 9.42 (+8%) | 2.07 / 3.02 / 3.02 | 2.51 / 3.00 / 3.02 |
| 8 | 8.20 | 10.79 (+31%) | 10.46 (+28%) | 9.72 | 10.96 (+13%) | 10.78 (+11%) | 1.55 / 2.96 / 3.01 | 2.28 / 2.98 / 3.02 |
| 9 | 7.98 | 12.20 (+53%) | 11.87 (+49%) | 10.08 | 12.42 (+23%) | 12.03 (+19%) | 1.46 / 2.93 / 2.99 | 1.70 / 2.96 / 2.99 |
| 9.5 | 8.03 | 12.96 (+61%) | 12.56 (+56%) | 10.06 | 12.91 (+28%) | 12.62 (+25%) | 1.63 / 2.97 / 3.02 | 1.55 / 2.95 / 2.99 |

In all 216 runs swap did not grow, and each prompt produced one token sequence across every arm. At
2 GiB the reading helper changes nothing; the spinning helper was 2–4% slower there in this sweep.

## The clock

`tools/decode_sections.py` replays one prompt (63 decoded tokens) and reads the compute thread's cycles,
instructions and CPU time by core type with `thread_selfcounts` (no sudo). Clock is cycles divided by CPU
seconds. Launched over ssh, mean of two runs per size (`probe/sec13`):

| cache GiB | tok/s | SSD wait s | Metal wait s | compute-thread CPU s | instructions (1e9) | clock GHz | on E-cores | CPU s in the process's other threads |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5.00 | 6.38 | 3.69 | 2.35 | 22.9 | 3.08 | 0% | 2.06 |
| 3 | 5.74 | 4.84 | 3.60 | 2.35 | 25.6 | 3.09 | 0% | 1.55 |
| 4 | 6.51 | 3.60 | 3.51 | 2.36 | 26.0 | 3.06 | 0% | 1.21 |
| 6 | 7.51 | 1.91 | 3.50 | 2.79 | 25.2 | 2.60 | 1% | 0.98 |
| 8 | 7.44 | 1.04 | 3.56 | 3.67 | 22.4 | 1.86 | 9% | 0.96 |
| 9 | 7.28 | 0.89 | 3.70 | 3.88 | 16.8 | 1.38 | 7% | 1.07 |
| 9.5 | 7.31 | 0.83 | 3.50 | 4.14 | 13.5 | 1.46 | 39% | 1.26 |
| 10 | 9.88 | 0.65 | 3.86 | 1.30 | 10.6 | 2.85 | 0% | 2.58 |

Metal wait stays flat. The other threads of the process use about the same CPU time at 4 GiB and at
9 GiB, so their load is not what keeps the clock up at small caches. At 10 GiB peak MLX memory is above
the Metal recommended working set; that row is not a usable setting.

SSD reads at 9 GiB (`probe/sec12`, `probe/sec14`). The helpers here are test rigs inside the probe, not
the patch:

| 9 GiB, one prompt, launched over ssh | tok/s | compute-thread clock GHz | on E-cores | CPU s in the process's other threads | helper reads GiB/s |
|---|---:|---:|---:|---:|---:|
| no change | 7.2 | 1.39 | 11% | 1.1 | 0.00 |
| reading helper, 256 KiB reads back to back | 10.7 | 3.03 | 0% | 0.8 | 0.78 |
| reading helper, 256 KiB reads 1 ms apart | 9.1 | 1.99 | 4% | 0.8 | 0.12 |
| reading helper, 256 KiB reads 5 ms apart | 7.8 | 1.59 | 11% | 1.0 | 0.03 |
| reading helper, 16 KiB reads back to back | 10.8 | 3.01 | 0% | 1.1 | 0.20 |
| reading helper, 16 KiB reads only during Metal waits | 10.8 | 3.05 | 0% | 0.9 | 0.15 |
| spinning helper, only during Metal waits | 10.7 | 3.08 | 0% | 3.9 | 0.00 |

Scheduler hints and CPU load at 9 GiB (`probe/sec8` to `probe/sec11`):

| 9 GiB, one prompt, launched over ssh unless noted | tok/s | compute-thread clock GHz | on E-cores |
|---|---:|---:|---:|
| no change | 7.8 | 1.38 | 6% |
| compute thread at QoS user-interactive | 7.9 | 1.35 | 2% |
| `taskpolicy -a` | 7.7 | 1.38 | 7% |
| `taskpolicy -l 0 -t 0` | 7.9 | 1.39 | 2% |
| real-time (time-constraint) thread policy | 7.4 | 1.30 | 6% |
| `os_workgroup` interval with a per-token deadline | 9.1 | 2.58 | 27% |
| spinning helper thread on the efficiency cores | 7.8 | 1.40 | 7% |
| spinning helper thread, 10% duty | 8.0 | 1.43 | 4% |
| spinning helper thread, 25% duty | 8.3 | 1.58 | 1% |
| spinning helper thread, 50% duty | 9.8 | 2.45 | 0% |
| spinning helper thread, always on | 10.4 | 3.03 | 0% |
| spinning helper thread, only during Metal waits | 10.6 | 3.06 | 0% |
| no change, launched from Terminal.app | 9.5 | 2.25 | 0% |

The rows of the last two tables come from batches run within two hours; the unmodified ssh run gave
7.2 to 7.8 tok/s across them, so compare within a table.

## Launch method

The same command gives different throughput at large caches depending on how it is started. Launched
over ssh, the compute thread spends 54–72% of its CPU time on efficiency cores at 9–9.5 GiB; launched
from Terminal.app on the M1 it is 7–14%. The sweep table has both. With the reading helper the two
agree within 2%. I do not know which property of an ssh-launched process causes this.

## Long prompts

`tools/entry_mac_context.py`: the shared-document copy task through `Backend.generate`, BF16 KV, 64 new
tokens, launched over ssh, helper off and on in alternation (`long/`):

| prompt tokens | cache GiB | helper | first token s: off / on | decode tok/s: off / on | change | runs per arm |
|---:|---:|---|---:|---:|---:|---:|
| 3,274 | 4 | spin | 50.2 / 48.9 | 5.00 / 6.82 | +37% | 2 |
| 3,274 | 8 | spin | 53.1 / 52.6 | 6.24 / 9.45 | +51% | 2 |
| 8,266 | 4 | spin | 93.4 / 93.9 | 4.38 / 6.28 | +43% | 1 |
| 3,274 | 4 | read | 51.5 / 50.2 | 5.09 / 6.63 | +30% | 2 |
| 3,274 | 8 | read | 54.5 / 54.6 | 6.16 / 9.38 | +52% | 2 |
| 8,266 | 4 | read | 96.0 / 95.0 | 4.37 / 6.23 | +43% | 1 |

## Files

    repro/    experiments/qwen_ssd_decode_ab.py as shipped; c<cache>-<off|on>-r<repeat>.jsonl
    sweep/    ab3-{off,read,spin}.jsonl (ssh), ab3gui-{off,read,spin}.jsonl (Terminal.app)
    probe/    sec8 to sec14: one JSON line per run with per-section wall time and per-core counters
    long/     kw256, kw640 (on = spin), kwread256, kwread640 (on = read); kw0 = off, kw1 = on
    tools/    decode_sections.py (run from the repository root); entry_mac_sweep.py and
              entry_mac_context.py (written to live in experiments/)
    make_tables.py    prints every table above from these files

## Limits

- One machine. The option stays off by default.
- Power was not measured (`powermetrics` needs sudo).
- The reading helper adds read traffic to the SSD: about 0.15 GiB/s during decode in the probe. No writes.
- Which rule in macOS ties the clock to I/O is unknown to me.
- Long-prompt rows are one or two runs each.
