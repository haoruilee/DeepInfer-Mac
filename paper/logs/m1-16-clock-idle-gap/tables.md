### No model: clock against idle time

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

### With the model: what the helper does (9 GiB, ssh)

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

### With the model: how often the helper wakes (9 GiB, ssh)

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

### With the model: how the process was launched (9 GiB, no helper)

| launched from | runs | decode tok/s | compute thread on P cores, GHz | its CPU time on E cores | its CPU s |
|---|---:|---:|---:|---:|---:|
| Terminal.app, its window frontmost | 8 | 9.43 (9.33–9.46) | 2.21 (2.19–2.24) | 0% | 2.19 |
| Terminal.app, Finder frontmost | 8 | 7.68 (7.41–7.89) | 1.31 (1.24–1.38) | 6% | 3.79 |
| ssh | 20 | 7.59 (7.23–7.87) | 1.30 (1.23–1.37) | 7% | 3.87 |

distinct output token sequences over every run above: 1

### Where decode sits

| cache GiB | helper | runs | decode tok/s | compute thread on P cores, GHz | waits for Metal over 0.2 ms, per token | their median, ms | compute-thread CPU per such wait, ms | experts read on demand, per token | read ahead in background threads, GiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | none | 4 | 6.88 | 1.22 | 48 | 1.21 | 1.40 | 10.6 | 1.0 |
| 9 | sleeps of 50 µs | 4 | 10.76 | 3.11 | 48 | 1.04 | 0.54 | 11.1 | 1.0 |
| 6 | none | 4 | 7.18 | 2.26 | 48 | 1.13 | 1.02 | 27.8 | 3.3 |
| 6 | sleeps of 50 µs | 4 | 8.18 | 3.12 | 48 | 1.05 | 0.74 | 29.0 | 3.3 |
| 4 | none | 4 | 6.67 | 3.04 | 48 | 1.11 | 0.77 | 53.3 | 6.8 |
| 4 | sleeps of 50 µs | 4 | 6.81 | 3.11 | 48 | 1.06 | 0.76 | 54.4 | 6.8 |

### Read-ahead off

| cache GiB | read-ahead | helper | runs | decode tok/s | compute thread on P cores, GHz | its CPU time on E cores | experts read on demand, per token | read ahead in background threads, GiB |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 4 | engine default | none | 4 | 6.35 (6.26–6.42) | 2.89 (2.84–2.95) | 0% | 52.7 | 6.8 |
| 4 | off | none | 4 | 4.95 (4.91–4.99) | 1.46 (1.42–1.51) | 7% | 82.1 | 0.0 |
| 4 | off | sleeps of 50 µs | 4 | 5.97 (5.77–6.10) | 3.08 (3.06–3.10) | 0% | 82.1 | 0.0 |
| 9 | off | none | 4 | 7.12 (7.05–7.19) | 1.08 (1.06–1.11) | 21% | 16.1 | 0.0 |

distinct output token sequences over ctlE–ctlH: 1

### The shipped driver, helper as shipped (sleeps of 20 µs)

| cache GiB | decode tok/s: unset | `DEEPINFER_KEEP_WARM=tick` | `DEEPINFER_KEEP_WARM=1` | requests per arm |
|---:|---:|---:|---:|---:|
| 4 | 7.31 | 7.80 (+7%) | 7.68 (+5%) | 8 |
| 9 | 7.59 | 12.12 (+60%) | 12.13 (+60%) | 8 |

distinct output token sequences per prompt: {'code': 1, 'explain': 1, 'story': 1, 'zh': 1}

### Tick period (9 GiB, shipped driver)

| helper | requests | decode tok/s | against unset |
|---|---:|---:|---:|
| unset | 8 | 7.80 (7.39–8.19) | 0% |
| tick, sleeps of 50 µs (wakes every 78 µs) | 8 | 11.75 (10.30–13.07) | +51% |
| tick, sleeps of 20 µs (every 32 µs) | 8 | 11.99 (10.47–13.20) | +54% |
| tick, sleeps of 5 µs (every 10 µs) | 8 | 12.03 (10.38–13.21) | +54% |
| `DEEPINFER_KEEP_WARM=1`, 16 KiB reads (every 57 µs) | 8 | 11.95 (10.43–13.24) | +53% |

distinct output token sequences per prompt: {'code': 1, 'explain': 1, 'story': 1, 'zh': 1}

### The shipped driver, first session (sleeps of 50 µs)

| cache GiB | decode tok/s: unset | `DEEPINFER_KEEP_WARM=tick` | `DEEPINFER_KEEP_WARM=1` | requests per arm |
|---:|---:|---:|---:|---:|
| 4 | 7.17 | 7.97 (+11%) | 7.99 (+11%) | 8 |
| 9 | 6.97 | 11.78 (+69%) | 12.60 (+81%) | 8 |

distinct output token sequences per prompt: {'code': 1, 'explain': 1, 'story': 1, 'zh': 1}

### Micro-burst: CPU or GPU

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

### Decode with the GPU kept busy (9 GiB, ssh)

| helper in the engine | second process runs on the GPU | one job every, ms | runs | decode tok/s | compute thread on P cores, GHz | median wait for Metal, ms |
|---|---|---:|---:|---:|---:|---:|
| none | nothing | - | 4 | 7.72 (7.50–7.98) | 1.33 | 1.08 |
| none | 256×256 matmuls back to back | 0.33 | 4 | 9.29 (9.09–9.57) | 2.34 | 1.10 |
| sleeps of 50 µs | nothing | - | 4 | 10.47 (10.19–10.74) | 3.05 | 1.08 |
| sleeps of 50 µs | 256×256 matmuls back to back | 0.33 | 4 | 10.35 (10.12–10.58) | 2.95 | 1.06 |
| sleeps of 50 µs | 256×256 matmuls, 200 µs sleep after each | 0.65 | 4 | 10.16 (9.79–10.43) | 2.99 | 1.12 |
| sleeps of 50 µs | 1024×1024 matmuls back to back | 1.68 | 4 | 7.23 (7.08–7.37) | 3.00 | 1.76 |

distinct output token sequences: 1
