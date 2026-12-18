# Four-Mac Thunderbolt Campaign & Round-2 Optimization, December 18–19

This bundle records the prioritized 60-case four-Mac overnight campaign, direct M3 expert-cache hit-rate retests, continuous hourly health checkpoints, and follow-up bottleneck optimizations executed across four 24 GiB Apple Silicon MacBook Airs (`m4a` M4, `m3` M3, `m4-local` M4, `m4b` M4; MLX `0.32.4`, MLX-LM `0.32.2`, `llama.cpp` `b13418` / `b06819177`).

- **Round 1 baseline ([`2daf7b9`](https://github.com/haoruilee/DeepInfer-Mac/commit/2daf7b96a075649d996aa6981e87d054e950ddfb))**: [round1-2daf7b9-summary.md](round1-2daf7b9-summary.md), [round1-2daf7b9-summary.json](round1-2daf7b9-summary.json) — 59/60 matrix cases `ok` (including both 1,024,000-token endurance arms) plus M3 3.0 / 4.5 GiB policy A/B ([policy-lru-cycle-3.0.json](policy-lru-cycle-3.0.json), [policy-lru-cycle-4.5.json](policy-lru-cycle-4.5.json)).
- **Round 2 & Round 3 optimization ([`ce9396d`](https://github.com/haoruilee/DeepInfer-Mac/commit/ce9396d40c255e183955b3c62677697e2796b228))**: [round2-ce9396d-summary.md](round2-ce9396d-summary.md), [round2-ce9396d-summary.json](round2-ce9396d-summary.json), [round3-ce9396d-cliff-free-summary.md](round3-ce9396d-cliff-free-summary.md), [round3-ce9396d-cliff-free-summary.json](round3-ce9396d-cliff-free-summary.json) — width-scaled resident batched prefill (`5/5` native sweep over MLX-LM at widths 1–32), bounded long-context `RollingKVState` resize, and cliff-free Thunderbolt DeepSeek stage cuts.
- **Round 4 targeted memory & I/O fixes ([`c29fd8c`](https://github.com/haoruilee/DeepInfer-Mac/commit/c29fd8c1d436f011a3ab15a7dda978b5c3dd089f))**: [round4-c29fd8c-summary.md](round4-c29fd8c-summary.md), [round4-c29fd8c-summary.json](round4-c29fd8c-summary.json), [round4-c29fd8c-wide6-summary.md](round4-c29fd8c-wide6-summary.md), [round4-c29fd8c-wide6-summary.json](round4-c29fd8c-wide6-summary.json) — non-blocking `ExpertStore` split-read fan-in callbacks (`8:2:0` on `m4-local` `2.83 → 3.03 GB/s`), layer-streamed `RollingKVState.rebind` consuming private prefill `SeqKV`s (`6.1K` contiguous peak MLX `21.34 → 20.06 GiB`, decode `24.48 → 31.47 tok/s`), and wide-batch `L20` `(3,3,3)` single-slab alignment (`m4-local` SSD wait `1.29 → 0.20 s`).
- **Cluster inventory & hourly telemetry**: [inventory-summary.json](inventory-summary.json), [checkpoints.md](checkpoints.md).

## 1. Physical Interconnect (`links`, 7/7 `ok`)

All six peer pairs over Thunderbolt Bridge plus the dedicated `m4b -> m4a` direct return link (`10.77.30.1`):

| Link | 4 KiB RTT (ms) | 8 MiB each-way (MB/s) |
|---|---:|---:|
| `m4a ↔ m3` | 0.090–0.091 | 3,726.6–3,731.8 |
| `m4-local ↔ m4b` | 0.068 | 2,186.9–2,191.2 |
| `m3 ↔ m4-local` | 0.102–0.105 | 2,179.0–2,188.9 |
| `m4a ↔ m4-local` | 0.117–0.121 | 2,135.8–2,151.8 |
| `direct-m4a-m4b` (`10.77.30.1`) | 0.153–0.155 | 1,997.8–2,029.3 |
| `m4a ↔ m4b` (`192.168.2.x`) | 0.164–0.166 | 1,948.0–1,951.0 |
| `m3 ↔ m4b` | 0.270–0.275 | 1,724.5–1,871.8 |

## 2. Qwen3-30B-A3B Full-Model Results (16 GiB 4-bit MoE Slab)

### Same-Machine Peers (`m4b`, 24 GiB M4, 128 fixed output tokens/row)

Native comparisons run from the identical affine 4-bit MLX checkpoint (`MLX-LM 0.32.2` vs DeepInfer `resident`); HTTP comparisons measure real loopback streaming HTTP against `llama.cpp` (`Qwen3-30B-A3B-Q4_K_M.gguf`, `q8_0` KV at widths 1–16, `q4_0` KV at width 32 — a separate weight/KV quantization control).

In Round 1 (`2daf7b9`), DeepInfer led `MLX-LM` on pure decode `tok/s` at all five widths, but `resident_prefill_tokens=256` dropped resident FFN slots above 8 rows (`ttft_all = 2.60 s` at width 16 and `5.13 s` at width 32, yielding `0.96×` and `0.99×` total completion). Scaling the default resident prefill budget with batch width (`512` at 16, `1024` at 32) with grouped fresh attention (`ce9396d`) cut width-32 TTFT **3.06× (`5.13 → 1.68 s`)** and established a **5/5 clean sweep over both `MLX-LM` and `llama.cpp`**:

| Width | MLX-LM → DeepInfer (`ce9396d`) decode tok/s | MLX-LM → DeepInfer (`ce9396d`) completion (s) | Native ratio | llama.cpp → DeepInfer HTTP decode tok/s | llama.cpp → DeepInfer HTTP completion (s) | HTTP ratio |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 50.43 → **53.71** | 2.75 → **2.54** | **1.08×** | 41.27 → **53.83** | 3.32 → **2.52** | **1.32×** |
| **4** | 76.98 → **84.84** | 7.03 → **6.34** | **1.11×** | 66.62 → **83.25** | 8.30 → **6.68** | **1.24×** |
| **8** | 94.12 → **96.83** | 11.45 → **11.05** | **1.04×** | 78.13 → **96.56** | 14.05 → **11.04** | **1.27×** |
| **16** | 107.38 → **111.90** | 20.12 → **19.07** | **1.05×** | 78.21 → **109.41** | 27.86 → **19.49** | **1.43×** |
| **32** | 129.16 → **141.41** | 33.66 → **30.42** | **1.11×** | 96.00 → **135.40** | 45.48 → **31.87** | **1.43×** |

### SSD Continuous Generation (`ssd`, 5/5 `ok` across all 4 Macs)

- **Ordinary 6-prompt continuations (`0.5 GiB` expert cache, 64 tokens, activation lookahead `0 → 8`)**: **1.355×** geometric-mean speedup across all 24 node-prompt pairs (`2.41–3.17 → 2.86–4.40 tok/s`), with **100% identical generated token IDs** across all 24 pairs.
- **0.6B neural draft (`0.5 GiB` cache, ~1.81 GiB peak MLX) vs `1.0 GiB` direct cache (~1.82 GiB peak MLX)**: 16/16 node-prompt pairs produced **100% identical token IDs**; neural draft leads on structured/explanatory prompts (`explain` up to `4.76 vs 4.49 tok/s` on `m3`, `4.66 vs 4.08 tok/s` on `m4a`), while the larger direct cache leads on higher-entropy `story`/`zh` continuations (`4.57–5.40 tok/s`).

### Paged Attention Long-Context Shared Prefix (`paged`, `16 GiB` resident)

- **6,149-token shared document (`m4a`, 4 × 128-token continuations, ABBA)**:
  - Round 1 (`2daf7b9`): `contiguous` **24.53 / 24.42 tok/s** (`21.07 / 21.13 s` warm completion, `21.34 GiB` peak MLX) → `paged` **44.50 / 44.42 tok/s (`1.82×`)** (`12.12 / 12.10 s`, **`1.74×`**, `17.65 GiB` peak MLX, `288` shared pages, 1 post-initial arena expansion `100 → 125` pages).
  - Round 4 (`c29fd8c`, layer-streamed `RollingKVState.rebind` releasing uniquely-owned private `SeqKV` layers during upload): `contiguous` peak MLX dropped by **`1.28 GiB` (`21.34 → 20.06 GiB`)**, lifting `contiguous` decode by **`+28.6%` (`32.18 / 30.76 tok/s`, `16.13 / 16.83 s` warm completion, 512/512 identical IDs)**; `paged` (**44.21 / 43.94 tok/s**, `12.13 / 12.22 s`, `17.65 GiB` peak MLX) retains **`1.40×` faster decode (`1.35×` completion, `-2.41 GiB` peak MLX)** without penalizing `contiguous` for duplicate transient `rebind` buffers. Both `contiguous` runs matched 512/512 IDs and both `paged` runs matched 512/512 IDs; forked suffix prefill + grouped GQA diverged on 3 of 4 open-ended greedy essays, keeping paging opt-in.
- **26,909-token shared document (`m4b`, 4 × 128-token continuations)**: `paged` completed both runs in **28.57 s (`18.67 tok/s`)** and **32.13 s (`16.51 tok/s`)** at **19.15 GiB** peak MLX with zero swap thrashing (`1,260` shared + `420` borrowed pages, 2 arena expansions `4 → 8 → 12`, 512/512 identical IDs across repeats). In `contiguous` mode, duplicating four 2.47 GiB BF16 KV caches plus `15.65 GiB` resident weights (`31.71 GiB` GPU allocation on 24 GiB physical DRAM) caused continuous swap thrashing past the `1,800 s` command limit (**>60×** wall-clock advantage for `paged` at 26.9K context).

### Multi-Mac Qwen Scaling & Dense 14B Generality (`qwen-pipe` 14/14 `ok`, `generality` 1/1 `ok`)

- **Strong scaling (`256` total rows, `64` prompts, `1.2 GiB` total expert budget)**: 1 Mac **59.39** → 2 Macs **67.24 (`1.13×`)** → 4 Macs **83.01 tok/s (`1.40×`)**, reducing per-wave SSD reads from `11.34 → 9.50 → 7.63 GB`.
- **Weak scaling (`256` rows/wave, `16` prompts/wave, `0.6 GiB`/Mac)**: 1 Mac **77.31** → 2 Macs **169.74 (`2.20×`)** → 4 Macs **346.65 tok/s (`4.48×` super-linear scaling)**, reaching **358.13 tok/s** with balanced stages (`0-10,11-22,23-35,36-47`) and outperforming weight-major `flexgen` (`112.81 tok/s`) by **3.03×**.
- **Dense Qwen3-14B (`qwen14-four-mac`, 40 layers)**: **311.14 tok/s** across 4 Macs (`4.21 GB` SSD/wave).

## 3. DeepSeek-V4.1-Flash Full-Model Results (748.5B, 338 GiB SSD Slab)

### 4-Mac Pipeline, Stage-Cliff Rebalancing & 8K KV Mesh (`deepseek-pipe`, 9/9 `ok`)

All paired `deepseek-cohort`, `deepseek-wire`, `deepseek-live`, and `deepseek-kv` runs verified **100% exact greedy token ID agreement** across arms:

| Study | Round 1 (`2daf7b9`, `12,11,10,7`) | Round 2 (`ce9396d`, `10,12,9,9`) | Round 3 (`ce9396d`, `11,11,10,8` cliff-free) | Key payload / memory delta |
|---|---|---|---|---|
| `deepseek-fixed-wave` | 11.69 tok/s | 10.44 tok/s *(M3 12-layer cliff)* | **12.85 tok/s (+9.9%)** | 15.20–15.26 GB/wave-step |
| `deepseek-fixed-cohort` | 13.10 tok/s (`1.12×`) | **14.01–14.04 tok/s (`1.34×`)** | **13.79 tok/s (+5.3%)** | **13.64–13.67 GB/wave-step (-10.5%)** |
| `deepseek-activations` (`bf16 → packed`) | 12.20 → 13.06 tok/s (`1.07×`) | **14.04 → 13.69 tok/s** | — | **83.89 → 60.30 MB/rank (-28.1% wire)** |
| `deepseek-refill-wave` (24 live refills) | 11.75 tok/s | 10.89 tok/s | **13.48 tok/s (+14.7%)** | 13.74–13.83 GB/wave-step |
| `deepseek-refill-cohort` (24 live refills) | 15.05 tok/s (`1.28×`) | 14.65 tok/s (`1.35×`) | **15.11 tok/s (`1.12×` vs R3 wave)** | **12.34–12.39 GB/wave-step (-10.4%)** |
| `deepseek-mesh` (real 8K context, 12 tok) | `replicated` 1.00 / `striped` 0.95 / `packed` 0.95 tok/s | — | — | Peak MLX `13.78 → 13.58 GiB`; KV wire **`1,051.24 → 296.13 MB` (`3.55×` smaller)** |

### Direct M3 Expert-Cache Hit-Rate A/B (`scripts/spec_ablation.py`, 144 tokens/arm)

All 9 prompt-round pairs at both budgets matched `input_ids`, `output_ids`, and `expected_ids` 100%:

| M3 Cache Budget | `idle-window` (LRU) | `idle-window-cycle` (Cycle) | Delta |
|---:|---|---|---|
| **3.0 GiB** | Hit **7.2%** · **0.92 tok/s** · **3.238 GiB/tok** | Hit **41.0%** · **1.24 tok/s** · **2.220 GiB/tok** | **+33.8 pp hit · `1.35×` tok/s · -31.4% GiB/tok** |
| **4.5 GiB** | Hit **44.0%** · **1.29 tok/s** · **2.100 GiB/tok** | Hit **51.0%** · **1.40 tok/s** · **1.889 GiB/tok** | **+7.0 pp hit · `1.09×` tok/s · -10.0% GiB/tok** |

### Million-Token Sustained Generation (`endurance`, 2/2 `ok`, 2,048,000 tokens generated)

4 waves × 2,560 rows × 100 decode steps (`1,024,000` subsequent tokens per arm, `PIPE_TEMP=1`, stages `0-8,9-17,18-28,29-39`), maintaining `Nominal`/`Fair` thermals across all four fanless MacBook Airs with zero thermal throttling:

| Arm | Generated tokens | Wall time (s) | Overall / 2nd-half tok/s | Mean stage compute (`m4a / m3 / m4-local / m4b`) | Expert reads (`sum GB_per_stage`) | 4-Mac physical NAND reads |
|---|---:|---:|---:|---|---:|---:|
| `million-wave` | 1,024,000 | 10,140.3 | **102.11 / 93.69** | `18.65 / 23.72 / 24.26 / 22.31 s` | 187.40 GB/wave-step | 68.71 TB |
| `million-cohort` | 1,024,000 | 12,330.2 | **83.92 / 78.44** | **`13.92 / 13.26 / 19.06 / 17.66 s` (`1.26–1.79×` faster)** | **100.78 GB/wave-step (-46.2%)** | **38.71 TB (-30.0 TB, -43.7%)** |

In `million-cohort`, merging 4 waves into `2` dual-wave cohorts cut per-token SSD reads nearly in half (**-30.0 TB** physical flash reads) and cut active stage compute by `21–44%`, but `2` cohorts circulating in a `4`-stage ring left 2 stages idle at every step (`idle_s = 13.38–19.11 s`, 50% ring occupancy). In Round 4 (`c29fd8c`, 6-step `4 × 2,560`-row diagnostic in [round4-c29fd8c-wide6-summary.json](round4-c29fd8c-wide6-summary.json)), aligning stage 2 with DeepSeek-V4.1's `L20` `(3,3,3)` + `kv_source=20` boundary (`20-29`) consolidated `m4-local` onto a single unified 270-slot slab (`slabs=[[15.48, 270, 24]]`), cutting `m4-local` `tok 1..5` SSD wait **`6.5×` (`1.29 → 0.20 s`)** and active stage time (`13.49 → 12.26 s` wave, `13.22 → 11.61 s` cohort; `tok 1..5` cohort decode `156.57 → 157.98 tok/s`), while confirming that `m3` must stay at `≤10` wide-batch layers (12 layers on `m3` crosses its 24 GiB KV+slab ceiling).

## 4. Component & Storage Kernel Benchmarks (Separate from Full-Model Runs)

- **Certified DoSA-Metal Indexer (`dosa-real-index`, 4/4 Macs `ok`)**: Real captured Layer-2 inputs from 32K to 524K context (`m3-layer2-32768`, `m4-layer2-262144`, `m4-layer2-393216`, `m4-layer2-393216-coherent16`, `m4-layer2-524288`) passed **60/60 exact Top-K matches** against both tiled dense and captured ground truth. At 524K keys, `default` completed in **228.36 ms** (`m4b`) and **246.63 ms** (`m3`); on the 16-query coherent capture (`196,736` compressed keys), `default` (**13.91–15.68 ms**) beat `early` admission (**18.90–21.24 ms**).
- **Expert-Read Storage Geometry (`ssd-read-geometry`, 4/4 Macs `ok`)**: Replaying captured Qwen expert routes (`23.66 GB` payload), 8 reader threads with 2-way split (`8:2:0`) achieved **3.18 GB/s** (`m4a`), **3.24 GB/s** (`m3`), and **3.14 GB/s** (`m4b`) in Round 1 (`2daf7b9`), while `m4-local` regressed to `2.83 GB/s` because `_join_reads` occupied worker threads inside `self.pool`. Replacing pool-submitted joiners with non-blocking `Future` completion callbacks (`c29fd8c`) lifted `m4-local` `8:2:0` to **3.03 GB/s (`+7.3%`)**, outperforming `8:1:0` (`2.98 GB/s`) across all four Macs (`3.03–3.12 GB/s`).
