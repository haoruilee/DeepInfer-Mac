# Single-stream SSD decode: predicting and sharing expert reads

A single sequence visits 48 Qwen3-30B-A3B layers per input token and selects eight of 128 experts at each layer. With a 512 MiB expert budget, 202 of the 6,144 expert records fit in memory. Fetching all 384 selected records costs 1.019 GB per input; with reuse, ordinary continuations in our initial traces still require 0.74–0.83 GB per token. The hot path is delivering routed weights, rather than the vocabulary head or the network.

We study three ways to spend that budget: move predicted reads into the current layer's unused I/O window, retain experts likely to be needed soon, and share an expert read across multiple verified positions of one sequence.

## Setup

All generation experiments use a 24 GB MacBook Air (M4), the same 48-layer affine-Q4 MLX Qwen3-30B-A3B checkpoint, MLX 0.32.5, greedy output and BF16 KV. The weights are converted without requantization. The default expert cache in this study is 512 MiB (202 slots, 2,654,208 bytes per expert); the cycle replacement rule, eight I/O workers, one read per missing expert and uncached expert reads are used throughout unless an arm changes them. Each trial clears the expert store and its reuse estimates. The neural experiments load the local 4-bit Qwen3-0.6B draft (approximately 320 MiB for weights, MLX-LM 0.32.2), with the target vocabulary.

Decode rate counts the inputs after the first emitted token: `(output_tokens - 1) / decode_s`. Prefill latency, end-to-end latency, logical requested expert bytes, speculative bytes subsequently demanded, wait time, peak MLX allocation and emitted token IDs are recorded separately. The reported peak covers MLX allocations rather than system memory. Timed generation uses the full model with trace hooks disabled; the trace and storage-only experiments have their own timings.

## 1. Predict expert demand from the current residual

A route from the preceding token captures topic locality but misses the next token's changing activation. Instead, evaluate layer `l+1`'s existing gate on the current normalized hidden vector from layer `l`. The real router still selects all eight experts after the next attention computation.

Across the four initial 80-token continuations (explanation, fiction, code and Chinese), the top four predicted experts belong to the next layer's true top eight in roughly 98% of cases. Precision falls with rank. A fixed four-expert forecast increased the explanation rate from 2.94 to 3.67 tokens/s and fiction from 3.22 to 4.02; reading all eight caused additional traffic. See [activation width](activation-screen.jsonl) and [actual routes and scores](routing-traces.jsonl).

The runtime ranks the forecast's scores, protects its top eight if already resident, and reads a variable prefix of four to eight. For predicted rank `r`, define the normalized gap

```
gap_r = (score_r - score_9) / (score_1 - score_16)
margin_next = max(0.10, 0.94 * margin, largest_false_positive_gap + 0.025)
```

An extra rank earns a speculative read when its gap exceeds the learned margin. Confirmed demand leases and read submissions precede optional reads; upcoming hits remain reserved across the current layer's transfer. When the next router executes, its actual selection updates the margin. This uses the target's own weights and online observations, without a trained route predictor. In the adaptive screening run, 97.0% and 98.1% of predicted expert IDs were selected on the explanation and fiction continuations.

### Residual-logit transport

Consider a forecast from layer `l` to future layer `j` at sequence position `t`. Let `h[l,t]` be the normalized hidden vector, `n[l]` its learned RMSNorm scale and `G[j]` the gate of the destination layer. Remap the source to the destination's scale,

```
base[j|l,t] = G[j]((h[l,t] / n[l]) * n[j])
error[j|l,t-1] = G[j](h[j,t-1]) - base[j|l,t-1]
forecast[j|l,t] = base[j|l,t] + 0.5 * error[j|l,t-1]
```

The previous-token displacement is already available when the next token reaches layer `l`. Its value is analogous to the residual in a one-step predictor: if successive displacements correlate, the least-squares coefficient is the ratio of their expected inner product to the expected squared previous displacement. The capture replay compares fixed coefficients, including 0.5, and a causal fitted coefficient.

For two separate 64-token science and history continuations, top-four forecast precision is:

| Lookahead layers | Science: original gate → transported | History: original gate → transported |
|---:|---:|---:|
| 1 | 98.4% → 98.8% | 98.7% → 99.0% |
| 8 | 87.7% → 91.7% | 87.2% → 90.1% |
| 12 | 83.9% → 88.2% | 83.7% → 86.4% |
| 24 | 72.4% → 79.2% | 73.9% → 77.9% |

[All horizons, coefficients and precisions](horizon-precision.jsonl) and [capture routes](horizon-traces.jsonl) accompany the replay. The online implementation keeps its adjacent-layer displacement on the GPU, scoped to an individual decode history. Farther forecasts improve route precision, while the depth-two latency results vary across the 512 MiB and 1 GiB tests. The serving configuration uses one-layer transport and allocates the optional I/O window to the nearest forecast.

## 2. Retention and read geometry

The new store uses the checkpoint's expert count as its cycle-prior denominator. A completed read can become a compute pin in the same lookup, and pin windows can retire once the target output has been evaluated.

To isolate replacement from prefetch, a demand-only replay uses the real science and history routes, two prior pinned groups and 8 warm-up steps. It compares periodic replacement, cross-wave anchors, forecast-biased admission and an oracle with knowledge of future uses. Mean hit rates across the two continuations:

| Expert slots | Cycle + anchors | Cycle | Forecast blended with cycle | Oracle |
|---:|---:|---:|---:|---:|
| 202 | 31.91% | 32.07% | 32.12% | 43.18% |
| 404 | 47.96% | 48.30% | 48.33% | 64.39% |
| 808 | 65.61% | 66.14% | 66.29% | 81.28% |

Forecasting has a much clearer effect on when a miss is issued than on which old expert to evict: the cycle rule already uses the exact layer visitation order. Strongly discounting long-term reuse for the next forecast lowered hit rates. The demand-trace replay estimates hit rates; timed generation measures service latency separately. Full results are in [cache-forecast-replay.jsonl](cache-forecast-replay.jsonl).

To measure the physical read path, we replay 32 real explanation steps after eight warm steps. Each arm requests the same 23.665 GB. The direct eight-worker, one-record arm delivers 2.93–2.98 GB/s. Grouping adjacent records into a single scatter read lowers submissions from 8,916 to 8,559 (4.0%) and delivers 2.94 GB/s. Splitting each record into two reads and doubling the worker count also produce about 2.93–2.96 GB/s. The measured full-depth generation screen supports the same choice: use single-record reads with eight workers by default, and spend the available bandwidth on useful expert records. See [I/O-only replay](io-screen.jsonl) and [full-depth screening](final-io-screen.jsonl).

The 202-slot oracle still needs approximately 1.019 × (1 − 0.4318) = 0.579 GB of expert payload per input on the two traces. At the measured storage-only bandwidth of 2.95 GB/s, this corresponds to about 196 ms of read service per input even with future-aware demand-only replacement. This model identifies why the next gain must also amortize reads across positions or increase usable expert capacity.

## 3. Share experts across verified positions, including ordinary text

Neural drafting extends expert reuse beyond repeated copy spans. A small, resident draft proposes a variable-length continuation; the target walks the layers once over that block. Each layer leases the union of expert IDs, applies the target's real routing weights and performs causal attention in position order. Several proposed positions can now use the same fetched weight tile.

The [teacher-forced draft scores](draft-confidence.jsonl) show why the span should vary. The draft predicts the target's greedy token 86.2% of the time in the explanation, 70.0% in code and Chinese, and 47.5% in fiction. Above draft confidence 0.7, the observed agreement is 93.8%, 95.5%, 80.9% and 70.0%, respectively. Across the real route traces, two consecutive accepted inputs need 1.48–1.62 times one input's expert union rather than twice; eight need 3.18–3.83 times rather than eight times. The SSD benefit depends on acceptance and union growth together.

The planner estimates the useful outputs from `m` proposals as

```
E[outputs(m)] = 1 + sum_{i=1..m} product_{j=1..i} p_j
C(m) = 1 + alpha * sum_{i=0..m-1} (1 + 0.18*i)^(-1) + m * delta
```

Here `p_j` is the draft confidence calibrated against the target's observed matching prefixes; `alpha` and `delta` are updated from measured verification and draft times relative to the direct token rate. Continue proposing while the estimated output-per-cost ratio increases (the first proposal must earn an additional 3%). Cheap empty probes retry on the next target token; slower probes are spaced according to their measured cost, targeting about 10% of direct-token time.

The native Q4 verifier uses the ordinary single-row Qwen attention, router and per-position head, sharing Q4 gate/up and down tiles while preserving the router-ordered FP32 reduction. Expert capacity bounds the group of rows. It writes causal KV in position order, and advances the cursor only over the target's matching inputs. The cache's recurrence clock and anchor history also advance over that committed prefix rather than over every tentative expert visit. Rejected candidates may have fetched useful weights, but their hypothetical visits contribute no observations to the next-use estimator.

The initial grouped verifier ([screen](neural-screen.jsonl)) changed rounding for some continuations. Keeping the single-row arithmetic restores the emitted IDs ([exact screen](neural-exact-screen.jsonl)). An ABBA run of the exact, commit-aware path ([records](neural-commit-ab.jsonl)) improved explanation decode from 3.80 to 4.61 tokens/s and code from 3.89 to 4.09, with all four 80-token outputs equal to plain generation. Explanation reads per generated token fell from 0.771 to 0.620 GB. Lower-confidence fiction was nearly flat, motivating the probe backoff and the direct-vs-neural control below.

## Final paired generation


Each arm emits 64 tokens (63 measured decode steps). Explanation and fiction run twice per arm in ABBA order; the other four prompts run once per arm. The control uses the route-history readahead policy on the same current store; the forecast arm adds the adaptive adjacent-layer predictor and residual transport. Thus these pairs isolate the I/O prediction policy from the shared store changes. For an arm with two trials, decode rate divides their total decoded tokens by their total decode time.

| Continuation | Route-history tok/s | Activation + transport tok/s | Speedup | Expert GB/token (history → forecast) | Wait ms/token (history → forecast) |
|---|---:|---:|---:|---:|---:|
| Explanation | 2.99 | 3.85 | 1.29× | 0.809 → 0.758 | 238 → 164 |
| Fiction | 3.18 | 4.21 | 1.32× | 0.739 → 0.677 | 214 → 141 |
| Code | 2.86 | 3.74 | 1.31× | 0.822 → 0.760 | 251 → 171 |
| Chinese | 3.04 | 3.50 | 1.15× | 0.803 → 0.739 | 229 → 188 |
| Science | 3.03 | 3.95 | 1.31× | 0.772 → 0.719 | 233 → 156 |
| History | 3.08 | 3.98 | 1.29× | 0.766 → 0.714 | 226 → 149 |

All emitted token IDs agree in each paired task and across the ABBA repeats. The geometric-mean speedup is **1.28×**, with an equal-task mean of 7.3% fewer requested expert bytes per decode token and 30.4% less blocking expert wait. On average, the selected forecast IDs are true next-layer experts in 98.1% of predictions; 97.5% of prefetched bytes are subsequently demanded (37.0% for the route-history control). Both arms peak near 1.32 GiB in MLX allocation. See the [ABBA replay](direct-final-ab.jsonl) and [four additional pairs](direct-final-heldout.jsonl).

### Neural drafting and cache capacity


The completed exact/commit-aware neural ABBA screen uses 80 output tokens, with the same 0.6B draft loaded in both arms. This isolates the decision to verify a neural proposal from the allocation of its weights; the expert slab stays at 512 MiB. These measurements precede the final adjacent-transport and empty-probe-backoff refinements.

| Continuation | Direct tok/s | Neural tok/s | Direct → neural GB/token | Neural accepted / proposed | Peak MLX (direct → neural) |
|---|---:|---:|---:|---:|---:|
| Explanation | 3.80 | 4.61 | 0.771 → 0.620 | 105 / 118 | 1.64 → 1.80 GiB |
| Code | 3.89 | 4.09 | 0.764 → 0.704 | 74 / 84 | 1.64 → 1.82 GiB |
| Chinese | 3.81 | 3.87 | 0.730 → 0.720 | 62 / 94 | 1.64 → 1.81 GiB |
| Fiction | 4.07 | 3.95 | 0.676 → 0.675 | 25 / 33 | 1.64 → 1.81 GiB |

Every output ID agrees in all four cases and repetitions. The explanation consumes 19.6% fewer expert bytes per emitted decode token and finishes 1.18× faster including prefill. Code gains 5.1% in decode; Chinese gains 1.7%; fiction is 3.0% slower. The cost policy makes neural verification useful in a predictable continuation even when exact repeated text is absent.

A second choice at similar peak allocation is to dedicate memory to expert retention. With one-layer transport, the earlier science and history direct tests rise from 4.04 and 4.14 tokens/s at 512 MiB to 4.36 and 4.84 at 1 GiB (peak MLX 1.82 GiB), with all IDs unchanged. Requested expert bytes fall from 0.719 and 0.714 to 0.565 and 0.537 GB/token. See the [512 MiB transport sweep](transport-screen-05.jsonl) and [1 GiB sweep](transport-screen-10.jsonl). A larger direct cache is a useful general-chat setting; the draft is an optional way to exploit predictability at a fixed expert budget.

During a later retest, concurrent video encoding increased system swap from approximately 11 to 17 GiB and reduced both generation rates sharply. The [contention screen](neural-contention-screen.jsonl) and [environment observation](contention-observation.json) preserve those completed records separately. Once rendering finished, a [fixed-backoff screen](neural-fixed-backoff-screen.jsonl) showed that skipping several tokens after an empty draft trial missed useful code spans: the code request used 49 direct steps and accepted only 19 neural proposals. Pricing the retries by measured probe cost recovered 35 accepted proposals with 27 direct steps.

The last release runs use the cost-paced neural policy and compare the same four 80-token continuations with a 1 GiB direct expert cache. The first two columns retain the 0.6B draft allocation in both arms; the third uses its memory for more experts.

| Continuation | 512 MiB direct tok/s | 512 MiB + draft tok/s | 1 GiB direct tok/s | GB/token with draft / 1 GiB direct | Draft accepted / proposed |
|---|---:|---:|---:|---:|---:|
| Explanation | 3.59 | 4.66 | 4.13 | 0.624 / 0.628 | 52 / 58 |
| Code | 3.93 | 4.31 | 4.31 | 0.690 / 0.609 | 35 / 37 |
| Chinese | 4.04 | 3.92 | 4.58 | 0.720 / 0.528 | 31 / 47 |
| Fiction | 4.28 | 4.15 | 4.89 | 0.676 / 0.489 | 13 / 18 |

All 80 output IDs agree across each task's arms. Peak MLX allocation is 1.80–1.82 GiB with the 512 MiB slab and draft, versus 1.82 GiB with the larger direct cache. The explanation with a draft is 1.13× faster than the larger direct cache, and code is essentially tied. Chinese and fiction favor the larger expert cache by 1.17× and 1.18×. These same-prompt, similar-allocation controls inform the serving choice: allocate memory to expert retention for general chat and exploit neural verification in highly predictable continuations. The [final neural pairs](neural-final.jsonl) and [larger-cache controls](memory-matched-direct.jsonl) contain the raw timings.

The real Qwen HTTP application also serves identical 24-token explanation text with the default forecast and with route-history readahead. The default arm reports 5,828 matched IDs out of 5,959 predictions and completes in 9.03 rather than 11.10 s, including prefill. The [direct application check](http-direct-real.json) includes cumulative I/O and forecast counters. The [neural application check](http-real.json) emits the exact 32-token target continuation and accepts 17 of 21 neural proposals through the OpenAI-compatible chat endpoint.

The implementation revisions are `559c8f1` (adjacent forecasting and exact block verification) and `649cdf9` (cost-paced probes and the service's I/O counters). The earlier screened candidates retain their own hyperparameters in their JSONL environment records.

## Relation to other engines

The [llama.cpp MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) documents direct reads and an eight-reader transfer pipeline for models larger than memory. An [expert-sidecar implementation for macOS](https://github.com/alexschiltmans/llama.cpp-per-layer-experts/blob/per-layer-experts/docs/moe-ssd-streaming.md) places experts contiguously and reads them directly from SSD. Our page-aligned slab also uses contiguous expert records and direct I/O, with the additional opportunity that the SSD can write into shared Metal buffers. The storage replay tests whether merging reads or increasing concurrency helps that particular layout.

[MLX-LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py) verifies a neural draft with a target block and trims KV after rejection; its 0.32.2 switch layers use indexed quantized matrix products and expert sorting for large route groups. We retain that target-verification idea and add an SSD-specific decision: a proposal's marginal cost is measured against a direct expert sweep, and its layer-local weight union is executed with direct single-position rounding.

[ds4's SSD streaming design](https://github.com/antirez/ds4/blob/main/docs/SSD_STREAMING.md) and [Palm-Infra's SSD offload](https://github.com/TencentYoutuResearch/Palm-Infra/blob/main/docs/ssd-offload.md) motivate prioritizing confirmed reads and using cross-layer router estimates. Research on [MoE-Infinity](https://arxiv.org/abs/2401.14361), [ProMoE](https://arxiv.org/abs/2410.22134), [ExpertFlow](https://arxiv.org/abs/2410.17954) and [FlashMoE](https://arxiv.org/abs/2601.17063) studies expert reuse and offload scheduling. Our route-transport experiment asks which part of a future gate's error can be recovered from the preceding position without training, and the verification path treats accepted expert visits as a logical execution history separate from physical I/O. The experiments above compare these mechanisms on the same checkpoint, cache and token sequence.

## Reproduction

From the repository root with the project Python, set `SLAB` to the converted Qwen3-30B-A3B checkpoint and `DRAFT` to the local Qwen3-0.6B-4bit model. Install the project's `draft` extra for neural experiments. The run script includes the full user prompts and emits JSON Lines, including every output ID.

```bash
export PYTHONPATH=.
python experiments/qwen_ssd_decode_ab.py "$SLAB" --tokens 64 \
  --case explain --case story --activation 0 --activation 8 --activation 8 --activation 0
python experiments/qwen_ssd_decode_ab.py "$SLAB" --tokens 64 \
  --case code --case zh --case science --case history --activation 0 --activation 8
python experiments/qwen_ssd_decode_ab.py "$SLAB" --tokens 80 \
  --case explain --case code --case zh --case story --draft "$DRAFT" --draft-width 0 --draft-width 8
python experiments/qwen_ssd_decode_ab.py "$SLAB" --cache 1.0 --tokens 80 \
  --case explain --case code --case zh --case story
```

For the route and storage analysis:

```bash
LOG=paper/logs/dec18-ssd-decode
python experiments/qwen_ssd_decode_ab.py "$SLAB" --tokens 80 --trace --predict --activation 0 \
  > /tmp/routes.jsonl
python experiments/qwen_draft_confidence.py "$DRAFT" /tmp/routes.jsonl
python experiments/qwen_expert_io_replay.py "$SLAB" /tmp/routes.jsonl
python experiments/qwen_ssd_decode_ab.py "$SLAB" --tokens 64 --case science --case history \
  --activation 0 --trace --predict --hidden-dir /tmp/qwen-hidden > /tmp/horizon.jsonl
python experiments/qwen_route_forecast.py "$SLAB" /tmp/horizon.jsonl /tmp/qwen-hidden /tmp/forecasts
python experiments/qwen_cache_forecast_replay.py "$LOG"
```

The compressed NPZ releases contain the predicted ranks for the actual 1–24 layer horizons rather than the larger BF16 hidden captures. The last command consumes the released route and forecast files directly. The raw model input and output IDs allow each route-dependent result to be reconstructed.
