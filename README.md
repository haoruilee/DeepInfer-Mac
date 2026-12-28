# DeepInfer-Mac

<p align="left">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <a href="https://github.com/ml-explore/mlx"><img alt="MLX" src="https://img.shields.io/badge/backend-MLX-orange"></a>
  <a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017"><img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash-536af5"></a>
  <a href="https://arxiv.org/abs/2610.36564"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.36564-b31b1b.svg"></a>
  <a href="../../actions/workflows/ci.yml"><img alt="CI" src="../../actions/workflows/ci.yml/badge.svg"></a>
</p>

[English](README.md) | [简体中文](README_zh.md)

<p align="center"><img src="docs/assets/hero.svg" alt="DeepInfer-Mac: 338 GiB of weights, 7.6 GiB resident, and a million-token four-Mac run" width="100%"></p>

DeepInfer-Mac runs large-model inference on Apple Silicon, from a single laptop to a physical four-Mac pipeline. It runs **DeepSeek-V4.1-Flash**
(748.5B text weights, a 338 GiB converted checkpoint) on a **24 GB MacBook Air**. It re-implements the model-side features
of DeepSeek's [DeepInfer](https://github.com/deepseek-ai/DeepInfer) on [MLX](https://github.com/ml-explore/mlx),
and replaces DeepInfer's multi-GPU expert parallelism with **SSD expert streaming**: the resident dense
weights take 7.6 GiB, and the 6 routed experts each layer picks per token are read from the SSD on demand.

The same storage engine supports **Qwen3-30B-A3B** and **Qwen3-14B** 4-bit checkpoints. Use resident
Qwen for concurrent chat and cached documents, SSD-backed compact waves for queued extraction and generation,
and DeepSeek for very large models and offline sampling. A layer's expert union grows more slowly than its
number of requests; many rows can reuse each expert read, although computation and KV memory still grow.

> DeepInfer-Mac is an independent community project inspired by DeepSeek.

## Current measured results

Real-model results on 24 GB MacBook Airs (latest verified numbers from the [55-page paper](paper/main.pdf)):

| Workload | Result | Comparison |
| :--- | :--- | :--- |
| Qwen3-30B, four Thunderbolt Airs (40 Gbps) | **358.13 tok/s** (**4.63×**) | **3.03×** over FlexGen (`113.87 tok/s`); **355.66 tok/s** w/ W3 shadow (+4.8% vs. wave) |
| DeepSeek-V4.1, four Thunderbolt Airs, cohorts | **15.11 / 15.415 tok/s** | Live-refill cohorts (`3.55×` smaller 8K KV wire); **−30.0 TB (−43.7%)** flash reads over 2.05M tokens |
| DeepSeek-V4.1, four Macs, W5 lossless wire codec | **13.858 tok/s (+1.3%)** | **−28.4%** wire bytes (0-ULP exact, 2,176/2,176 IDs); **20.4×** faster GCD ARM64 C pack+unpack vs. NumPy |
| Qwen3-30B, four 26.9K shared continuations (clean M4) | **28.47 s (19.15 GiB)** | Contiguous BF16 stalls past **1,800 s** (31.7 GiB swap); Paged-Q8 cuts peak to **17.78 GiB (0 MB swap)** |
| Qwen3-30B, 54,909-token frontier (clean M4, Paged-Q8) | **10.70 tok/s (19.22 GiB)** | BF16 prefill OOMs; Q8 completes `4×64` continuations with **0.00 MB decode swap** |
| Qwen3-30B resident, 32 continuations | **143.86 tok/s** | 130.07 tok/s in MLX-LM, same weights and M4 |
| Qwen3-30B, 32 streaming HTTP requests | **30.05–30.20 s** | 46.67–50.21 s in tuned llama.cpp, 4,096 tokens, different weight quantizations |
| Qwen3-30B, 128 short SSD-backed requests | **17.15 s** | 99.01 s at 16-row default; 512 MiB expert slab |
| Qwen3-30B, one ordinary SSD continuation | **3.85 / 4.21 tok/s** | 2.99 / 3.18 before forecasts, identical IDs, 512 MiB slab; **4.66 tok/s** w/ neural draft (1 GiB) |
| DeepSeek-V4.1, real long prefix & 2M indexing | **524K @ 16.52 GiB; 7.89×** | Exact bounded prefix replay; **Certified DoSA-Metal** accelerates 2M-token indexing by 7.89× |
| DeepSeek-V4.1, four Macs, 1.024M-token decode | **103.6 tok/s** | 64 prompts × 160 samples × 100 steps; 90.6 tok/s steady-state |
| Four-Mac W4 donor RAM (L00–L15, 2,048 experts) | **−34.1% local SSD** | Survives hard `kill -9` donor crash (16/16 exact IDs); 0.86–0.87× wall speed vs. local NVMe |

The native MLX-LM and HTTP llama.cpp comparisons use separate matched workloads (same 4-bit MLX weights vs. MLX-LM; GGUF Q4_K_M vs. llama.cpp). See [arXiv:2610.36564](https://arxiv.org/abs/2610.36564) ([PDF](paper/main.pdf)), [next-gen W1–W5 acceptance](docs/next_gen_acceptance_results.json), and the [December 17–18 benchmark dossier](paper/logs/night18/).

<p align="center">
  <img src="paper/figures/fourmac_qwen_scale.png" alt="Four-Mac Thunderbolt Qwen3-30B scaling to 358 tok/s (4.63x, 3.03x FlexGen) and Qwen3-14B" width="49%">
  <img src="paper/figures/fourmac_deepseek_cohort.png" alt="Four-Mac DeepSeek-V4.1 two-wave cohorts reaching 15.1 tok/s live refill and saving 30.0 TB flash reads over 2.05M tokens" width="49%">
</p>

Four-Mac Thunderbolt scaling (**Qwen3-30B-A3B** up to **358.13 tok/s**, **3.03× FlexGen**) and **DeepSeek-V4.1** two-wave cohorts (**15.11 tok/s** live refills, **−30.0 TB** flash reads across 2.05M tokens).

<p align="center">
  <img src="paper/figures/nextgen_tb_w3_ds.png" alt="Four-Mac Thunderbolt W3 DeepSeek-V4.1 schedules: cohort leads at 15.4 tok/s and cuts local SSD reads by 10.3%" width="49%">
  <img src="paper/figures/nextgen_w5_wire.png" alt="Lossless BF16 activation wire codec: -30.1% wire payload, 0-ULP exact, 19.7-20.4x faster GCD ARM64 C" width="49%">
</p>

**W3** four-Mac Thunderbolt schedule comparison (`cohort` reaches **15.4 tok/s** live, **−10.3%** SSD, 100% exact IDs) and **W5** lossless BF16 activation wire codec (**−30.1%** payload, 0-ULP exact, **20.4×** faster GCD ARM64 C than NumPy).

## Batch generation

For offline **DeepSeek** generation, use `deepinfer-mac batch`. For many short
continuations of one prompt, add `--coalesce`. The transformer processes each distinct prefix once, and every sample still gets an independent draw. Set `--rows` at least as large as `--samples`. Memory grows with distinct prefixes; start smaller for long or high-temperature runs. The two-stage sampler changes the sequence for a fixed seed.

```bash
python -m deepinfer_mac batch paper/logs/batch_cli_1024x32_m4.prompt.jsonl -o story.jsonl \
  --coalesce --samples 1024 --rows 1024 --max-tokens 12 --temperature 0.6 --seed 42
```

Whole runs of DeepSeek-V4.1-Flash on 24 GB MacBook Airs:

| Setup | Workload | Rows in flight | Tokens per row | Reported tok/s |
| :--- | :--- | ---: | ---: | ---: |
| One M4 Air, one stream | chat | 1 | | 1.27 (decode) |
| One M4 Air, `deepinfer-mac batch` ([log](paper/logs/batch_cli_1024x32_m4.log)) | 1 prompt × 1,024 samples, temperature 0.6 | 1,024 | 32 | **29.5** end to end |
| Four Airs, `scripts/batch_pipe.py` ([report](paper/)) | 64 prompts × 160 samples | 10,240 | 100 | **103.6** decode (90.6 in the second half) |

How fast a step runs depends on how many distinct experts its rows route to. Right after the prompt, samples
of one prompt route almost alike; as they drift apart, a step reads more. In the Air run above a step read
3 GB at the first token, 42 GB at the 8th and 96 GB at the 31st, and took 18.5 s, 30 s and 46 s, so longer
generations average less per row than this 32-token run. Once the reads approach the whole store, more rows
raise throughput (about 55 tok/s in the historical 2,560-row run below). Small batches of
distinct prompts gain nothing: 16 distinct prompts at 16 rows decode at 0.94 tok/s.

The first 8 decode steps after the prompt on one Air, by batch size
([`paper/logs/single_mac_batched_m4.json`](paper/logs/single_mac_batched_m4.json)):

| Workload | Rows in flight | tok/s | J/token (whole board) | SSD read per step |
| :--- | ---: | ---: | ---: | ---: |
| 16 samples of one prompt | 16 | 2.69 | 2.78 | 15.7 GB |
| 16 distinct prompts | 16 | 0.94 | 11.03 | 54.0 GB |
| 256 samples of one prompt | 256 | 28.8 | 0.42 | 22.2 GB |
| 1,024 samples of one prompt | 1,024 | 54.9 | 0.39 | 25.3 GB |
| 2,560 samples of one prompt | 2,560 | 54.8 | 0.47 | 30.9 GB |
| 16 prompts × 160 samples | 2,560 | 48.1 | 0.51 | 111.2 GB |

```bash
python -m deepinfer_mac batch prompts.jsonl -o answers.jsonl --samples 64 --rows 1024 --max-tokens 1024 --temperature 0.6
```

Each input line is `{"id": ..., "prompt": ...}` or `{"id": ..., "messages": [...]}`, optionally with its own
`"n"`, `"max_tokens"` and `"thinking"`. Each prompt is prefilled once and its samples share that state; a
sequence that ends frees its row for the next sample, and finished rows are dropped once nothing is left to
start. Answers are appended to `answers.jsonl` as they finish (`id`, `sample`, `text`, `n_tokens`,
`finished`), so rerunning the command resumes. Before allocating, the command checks that the rows' KV
state fits in memory and otherwise says how many rows fit. Run statistics go to `answers.summary.json`.

## Supported models and features

- DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, 748.5B MLA/YOCO/DSA MoE): chat, HTTP service, batch CLI and multi-Mac pipeline.
- Qwen3-30B-A3B (128-expert MoE) and Qwen3-14B (dense), from local MLX 4-bit checkpoints: greedy OpenAI-compatible text service and the Qwen slab engine's own replay and pipeline entry points (`scripts/qwen_slab_engine.py`, `scripts/convert_qwen_slabs.py`).

Supported features:

- MLX port of the official reference model, parity-tested against it
- SSD expert streaming (zero-copy reads into MLX slabs, `gather_qmm` over slots)
- DSpark and confidence-scheduled verification
- SWA bounded replay
- Prefix reuse across chat turns
- Structured outputs
- Image input (ViT + aligner, VL routing bias)
- OpenAI / Anthropic / Responses-compatible server on [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)
- Offline batch generation (`deepinfer-mac batch`, `deepinfer_mac/batch_job.py`): continuous batching on one Mac; each prompt is prefilled once and shared by its samples, finished rows are refilled or dropped. See [Batch generation](#batch-generation)
- Long-context prefill indexer (`deepinfer_mac/model/flash_indexer_mlx.py`): causal key tiles sized to the system-level cache, a two-pass 16-bit radix Top-K, two-level candidate blocks scored with `simdgroup_bfloat8x8`, YOCO Layer-20 replay-boundary hoisting, and DoSA-style certified screening ported to Metal. The [adaptive DoSA replay](paper/logs/dosa_gate/) checks all eight layers against exhaustive Top-K and isolates screening from the other indexer optimizations. End-to-end cold prefill on a 24 GB M4 Air: 568.9 → 528.1 s at 32K and 2613 → 2471 s at 128K with identical greedy output; 20/20 needle retrieval from 16K to 128K
- Multi-Mac batched decoding (`deepinfer_mac/pipeline.py`, `deepinfer_mac/batch.py`, `deepinfer_mac/scaling.py`, `scripts/batch_pipe.py`): lockstep waves of thousands of rows circulate through a layer pipeline across Macs linked by Thunderbolt, with ragged variable-length prefill and decode, in-flight EOS replacement, expert parallelism, loop-cut anchor slabs, thermal- and SSD-aware stage partitioning and expert-affinity wave packing. On four 24 GB MacBook Airs: 103.6 tok/s averaged over a 100-step, 1,024,000-token run with 64 prompts × 160 samples, and 180.6 tok/s over 16 steps with 10,240 rows sampling one prompt; whole-board energy falls from 11.22 J/token (one Mac, batch 1) to 0.52–0.61 J/token. Details in the [technical report](paper/)
  For equal-length work on fixed stages, `PIPE_SCHEDULE=cohort PIPE_COHORT=2`
  shares expert reads between pairs of waves without synchronizing the
  whole pipeline. [Four-Mac replay](paper/logs/night18/#circulating-cohorts-share-reads-and-keep-the-stages-busy):
  12.00 → 23.72 tok/s at 16 rows × 8 waves, with identical IDs.
- Other architectures (`scripts/qwen_slab_engine.py`, `paper/logs/cross_model_generality.json`): on four Airs, with the slab capped below the model size so that weights stream from the SSD, Qwen3-30B-A3B decodes at 188.5 tok/s and Qwen3-14B at 314.0 tok/s (B=1024)
- Measurement suite (`experiments/`): a [reusable four-Mac campaign](experiments/four_mac/README.md) for matched SSD, paged-attention, pipeline, DoSA and peer comparisons, a trace-calibrated working-set model of out-of-core MoE throughput ([`experiments/THEORY.md`](experiments/THEORY.md), in Chinese), and a head-to-head harness against other engines such as [ds4](https://github.com/antirez/ds4), on distinct prompts (`e5_baselines.sh h2h`) and on sampling (`e5_baselines.sh h2hs`)

<details>
<summary>Feature details and configuration</summary>

- **Model:** window + compressed sparse attention with the two-level indexer and cross-layer KV
  sharing, Engram n-gram memory, Hyper-Connections (Sinkhorn), 384-expert MoE with sqrt-softplus
  routing, and the training-time fp8/fp4 activation and cache rounding — ported 1:1 from
  `inference/model.py`. Prefill and decode share one code path that runs any chunk at any position.
- **SSD expert streaming:** experts live in page-aligned records; a miss takes a slot in a
  preallocated per-layout slab and one `preadv` (`F_NOCACHE`) scatters the record straight into
  unified memory. Routed experts run in slab-sized groups with gathered quantized projections.
  `--cache-gb` is a hard cap on reserved expert-slab bytes. Prefill batches adapt to the
  available slots; optional reads reserve capacity for demand. The default estimates free memory
  after dense weights and a safety margin. See [cache guarantees](docs/architecture.md#a-global-budget-and-reserved-demand-capacity).
- **DSpark and confidence-scheduled verification:** draft stages, Markov head and confidence head,
  verified by speculative rejection sampling (exact at any temperature). Enable with `--spec` or
  `DEEPINFER_ENABLE_MTP_VARLEN=1`; `DEEPINFER_USE_NEXTN_DECODE` sets the maximum draft length
  (default: 5). On SSD-bound machines it helps only with a warm expert cache.
- **SWA bounded replay:** layers up to the last KV source see the whole prompt; the decoder layers
  replay only a bounded suffix. `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` and
  `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` are the defaults, as in DeepInfer.
- **Prefix reuse:** a request whose prompt extends the previous one feeds only the new tokens
  (DeepInfer's open-source release ships no KV cache system).
- **Structured outputs:** pass `so_args={"schema_type": "json" | "regex" | "ebnf" | "json_object",
  "schema": ...}` to `SamplingParams` (via [xgrammar](https://github.com/mlc-ai/xgrammar)); see
  [examples/structured_output.py](examples/structured_output.py).
- **Deterministic sampling:** pass a fixed `seq_seed` to `SamplingParams`.

</details>

Supported hardware:

- Apple Silicon Macs (M1 or later), 24 GB of unified memory or more, ~360 GB of free SSD for the conversion

Runtime scope: laptop-oriented execution. DeepInfer's datacenter Attention DP/CP and EPLB remain separate; greedy tokens can vary with batch composition.

## What it looks like

<p align="center"><img src="docs/assets/showcase.svg" alt="Actual multilingual outputs from a four-Mac DeepSeek run: 64 prompts, 13,312 concurrent rows, 319,488 generated tokens and 139.9 tokens/s" width="100%"></p>

Four representative excerpts from the 64-prompt run are reconstructed from [recorded token pieces](paper/logs/live_64prompt_v5_trace.jsonl.gz). This separate, fan-cooled physical-cluster experiment ran 13,312 rows for 24 decode steps. See the [20-second trace visualization](https://github.com/haoruilee/DeepInfer-Mac/blob/28b2a44072f4255c13a994927a01577735c3c80f/docs/showcase_64prompt_multilingual_60fps.mp4).

<details>
<summary>Single-Mac interactive chat (original terminal transcript)</summary>

Real output of `python -m deepinfer_mac chat` on the 24 GB M4 Air, including text and image input:

<p align="center"><img src="docs/assets/chat.svg" alt="Real DeepSeek chat output on one M4 MacBook Air" width="100%"></p>

[Recorded text](docs/benchmark_history.md#single-device-chat-transcript)

</details>

## Getting started

### Prerequisites

- macOS 14+ on Apple Silicon
- Python 3.11+ ([uv](https://github.com/astral-sh/uv) recommended)

### Install

```bash
git clone https://github.com/haoruilee/DeepInfer-Mac && cd DeepInfer-Mac
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

### Convert the checkpoint

The converter range-reads every tensor straight from the Hugging Face Hub, converts it on the GPU
and writes it to its final place — the 510 GB release streams tensor by tensor. It is resumable at any point;
stalled transfers resume from the last byte and alternate between `huggingface.co` and `hf-mirror.com`.

```bash
python -m deepinfer_mac convert --out ~/models/dsv41-mac   # ~340 GB written
python -m deepinfer_mac doctor                             # progress, disk, memory, cache size
```

### Offline inference

```bash
python examples/offline_inference.py
```

```python
from deepinfer_mac import LLM, SamplingParams

llm = LLM()  # ~/models/dsv41-mac, or $DEEPINFER_HF_MODEL_DIR
prompt_ids, _ = llm.chat_prompt([{"role": "user", "content": "Hello!"}])
outputs = llm.generate(prompt_token_ids=[prompt_ids], sampling_params=SamplingParams(temperature=0.6, max_tokens=256))
print(llm.tokenizer.decode([o.token_id for o in outputs[0]]))
```

Each output is a list of per-token `RequestOutput(token_id, token_logprobs, prompt_len, draft_tok, accept_tok)`,
as in DeepInfer.

### DeepSeek chat, server and batch

```bash
python -m deepinfer_mac chat [--think]      # multi-turn chat; /img photo.jpg <question> for images
python -m deepinfer_mac serve --port 8000   # /v1/chat/completions, /v1/responses, /v1/messages
python -m deepinfer_mac batch in.jsonl -o out.jsonl --samples 16   # offline batch, see Batch generation
```

The server renders prompts and parses outputs (thinking, tool calls, JSON) with deepseek-recipe, so
clients see the same API as DeepSeek's. See [examples/openai_client.py](examples/openai_client.py).

For overlapping short text requests, try `python -m deepinfer_mac serve --rows 4`. The server
admits up to four requests, replacing finished rows between tokens. It allows 5–100 ms to combine a burst,
based on estimated repeated reads and observed prefill bandwidth. Requests with a cached prefix, images, grammar constraints, speculative
decoding, or more than 4,096 total input and requested output tokens use the serial path.
The default is `--rows 1`. A fixed seed controls each request's draws; switching kernel
shapes can change logits and sampled text. Check `/stats` → `scheduler` for queue time,
first-token time, peak active rows and refills. Compare configurations on the same machine
with `python experiments/serve_load.py results.json` after starting each fresh server.

**Four clients, independent requests.** In a [streaming benchmark](paper/logs/online) on four MacBook Airs, each laptop answered the same 12 synthetic packing-list questions correctly in both modes. Median wall time fell from 470.0 s (serial) to 109.9 s (four rows, 4 GiB expert cache). Median time to first visible text was still 34.6 s. Use this configuration for queued extraction rather than low-latency chat.

To share load across independent replicas, forward each remote server to a different local
port over SSH. For example, with two replicas listening locally on ports 8101 and 8102:

```bash
python -m deepinfer_mac gateway --port 8000 8101 8102
python experiments/serve_load.py comparison.json --clients 4
```

Use the same API at `http://127.0.0.1:8000/v1`. The gateway estimates queued work from request bytes divided by four plus the requested
output budget (capped at 4,096 for scheduling). It weights that estimate by each worker’s
moving average seconds per work unit. These estimates are used for routing. An optional opaque `X-DeepInfer-Session` header favors the last replica
for a conversation. The gateway only retries connection failures before submission.
`GET /stats` lists each worker and combined counters.

For DeepSeek document Q&A, keep the directory or document first and put the changing
question last. The text engine learns a shared prefix on the second matching request
and can reuse it from the third. See `/stats` for `reused_tokens` and
`prefill_expert_bytes`. Use `LLM(shared_prefix=False)` to compare against ordinary conversation caching.

### Qwen3 chat and document serving

Convert a local MLX 4-bit checkpoint, then start a resident MoE server:

```bash
python scripts/convert_qwen_slabs.py "$RAW" "$SLAB"
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 16
```

This backend accepts greedy text chat at `/v1/chat/completions` (temperature
zero, streaming or ordinary JSON). Greedy MoE replicas start with a
2 ms collection window and normally decode up to four requests together.
Prefill chunks are interleaved with active decode rows. The contiguous KV
arena keeps surviving physical slots, fills vacancies, and grows along the
time axis as tokens are generated. Native GQA reads consecutive live spans.
A [real-weight staggered replay](paper/logs/dec18-five-optimizations/#2-persistent-rolling-kv-slots)
measures 3.67× faster admissions and 5.99× less retained-history copying.
`/stats` reports admissions as `scheduler.refills`, joint streamed sweeps
as `scheduler.mixed_steps`, explicit history transfers as
`scheduler.contiguous_kv_copy_bytes`, and peak arena tensor size as
`scheduler.peak_contiguous_kv_bytes`.

Resident replicas reuse the previous prompt's exact matching prefix and
keep up to 256 MiB of immutable 64-token pages for earlier prompts with
the same system message. The last input token is evaluated for fresh
logits. Pages are shared in the prefix tree. Add `--paged-attention` for
direct Metal reads from shared KV pages during resident greedy decode.
The page table selects 64-token blocks. Full cached prefix blocks can be
shared across active requests even beyond the persistent cache budget.
When a warm prefix already has contiguous KV, read its full pages in
place and keep only private tails in the growing GPU arena. Up to eight
short branches of the same warmed long document can share a prefill pass. During decode,
long 128-dimension GQA reuses each KV tile across its eight query heads.
This mode changes softmax reduction order and may change tokens, so
contiguous decode remains the default. `/stats` reports reused page
references as `peak_shared_pages` and full prefix pages read in place
as `peak_borrowed_pages`. See the
[30B shared-document replays](paper/logs/night18/#batched-suffixes-of-a-warmed-document).

For Qwen3 deployments that routinely exceed its
[32,768-token native context](https://huggingface.co/Qwen/Qwen3-30B-A3B#processing-long-texts),
set the converted slab's `config.json` to use static YaRN. The tested
41K configuration sets `"rope_scaling": {"rope_type": "yarn", "factor": 2.0,
"original_max_position_embeddings": 32768}`. Keep the original config
for ordinary short requests. See the
[41K seed and warm-lookup measurements](paper/logs/night18/#qwen-41k-context).
The lossless BF16 prefix-compression prototype is available as an experiment
patch there. For memory-limited contiguous greedy MoE serving, add
`--kv-bits 8` to compress the live decode arena with affine Q8 groups.
The fused Metal attention reads packed codes directly and shares
dequantized vectors across query heads. The arena occupies 56.25% of
the BF16 tensor bytes; a [real-weight 16K-context replay](paper/logs/dec18-five-optimizations/#3-packed-q8-kv)
measures 1.12× faster four-row decode through four layers. BF16 remains
the default for precision-sensitive decoding; Q8 trades precision for capacity,
while prompt construction and stored prompt pages retain BF16.

For experiments using `_extend_resident(..., q8_mode="direct_read")`,
`DEEPINFER_Q8_JOIN=1` writes packed history and the current BF16 chunk
directly into the two SDPA inputs. This opt-in path handles up to 16
nonempty Q8 slabs and leaves decode unchanged. To compare it with the
default on synthetic paged history, run
`PYTHONPATH=. python experiments/qwen_q8_join_ab.py`. The timing covers
one warm attention layer, excluding cache construction. Add `--factorial`
to compare both assembly paths under both masks. The
[slab-count sweep](paper/logs/qwen_q8_join.md) separates first-use
and hot K/V assembly from full attention.

For queued compact requests with all experts resident, use
`--resident-compact-rows 8`, `16`, or `32`. With Qwen3-30B-A3B, `--cache-gb 16`
fits the expert slab. The scheduler combines short fresh prompts when
at least eight are ready, and refills the wave as requests finish.
Choose this mode for burst throughput; the four-row default starts
the first few replies sooner. See the
[streaming HTTP replay](paper/logs/night18/#resident-compact-waves-over-streaming-http)
and [same-M4 comparison with llama.cpp](paper/logs/night18/#same-m4-qwen3-30b-check-against-llamacpp).

When experts stream from SSD, the scheduler combines compact requests
in waves of up to 16. For large queued bursts, try `--compact-rows 32`,
`64`, `128`, `256` or `512`. A compact
request has one message of at most 256 UTF-8 bytes and requests at most
128 output tokens. A longer request drains the compact wave to fewer
than four rows before admission. Each prefill iteration shares a
token budget across pending prompts, rising from 256 for a regular
wave to 16,384 at width 512. Use the larger limit when burst completion
matters more than the first reply: the [256-request replay](paper/logs/night18/#256-streamed-qwen-requests)
finishes the short burst in 43.64 s versus 71.49 s at width 128, but
the first full reply takes 36.10 s versus 23.29 s. In the
[512-request sustained replay](paper/logs/night18/#512-streamed-qwen-requests),
width 512 finishes 16,384 output tokens in 231.02 s versus 406.03 s
at width 256. Each row keeps its own
causal KV. When new prompts arrive during decode, both kinds of tokens
share one expert sweep per layer. A [48-layer mixed-batch replay](paper/logs/dec18-five-optimizations/)
at 512 MiB measures 1.11–1.17× faster mixed phases with identical output
IDs. Refill favors requests with previously observed expert overlap;
the oldest request may be bypassed twice. Wider waves improve aggregate throughput
but can increase first-request latency and change greedy continuations. See the
[512 MiB burst and sustained replays](paper/logs/night18/#streaming-30b-with-a-512-mib-expert-cache).

For example, after converting the same local checkpoint, start a 128-row
SSD-backed service:

```bash
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 0.5 --compact-rows 128
```

For a single SSD-backed Qwen3-30B-A3B conversation, the default decoder
predicts the next layer's expert demand from the current activation and
previous-token gate displacement. It protects likely resident experts and
issues four to eight predicted reads behind the confirmed demand. On a
512 MiB expert slab the explanation and fiction controls improve from
2.99 to 3.85 and 3.18 to 4.21 tokens/s, respectively, with all output IDs
unchanged. See the [ordinary-generation replay](paper/logs/dec18-ssd-decode/).
The service's `/stats` reports cumulative `expert_io` bytes, reads and wait
time, and `route_forecast` predicted and matched expert IDs.

Speculative and dense replicas process one request at a time. For SSD-backed
copying and structured extraction, enable prompt lookup:

```bash
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 0.5 --spec --spec-k 48
```

One causal verification block shares expert reads across multiple proposed
input tokens, and advances the KV cursor by the verified prefix. On the full
30B model with 512 MiB for experts, a [paired replay](paper/logs/dec18-five-optimizations/#5-prompt-lookup-verification-on-ssd)
accelerates numeric copying by 5.24× in decode (3.32× end to end) and JSON
copying by 3.97× (2.52× end to end), with identical output IDs. The same
open-ended explanation takes essentially the same time. `/stats` exposes
verified proposals, accepted proposals, emitted tokens and expert bytes
under `streamed_lookup`.

To share expert reads across predictable positions of ordinary text, install
the `draft` extra and use a small Qwen draft with the same vocabulary:

```bash
uv pip install -e '.[draft]'
DRAFT=/path/to/Qwen3-0.6B-4bit
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 0.5 \
  --draft-model "$DRAFT" --spec-k 8
```

The SSD neural verifier chooses the proposal width using draft confidence and
measured expert-sweep cost. It shares Q4 expert tiles while preserving
single-position target arithmetic and updates the reuse history when inputs
commit. In a similar-allocation test, an expert slab of 512 MiB plus the
0.6B draft reaches 4.66 tok/s for an explanation, against 4.13 with a 1 GiB
direct expert cache. Code ties at 4.31 tok/s; Chinese and fiction favor the
larger direct cache. Choose the direct decoder for mixed chat workloads and
compact multi-request waves. The
[single-stream SSD study](paper/logs/dec18-ssd-decode/) compares both modes
and a larger direct expert cache. For resident copying use `--spec --spec-k 12`;
for resident neural drafting try `--draft-model PATH --spec-k 4` (see
[resident draft comparisons](paper/logs/qwen_h2h/online/)).
See [document sessions](paper/logs/qwen_h2h/session/) for Python usage.

### Distributed index scoring

DeepSeek replicas can [split independent index scoring across a trusted TCP mesh](paper/logs/dosa_gate/README.md#replicated-deepseek-generation-with-hybrid-index-scoring).
Use `python -m deepinfer_mac.distributed_index --help` for the rank launcher. Add `--shard-kv` on all ranks to trade network round trips for lower compressed KV storage.
All ranks need the complete checkpoint. Index scoring is distributed;
weights, index keys and sliding windows remain replicated.
Wide causal prefills are split by query; narrower decode uses key sharding.
[The matched two- and three-Mac experiment](paper/logs/night18/deepseek-query-axis.jsonl)
reduces index traffic without changing the selected IDs.

`--packed-kv` stores DeepSeek's compressed values in their original
FP4 codes and scales, with no additional quantization. It uses 9 instead
of 32 bytes per 16 channels and unpacks only the pages attention reads.
Use it with single-Mac `chat` or `serve`, or pass it to **all ranks**
with `--shard-kv` to send the same compact values over TCP. The [8K
four-Mac replay](paper/logs/night18/#four-macs-packed-compressed-kv) reports
memory, wire bytes and latency separately.

When the query-sharded index is limited by link bandwidth, set
`DEEPINFER_PACK_INDEX_IDS=1` on all ranks to delta-code the sorted Top-K IDs.
The [matched 16K replay](paper/logs/night18/#lossless-index-id-packets)
halved index payload over Wi-Fi with identical greedy IDs.

For a bandwidth-limited layer pipeline, set `PIPE_PACK_ACTIVATIONS=1`
on every rank running `scripts/batch_pipe.py` to send BF16 stage
activations losslessly in fewer bytes. The
[512-row Wi-Fi replay](paper/logs/night18/#lossless-stage-activations-on-wi-fi)
reduced total decode payload by 26.6% at roughly the same throughput.
For complete layer-pipeline launches, cohorts and experimental expert parallelism,
see [distributed execution](docs/architecture.md#distributed-execution).

## How it works

Demand-first leases reserve required expert groups before reading ahead. The expert cache exposes SSD records directly to MLX; resident Qwen reads from the same slabs. DeepSeek prefix coalescing shares identical transformer histories across samples, while Qwen page borrowing shares immutable document KV across branches. A layer pipeline distributes contiguous layer ranges and circulates waves; two-wave cohorts reuse expert reads across their separate sequence states.

<p align="center"><img src="docs/assets/architecture.svg" alt="One DeepSeek layer across unified memory and SSD, and a four-Mac layer pipeline with two-wave cohorts" width="100%"></p>

See [architecture](docs/architecture.md), [distributed execution](docs/architecture.md#distributed-execution) and the [matched cohort replay](paper/logs/night18/#circulating-cohorts-share-reads-and-keep-the-stages-busy).

<p align="center">
  <img src="paper/figures/nextgen_tb_w4_wall.png" alt="W4 donor RAM offload across real Thunderbolt pairs and loopback: -34.1% local SSD traffic with hard SIGKILL recovery" width="56%">
</p>

Cross-Mac **W4** donor RAM slabs cut local SSD traffic by **34.1%** across real Thunderbolt pairs (`2.28–2.29 GB/s` zero-copy `recv_into`) and recover cleanly from hard `kill -9` donor termination (`16/16` exact IDs).

## Weight format

| Part | Release | DeepInfer-Mac | Size | Where |
| :--- | :--- | :--- | ---: | :--- |
| Dense: attention, shared experts, gates, mHC, Engram projections | FP8 e4m3, 32×32 E8M0 | MLX **mxfp8**, bit-exact | 6.9 GB | RAM |
| Output head and other global tensors | BF16 | affine 8-bit / BF16 | 0.7 GB | RAM |
| Embedding | BF16 | BF16 (memory-mapped) | 1.2 GB | SSD |
| Routed experts, 40 × 384 | FP4 e2m1 + E8M0/32 | affine g64 with clipping search: 3-bit in layers 0–3, 8, 14 and the decoder band 20–38; 4-bit in layer 39; 2-bit gate/up + 3-bit down in layers 4–7, 9–13, 15–19 | 208 GB | SSD |
| DSpark draft layers (dense / 3 × 128 experts) | FP8 / FP4 | mxfp8 / 2-bit gate/up, 3-bit down | 0.7 / 4.5 GB | SSD |
| Vision encoder | BF16 | BF16 | 0.9 GB | SSD |
| Engram tables, 2 × 384M rows | FP8 + E8M0/32 | 4-bit g32 with clipping search, 160-byte rows | 114 GB | SSD |

Sizes are GiB on disk (338 in total). Lossless MXFP4 conversion helpers exist, but the on-disk
expert store and production converter currently support affine experts; MXFP4 requires extending
the format and runtime.

## Performance benchmarks

<details>
<summary>Same-M4 engine comparison</summary>

<p align="center"><img src="docs/assets/serving.svg" alt="Same-M4 Qwen3-30B comparisons: 143.86 versus 130.07 tokens/s in MLX-LM, and 30.05–30.20 seconds versus 46.67–50.21 in llama.cpp" width="100%"></p>

[Full MLX-LM and llama.cpp comparisons](paper/logs/night18/)

</details>

### Queued requests with a small expert slab

Choose the compact width for the latency and throughput objective. The 128-request short burst gives identical replies at each measured width; 125 of 128 answers are correct. The 512 × 32 fixed-output burst reaches its full 16,384-token budget at either width, with 351 matching full texts. The larger wave finishes the queue sooner while the first complete reply arrives later. See the [128-request measurements](paper/logs/night18/#one-hundred-twenty-eight-compact-requests-share-a-streamed-wave) and [512-request endurance](paper/logs/night18/#512-streamed-qwen-requests).

<details>
<summary>SSD wave-width measurements</summary>

<p align="center"><img src="docs/assets/streaming.svg" alt="Qwen3-30B using a 512 MiB expert slab: 128 short queries at 17.15 seconds, 512 by 32 tokens at 231.02 seconds, and a 32,768-token follow-up" width="100%"></p>

</details>

### Long-context execution and warm document serving

The DeepSeek prefix replay measures Metal allocation for each 4,096-token bounded-replay chunk; the final three-arm 256-token append agrees at all eight index layers and in the logits. The Qwen comparison times warm lookups after the shared document is built; borrowing full pages reduces duplicative KV work. See the [real frontier](paper/logs/night18/#real-half-million-token-deepseek-prefix) and [shared-page replay](paper/logs/night18/#read-qwen-prefix-pages-in-place).

<p align="center">
  <img src="paper/figures/fourmac_paged_kv.png" alt="Shared-prefix Paged Attention on a 24 GiB M4 Air: 28.5s (>60x, 19.2 GiB, 0 swap) vs >1800s swap thrashing" width="49%">
  <img src="paper/figures/nextgen_w1_q8.png" alt="Paged-Q8 and register-grouped GQA Metal kernels cutting KV footprint by 43.8% while beating legacy BF16 by 1.15x" width="49%">
</p>

**Paged Attention** finishes four 26.9K shared-prefix continuations in **28.5 s** (`19.2 GiB`, zero swap) where contiguous BF16 stalls past **1,800 s**; **W1 Paged-Q8** cuts raw KV storage by **43.75%** (`17.78 GiB` peak, zero swap) and unlocks the **54,909-token** frontier (`19.22 GiB`, `0.00 MB` decode swap) on a single 24 GiB Air.

<details>
<summary>DeepSeek 524K prefix & historical single-Mac benchmarks</summary>

<p align="center"><img src="docs/assets/context.svg" alt="Real DeepSeek 524,288-token bounded prefix at 16.52 GiB peak Metal and Qwen warm 25,776-token document queries in 3.05 to 3.22 seconds" width="100%"></p>

See [historical single-stream benchmarks](docs/benchmark_history.md) for the original machines, cache sizes and comparison protocols.

</details>

Regenerate all figures from the published experiment records with `python scripts/make_figures.py`.

## Tuning for your Mac

| Flag | Default | Effect |
| :--- | :--- | :--- |
| `--cache-gb` | DeepSeek: automatic; Qwen server: 4 GiB | Hard expert-slab budget; too-small budgets fail before allocation. For automatic DeepSeek sizing, use min(free RAM − dense − 4 GiB, RAM − dense − 9 GiB), floored at zero. Process RSS is measured separately. |
| `--prefill-chunk N` | 4,096 (DeepSeek single request), 256 (Qwen single resident; wide workers adapt) | Wider chunks share more expert reads but use more temporary memory. See the [16K DeepSeek width and mHC replay](paper/logs/night18/#prefill-width-on-a-16k-deepseek-prompt). |
| `--packed-kv` | off, DeepSeek | Preserve original FP4 compressed KV codes; unpack only selected rows. |
| `--paged-attention` | off, Qwen resident | Share full KV pages and grow private tails on demand. Requires resident greedy MoE. |
| `--kv-bits 8` | 16 (BF16), Qwen MoE | Affine Q8 live contiguous decode cache with fused packed attention; choose this for memory-constrained greedy serving. |
| `DEEPINFER_Q8_FAST_PEAK=1` | off, Qwen | Opt in before model construction to a predicated softmax update for contiguous Q8 decode on base M4. Applies to four BF16 query rows, 32 or 64 heads, four KV heads, head dim 128 and a batch maximum of 2,048–32,768 tokens. [Synthetic A/B](experiments/qwen_q8_fast_peak_ab.py). |
| `--resident-compact-rows` / `--compact-rows` | 4 / 16, Qwen | Resident wave up to 32, streamed wave up to 512. |
| `--skip-miss 0.08` | off | Skip an uncached expert carrying < 8% of a token's routing weight. Earlier, non-interleaved measurement: +19% decode speed; top-1 agreement 91.2% → 88.8%. |
| `--skip-miss 0.12` | off | +29% decode speed, agreement 88.8%, NLL +13%. |
| `--prefill-topk 4` | off | Route prompt tokens outside the last 140 to their top-4 experts (lossy; helps only short-to-medium prompts). |
| `DEEPINFER_CACHE_POLICY` | `cycle` | Expert replacement rule. `cycle` replaces the expert whose next use is expected latest (decode visits layers in a fixed cycle); `lru` is the previous rule. Matched decode on an M3 Air: +6% at 4.5 GiB, +36% at 3.0 GiB, where LRU's hit rate collapses to 6%. |
| `DEEPINFER_KEEP_WARM=1` | off | Qwen streamed layers. While the compute thread waits for Metal, a helper thread sleeps 20 µs at a time and does nothing else (no I/O, no arithmetic). On an M1 with 16 GiB, macOS runs the short CPU stretch between two Metal waits at 1.2 GHz once the performance cores have been idle for 0.2 ms, which a large expert cache exposes by removing the read-ahead wakes. The helper holds 3.1 GHz: decode 7.59 → 12.12 tok/s at 9 GiB and 7.31 → 7.80 at 4 GiB, identical IDs. Measured on one machine; `scripts/bench_cpu_idle_gap.py` checks another Mac without a model in 45 s. See the [M1 16 GiB log](paper/logs/m1-16-clock-idle-gap/). |
| `PIPE_GPU_IDLE_GAP_MS=200` | off, Qwen `single` / `pipe` | Sleep 200 ms before a decode step, at most once per `PIPE_GPU_IDLE_GAP_EVERY_S` (10 s). A base M4 lowers its GPU clock about 20 s into streamed decode, and one such idle brings it back. M4 alone, 256 rows, 0.6 GiB slab, 128 steps: 63.0 → 71.7 tok/s, p50 4.06 → 3.55 s, p99 4.9 → 5.3 s. In a pipeline set it on the M4 only, a base M1 keeps its clock. The sleep is part of the step time and of what the stage planner reads. [Observation](paper/logs/m4-m1-gpu-idle-gap/). |
| `--spec-k K` | 3 | DeepSeek: read K predicted next-layer experts after demand reads. Qwen with `--spec` or `--draft-model`: maximum proposal width (try 48 for SSD copying or 8 with a small neural draft). `0` disables the respective feature. |
| `--lookahead K` | off | Eagerly read predicted next-layer experts alongside demand reads. This ablation mode issues optional reads alongside demand. |
| `--moe-topk N` | 6 | Experts per token for every token (lossy). |
| `--spec` | off | DeepSeek DSpark with cumulative-confidence ranking and measured throughput selection; Qwen prompt lookup on resident or SSD-backed replicas. |

See [docs/architecture.md](docs/architecture.md) for how the pieces fit together.

## Validation

**Against the official DeepSeek API.** Continuations sampled from DeepSeek's API (`deepseek-flash`,
the V4.1 vectors published by [antirez/ds4](https://github.com/antirez/ds4)), teacher-forced through
the converted model ([`scripts/score_api.py`](scripts/score_api.py)):

| Cases | Top-1 agreement with the API | Notes |
| :--- | :---: | :--- |
| Prose, code, arithmetic, Italian (5) | 86.0% of 129 tokens | open-ended continuations; model-revision differences confound compression effects |
| Needle retrieval at 127 / 128 / 129 / 511 / 512 / 513 / 1023 / 1024 / 1025 / 16383 / 16384 / 16385 tokens (12) | **100%** | answer `074` correct in all 12 — crosses the sliding window, compressed-key selection and the hierarchical candidate-block boundaries |
| **All 17** (mean per case) | **96.7%** | mean of case NLLs 0.127 (API 0.046) |

Across tokens the agreement is **123/141 = 87.2%**. API vectors were collected on September 10, 2026; the converted checkpoint is V4.1-Flash-1017. The scores reflect both revision and quantization differences.

**Against the official PyTorch reference.** [`tests/`](tests) runs DeepSeek's `inference/model.py` —
with CPU emulations of its TileLang kernels — as the oracle:

- **Model parity** (`test_parity.py`): prefill and 19 decode steps on small random configurations
  covering every mechanism. With activation rounding disabled on both sides, median logit cosine
  ≥ 0.9999; query-blocked indexer identical to the one-shot version.
- **Vision** (`test_vision.py`): ViT + aligner identical in fp32 (cosine 1.0000000); multimodal
  forward ≥ 0.9999.
- **DSpark** (`test_dspark.py`): reference draft logits, confidence and resolved greedy rankings on the same Markov history; greedy
  speculative decoding reproduces plain greedy decoding on both the reject and full-accept paths.
- **Engine, store, server** (`test_engine.py`, `test_store.py`, `test_server.py`): the converted
  on-disk format end to end, slab/LRU invariants and regressions, the HTTP API.
- **Real weights** ([`scripts/real_check.py`](scripts/real_check.py)): converted layers of the actual
  checkpoint against the reference on a real chat prompt — every layer ≥ 0.99997 cosine with activation
  rounding disabled; Engram hash ids identical; converted Engram rows within 0.64% of the originals.

```bash
DSV41_REF=/path/to/DeepSeek-V4.1-Flash-1017/inference pytest tests/
```

## Contributing

See the pinned [Roadmap](../../issues/1), the [good first issues](../../issues?q=is%3Aopen+label%3A%22good+first+issue%22) and [CONTRIBUTING.md](CONTRIBUTING.md). Benchmark results from other Macs are especially welcome.

## License

DeepInfer-Mac is released under the Apache License 2.0. See [LICENSE](LICENSE) for details. The
DeepSeek-V4.1-Flash weights are released by DeepSeek under the MIT License.

## Acknowledgments

DeepInfer-Mac follows the design of DeepSeek's [DeepInfer](https://github.com/deepseek-ai/DeepInfer)
and [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe), and ports the official
DeepSeek-V4.1-Flash reference implementation. It is built on [MLX](https://github.com/ml-explore/mlx)
and [xgrammar](https://github.com/mlc-ai/xgrammar). Ideas and corrections came from
[PipeNetwork/deepseek-v41-mlx](https://github.com/PipeNetwork/deepseek-v41-mlx),
[ssd-moe/deepseek-v4-flash-mlx](https://github.com/ssd-moe/deepseek-v4-flash-mlx),
[antirez/ds4](https://github.com/antirez/ds4), [flash-moe](https://github.com/danveloper/flash-moe)
and the rapid-mlx quantization study. We thank their developers.

## Citation

```bibtex
@article{deepinfermac2026,
  title = {DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop},
  author = {Haorui Li and Taosong Fang and Ruiyan Ma},
  year = {2026},
  eprint = {2610.36564},
  archivePrefix = {arXiv},
  primaryClass = {cs.PF},
  url = {https://arxiv.org/abs/2610.36564},
}
```
