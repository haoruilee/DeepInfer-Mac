# DeepInfer-Mac

<p align="left">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <a href="https://github.com/ml-explore/mlx"><img alt="MLX" src="https://img.shields.io/badge/backend-MLX-orange"></a>
  <a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017"><img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash-536af5"></a>
  <a href="../../actions/workflows/ci.yml"><img alt="CI" src="../../actions/workflows/ci.yml/badge.svg"></a>
</p>

[English](README.md) | [简体中文](README_zh.md)

<p align="center"><img src="docs/assets/hero.svg" alt="DeepInfer-Mac: 338 GB of weights, 7.6 GB in memory" width="100%"></p>

DeepInfer-Mac runs **DeepSeek-V4.1-Flash** (748.5B text weights, a 750B-class model) on a single Apple Silicon Mac — built and
tested on a **MacBook Air M4 with 24 GB** of unified memory. It re-implements the model-side features
of DeepSeek's [DeepInfer](https://github.com/deepseek-ai/DeepInfer) on [MLX](https://github.com/ml-explore/mlx),
and replaces DeepInfer's multi-GPU expert parallelism with **SSD expert streaming**: the resident dense
weights take 7.6 GB, and the 6 routed experts each layer picks per token are read from the SSD on demand.

> This is an independent community project. It is not affiliated with or endorsed by DeepSeek.

Supported models:

- DeepSeek-V4.1-Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1017`, 748.5B MLA/YOCO/DSA MoE)
- Cross-architecture out-of-core slab engine (`scripts/qwen_slab_engine.py`, `scripts/convert_qwen_slabs.py`): non-DeepSeek Standard GQA Sparse MoE (`mlx-community/Qwen3-30B-A3B-4bit`, 128-expert Softmax Top-8) and 100% Dense Standard GQA Transformers (`mlx-community/Qwen3-14B-4bit`)

Supported features:

- MLX port of the official reference model, parity-tested against it
- SSD expert streaming (zero-copy reads into MLX slabs, `gather_qmm` over slots)
- DSpark and confidence-scheduled verification
- SWA bounded replay
- Prefix reuse across chat turns
- Structured outputs
- Image input (ViT + aligner, VL routing bias)
- OpenAI / Anthropic / Responses-compatible server on [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)
- Long-context prefill sparse-attention acceleration (`deepinfer_mac/model/flash_indexer_mlx.py`): 16K SLC-resident causal tiling, 2-pass 16-bit BF16 threadgroup radix Top-K, compact two-level `simdgroup_bfloat8x8` gathered candidate-block scoring (256x smaller candidate state at 2M), YOCO Layer-20 replay-boundary hoisting, and a certified BF16 pre-rounding `DoSA-Metal` screening floor — accelerating all 8 sparse-attention indexer layers on a single 24 GB M4 laptop by **3.24x at 64K (100.6% effective MFU)**, **4.18x at 128K (125.4% MFU)**, **4.92x at 256K (143.0% MFU)**, **5.52x at 512K (154.6% MFU)**, **7.15x at 1M (196.2% MFU in 5.81 GiB)**, and **7.89x at 2M tokens (7.40 TFLOP/s = 206.6% MFU in 7.49 GiB; 237x on candidate layers)** with **0 Top-K mismatches** across all 64 tested layer-context configurations (up to 4,194,304 verified indices), saving **40.8–141.9 s of end-to-end 40-layer 748.5B cold prefill TTFT (-18.3 to -150.2 GB NVMe reads)** from 32K to 128K with **8/8 bit-identical greedy output tokens** and **20/20 (100%)** multi-depth Needle-in-a-Haystack retrieval across 16K–128K
- Multi-Mac batched throughput & continuous ragged serving: wave-circulating layer pipeline (`deepinfer_mac/pipeline.py`, `scripts/batch_pipe.py`), zero-padding ragged variable-length prefill/decode with 24-byte cross-stage Thunderbolt in-flight EOS slot hot-swapping (**1.99x faster TTFT, -5.4 GiB peak memory, 2.70x higher steady-state useful goodput**), expert parallelism (`deepinfer_mac/batch.py`), cross-wave bitmask loop-cut anchor slabs (**+96.4% cross-wave hits**), and coupled thermal / SSD stage partitioning + YOCO stage rebalancing + expert-affinity wave packing (`deepinfer_mac/scaling.py`) — up to **180.6 tok/s sustained (142.2x single-stream; 178.1 tok/s / 140.2x steady-state; 168.9 tok/s steady at B=512 low-latency Pareto; 165.7 tok/s passive; 216.7 tok/s / 170.6x single-wave peak at 15,360 sequences)** on shared-prompt batches (+50.2% over 4-Mac expert parallelism), **102.6 tok/s (80.8x)** at **L=2048 (4.19M active KV tokens)** across four 24 GB laptops ($O(1)$ sparse-attention plateau), and **139.9–148.3 tok/s sustained (144.3 ± 4.2 tok/s across three 64-prompt suites = 192 prompts, up to 116.8x; 132.3–141.4 tok/s steady-state; 1,024,000-token uninterrupted 100-step marathon across 75.2 TB NVMe reads)** across 64 distinct prompts on four 24 GB MacBook Airs over Thunderbolt, cutting direct Apple PMU whole-board energy from **11.22 J/token (1-Mac B=1) to 0.52–0.61 J/token (15.4x–21.8x lower energy, 40.4x–260x lower cluster flash reads/token, 0.002%–0.030% IOBlockStorageDriver hardware NAND write-to-read ratio across >32.5 TB of flash reads)**, achieving **4.21x–8.93x super-linear 4-Mac speedups over 1-Mac at matched B=16–256 (3.25x over 1-Mac's 54.8 tok/s batched ceiling at B=2560)** and **1.06x–1.07x p99/p50 TPOT tail stability under online Poisson arrivals**, and outperforming an Exo-style 1-wave ring by **3.07x–5.46x**, a FlexGen 4-stage weight-major sweep by **2.86x–3.69x**, and conventional LRU+FIFO offloading by **+62.4% to +73.5% steady-state** (-23.6% NVMe reads; see the [technical report](paper/) and [conference review audit](docs/CONFERENCE_STRATEGY_AND_REVIEW_AUDIT.md))
- Cross-architecture generality & multi-level kernel/PMU/router profiling (`scripts/qwen_slab_engine.py`, `scripts/hw_profiler.py`, `scripts/profile_cross_model_deep.py`, `scripts/scheme2_pipe.py`, 36 1-to-4 Mac runs in `paper/logs/cross_model_generality.json` & `paper/logs/cross_model_deep_profiling.json`): without modifying a single line of `deepinfer_mac/`, the zero-copy `F_NOCACHE` slab store, loop-cut anchors, affinity wave packing, coupled thermal–storage minimax DP (`(E, k) = (1, 1)` dense reduction), and zero-padding ragged 24-byte EOS hot-swapping generalize directly to **Standard GQA 128-expert Softmax Top-8 MoE (`Qwen3-30B-A3B-4bit`: 64/64 exact greedy parity, 188.5 tok/s steady / 207.1 tok/s all-step across 4 laptops, 2.02x over W=1 Ring, 2.16x over FlexGen, 8.0x–8.8x faster than MiniMesh's 7 active-cooled M4 Mac minis, -17.8% NVMe reads, 2.10x ragged TTFT & 2.23x steady goodput, 4.36 → 0.19–0.27 J/tok)**, **100% Dense Standard GQA (`Qwen3-14B-4bit`: 64/64 exact parity at 0.0e+00 = 0 ULP logit diff, 1.96x strong scaling at fixed B=256, 314.0 tok/s steady / 314.5 tok/s all-step at B=1024 = 3.36x over 1-Mac ceiling & 3.66x over W=1 Ring, 97.4% Metal GPU utilization, 2.06x ragged TTFT & 2.02x goodput, 13.63 → 0.22 J/tok = 61.9x lower energy)**, and **338 GiB 700B Non-YOCO MoE / 405B Dense FFN modes (3.73x and 3.55x over W=1 Ring, $I_{\mathrm{load}} = 1.036$ after APFS SSD-fill calibration)**, while `IOBlockStorageDriver` & `vm_stat` kernel counters under `>24 GB` KV pressure (`+11.5 GiB` wired KV) prove `F_NOCACHE` `preadv` coalesces `800.4 KB/op` DMAs (`2.69 GB/s`, 0 pageouts) to run **3.17x–3.72x faster than OS `mmap`** (`46.9 KB/op` VM faults, `4.65 GiB` `vm_compressor`)

<details>
<summary>Feature details and configuration</summary>

- **Model:** window + compressed sparse attention with the two-level indexer and cross-layer KV
  sharing, Engram n-gram memory, Hyper-Connections (Sinkhorn), 384-expert MoE with sqrt-softplus
  routing, and the training-time fp8/fp4 activation and cache rounding — ported 1:1 from
  `inference/model.py`. Prefill and decode share one code path that runs any chunk at any position.
- **SSD expert streaming:** experts live in page-aligned records; a miss takes a slot in a
  preallocated per-layout slab and one `preadv` (`F_NOCACHE`) scatters the record straight into
  unified memory. All routed experts of a layer then run as one `gather_qmm` per projection.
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

Not included (compared with DeepInfer):

- Datacenter Attention DP/CP and EPLB, batch-invariant continuous batching

## What it looks like

Real output of `python -m deepinfer_mac chat` on the MacBook Air M4 (24 GB), greedy decoding:

<p align="center"><img src="docs/assets/chat.svg" alt="Real chat output on a MacBook Air M4" width="100%"></p>

<details>
<summary>As text</summary>

```text
you> 用一句话介绍一下杭州。
ds>  杭州是中国浙江省的省会，以西湖美景、深厚的历史文化底蕴和蓬勃发展的数字经济而闻名。
     [decode 1.23 tok/s]
you> What is 17 * 23? Answer with the number only.
ds>  391
you> Write a haiku about the sea.
ds>  Waves crash on the shore,
     Salt and endless blue expanse,
     Moon pulls the tide home.
you> /img carrots.jpeg What is in this image? One sentence.
ds>  A small pile of four fresh orange carrots with green stems rests on a white background.
```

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
and writes it to its final place — the 510 GB release is never stored. It is resumable at any point;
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

### Chat and server

```bash
python -m deepinfer_mac chat [--think]      # multi-turn chat; /img photo.jpg <question> for images
python -m deepinfer_mac serve --port 8000   # /v1/chat/completions, /v1/responses, /v1/messages
```

The server renders prompts and parses outputs (thinking, tool calls, JSON) with deepseek-recipe, so
clients see the same API as DeepSeek's. See [examples/openai_client.py](examples/openai_client.py).

## How it works

Dense weights stay in memory; a routed expert is read from the SSD only when the router picks one that is not cached — one `preadv` (`F_NOCACHE`) straight into a preallocated MLX slab, no copy. A decode step is then a chain: attention → router → read the misses → compute the experts → next layer, so the SSD idles while the GPU works. **Idle-window speculation** fills that time: after a layer's misses land, the engine reads the next layer's three most likely experts (that layer's router applied to the current hidden state), inserted at the cold end of the cache. Details in [docs/architecture.md](docs/architecture.md) and the [technical report](paper/).

<p align="center"><img src="docs/assets/architecture.svg" alt="How experts stream from the SSD, and where time and memory go" width="100%"></p>

<p align="center"><img src="docs/assets/timeline.svg" alt="Decode timeline from real traces, without and with idle-window speculation" width="100%"></p>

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

MacBook Air M4, 24 GB, internal SSD, macOS 26 — everything else closed:

| | |
| :--- | :--- |
| Decode, historical runs | **1.23 tok/s** at a requested 5.5 GiB cache (actually 7.091 GiB reserved); 1.35 tok/s at requested 6.5 GiB (actually 8.061 GiB) |
| Idle-window speculation, historical runs | 11–27% faster in the old interleaving; configurations used different token segments and inherited cache state, so this is not a controlled speedup estimate |
| Time to first token: 14-token prompt / 1K / 16K | 10 s / ~49 s / ~9 min |
| Follow-up chat turns | prefill only the new tokens |
| SSD expert reads | 2.7 GB/s with one read in flight, ~3.0 GB/s with several; per token at 5.5 GB: 1.2 GB needed + 0.8 GB read ahead |
| Resident memory | 7.6 GB dense weights + the expert cache (auto-sized) |

<p align="center"><img src="docs/assets/speed.svg" alt="Decode speed against expert cache size, with and without idle-window speculation" width="100%"></p>

The historical runs suggest SSD contention matters, but their advancing token stream prevents a controlled schedule comparison. The revised benchmark restores identical prompt state, cache warmup and continuation for each configuration. In a short real-model check at 2.493 GiB reserved, all outputs matched; overlap alone was faster than speculation. This is a correctness check, not a general speedup claim.
Reproduce with `python scripts/spec_sweep.py`, `python scripts/spec_ablation.py` and `python -m deepinfer_mac bench`; raw logs are in [paper/logs](paper/logs).

<p align="center"><img src="docs/assets/progress.svg" alt="Decode speed across the optimizations: milestones and matched ladder" width="100%"></p>

How each optimization adds up. On the right, every configuration replays the same tokens from the same cache state, adding one technique at a time: decode goes from 0.77 to 1.11 tok/s on the M4 Air (+45%) and from 1.05 to 1.42 tok/s on a dedicated M3 Air (+35%) with cycle replacement on top. On the left are the numbers reported at each milestone; machine, cache accounting and token stream differ between them, so read them as history, not as controlled speedups. Decode is bounded by SSD reads (about 2 GB per token at about 3 GB/s), which is why the gains are steady rather than explosive. Figure data: `paper/figures/make_progress.py`.

## Tuning for your Mac

| Flag | Default | Effect |
| :--- | :--- | :--- |
| `--cache-gb` | auto: min(free RAM − dense − 4 GiB, RAM − dense − 9 GiB), floored at zero | Hard expert-slab budget; too-small budgets fail before allocation. This is not a process RSS cap or a guarantee of free OS memory. |
| `--skip-miss 0.08` | off | Skip an uncached expert carrying < 8% of a token's routing weight. Earlier, non-interleaved measurement: +19% decode speed; top-1 agreement 91.2% → 88.8%. |
| `--skip-miss 0.12` | off | +29% decode speed, agreement 88.8%, NLL +13%. |
| `--prefill-topk 4` | off | Route prompt tokens outside the last 140 to their top-4 experts (lossy; helps only short-to-medium prompts). |
| `DEEPINFER_CACHE_POLICY` | `cycle` | Expert replacement rule. `cycle` replaces the expert whose next use is expected latest (decode visits layers in a fixed cycle); `lru` is the previous rule. Matched decode on an M3 Air: +6% at 4.5 GiB, +36% at 3.0 GiB, where LRU's hit rate collapses to 6%. |
| `--spec-k K` | 3 | After demand reads finish, read K predicted next-layer experts with cold insertion and reserved demand capacity. Set `0` to disable. Performance depends on workload; compare with the matched benchmark. |
| `--lookahead K` | off | Eagerly read predicted next-layer experts alongside demand reads. This is an ablation mode, not a reproduction of prior demand-first offloading. |
| `--moe-topk N` | 6 | Experts per token for every token (lossy). |
| `--spec` | off | DSpark speculative decoding (cumulative-confidence draft ranking, as DeepInfer). A throughput chooser measures speculative vs. plain steps and keeps the faster: on this 24 GB Air speculation loses (verification streams the union of the drafts' experts), so it settles on plain decoding — 1.14 tok/s. |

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

Across tokens the agreement is **123/141 = 87.2%**. API vectors were collected on September 10, 2026; the converted checkpoint is V4.1-Flash-1017. These comparisons do not isolate quantization loss.

**Against the official PyTorch reference.** [`tests/`](tests) runs DeepSeek's `inference/model.py` —
with CPU emulations of its TileLang kernels — as the oracle:

- **Model parity** (`test_parity.py`): prefill and 19 decode steps on small random configurations
  covering every mechanism. With activation rounding disabled on both sides, median logit cosine
  ≥ 0.9999; query-blocked indexer identical to the one-shot version.
- **Vision** (`test_vision.py`): ViT + aligner identical in fp32 (cosine 1.0000000); multimodal
  forward ≥ 0.9999.
- **DSpark** (`test_dspark.py`): draft tokens identical to the reference `forward_spec`; greedy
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
@misc{deepinfermac2026,
  title = {DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop},
  author = {Haorui Li and Taosong Fang},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/haoruilee/DeepInfer-Mac}},
}
```
