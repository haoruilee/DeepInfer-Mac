# Single-Mac Qwen3-30B-A3B, 4-bit

Historical single-Mac startup, decode and reconciliation study. The [December 17–18 results](../night18/) add matched resident 1/8/16/32-row, same-M4 llama.cpp, paged-document and SSD wide-wave comparisons.

One M4 Air, 24 GB, macOS 26.6.2. MLX 0.32.4 for both engines,
MLX-LM 0.32.2. One engine per fresh process, no other model server on that Mac.
The slab copy came from the same MLX checkpoint via
`scripts/convert_qwen_slabs.py` (no requantization). This compares the Qwen
backend in `scripts/qwen_slab_engine.py` with MLX-LM.
The model fits in memory. MLX peak allocation measures framework-managed buffers.

## First use versus repeated requests

A two-token first request followed by three different prompts of eight greedy
tokens each, batch one. Each cell gives both trials in seconds except memory.
Timing excludes Python imports, prompt encoding and checkpoint conversion.
First use adds model loader time and the first request's time to first token.
It measures process startup with the recorded storage state. MLX-LM's public load
also constructs its tokenizer. For the scored task below, both engines use
model-only loading. Run order: slab1, mlx1, mlx2, slab2, lazy1, wide1, wide2,
lazy2. Each configuration uses the same four input token lists.

| Engine | Loader + first token | Next three requests combined | Peak MLX GiB |
| --- | ---: | ---: | ---: |
| DeepInfer 4 GiB (slab) | 3.71 / 3.73 | 12.00 / 12.04 | 4.82 |
| DeepInfer 10 GiB (wide) | 3.81 / 3.56 | 5.70 / 5.71 | 10.82 |
| MLX-LM (mlx) | 18.61 / 18.10 | 1.18 / 1.24 | 16.09 |
| MLX-LM lazy | 27.38 / 11.71 | 1.20 / 6.95 | 16.09 |

DeepInfer returned the first token earlier; resident MLX-LM was faster after
warmup. The Chinese continuation diverged at token four in both 4 GiB trials
and the first 10 GiB trial. The fixed-length timings compare equal token work with differing generated sequences.

## Reproduction

Set RAW to the MLX checkpoint and SLAB to its converted directory.
Use a new process for each command. Add `--orders` to score reconciliation.

```sh
python experiments/qwen_head_to_head.py slab "$SLAB" slab1.json
python experiments/qwen_head_to_head.py slab "$SLAB" wide1.json --cache-gb 10
python experiments/qwen_head_to_head.py mlx-lm "$RAW" mlx1.json
python experiments/qwen_head_to_head.py mlx-lm-lazy "$RAW" lazy1.json
```

## Eight scored requests, fresh process

The same eight packing-list adjustments (IDs 400–407, `reconcile_digits`)
are evaluated sequentially with greedy decoding, stopping at the chat end
token or eight tokens. No warmup. Trial order: slab1, mlx1, mlx2, slab2
(files prefixed `orders_`). Times sum model-only loading and generation,
excluding encoding, detokenization and logging. Exact numeric scoring after
trimming whitespace. Two trials repeat the same questions.

| Engine | Loader + first token (s) | Loader + eight requests (s) | Correct | Peak MLX GiB |
| --- | ---: | ---: | ---: | ---: |
| DeepInfer 10 GiB | 6.28 / 6.29 | 24.08 / 24.24 | 3/8, 4/8 | 10.87 |
| MLX-LM | 18.54 / 19.84 | 24.76 / 26.04 | 4/8, 4/8 | 16.36 |

The start advantage shrank to less than two seconds by request eight.
DeepInfer scored one fewer correct answer across the two trials. Sustained correct-answer throughput favored MLX-LM. The later Qwen studies add a matched same-M4 llama.cpp comparison.

## Testing device-side routing

For repeated single-stream generation with enough memory for every expert,
use `python experiments/qwen_head_to_head.py slab-resident "$SLAB" resident.json --cache-gb 16`
for the 30B checkpoint. The budget is for experts only. The first request
includes populating the slab. Inputs longer than 256 tokens retain grouped
prefill; subsequent decode still routes on device. Use ordinary `slab` to
stream with a smaller cache. [The device dispatch test](../dispatch/README.md)
uses a tiny fixture; the 30B results above predate this option.

[Real 128-token replay](replay/README.md) compares repeated greedy outputs and timings before and after ordered expert reduction.
