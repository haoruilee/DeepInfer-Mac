# Base M4 long-context indexing for 9–15 queries

On a 16 GiB Apple M4 with 10 GPU cores, the existing row scorer reduced the
median time of the full indexer in all 112 comparisons in each of two runs.
The median time reductions were 34.67% and 32.34%. The median reductions in
peak extra MLX allocation were 93.72% and 93.73%.

The short-query branch handles at most eight rows. The original
`DEEPINFER_M4_ROW_TOPK=1` branch started at 16. At 9–15 rows and
131,072–262,272 visible keys the same scorer fits the entire batch in one
group. Complete 16,384-key slabs use the existing dense kernel. MLX still
scores the remainder with the original query shape to preserve rounding.
Small widths stay on the old route because a partial slab can dominate the work.
The flag defaults to off.

## Reproduce

From the repository root with MLX and NumPy installed and all `DEEPINFER_*`
overrides unset, run each command in a fresh process.

```sh
PYTHONPATH=. python experiments/m4_row_gap_ab.py > row-a.jsonl
PYTHONPATH=. python experiments/m4_row_gap_ab.py --reverse > row-b.jsonl
PYTHONPATH=. python -m pytest -q tests/test_m4_row_topk.py tests/test_m4_radix_split.py
```

Measured on macOS 27.3, Python 3.13.7, MLX 0.33.0, NumPy 2.6.0. The base
revision was `13205ab`. The only switch changed between arms was
`DEEPINFER_M4_ROW_TOPK`. The driver verifies the selected route during warmup.

## Measurements

Each cell gives the median percentage reduction in wall time across 28
inputs, calculated as 100 × (1 − median row time / median tiled time)
for each input. Each input gets equal weight.

| Selector | Outputs | [Run A](row-a.jsonl) | [Run B](row-b.jsonl) |
|---|---|---:|---:|
| Default | Tokens | 34.76% | 30.76% |
| Default | Tokens and blocks | 34.24% | 30.60% |
| M4 radix split | Tokens | 34.01% | 34.90% |
| M4 radix split | Tokens and blocks | 37.10% | 35.84% |

The slowest relative win was 3.84% for 12 × 131,200 with both outputs and
the default selector in B. At 15 × 262,272 with tokens and the default
selector, the median fell from 22.35 to 16.04 ms in A and 24.53 to 17.86 ms
in B. Peak extra allocation fell from 255.18 to 15.18 MiB in both processes.

- The inputs are the last 9 through 15 rows of each of the four archived
  [Layer 2 captures](../night18/captures/), trimmed to the last visible key.
  The four widths are 131,200, 196,693, 196,736 and 262,272.
- Each arm had four warmups and 20 timed calls per case in alternating AB/BA
  order. Run B reversed the case order and starting arm. The timer covers
  `run_flash_indexer` through `mx.eval` of every requested output. The peak
  is the maximum MLX allocation above the pre-call active level.
- The changed full slabs matched the visible BF16 score bits of the tiled
  scorer. All 8,960 timed calls matched all 55,050,240 ordered token IDs
  checked against the captures and 110,100,480 block IDs checked against
  the default tiled path. Counts include repeated inputs and both arms.
- The two-output test exercises the candidate-source interface on Layer 2
  inputs. It does not measure a Layer 20 checkpoint or end-to-end generation.
