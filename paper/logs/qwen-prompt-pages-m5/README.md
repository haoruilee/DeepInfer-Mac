# Prompt page materialization on a base M5

The single-owner worker saves new prompt pages before emitting the first token. Each
64-token page used to wait for its own MLX evaluation. Grouping up to eight new pages
amortizes that wait while keeping a bound on outstanding lazy work.

Apple M5, 16 GiB, macOS 27.3.1, Python 3.12.13, MLX 0.33.0. Two processes, two warm-up
pairs then 24 measured pairs per case per process, alternating AB and BA. A is
`13205ab5`, B is grouped evaluation. Both arms use the same precomputed input or
resident model. All times below are medians in ms. [Run 1](run1.jsonl) and
[run 2](run2.jsonl) include individual samples in ns, order and results.

| Timed region | Tokens | Run 1 A → B | Run 2 A → B |
|---|---:|---:|---:|
| BF16 store | 2,051 | 14.393 → 8.336 | 14.274 → 8.215 |
| BF16 store, 1,024 cached | 2,051 | 6.918 → 4.512 | 7.898 → 4.350 |
| Packed Q8 store | 4,096 | 26.662 → 19.980 | 27.015 → 18.246 |
| BF16 first text | 1,029 | 12.042 → 9.447 | 10.296 → 7.928 |
| BF16 first text | 2,053 | 24.526 → 19.874 | 23.121 → 19.586 |
| BF16 all three tokens | 2,053 | 26.348 → 21.658 | 24.913 → 21.924 |
| Paged Q8 first text | 1,029 | 18.724 → 18.531 | 19.345 → 20.251 |
| Paged Q8 first text | 2,053 | 39.543 → 38.896 | 38.877 → 37.074 |

- Store times include synchronization and exclude KV creation. Synthetic 48 layers,
  4 KV heads, head dimension 128. The default 256 MiB budget admits all 64 Q8
  pages but only 42 BF16 pages at 4,096 tokens. The MLX peak above active bytes at
  entry matched for both arms in each case, including 288 MiB for the 4,096 Q8 store.
  The corresponding cache payload is 216 MiB, measured by summing tensor sizes.
  Single-page results moved by only a few microseconds in either direction.
- Service times use the repository's tiny 7-layer MoE fixture and in-process
  `Backend.generate` with an empty prompt cache, three greedy tokens and a warm
  model. Q8 uses paged decode and `paged_write`. Tokenization is included, model
  loading, HTTP and the BF16 exact replay check are outside timing. All first IDs
  and text events matched. Paged Q8 service results were mixed, including the
  1,029-token regression above. Real checkpoint and SSD streaming remain unmeasured.

Reproduce from the repository root with test dependencies installed:

```sh
scratch=$(mktemp -d)
git show 13205ab5:deepinfer_mac/qwen_pages.py > "$scratch/original_pages.py"
PYTHONPATH=.:scripts:tests:"$scratch" nice -n 10 python experiments/qwen_prompt_pages_ab.py --reps 24
```
