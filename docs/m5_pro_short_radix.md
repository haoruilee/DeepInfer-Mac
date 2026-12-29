# Short-query Top-512 on Apple M5 Pro

Layer 2 of the 32,768-token capture has 16,512 compressed keys. The short path trims each call to the maximum visible key count. The previous 131,072-key gate kept this workload on the stock selector even with the M5 Pro experiment enabled.

With `DEEPINFER_M5_PRO_RADIX_SPLIT=1`, 1–8 BF16 query rows can now use the existing packed selector from 16,384 keys. The 9–16 row gate still starts at 131,072. The default remains off. The score kernels, the other chip gates and the explicit scan overrides are unchanged.

## What changed on one machine

Apple M5 Pro, 20 GPU cores, 64 GB unified memory, macOS 26.7.3, Python 3.12.16, MLX 0.32.4. These are full `run_flash_indexer` calls on resident arrays. No model weights or SSD reads are in the timed section.

| Input | Cases per pass | Forward | Reverse | Faster pairs |
|---|---:|---:|---:|---:|
| Recorded M3 queries, original visibility and IDs | 12 | 6.23% | 6.01% | 827 / 960 |
| M4 data with constructed visible prefixes in the new range | 36 | 10.53% | 10.25% | 2,643 / 2,880 |
| Same M4 control at 16,383 keys, stock in both modes | 4 | 0.79% | 0.78% | 169 / 320 |

Each cell reports the median across cases of `100 × (1 − split median / stock median)`. Each case uses four warmup pairs and 40 timed pairs alternating AB and BA with the repository's `m4_radix_split_ab.measure`. Reverse flips case order within each input. The timer covers graph construction and `mx.eval`. All 24 recorded-case medians improved. The difference between per-mode maxima of extra MLX allocation on these cases ranged from +4,104 to +65,544 bytes.

Both passes time 1, 2, 4 and 8 rows. The M3 windows start at 0, 120 and the final possible row block. The separate M4 sweep uses the last query rows and shortens their visibility to exercise pack boundaries. It checks against a stable CPU sort of the stock scores and cannot establish how often these widths occur in generation. No end-to-end speedup is claimed.

## Reproduce

Run on M5 Pro Metal in the project environment with no `DEEPINFER_*` overrides. Both inputs ship in [the capture bundle](../paper/logs/night18/captures/README.md).

```sh
export PYTHONPATH=.:scripts
python experiments/m5_pro_short_radix.py --verify-all
python experiments/m5_pro_short_radix.py --pairs 40 > forward.jsonl
python experiments/m5_pro_short_radix.py --pairs 40 --reverse > reverse.jsonl
python experiments/m5_pro_verify_dispatch.py > dispatch.jsonl
```

The untimed check partitions all 256 M3 query rows at each width from 1 to 8, including the last partial batch. It observed 698 packed calls, 33,687,545 bitwise-equal BF16 scores and 1,048,576 ordered ID comparisons against both implementations and the capture. The same 131,072 reference IDs are checked under eight batchings. The dispatch script also checks FP4 cancellations, longer inputs and the visibility boundary with the allocation held fixed.

[Full capture check](../paper/logs/m5-pro-short-1229/all-rows.jsonl) · [Forward](../paper/logs/m5-pro-short-1229/forward.jsonl) · [Reverse](../paper/logs/m5-pro-short-1229/reverse.jsonl) · [Dispatch and FP4 controls](../paper/logs/m5-pro-short-1229/dispatch.jsonl)
