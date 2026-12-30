# Packed Top-512 selection on M1 Pro

On the 19 Layer 2 cases from [#59](https://github.com/haoruilee/DeepInfer-Mac/pull/59), the packed selector saved about 40% of selection time. The median reduction across complete indexer calls was 6.61% in one run and 7.34% in the other. These are component replays. They do not measure token generation.

Set `DEEPINFER_M1_PRO_RADIX_SPLIT=1` to try it. The flag leaves scoring alone and applies to BF16 Top-512 on M1 Pro Metal for 1–16 rows and 131072–262272 keys, subject to the existing scan and bands overrides. It defaults off. The captures cover the long-slab range sampled below. They do not establish the optimum threshold for smaller inputs.

## Timing

Each process used four warm-up pairs per shape, then alternated stock/packed and packed/stock. The timer ends at `mx.eval(ids)`. The two modes share materialized scores for selection only. The indexer regenerates scores. For each shape the reduction is one minus the ratio of the packed and stock median times. The summary gives each shape equal weight. Memory is the change in maximum extra MLX allocation, in bytes, across shapes.

| Run | Scope | Median reduction | Faster shapes | Faster pairs | Peak change range |
| --- | --- | ---: | ---: | ---: | ---: |
| [Forward](forward.jsonl) | Selection | 38.93% | 19/19 | 553/570 | −2222648 to +262152 |
| [Reverse](reverse.jsonl) | Selection | 41.62% | 19/19 | 560/570 | −2361924 to +262152 |
| Forward | Indexer | 6.61% | 17/19 | 450/570 | −2361908 to +262152 |
| Reverse | Indexer | 7.34% | 17/19 | 459/570 | −2361908 to +675840 |
| [Follow-up](follow.jsonl) | Indexer, 1–8 rows | 7.24% | 12/12 | 554/720 | −2361908 to −234294 |

The main runs visit three captures with 131200, 196736 and 262272 keys in the same order, reversing the row counts per capture. Both end with coherent16 trimmed to 196693 keys. At 262272 keys the one-row indexer was 15.23% slower forward and 16.35% faster in reverse. The other slower cases were two rows at 196736 keys forward, then two and four rows at 262272 keys in reverse. A fresh run with 60 pairs on all short batches in reverse capture order improved those four cases by 7.42%, 7.07%, 3.81% and 7.87% respectively. The run-to-run variation is a reason to keep this optional.

## Correctness

The [untimed dispatch check](dispatch.jsonl) observed one packed call in each enabled indexer case and none with the option off. All 26,755,408 BF16 score patterns matched, and all 69,632 ordered positions matched the stock run and the saved IDs. With a 131200-key allocation, effective widths 131071, 131072 and 131073 produced zero, one and one packed calls. A row with 511 visible keys kept its final −1.

The [FP4 controls](../../../experiments/fp4_index_cutoff.py) show why scoring stays separate. With 65537 keys, key 511 scores 2⁻²⁷. For one row the stock scorer gives key 65536 a score of 2⁻²⁶ and selects it. Recomputing the tail gives zero and selects 511. For two rows stock gives zero and selects 511, while block scoring gives 2⁻²⁶ and selects 65536. These widths are below the switch. The direct selector check uses each scorer's own tensor. All 38,912 positions across the six control cases matched with the flag off and on.

## Reproduce

Base `13205ab504733acaede645abb7767fc522b23395`, M1 Pro with 16 GiB, macOS 27.2.1, Python 3.13.1, MLX 0.32.4, NumPy 2.5.4. Run from the repository root with no DEEPINFER overrides. No checkpoint is required.

```sh
export PYTHONPATH=.:scripts
python experiments/m5_pro_verify_dispatch.py
python experiments/m4_radix_split_ab.py --pairs 30
python experiments/m4_radix_split_ab.py --pairs 30 --rows 16 9 8 4 2 1
python experiments/unpack_frontier_captures.py ../captures
PYTHONPATH=.:scripts:experiments python - <<'PY'
from pathlib import Path
import mlx.core as mx
from m4_radix_split_ab import replay
mx.set_cache_limit(96 << 20)
for prefix in (524288, 393216, 262144):
    for rows in (1, 2, 4, 8):
        replay(Path("../captures") / f"m4-layer2-{prefix}.npz", rows, 60)
PY
```
