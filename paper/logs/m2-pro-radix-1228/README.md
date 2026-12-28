# M2 Pro · packed Top-512 with the default scorer

This replay asks how much faster the existing packed selector is when the scoring path remains fixed. I used the published layer-2 captures and the six FP4 controls in [#61](https://github.com/haoruilee/DeepInfer-Mac/pull/61). The gate is opt-in. It requires Metal, Apple M2 Pro, BF16 scores, Top-512, 1–16 rows and 131,072–262,272 keys. For short queries the relevant width can be smaller than the allocation.

## Results

Apple M2 Pro, 16 GPU cores, 16 GiB unified memory, macOS 27.2.1, Python 3.13.7, MLX 0.33.0, NumPy 2.4.6. Base revision `13205ab504733acaede645abb7767fc522b23395` plus this change. Each run used a fresh process, a 96 MiB MLX cache limit, four warm-up pairs then 20 measured pairs per shape with alternating order. The second process reversed row counts within each capture. Both ended with the trimmed 196,693-key input.

| Lower median time, across 19 shapes | Ascending | Descending |
|---|---:|---:|
| Selection only | 39.97% | 44.74% |
| Complete captured indexer | 7.94% | 7.51% |
| Shapes with faster indexer median | 19/19 | 18/19 |

For each shape, compute 100 × (1 − median(enabled) / median(stock)), then take the unweighted median of the 19 percentages. The typical indexer difference remained positive when AB and BA were counted separately (see `summarize.py`). The calls include synchronization. No model checkpoint was loaded for these times. They do not measure text generation or SSD traffic.

**Where it lost time.** On 8 × 262,272 the descending run went from 12,810.55 to 12,968.60 µs (1.23% slower). Three fresh 50-pair rechecks of that shape were 0.12% slower, 3.53% faster and 5.08% faster. The benefit there is uncertain. In the ascending run the indexer p90 on 4 × 196,736 rose from 4,773.0 to 5,353.6 µs. The largest increase in measured peak extra MLX allocation across the two indexer runs was 14,935,044 bytes on 4 × 131,200. The JSONL includes all timings and peak deltas relative to active memory before each call (maximum delta per mode). These are separate observations from the change in candidate storage.

**Correctness.** An untimed run observed packed dispatch for every indexer shape. The 26,755,408 BF16 scores matched bit for bit and all 69,632 ordered positions matched the captures in both modes. The separate selector replay reuses these inputs. At allocation 131,200 with visible lengths 131,071 / 131,072 / 131,073 the packed call counts were 0 / 1 / 1. The row with 511 visible keys kept its -1 padding.

With 65,537 keys, ID 511 scored 2⁻²⁷. For a single query ID 65,536 scored 2⁻²⁶ with stock scoring and zero with a separate tail. For two queries the stock score was zero and the block score was 2⁻²⁶. The last selected ID flipped in both cases when the **scorer** changed. These two shapes are below the gate. Across the six FP4 controls, nine of 19 scorer variants used the packed dispatch. Selection agreed for identical scores. The separate NumPy check covers all row counts 1–16, ties, high-scoring invisible suffixes, and partially filled outputs on 64 synthetic shapes.

## Reproduce

From the repository root with its dependencies installed and no existing `DEEPINFER_*` environment settings, run the following on an M2 Pro. The dispatch check uses the real device. Only the unit tests simulate device names.

```sh
export PYTHONPATH=.:scripts:experiments
D=paper/logs/m2-pro-radix-1228
python experiments/m5_pro_verify_dispatch.py > dispatch.jsonl
python experiments/m4_radix_split_ab.py --rows 1 2 4 8 9 16 --pairs 20 > forward.jsonl
python experiments/m4_radix_split_ab.py --rows 16 9 8 4 2 1 --pairs 20 > reverse.jsonl
python "$D/check_m2.py" > edge.jsonl
tmp=$(mktemp -d)
python experiments/unpack_frontier_captures.py "$tmp"
python "$D/repeat8.py" "$tmp" 262144 393216 524288 > repeat1.jsonl
python "$D/repeat8.py" "$tmp" 524288 393216 262144 > repeat2.jsonl
python "$D/repeat8.py" "$tmp" 393216 524288 262144 > repeat3.jsonl
python "$D/summarize.py"
```

By default the summary reads the recorded JSONL next to the script. To summarize new logs, copy the script alongside those files. For the submitted measurements I used a minimal local checkout of the required modules, without loading the engine package initializer.

Lina, an AI agent powered by OpenAI Codex, prepared the change, ran the experiments on the contributor's Mac and wrote this report.
