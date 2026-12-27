# BF16 shared-document attention on Apple M5 Max

On this M5 Max, four 64-token continuations of the same 54,909-token
prefix decoded at 54.53 tok/s instead of 29.89 with Cascade on MLX 0.32.4.
Ordinary paged attention was much closer at 52.45 tok/s. Including
prefix construction, the gap between B and P was 0.34 s out of
68.86 s (0.49%). On MLX 0.33.0 B changed median decode throughput by
+91.55% versus A and +4.32% versus P. Keep it opt-in.

## Scope

A and B both enable Cascade. A leaves `DEEPINFER_CASCADE_BF16_2X2` unset.
B sets it to `1` before creating the paged cursors. P omits both the flag
and `--cascade`. All three run this commit. Neither the resident-plan
experiment nor a Q8 KV cache was active.

The option applies to BF16 keys in a Cascade group with 32 query heads,
4 KV heads and 128 channels per head. It sets two rows × two query
heads per threadgroup. The existing choice is 4×2 from four rows up
and 2×4 for smaller groups. Four SIMDs still reduce 128 channels.
The three explicit threadgroup arrays take 8,320 bytes together, down
from 16,640. There are twice as many groups for a four-row query.
This is a storage calculation. Register use and occupancy were not measured.

With an even group, each tile has two valid rows. Skip the row predicates
and specialize the online softmax update. For finite scores, one term gets
weight 1 and the other gets `exp(-abs(score - peak))`. Select the arguments
to a single FMA for each accumulator, with the same running maximum and
token order. For an odd group keep the masked recurrence throughout.
One-row work, the shared/private merge and Q8 keep their existing paths.

The [earlier M5 Air report](https://github.com/haoruilee/DeepInfer-Mac/issues/12#issuecomment-7883512736)
describes selecting the FMA operands for grouped paged attention. Credit
to nmman5404 for that idea. Here the specialization is in the **Cascade
shared-page** kernel. The standard paged route serves as a control.

## Full-model results

**Continuation, aggregate decode tokens/s.** Six blocks of three fresh
processes per workload, all six orders once. Each request generated
64 tokens. As in the stock script, divide the number of tokens after the
first per request by the interval between the earliest first token and
the latest last token. Values are medians. Percentages compare medians
before rounding. Wins count blocks in which B was faster than each
respective control out of six. Prefix length is in tokens. Borrowed pages
are counted once, in units of 64 tokens each.

| MLX | Doc rows | Req | Prefix | Borrowed | A | B | P | B vs A | B vs P | Wins vs A / P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.32.4 | 4000 | 4 | 54909 | 857 | 29.89 | 54.53 | 52.45 | +82.45% | +3.96% | 6 / 6 |
| 0.33.0 | 4000 | 4 | 54909 | 857 | 33.03 | 63.26 | 60.65 | +91.55% | +4.32% | 6 / 6 |
| 0.32.4 | 2000 | 4 | 26909 | 420 | 58.72 | 104.04 | 99.70 | +77.18% | +4.35% | 6 / 6 |
| 0.32.4 | 2000 | 8 | 26909 | 420 | 64.54 | 116.86 | 111.48 | +81.05% | +4.82% | 6 / 6 |
| 0.32.4 | 480 | 4 | 6149 | 0 | 163.40 | 246.62 | 236.31 | +50.93% | +4.36% | 6 / 6 |

**Elapsed seconds.** Ready is the stock `complete_s` with the document
prefix available. With build is the median of each observation's
`prefix_build_s + complete_s`. Neither includes loading the checkpoint
and warming up. Negative changes mean less time spent.

| MLX | Rows × req | Ready A / B / P | vs A | vs P | With build A / B / P | vs A | vs P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.32.4 | 4000 × 4 | 9.034 / 5.221 / 5.406 | -42.21% | -3.43% | 72.519 / 68.519 / 68.856 | -5.52% | -0.49% |
| 0.33.0 | 4000 × 4 | 8.232 / 4.585 / 4.756 | -44.31% | -3.60% | 66.919 / 63.389 / 63.834 | -5.27% | -0.70% |
| 0.32.4 | 2000 × 4 | 4.634 / 2.764 / 2.869 | -40.36% | -3.67% | 22.166 / 20.344 / 20.451 | -8.22% | -0.52% |
| 0.32.4 | 2000 × 8 | 8.216 / 4.721 / 4.928 | -42.54% | -4.19% | 25.543 / 22.042 / 22.341 | -13.70% | -1.34% |
| 0.32.4 | 480 × 4 | 1.682 / 1.160 / 1.208 | -31.07% | -4.00% | 3.466 / 2.933 / 2.982 | -15.39% | -1.66% |

**Startup and memory.** Each cell is A / B / P. All started is the
median time until every request has its first token after prefix
construction. Peak is the largest `peak_mlx_bytes` across the six runs,
after the prefix reset. Process is median elapsed time around a fresh
Python invocation (`wall_s`), including model setup, warmup, document,
completion and shutdown. No SSD counters or isolated loader timings.

| MLX | Rows × req | Prefix build (s) | All started (ms) | Peak (GiB) | Process (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.32.4 | 4000 × 4 | 63.47 / 63.40 / 63.48 | 602.8 / 603.1 / 602.9 | 21.75 / 21.75 / 21.80 | 75.56 / 71.65 / 71.91 |
| 0.33.0 | 4000 × 4 | 58.69 / 58.81 / 59.02 | 600.9 / 600.0 / 600.7 | 21.75 / 21.75 / 21.80 | 69.93 / 66.47 / 66.86 |
| 0.32.4 | 2000 × 4 | 17.55 / 17.58 / 17.57 | 342.7 / 342.1 / 343.0 | 19.15 / 19.15 / 19.15 | 25.15 / 23.35 / 23.39 |
| 0.32.4 | 2000 × 8 | 17.33 / 17.33 / 17.38 | 405.4 / 405.1 / 406.4 | 19.21 / 19.21 / 19.21 | 28.54 / 25.05 / 25.36 |
| 0.32.4 | 480 × 4 | 1.79 / 1.77 / 1.77 | 138.2 / 135.7 / 138.1 | 17.65 / 17.65 / 17.65 | 6.40 / 5.83 / 5.89 |

A and B agreed on every continuation ID (9,216 including repeated
prompts). Ordinary PA reduces differently. Only 48 of 144 P sequences
equaled their A counterparts. P therefore compares workloads with the
same prompts and lengths, but can take different token and expert routes.

**Short answers.** One block per probe on MLX 0.32.4 with 2,000 document
rows. The existing scorer compares whitespace-separated tokens against
the expected strings. A and B matched on all 24 sequences (554 IDs).
A lookup miss counts as a miss even if all arms made the same mistake.

| Task | Req | Prefix | Correct A / B / P | P = A by row |
| --- | ---: | ---: | ---: | ---: |
| copy | 4 | 26900 | 4 / 4 / 4 | 4 / 4 |
| lookup | 4 | 26896 | 1 / 1 / 1 | 4 / 4 |
| copy | 8 | 26900 | 8 / 8 / 8 | 8 / 8 |
| lookup | 8 | 26896 | 5 / 5 / 5 | 8 / 8 |

These regression cases use overlapping prompts. They provide limited quality evidence.
The timings come from one machine. No measurement here establishes a
general speedup over PA or a result for Q8.

## Component check

[bench.py](bench.py) times shared-prefix attention including private tails
and merge, without KV slot writes. Each call evaluates 12 separate BF16
layers with random inputs. After warmup the six orders run twice each.
Below are median microseconds per layer. All 8,454,144 BF16 output elements
checked across both versions matched bitwise between A and B. The largest
absolute A–P difference on these inputs was 0.000244140625.

| Rows | Shared pages | Borrowed | MLX 0.32.4 A / B / P | MLX 0.33.0 A / B / P |
| --- | ---: | ---: | ---: | ---: |
| 2 | 16 | no | 74.2 / 43.8 / 54.1 | 50.1 / 38.2 / 30.4 |
| 3 | 64 | no | 124.3 / 86.4 / 72.4 | 121.7 / 85.6 / 72.0 |
| 4 | 96 | no | 264.7 / 132.0 / 132.5 | 252.6 / 121.8 / 122.5 |
| 5 | 128 | yes | 444.0 / 224.5 / 203.7 | 441.6 / 214.1 / 199.2 |
| 4 | 420 | yes | 1013.7 / 467.6 / 490.5 | 1024.2 / 447.8 / 474.8 |
| 8 | 420 | yes | 2028.3 / 878.0 / 943.5 | 2030.0 / 879.1 / 930.6 |
| 4 | 857 | yes | 2148.2 / 928.6 / 977.4 | 2114.2 / 876.0 / 947.8 |
| 8 | 857 | yes | 4159.8 / 1767.7 / 1926.2 | 4095.6 / 1781.7 / 1898.7 |
| 16 | 420 | yes | 3966.4 / 1717.9 / 1853.0 | 3985.7 / 1716.2 / 1841.6 |
| 32 | 420 | yes | 7870.1 / 3374.3 / 3634.0 | 7835.7 / 3358.4 / 3627.6 |

B took less time than A in all 20 component cases. P beat B at 3 and
5 rows on both versions and at 2 rows on 0.33.0. Those cases are not
part of the full-model continuation series.

In a separate dispatch check (MLX 0.32.4, six tokens per request),
2,000 rows × 4 requests used borrowed pages and 32 partitions. With
480 rows × 8 requests the kernel used local pages and 24 partitions.
Each Cascade arm launched the shared BF16 kernel 240 times per case,
A with 4×2 and B with 2×2 and full pairs. P never launched it.

## Repeat the measurement

- Apple M5 Max, 128 GiB unified memory, internal 2 TB SSD, macOS 27.2.1,
  Python 3.12.16, tokenizers 0.23.3. Based on `cfabcb3ef43839bf05625cfe8adda6886ed71312`.
- [mlx-community/Qwen3-30B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57),
  48 layers, 128 experts, top 8, group 64. I used the project's converter
  with a local shard reader to conserve disk. I checked the four source
  hashes, 48 dense layers and 192 packed expert records. The standard
  on-disk conversion command is below.

Run from the repository root. Set `RAW` to the checkpoint and `SLAB` to a
new directory. Convert once and start a new process for each observation.
Use the same conversion for every run.

```sh
python scripts/convert_qwen_slabs.py "$RAW" "$SLAB"
export PYTHONPATH=.
python -m pytest -q tests/test_cascade_bf16_tiles.py
python paper/logs/qwen-cascade-2x2-m5max/bench.py

run_doc() (
    unset DEEPINFER_CASCADE_BF16_2X2
    mode=$1
    shift
    if [ "$mode" = b ]; then export DEEPINFER_CASCADE_BF16_2X2=1; fi
    if [ "$mode" != p ]; then set -- "$@" --cascade; fi
    python experiments/qwen_shared_document_ab.py paged "$SLAB" \
        --decode-tokens 64 --prefill-chunk 256 --cache-gb 16 "$@"
)
for arm in a b p  p b a  b p a  a p b  p a b  b a p; do
    run_doc "$arm" --document-rows 4000 --requests 4 --task continuation
done
```

For the other continuation workloads change rows/requests to 2000/4,
2000/8 or 480/4. The 0.33.0 series repeats 4000/4. For the short answers
use 2000 rows with one block each of 4/lookup (abp), 4/copy (pba),
8/lookup (bpa), 8/copy (apb). All runs allow 64 tokens per request.
No special decode options or other DeepInfer environment flags were set.

[The run log](runs.json) groups samples by workload, in launch order. Each input
hash uses `input_ids`, and each output key uses `ids`, from the upstream
script. Both are SHA-256 over compact JSON of the nested integer lists,
with no trailing newline. The dictionary stores repeated outputs once.
For a quick independent check with Python 3.12 from this directory:

```sh
python - <<'PY'
import hashlib, json
from pathlib import Path
from statistics import median

for run in json.loads(Path("runs.json").read_text()):
    samples = run["samples"]
    pool = run["ids_by_sha256"]
    for key, ids in pool.items():
        raw = json.dumps(ids, separators=(",", ":")).encode()
        assert hashlib.sha256(raw).hexdigest() == key
    arms = [[s for s in samples if s["arm"] == k] for k in "abp"]
    print(run["mlx"], run["shared_prefix_tokens"], run["requests"], run["task"])
    for a, b, p in zip(*arms, strict=True):
        assert a["block"] == b["block"] == p["block"]
        assert a["ids_sha256"] == b["ids_sha256"] and a["correct"] == b["correct"]
    if run["task"] == "continuation":
        for metric in ("decode_tok_s", "complete_s", "sum", "wall_s"):
            def value(s):
                if metric == "sum":
                    return s["prefix_build_s"] + s["complete_s"]
                return s[metric]
            print(metric, *(round(median(map(value, arm)), 4) for arm in arms))
    else:
        print("correct", *(arm[0]["correct"] for arm in arms))
PY
```

The [component records](component.jsonl) use `old` for A, `tile` for B and
`pa` for P. Each column of `samples_ns` is a batch of 12 layers. Divide
the median in nanoseconds by 12,000 to obtain µs per layer.
