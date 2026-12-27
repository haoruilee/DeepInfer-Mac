# Qwen3-30B-A3B Q4 resident decode on M5 Max

At 16 rows the vector plan cut median warm replay from 3.389 to 3.173 s on MLX
0.33.0 and from 4.622 to 4.309 s on 0.32.4. All ten adjacent comparisons at that
width favored it for steady decode. This is an **opt-in** experiment on one
machine. The 32-row result on 0.33.0 split 3–3. At 8 rows both arms run the same
path, giving a rough check on timing variation.

## Change and limits

A is this revision with `DEEPINFER_QWEN_VECTOR_PLAN` unset. B sets it to `1`
before tracing. Each leader reads its four plan entries as one `uint4`. The
unrolled loops check each slot against the existing padding value before use.
The plan producer, route order, quantization, floating-point expressions and
reduction order are unchanged. The gated path also uses 128 threads per group
where the grid allows it. The numbers measure the combination.

The planned gate/up projections use this from 9 to 32 rows. Down uses it for
the eight-column tile through 16 rows. An earlier pilot that also switched
wide down to an eight-column tile lost about 6% at 32 rows. That trial changed
several things together, so it cannot isolate the cause. Wide down retains
the original four-column path. Pilot and tuning runs are outside both series.

## Two runs of the same protocol

Each row shows medians by arm. Change is the ratio of median aggregate decode
rates minus one. Compute each rate as `rows * (128 - 1) / (seconds - first_all_s)`.
A win means the B rate exceeds A in an adjacent AB or BA pair. First is elapsed
time through the first token for every row. Replay includes prefill and first
tokens. It excludes model load, tokenization, warmup and the separate answer
check. Peak is MLX memory during replay after resetting its high-water mark.
All paired peak differences were below 1 MiB. Load benefits from OS caching.

### MLX 0.33.0 · 84 processes · [records](confirm.json)

| Rows | Decode A / B (tok/s) | Change | B wins | Load A / B (s) | First A / B (ms) | Replay A / B (s) | Peak A / B (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 484.35 / 482.12 | -0.46% | 2/6 | 0.58 / 0.59 | 66.4 / 66.1 | 2.164 / 2.173 | 16538.8 / 16538.8 |
| 9 | 512.82 / 534.53 | +4.23% | 6/6 | 0.58 / 0.59 | 71.3 / 71.3 | 2.300 / 2.210 | 16562.5 / 16562.4 |
| 12 | 573.78 / 605.05 | +5.45% | 6/6 | 0.58 / 0.58 | 87.1 / 87.4 | 2.743 / 2.606 | 16591.4 / 16591.4 |
| 16 | 619.13 / 662.70 | +7.04% | 6/6 | 0.62 / 0.59 | 106.9 / 106.9 | 3.389 / 3.173 | 16661.5 / 16661.5 |
| 17 | 623.58 / 645.35 | +3.49% | 6/6 | 0.58 / 0.57 | 112.5 / 112.4 | 3.575 / 3.458 | 16679.3 / 16679.2 |
| 24 | 672.62 / 706.26 | +5.00% | 6/6 | 0.58 / 0.58 | 145.7 / 146.1 | 4.678 / 4.461 | 16802.3 / 16802.3 |
| 32 | 730.59 / 748.35 | +2.43% | 3/6 | 0.58 / 0.58 | 184.2 / 184.5 | 5.748 / 5.616 | 16942.6 / 16942.7 |

### MLX 0.32.4 (`uv.lock`) · 56 processes · [records](locked.json)

| Rows | Decode A / B (tok/s) | Change | B wins | Load A / B (s) | First A / B (ms) | Replay A / B (s) | Peak A / B (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 398.30 / 394.56 | -0.94% | 3/4 | 0.59 / 0.60 | 91.9 / 91.9 | 2.643 / 2.668 | 16525.8 / 16526.0 |
| 9 | 399.73 / 423.48 | +5.94% | 4/4 | 0.58 / 0.58 | 99.8 / 99.8 | 2.960 / 2.799 | 16539.5 / 16539.5 |
| 12 | 420.14 / 442.34 | +5.28% | 3/4 | 0.59 / 0.58 | 125.2 / 125.5 | 3.754 / 3.572 | 16591.1 / 16591.1 |
| 16 | 455.35 / 489.66 | +7.53% | 4/4 | 0.59 / 0.58 | 159.1 / 158.5 | 4.622 / 4.309 | 16661.5 / 16661.5 |
| 17 | 454.88 / 480.78 | +5.69% | 3/4 | 0.58 / 0.59 | 167.9 / 168.5 | 4.917 / 4.658 | 16678.8 / 16678.8 |
| 24 | 495.17 / 523.35 | +5.69% | 4/4 | 0.59 / 0.57 | 232.0 / 230.8 | 6.389 / 6.057 | 16803.4 / 16803.4 |
| 32 | 554.83 / 580.42 | +4.61% | 4/4 | 0.61 / 0.60 | 318.6 / 310.0 | 7.637 / 7.311 | 16943.9 / 16943.9 |

Both series include every scheduled sample in execution order. There were
three blocks per width in the first series and two in the second. Each block
ran ABBA or BAAB, rotating widths between blocks. Power, temperature and
other activity were uncontrolled. Compare within each series only. These
samples do not establish a version difference or a speedup on other devices.

## Workload and output checks

- Apple M5 Max, 128 GiB unified memory, internal 2 TB SSD, macOS 27.2.1,
  Python 3.12.16, tokenizers 0.23.3. Based on `cfabcb3ef43839bf05625cfe8adda6886ed71312`.
- [mlx-community/Qwen3-30B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57),
  48 layers, 128 experts, top 8, group 64. I used the project's converter
  with a local shard reader to conserve disk. I checked the four source
  hashes, 48 dense layers and 192 packed expert records. The standard
  on-disk conversion command is below.
- Unmodified `experiments/qwen_resident_batch_ab.py`, resident model,
  `cache_gb=16`, `cold_start=False`, 128 MiB MLX cache limit. Prompt set
  `TOPICS[:rows]`, two warmup steps on the same prompts, then 128 greedy
  tokens per row. Default prefill budgets at 8, 9–16 and 17–32 rows were
  256, 512 and 1024 respectively.
- Within each series, all input IDs, continuation IDs and answer strings
  matched at each width. That covers 90,624 and 60,416 paired continuation
  positions respectively, including repeats. The separate eight-step
  `MIXED[:rows]` check scored 8/8, 9/9, 11/12 and 15/16 at every larger
  width in both arms. It has just 16 questions. This checks for drift on
  these inputs and says little about general answer quality.

## Repeat

From the repository root, set `RAW` to the checkpoint directory and `SLAB`
to a new output directory. Use the same interpreter and slab in both arms.
For the full schedule, take `rows` and `variant` from `samples` in file order.
Start a new Python process for every sample, as in this one-block example.

```sh
python scripts/convert_qwen_slabs.py "$RAW" "$SLAB"
export PYTHONPATH=.
for arm in A B B A; do
    unset DEEPINFER_QWEN_VECTOR_PLAN
    if [ "$arm" = B ]; then export DEEPINFER_QWEN_VECTOR_PLAN=1; fi
    python experiments/qwen_resident_batch_ab.py resident "$SLAB" --rows 16 --tokens 128
done
unset DEEPINFER_QWEN_VECTOR_PLAN
```

Each file stores the common fields once per width after exact comparison
across processes. Each sample retains all four varying fields and a SHA-256
of the canonical JSON object emitted by the benchmark (re-serialized as
below). To reconstruct the objects, check the hashes and recompute rates,
run this in the directory containing the two files using Python 3.10+.

```python
import hashlib
import json
from pathlib import Path
from statistics import median

for name in ("confirm", "locked"):
    doc = json.loads(Path(name + ".json").read_text())
    samples = doc["samples"]
    fields = ("load_s", "first_all_s", "seconds", "peak_mlx_bytes")
    print(name, len(samples), "runs")
    for s in samples:
        record = doc["common"][str(s["rows"])] | {k: s[k] for k in fields}
        data = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        assert hashlib.sha256(data.encode()).hexdigest() == s["sha256"]
        s["rate"] = s["rows"] * (record["tokens"] - 1) / (s["seconds"] - s["first_all_s"])
    for width, common in doc["common"].items():
        group = [s for s in samples if str(s["rows"]) == width]
        assert len(group) == (12 if name == "confirm" else 8)
        for i in range(0, len(group), 4):
            block = group[i:i+4]
            assert "".join(row["variant"] for row in block) in ("ABBA", "BAAB")
        pairs = [sorted(group[i:i+2], key=lambda s: s["variant"]) for i in range(0, len(group), 2)]
        first, second = zip(*pairs)
        a, b = [median(s["rate"] for s in rows) for rows in (first, second)]
        wins = sum(q["rate"] > p["rate"] for p, q in pairs)
        print(width, round(a, 2), round(b, 2), round(100*(b/a-1), 2), wins, "/", len(pairs))
```

OpenAI Codex performed the implementation, measurements and write-up with
the account holder's authorization.
