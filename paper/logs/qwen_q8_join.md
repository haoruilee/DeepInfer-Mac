# Q8 prefill on M2 Pro

On a synthetic history of 54,909 tokens in fourteen slabs with a 256-token append, keeping the native causal mask fixed gives a peak increment of **217.000 MiB with concatenation and 110.250 MiB with direct writes**. The warm single-layer medians were 98.799 and 93.392 ms. Direct writes won 25 of the 36 matched rounds. The median of the paired differences was −2.704 ms. With an explicit mask, direct writes won 17 of 36. The gain in peak memory was more consistent than the timing change.

This is an opt-in experiment on one Apple M2 Pro with 16 GiB, macOS 26.7.3, Python 3.12.13 and MLX 0.32.4. The implementation was applied to `4f817939`. The measurements cover one attention layer, with 32 query heads, four KV heads, dimension 128 and BF16 outputs. They do not measure model throughput, prompt ingestion or time to first token.

## Isolate the mask

| Arm | K and V assembly | Causal mask |
|---|---|---|
| A | Unpack slabs separately and concatenate | Explicit Boolean array |
| B | Unpack slabs separately and concatenate | MLX causal |
| C | Direct writes including the tail | Explicit Boolean array |
| D | Direct writes including the tail | MLX causal |

The [benchmark](../../experiments/qwen_q8_join_ab.py) uses a common timing wrapper. It first checks both production paths against one another, then each arm against the production default. A and D are the production combinations. B and C isolate the two changes. Every input has a multi-token append. The Boolean mask uses the history length as the offset.

Each seed uses a fresh process and fresh synthetic inputs. The history is appended to a `PagedQ8PrefixKV` cache in chunks of at most 4,096 tokens. The slab-size option regroups the packed pages outside timing. Within each shape the same seeds drive each partition. The two warm-up passes precede 12 four-arm rounds. Each arm occurs equally often in each position. Every ordered pair of different arms occurs equally often as consecutive calls within rounds. Timing includes the call and `mx.eval`. Pauses for the shared desktop GPU and bit checks are outside timing. The peak is the largest increment of the MLX allocator above live bytes immediately before a measured call.

## First use and warm calls

Before running either production attention path, the driver constructs and evaluates the reference K/V tensors, then measures direct K/V assembly alone. The first-use clock starts before requesting the slab-count specialization and stops after evaluating both returned arrays. The raw `factory_ns` covers getting the kernel object. The separate `first_eval_ns` covers the first dispatch through synchronization. Compilation can be lazy. First use includes any compilation on this path, allocation, dispatch and work. The driver checks for an in-process factory cache miss. OS and driver caches are left intact. These clocks cannot isolate compiler CPU time.

Each row reports the median of three first-use samples and of 36 subsequent K/V assemblies. Both first and warm K/V outputs are checked bit-for-bit. The A–D columns are separate medians of 36 warm attention calls **per arm**, including the corresponding assembly. Each peak column follows the same A–D order. The final column counts how often D was faster than B in a matched round.

History + chunk | Slabs | First join ms | Hot join ms | A / B / C / D ms | Peak MiB | D < B
---|---:|---:|---:|---|---|---:
128 + 16 | 1 | 1.127 | 1.089 | 1.886 / 1.713 / 2.023 / 1.634 | 0.675 / 0.672 / 0.440 / 0.438 | 22/36
4096 + 256 | 1 | 1.938 | 1.208 | 9.956 / 9.804 / 10.147 / 9.305 | 19.595 / 18.500 / 12.095 / 11.000 | 23/36
4096 + 256 | 2 | 1.577 | 1.280 | 10.349 / 9.397 / 9.944 / 8.902 | 19.595 / 18.500 / 12.095 / 11.000 | 20/36
4096 + 256 | 4 | 1.285 | 1.247 | 10.368 / 9.443 / 10.248 / 9.129 | 19.595 / 18.500 / 12.095 / 11.000 | 24/36
4096 + 256 | 8 | 1.389 | 1.301 | 10.216 / 9.488 / 9.731 / 9.110 | 19.595 / 18.500 / 12.095 / 11.000 | 23/36
4096 + 256 | 16 | 1.461 | 1.479 | 10.554 / 10.077 / 10.766 / 9.371 | 19.595 / 18.500 / 12.095 / 11.000 | 29/36
6140 + 256 | 2 | 1.519 | 1.617 | 13.976 / 12.145 / 13.706 / 11.760 | 28.095 / 26.500 / 16.595 / 15.000 | 29/36
26909 + 256 | 7 | 5.028 | 2.967 | 48.082 / 47.209 / 46.932 / 46.224 | 114.376 / 107.625 / 62.314 / 55.563 | 30/36
54909 + 256 | 1 | 43.706 | 4.140 | 111.282 / 97.441 / 110.161 / 95.034 | 230.688 / 217.000 / 123.938 / 110.250 | 21/36
54909 + 256 | 2 | 11.718 | 4.018 | 110.466 / 98.075 / 109.770 / 93.304 | 230.688 / 217.000 / 123.938 / 110.250 | 26/36
54909 + 256 | 4 | 12.065 | 3.925 | 112.233 / 96.296 / 110.342 / 94.280 | 230.688 / 217.000 / 123.939 / 110.250 | 25/36
54909 + 256 | 8 | 11.823 | 4.317 | 111.995 / 96.189 / 111.969 / 98.523 | 230.688 / 217.000 / 123.939 / 110.250 | 23/36
54909 + 256 | 14 | 50.009 | 4.330 | 112.003 / 98.799 / 111.089 / 93.392 | 230.688 / 217.000 / 123.939 / 110.250 | 25/36
54909 + 256 | 16 | 15.119 | 4.752 | 114.050 / 97.126 / 109.808 / 93.930 | 230.688 / 217.000 / 123.939 / 110.250 | 21/36

Across the six 54,909 + 256 layouts, D used less peak memory in every B/D pair and was faster in 141 of 216. At eight slabs, D won 23 pairs but had the higher unpaired median. In the fourteen-slab layout the three first uses were 108.053, 36.238 and 50.009 ms (rounded), compared with a 4.330 ms hot median. Across the six layouts the first-use median ranged from 11.718 to 50.009 ms. It did not grow monotonically with slab count. The 4096 + 256 sweep changes the number of input buffers at a much smaller allocation size.

All 2016 timed attention outputs agreed with the default path at the BF16 bit level. K and V agreed with the separately unpacked tensors in 42 first uses and 504 hot assemblies.

The first pass included the short 128 + 16 case, all five 4,096 + 256 layouts and the three longer inputs with 4,096-token slabs. The high first-use time for 54,909 + 256 prompted the second pass with five more slab counts at that length. The two passes were taken separately. First-use samples are few, and allocator and driver state can affect them. Keep these measurements separate from the [earlier two-arm data](qwen_q8_join_m2pro.jsonl).

## Reproduce

Read the [raw records](qwen_q8_join_factorial_m2pro.jsonl) without MLX from the repo root.

```sh
python3 -B -S experiments/qwen_q8_join_report.py paper/logs/qwen_q8_join_factorial_m2pro.jsonl
```

To repeat a single long case with a new process, run

```sh
PYTHONPATH=. python experiments/qwen_q8_join_ab.py --factorial --lengths 54909 --chunk 256 --slab-tokens 4096 --reps 12 --seed 753
```

The following driver reproduces the recorded case order. Close other GPU work for timings. The commands leave the production dispatch setting unchanged.

```sh
export PYTHONPATH=.
python - <<'PY' > q8-new.jsonl
import subprocess
import sys

fixed = [(4096, 256, s) for s in (4096, 2048, 1024, 512, 256)]
long = [(n, 256, 4096) for n in (6140, 26909, 54909)]
counts = [1, 2, 4, 8, 16]
for followup in (False, True):
    for i, seed in enumerate((753, 754, 755)):
        cases = fixed[i*2:] + fixed[:i*2] + long[i:] + long[:i] + [(128, 16, 4096)]
        if followup:
            cases = [(54909, 256, ((858 + m - 1) // m) * 64)
                     for m in counts[i*2:] + counts[:i*2]]
        for n, q, s in cases:
            subprocess.run([sys.executable, "experiments/qwen_q8_join_ab.py",
                            "--factorial", "--lengths", str(n), "--chunk", str(q),
                            "--slab-tokens", str(s), "--reps", "12", "--seed", str(seed)],
                           check=True)
PY
python3 -B -S experiments/qwen_q8_join_report.py q8-new.jsonl
```
