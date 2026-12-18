# Four-Mac experiment results

Source: `ce9396d40c255e183955b3c62677697e2796b228` · Profile: `overnight`

| Case | Status | Completed nodes |
|---|---|---|
| link-m4a-m3 | pending | 0/2 |
| link-m4a-m4-local | pending | 0/2 |
| link-m4a-m4b | pending | 0/2 |
| link-m3-m4-local | pending | 0/2 |
| link-m3-m4b | pending | 0/2 |
| link-m4-local-m4b | pending | 0/2 |
| direct-m4a-m4b | pending | 0/2 |
| paged-continuous | partial | 1/2 |
| ssd-ordinary-abba | pending | 0/4 |
| ssd-ordinary-heldout | pending | 0/4 |
| ssd-neural | pending | 0/4 |
| ssd-larger-cache | pending | 0/4 |
| ssd-read-geometry | pending | 0/4 |
| qwen-strong-1 | pending | 0/1 |
| qwen-strong-2 | pending | 0/2 |
| qwen-strong-4 | pending | 0/4 |
| qwen-weak-1 | pending | 0/1 |
| qwen-weak-2 | pending | 0/2 |
| qwen-weak-4 | pending | 0/4 |
| qwen-schedule-wave | pending | 0/4 |
| qwen-schedule-flexgen | pending | 0/4 |
| qwen-affinity-off | pending | 0/4 |
| qwen-affinity-on | pending | 0/4 |
| qwen-stages-equal | pending | 0/4 |
| qwen-stages-balanced | pending | 0/4 |
| qwen-return-ring | pending | 0/4 |
| qwen-return-direct | pending | 0/4 |
| deepseek-fixed-wave | ok | 4/4 |
| deepseek-fixed-cohort | ok | 4/4 |
| deepseek-activations-0 | ok | 4/4 |
| deepseek-activations-1 | ok | 4/4 |
| deepseek-refill-wave | ok | 4/4 |
| deepseek-refill-cohort | ok | 4/4 |
| deepseek-mesh-replicated | pending | 0/4 |
| deepseek-mesh-striped | pending | 0/4 |
| deepseek-mesh-packed | pending | 0/4 |
| dosa-real-index | pending | 0/4 |
| native-1-mlx-lm | ok | 1/1 |
| native-1-resident | ok | 1/1 |
| http-1-llamacpp | pending | 0/1 |
| http-1-deepinfer | pending | 0/1 |
| native-4-mlx-lm | ok | 1/1 |
| native-4-resident | ok | 1/1 |
| http-4-llamacpp | pending | 0/1 |
| http-4-deepinfer | pending | 0/1 |
| native-8-mlx-lm | ok | 1/1 |
| native-8-resident | ok | 1/1 |
| http-8-llamacpp | pending | 0/1 |
| http-8-deepinfer | pending | 0/1 |
| native-16-mlx-lm | ok | 1/1 |
| native-16-resident | ok | 1/1 |
| http-16-llamacpp | pending | 0/1 |
| http-16-deepinfer | pending | 0/1 |
| native-32-mlx-lm | ok | 1/1 |
| native-32-resident | ok | 1/1 |
| http-32-llamacpp | pending | 0/1 |
| http-32-deepinfer | pending | 0/1 |
| qwen14-four-mac | pending | 0/4 |
| million-wave | pending | 0/4 |
| million-cohort | pending | 0/4 |

## SSD generation

| Node / prompt | Study | Before | After | Speedup | Same IDs |
|---|---|---:|---:|---:|---|

## Pipeline, KV and peer comparisons

| Study | Control → arm | Speed ratio | Token evidence |
|---|---|---:|---|
| deepseek-cohort | wave → cohort | 1.34× | True |
| deepseek-wire | bf16 → packed | 0.98× | True |
| deepseek-live | wave → cohort | 1.35× | True |
| native-1 | mlx-lm → resident | 1.08× | 0.890625 |
| native-4 | mlx-lm → resident | 1.11× | 0.68359375 |
| native-8 | mlx-lm → resident | 1.04× | 0.48828125 |
| native-16 | mlx-lm → resident | 1.05× | 0.60595703125 |
| native-32 | mlx-lm → resident | 1.11× | 0.557373046875 |

## Paged attention

| Node / context | Arm | Decode tok/s | Warm seconds | Peak MLX GiB | Expansions | Same IDs |
|---|---|---:|---:|---:|---:|---|
| m4a / 6149 | short-1-contiguous | 21.96 | 23.49 | 21.34 | 0 | True |
| m4a / 6149 | short-2-paged | 44.35 | 12.13 | 17.65 | 1 | False |
| m4a / 6149 | short-3-paged | 42.28 | 12.69 | 17.65 | 1 | False |
| m4a / 6149 | short-4-contiguous | 19.75 | 26.05 | 21.34 | 0 | True |

## Physical links

| Pair / rank | 4 KiB exchange (ms) | 8 MiB each-way MB/s |
|---|---:|---:|

## Expert-read geometry

| Node | Threads:split:coalesce | GB/s | Expert bytes |
|---|---|---:|---:|

## Certified DoSA indexer (real captured inputs)

| Node / capture | Arm | Time (ms) | Exact dense IDs | Exact captured IDs |
|---|---|---:|---|---|

Detailed timings, swap, RSS, wire bytes, allocation growth, rank outputs and incomplete-job reasons are in `summary.json` and the attempt directories.
