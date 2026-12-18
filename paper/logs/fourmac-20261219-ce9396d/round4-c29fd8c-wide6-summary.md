# Four-Mac experiment results

Source: `c29fd8c1d436f011a3ab15a7dda978b5c3dd089f` · Profile: `overnight`

| Case | Status | Completed nodes |
|---|---|---|
| link-m4a-m3 | pending | 0/2 |
| link-m4a-m4-local | pending | 0/2 |
| link-m4a-m4b | pending | 0/2 |
| link-m3-m4-local | pending | 0/2 |
| link-m3-m4b | pending | 0/2 |
| link-m4-local-m4b | pending | 0/2 |
| direct-m4a-m4b | pending | 0/2 |
| paged-continuous | pending | 0/2 |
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
| deepseek-fixed-wave | pending | 0/4 |
| deepseek-fixed-cohort | pending | 0/4 |
| deepseek-activations-0 | pending | 0/4 |
| deepseek-activations-1 | pending | 0/4 |
| deepseek-refill-wave | pending | 0/4 |
| deepseek-refill-cohort | pending | 0/4 |
| deepseek-mesh-replicated | pending | 0/4 |
| deepseek-mesh-striped | pending | 0/4 |
| deepseek-mesh-packed | pending | 0/4 |
| dosa-real-index | pending | 0/4 |
| native-1-mlx-lm | pending | 0/1 |
| native-1-resident | pending | 0/1 |
| http-1-llamacpp | pending | 0/1 |
| http-1-deepinfer | pending | 0/1 |
| native-4-mlx-lm | pending | 0/1 |
| native-4-resident | pending | 0/1 |
| http-4-llamacpp | pending | 0/1 |
| http-4-deepinfer | pending | 0/1 |
| native-8-mlx-lm | pending | 0/1 |
| native-8-resident | pending | 0/1 |
| http-8-llamacpp | pending | 0/1 |
| http-8-deepinfer | pending | 0/1 |
| native-16-mlx-lm | pending | 0/1 |
| native-16-resident | pending | 0/1 |
| http-16-llamacpp | pending | 0/1 |
| http-16-deepinfer | pending | 0/1 |
| native-32-mlx-lm | pending | 0/1 |
| native-32-resident | pending | 0/1 |
| http-32-llamacpp | pending | 0/1 |
| http-32-deepinfer | pending | 0/1 |
| qwen14-four-mac | pending | 0/4 |
| million-wave | ok | 4/4 |
| million-cohort | ok | 4/4 |

## SSD generation

| Node / prompt | Study | Before | After | Speedup | Same IDs |
|---|---|---:|---:|---:|---|

## Pipeline, KV and peer comparisons

| Study | Control → arm | Speed ratio | Token evidence |
|---|---|---:|---|
| million | wave → cohort | 0.80× | False |

## Paged attention

| Node / context | Arm | Decode tok/s | Warm seconds | Peak MLX GiB | Expansions | Same IDs |
|---|---|---:|---:|---:|---:|---|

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
