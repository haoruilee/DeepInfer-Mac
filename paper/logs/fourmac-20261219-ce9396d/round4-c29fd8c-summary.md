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
| paged-continuous | partial | 1/2 |
| ssd-ordinary-abba | pending | 0/4 |
| ssd-ordinary-heldout | pending | 0/4 |
| ssd-neural | pending | 0/4 |
| ssd-larger-cache | pending | 0/4 |
| ssd-read-geometry | ok | 4/4 |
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
| million-wave | pending | 0/4 |
| million-cohort | pending | 0/4 |

## SSD generation

| Node / prompt | Study | Before | After | Speedup | Same IDs |
|---|---|---:|---:|---:|---|

## Pipeline, KV and peer comparisons

| Study | Control → arm | Speed ratio | Token evidence |
|---|---|---:|---|

## Paged attention

| Node / context | Arm | Decode tok/s | Warm seconds | Peak MLX GiB | Expansions | Same IDs |
|---|---|---:|---:|---:|---:|---|
| m4a / 6149 | short-1-contiguous | 32.18 | 16.13 | 20.06 | 0 | True |
| m4a / 6149 | short-2-paged | 44.21 | 12.13 | 17.65 | 1 | False |
| m4a / 6149 | short-3-paged | 43.94 | 12.22 | 17.65 | 1 | False |
| m4a / 6149 | short-4-contiguous | 30.76 | 16.83 | 20.06 | 0 | True |

## Physical links

| Pair / rank | 4 KiB exchange (ms) | 8 MiB each-way MB/s |
|---|---:|---:|

## Expert-read geometry

| Node | Threads:split:coalesce | GB/s | Expert bytes |
|---|---|---:|---:|
| m4a | 8:1:0 | 2.95 | 23,664,918,528 |
| m4a | 8:1:1 | 1.99 | 23,664,918,528 |
| m4a | 8:2:0 | 3.10 | 23,664,918,528 |
| m4a | 16:1:0 | 2.97 | 23,664,918,528 |
| m4a | 8:1:0 | 2.43 | 23,664,918,528 |
| m3 | 8:1:0 | 3.17 | 23,664,918,528 |
| m3 | 8:1:1 | 3.16 | 23,664,918,528 |
| m3 | 8:2:0 | 3.12 | 23,664,918,528 |
| m3 | 16:1:0 | 3.07 | 23,664,918,528 |
| m3 | 8:1:0 | 3.13 | 23,664,918,528 |
| m4-local | 8:1:0 | 2.98 | 23,664,918,528 |
| m4-local | 8:1:1 | 2.98 | 23,664,918,528 |
| m4-local | 8:2:0 | 3.03 | 23,664,918,528 |
| m4-local | 16:1:0 | 2.98 | 23,664,918,528 |
| m4-local | 8:1:0 | 2.98 | 23,664,918,528 |
| m4b | 8:1:0 | 3.12 | 23,664,918,528 |
| m4b | 8:1:1 | 3.12 | 23,664,918,528 |
| m4b | 8:2:0 | 3.09 | 23,664,918,528 |
| m4b | 16:1:0 | 2.84 | 23,664,918,528 |
| m4b | 8:1:0 | 3.12 | 23,664,918,528 |

## Certified DoSA indexer (real captured inputs)

| Node / capture | Arm | Time (ms) | Exact dense IDs | Exact captured IDs |
|---|---|---:|---|---|

Detailed timings, swap, RSS, wire bytes, allocation growth, rank outputs and incomplete-job reasons are in `summary.json` and the attempt directories.
