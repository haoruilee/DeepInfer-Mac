# Four-Mac experiment results

Source: `2daf7b96a075649d996aa6981e87d054e950ddfb` · Profile: `overnight`

| Case | Status | Completed nodes |
|---|---|---|
| link-m4a-m3 | ok | 2/2 |
| link-m4a-m4-local | ok | 2/2 |
| link-m4a-m4b | ok | 2/2 |
| link-m3-m4-local | ok | 2/2 |
| link-m3-m4b | ok | 2/2 |
| link-m4-local-m4b | ok | 2/2 |
| direct-m4a-m4b | ok | 2/2 |
| paged-continuous | partial | 1/2 |
| ssd-ordinary-abba | ok | 4/4 |
| ssd-ordinary-heldout | ok | 4/4 |
| ssd-neural | ok | 4/4 |
| ssd-larger-cache | ok | 4/4 |
| ssd-read-geometry | ok | 4/4 |
| qwen-strong-1 | ok | 1/1 |
| qwen-strong-2 | ok | 2/2 |
| qwen-strong-4 | ok | 4/4 |
| qwen-weak-1 | ok | 1/1 |
| qwen-weak-2 | ok | 2/2 |
| qwen-weak-4 | ok | 4/4 |
| qwen-schedule-wave | ok | 4/4 |
| qwen-schedule-flexgen | ok | 4/4 |
| qwen-affinity-off | ok | 4/4 |
| qwen-affinity-on | ok | 4/4 |
| qwen-stages-equal | ok | 4/4 |
| qwen-stages-balanced | ok | 4/4 |
| qwen-return-ring | ok | 4/4 |
| qwen-return-direct | ok | 4/4 |
| deepseek-fixed-wave | ok | 4/4 |
| deepseek-fixed-cohort | ok | 4/4 |
| deepseek-activations-0 | ok | 4/4 |
| deepseek-activations-1 | ok | 4/4 |
| deepseek-refill-wave | ok | 4/4 |
| deepseek-refill-cohort | ok | 4/4 |
| deepseek-mesh-replicated | ok | 4/4 |
| deepseek-mesh-striped | ok | 4/4 |
| deepseek-mesh-packed | ok | 4/4 |
| dosa-real-index | ok | 4/4 |
| native-1-mlx-lm | ok | 1/1 |
| native-1-resident | ok | 1/1 |
| http-1-llamacpp | ok | 1/1 |
| http-1-deepinfer | ok | 1/1 |
| native-4-mlx-lm | ok | 1/1 |
| native-4-resident | ok | 1/1 |
| http-4-llamacpp | ok | 1/1 |
| http-4-deepinfer | ok | 1/1 |
| native-8-mlx-lm | ok | 1/1 |
| native-8-resident | ok | 1/1 |
| http-8-llamacpp | ok | 1/1 |
| http-8-deepinfer | ok | 1/1 |
| native-16-mlx-lm | ok | 1/1 |
| native-16-resident | ok | 1/1 |
| http-16-llamacpp | ok | 1/1 |
| http-16-deepinfer | ok | 1/1 |
| native-32-mlx-lm | ok | 1/1 |
| native-32-resident | ok | 1/1 |
| http-32-llamacpp | ok | 1/1 |
| http-32-deepinfer | ok | 1/1 |
| qwen14-four-mac | ok | 4/4 |
| million-wave | ok | 4/4 |
| million-cohort | ok | 4/4 |

## SSD generation

| Node / prompt | Study | Before | After | Speedup | Same IDs |
|---|---|---:|---:|---:|---|
| m4a / explain | ssd-ordinary-abba | 2.90 | 3.97 | 1.37× | True |
| m4a / story | ssd-ordinary-abba | 3.17 | 4.36 | 1.37× | True |
| m3 / explain | ssd-ordinary-abba | 2.91 | 3.93 | 1.35× | True |
| m3 / story | ssd-ordinary-abba | 3.16 | 4.40 | 1.39× | True |
| m4-local / explain | ssd-ordinary-abba | 2.73 | 3.65 | 1.34× | True |
| m4-local / story | ssd-ordinary-abba | 3.00 | 4.03 | 1.35× | True |
| m4b / explain | ssd-ordinary-abba | 2.82 | 3.43 | 1.22× | True |
| m4b / story | ssd-ordinary-abba | 2.90 | 4.00 | 1.38× | True |
| m4a / code | ssd-ordinary-heldout | 2.91 | 4.06 | 1.40× | True |
| m4a / zh | ssd-ordinary-heldout | 2.88 | 3.18 | 1.11× | True |
| m4a / science | ssd-ordinary-heldout | 2.41 | 2.86 | 1.18× | True |
| m4a / history | ssd-ordinary-heldout | 2.47 | 4.01 | 1.63× | True |
| m3 / code | ssd-ordinary-heldout | 2.92 | 4.06 | 1.39× | True |
| m3 / zh | ssd-ordinary-heldout | 3.01 | 4.09 | 1.36× | True |
| m3 / science | ssd-ordinary-heldout | 3.03 | 4.15 | 1.37× | True |
| m3 / history | ssd-ordinary-heldout | 3.05 | 4.18 | 1.37× | True |
| m4-local / code | ssd-ordinary-heldout | 2.79 | 3.76 | 1.35× | True |
| m4-local / zh | ssd-ordinary-heldout | 2.86 | 3.83 | 1.34× | True |
| m4-local / science | ssd-ordinary-heldout | 2.89 | 3.86 | 1.34× | True |
| m4-local / history | ssd-ordinary-heldout | 2.92 | 3.90 | 1.34× | True |
| m4b / code | ssd-ordinary-heldout | 2.91 | 4.02 | 1.38× | True |
| m4b / zh | ssd-ordinary-heldout | 2.62 | 4.02 | 1.53× | True |
| m4b / science | ssd-ordinary-heldout | 2.98 | 4.10 | 1.38× | True |
| m4b / history | ssd-ordinary-heldout | 3.05 | 4.15 | 1.36× | True |
| m4a / explain | ssd-neural | 3.75 | 4.66 | 1.24× | True |
| m4a / code | ssd-neural | 3.54 | 3.91 | 1.10× | True |
| m4a / zh | ssd-neural | 3.96 | 4.08 | 1.03× | True |
| m4a / story | ssd-neural | 4.18 | 3.40 | 0.81× | True |
| m3 / explain | ssd-neural | 3.88 | 4.76 | 1.22× | True |
| m3 / code | ssd-neural | 4.06 | 4.57 | 1.13× | True |
| m3 / zh | ssd-neural | 4.14 | 4.18 | 1.01× | True |
| m3 / story | ssd-neural | 4.42 | 4.32 | 0.98× | True |
| m4-local / explain | ssd-neural | 3.66 | 4.45 | 1.22× | True |
| m4-local / code | ssd-neural | 3.79 | 4.29 | 1.13× | True |
| m4-local / zh | ssd-neural | 3.83 | 3.88 | 1.01× | True |
| m4-local / story | ssd-neural | 4.01 | 3.89 | 0.97× | True |
| m4b / explain | ssd-neural | 3.89 | 3.75 | 0.96× | True |
| m4b / code | ssd-neural | 4.04 | 4.40 | 1.09× | True |
| m4b / zh | ssd-neural | 4.03 | 3.83 | 0.95× | True |
| m4b / story | ssd-neural | 4.33 | 4.18 | 0.96× | True |

Geometric mean over 24 available ordinary pairs: 1.355×.

| Node / prompt | Draft tok/s (peak GiB) | Larger direct tok/s (peak GiB) | Same IDs |
|---|---:|---:|---|
| m4a / explain | 4.66 (1.80) | 4.08 (1.82) | True |
| m4a / code | 3.91 (1.82) | 4.07 (1.82) | True |
| m4a / zh | 4.08 (1.81) | 3.63 (1.82) | True |
| m4a / story | 3.40 (1.81) | 4.73 (1.82) | True |
| m3 / explain | 4.76 (1.80) | 4.49 (1.82) | True |
| m3 / code | 4.57 (1.82) | 4.72 (1.82) | True |
| m3 / zh | 4.18 (1.81) | 5.06 (1.82) | True |
| m3 / story | 4.32 (1.81) | 5.40 (1.82) | True |
| m4-local / explain | 4.45 (1.80) | 4.05 (1.82) | True |
| m4-local / code | 4.29 (1.82) | 4.28 (1.82) | True |
| m4-local / zh | 3.88 (1.81) | 4.57 (1.82) | True |
| m4-local / story | 3.89 (1.81) | 4.86 (1.82) | True |
| m4b / explain | 3.75 (1.80) | 4.26 (1.82) | True |
| m4b / code | 4.40 (1.82) | 4.39 (1.82) | True |
| m4b / zh | 3.83 (1.81) | 4.72 (1.82) | True |
| m4b / story | 4.18 (1.81) | 5.03 (1.82) | True |

## Pipeline, KV and peer comparisons

| Study | Control → arm | Speed ratio | Token evidence |
|---|---|---:|---|
| qwen-strong | 1-mac → 2-mac | 1.13× | False |
| qwen-strong | 1-mac → 4-mac | 1.40× | False |
| qwen-weak | 1-mac → 2-mac | 2.20× | — |
| qwen-weak | 1-mac → 4-mac | 4.48× | — |
| qwen-schedule | wave → flexgen | 0.33× | False |
| qwen-affinity | off → on | 0.98× | False |
| qwen-stages | equal → balanced | 1.04× | False |
| qwen-return | ring → direct | 0.97× | True |
| deepseek-cohort | wave → cohort | 1.12× | True |
| deepseek-wire | bf16 → packed | 1.07× | True |
| deepseek-live | wave → cohort | 1.28× | True |
| deepseek-kv | replicated → striped | 0.95× | True |
| deepseek-kv | replicated → packed | 0.96× | True |
| native-1 | mlx-lm → resident | 1.08× | 0.890625 |
| http-1 | llama.cpp → deepinfer | 1.32× | True |
| native-4 | mlx-lm → resident | 1.15× | 0.68359375 |
| http-4 | llama.cpp → deepinfer | 1.24× | True |
| native-8 | mlx-lm → resident | 1.03× | 0.48828125 |
| http-8 | llama.cpp → deepinfer | 1.27× | True |
| native-16 | mlx-lm → resident | 0.96× | 0.47216796875 |
| http-16 | llama.cpp → deepinfer | 1.43× | True |
| native-32 | mlx-lm → resident | 0.99× | 0.510009765625 |
| http-32 | llama.cpp → deepinfer | 1.43× | True |
| million | wave → cohort | 0.84× | False |

## Paged attention

| Node / context | Arm | Decode tok/s | Warm seconds | Peak MLX GiB | Expansions | Same IDs |
|---|---|---:|---:|---:|---:|---|
| m4a / 6149 | short-1-contiguous | 24.53 | 21.07 | 21.34 | 0 | True |
| m4a / 6149 | short-2-paged | 44.50 | 12.12 | 17.65 | 1 | False |
| m4a / 6149 | short-3-paged | 44.42 | 12.10 | 17.65 | 1 | False |
| m4a / 6149 | short-4-contiguous | 24.42 | 21.13 | 21.34 | 0 | True |

## Physical links

| Pair / rank | 4 KiB exchange (ms) | 8 MiB each-way MB/s |
|---|---:|---:|
| link-m4a-m3 / m4a | 0.090 | 3731.8 |
| link-m4a-m3 / m3 | 0.091 | 3726.6 |
| link-m4a-m4-local / m4a | 0.117 | 2135.8 |
| link-m4a-m4-local / m4-local | 0.121 | 2151.8 |
| link-m4a-m4b / m4a | 0.166 | 1948.0 |
| link-m4a-m4b / m4b | 0.164 | 1951.0 |
| link-m3-m4-local / m3 | 0.102 | 2179.0 |
| link-m3-m4-local / m4-local | 0.105 | 2188.9 |
| link-m3-m4b / m3 | 0.275 | 1724.5 |
| link-m3-m4b / m4b | 0.270 | 1871.8 |
| link-m4-local-m4b / m4-local | 0.068 | 2186.9 |
| link-m4-local-m4b / m4b | 0.068 | 2191.2 |
| direct-m4a-m4b / m4a | 0.155 | 1997.8 |
| direct-m4a-m4b / m4b | 0.153 | 2029.3 |

## Expert-read geometry

| Node | Threads:split:coalesce | GB/s | Expert bytes |
|---|---|---:|---:|
| m4a | 8:1:0 | 2.31 | 23,664,918,528 |
| m4a | 8:1:1 | 2.99 | 23,664,918,528 |
| m4a | 8:2:0 | 3.18 | 23,664,918,528 |
| m4a | 16:1:0 | 2.99 | 23,664,918,528 |
| m4a | 8:1:0 | 2.99 | 23,664,918,528 |
| m3 | 8:1:0 | 3.21 | 23,664,918,528 |
| m3 | 8:1:1 | 3.20 | 23,664,918,528 |
| m3 | 8:2:0 | 3.24 | 23,664,918,528 |
| m3 | 16:1:0 | 3.21 | 23,664,918,528 |
| m3 | 8:1:0 | 3.21 | 23,664,918,528 |
| m4-local | 8:1:0 | 3.02 | 23,664,918,528 |
| m4-local | 8:1:1 | 3.02 | 23,664,918,528 |
| m4-local | 8:2:0 | 2.83 | 23,664,918,528 |
| m4-local | 16:1:0 | 3.02 | 23,664,918,528 |
| m4-local | 8:1:0 | 2.59 | 23,664,918,528 |
| m4b | 8:1:0 | 3.12 | 23,664,918,528 |
| m4b | 8:1:1 | 3.07 | 23,664,918,528 |
| m4b | 8:2:0 | 3.14 | 23,664,918,528 |
| m4b | 16:1:0 | 2.55 | 23,664,918,528 |
| m4b | 8:1:0 | 2.46 | 23,664,918,528 |

## Certified DoSA indexer (real captured inputs)

| Node / capture | Arm | Time (ms) | Exact dense IDs | Exact captured IDs |
|---|---|---:|---|---|
| m4a / m3-layer2-32768.npz | tiled | 15.615 | True | True |
| m4a / m3-layer2-32768.npz | default | 15.653 | True | True |
| m4a / m3-layer2-32768.npz | early | 15.637 | True | True |
| m4a / m4-layer2-262144.npz | tiled | 187.371 | True | True |
| m4a / m4-layer2-262144.npz | default | 185.925 | True | True |
| m4a / m4-layer2-262144.npz | early | 185.648 | True | True |
| m4a / m4-layer2-393216.npz | tiled | 280.114 | True | True |
| m4a / m4-layer2-393216.npz | default | 275.559 | True | True |
| m4a / m4-layer2-393216.npz | early | 279.040 | True | True |
| m4a / m4-layer2-393216-coherent16.npz | tiled | 15.810 | True | True |
| m4a / m4-layer2-393216-coherent16.npz | default | 15.636 | True | True |
| m4a / m4-layer2-393216-coherent16.npz | early | 21.237 | True | True |
| m4a / m4-layer2-524288.npz | tiled | 372.655 | True | True |
| m4a / m4-layer2-524288.npz | default | 375.669 | True | True |
| m4a / m4-layer2-524288.npz | early | 374.557 | True | True |
| m3 / m3-layer2-32768.npz | tiled | 15.705 | True | True |
| m3 / m3-layer2-32768.npz | default | 15.676 | True | True |
| m3 / m3-layer2-32768.npz | early | 15.788 | True | True |
| m3 / m4-layer2-262144.npz | tiled | 121.538 | True | True |
| m3 / m4-layer2-262144.npz | default | 122.248 | True | True |
| m3 / m4-layer2-262144.npz | early | 122.920 | True | True |
| m3 / m4-layer2-393216.npz | tiled | 184.396 | True | True |
| m3 / m4-layer2-393216.npz | default | 184.180 | True | True |
| m3 / m4-layer2-393216.npz | early | 184.813 | True | True |
| m3 / m4-layer2-393216-coherent16.npz | tiled | 15.125 | True | True |
| m3 / m4-layer2-393216-coherent16.npz | default | 15.345 | True | True |
| m3 / m4-layer2-393216-coherent16.npz | early | 20.816 | True | True |
| m3 / m4-layer2-524288.npz | tiled | 245.626 | True | True |
| m3 / m4-layer2-524288.npz | default | 246.633 | True | True |
| m3 / m4-layer2-524288.npz | early | 245.964 | True | True |
| m4-local / m3-layer2-32768.npz | tiled | 14.824 | True | True |
| m4-local / m3-layer2-32768.npz | default | 14.578 | True | True |
| m4-local / m3-layer2-32768.npz | early | 15.159 | True | True |
| m4-local / m4-layer2-262144.npz | tiled | 116.179 | True | True |
| m4-local / m4-layer2-262144.npz | default | 116.337 | True | True |
| m4-local / m4-layer2-262144.npz | early | 116.807 | True | True |
| m4-local / m4-layer2-393216.npz | tiled | 175.950 | True | True |
| m4-local / m4-layer2-393216.npz | default | 175.833 | True | True |
| m4-local / m4-layer2-393216.npz | early | 176.296 | True | True |
| m4-local / m4-layer2-393216-coherent16.npz | tiled | 13.782 | True | True |
| m4-local / m4-layer2-393216-coherent16.npz | default | 13.911 | True | True |
| m4-local / m4-layer2-393216-coherent16.npz | early | 18.896 | True | True |
| m4-local / m4-layer2-524288.npz | tiled | 241.710 | True | True |
| m4-local / m4-layer2-524288.npz | default | 246.985 | True | True |
| m4-local / m4-layer2-524288.npz | early | 251.449 | True | True |
| m4b / m3-layer2-32768.npz | tiled | 14.389 | True | True |
| m4b / m3-layer2-32768.npz | default | 14.411 | True | True |
| m4b / m3-layer2-32768.npz | early | 14.413 | True | True |
| m4b / m4-layer2-262144.npz | tiled | 112.769 | True | True |
| m4b / m4-layer2-262144.npz | default | 112.750 | True | True |
| m4b / m4-layer2-262144.npz | early | 113.445 | True | True |
| m4b / m4-layer2-393216.npz | tiled | 170.614 | True | True |
| m4b / m4-layer2-393216.npz | default | 170.582 | True | True |
| m4b / m4-layer2-393216.npz | early | 171.114 | True | True |
| m4b / m4-layer2-393216-coherent16.npz | tiled | 13.580 | True | True |
| m4b / m4-layer2-393216-coherent16.npz | default | 13.996 | True | True |
| m4b / m4-layer2-393216-coherent16.npz | early | 20.960 | True | True |
| m4b / m4-layer2-524288.npz | tiled | 227.783 | True | True |
| m4b / m4-layer2-524288.npz | default | 228.360 | True | True |
| m4b / m4-layer2-524288.npz | early | 228.501 | True | True |

Detailed timings, swap, RSS, wire bytes, allocation growth, rank outputs and incomplete-job reasons are in `summary.json` and the attempt directories.
