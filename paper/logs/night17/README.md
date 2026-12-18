# Four Mac overnight trial, Dec 16–17

Historical Dec 16–17 snapshot. The subsequent [eight-hour Dec 17–18 study](../night18/) contains physical live-refill tests, same-Mac competitor runs, long-prefix evidence and raw trial history.

The schedule below lists planned trials, with JSON files for completed runs.

## Qwen3-30B-A3B on the 24 GiB M4 Air

Use the [same checkpoints and protocol](../qwen_h2h/README.md). Run
`experiments/qwen_head_to_head.py` with `slab-resident` (16 GiB budget)
and `mlx-lm`, in resident / MLX-LM / MLX-LM / resident order.
No prefix reuse. Default: two warmup tokens then three eight-token
prompts. Prefix `orders_`: add `--orders` for eight scored requests;
`long_`: add `--decode-tokens 128` instead. Decode rate is the sum of
post-warmup output lengths minus one per request divided by the sum
of total time minus first-token time. Compare load + first token and
full request time separately. Other Macs serve DeepSeek via tunnels
on the same host. Swap pressure can dominate: an initial uncapped
16 GiB slab attempt was stopped after 90+ seconds without an output.
The paired comparison remains incomplete.

## DeepSeek-V4.1-Flash replicas

Four-row, 4 GiB expert cache per remote replica. Each of nodes 0, 1
and 3 scored 8/8 on the **same** digit reconciliation IDs 400–407,
in 91.83, 92.42 and 88.38 seconds respectively. These are repeated independent load tests on the same questions. The three-node gateway trial
uses IDs 800–847 with 12 clients.

The four-node sweep uses `experiments/serve_load.py` through the gateway
with 96 requests per file. Stages 0–3 target 4/8/8/4 rows per replica,
alternating 16 and 32 clients. Stages 0–1 start at ID 1000; 2–3 at
1200. File names encode stage, rows, task, token cap and clients.
Compare correct answers/hour with p95 latency, empty responses and
expert bytes. The two digit budgets test truncation sensitivity.
