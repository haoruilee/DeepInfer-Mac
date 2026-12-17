# Replaying real Qwen3-30B-A3B on the M4 Air

Three warm prompts per fresh process, 128 greedy tokens each, same
checkpoint and input IDs. Each pair repeats the same prompts. Compare
complete output sequences **between repeats of the same variant**.
Reproducibility does not measure correctness. The old engine diverged
even on identical inputs, so its first run is not a unique target.

Run from the project root with the [30B slab](../README.md):

```bash
python experiments/qwen_head_to_head.py slab-resident "$SLAB" run.json --cache-gb 16 --decode-tokens 128
```

Discard the two-token warmup. TTFT averages six first-token times.
Decode rate divides 762 tokens by summed time after the first token.
Total seconds include prefill and decode for all six requests. Runs
were sequential: old, new (QKV packing only, exploratory), stable1,
stable2, old2, direct1, direct2, final1, final2. These timings are
diagnostic; small rate differences may reflect machine load.

| Variant | Identical repeats | Mean TTFT ms | Decode tok/s | Total s |
|---|---:|---:|---:|---:|
| old / old2, f7890a0 | 0/3 | 213 | 46.55 | 17.65 |
| stable: packed QKV, inverse sort then reduce | 3/3 | 213 | 46.36 | 17.71 |
| direct: no packing, direct gather through 256 pairs | 3/3 | 290 | 47.09 | 17.92 |
| final: direct through 64 pairs, unique writes then reduce | 3/3 | 219 | 46.08 | 17.85 |

The final resident path restores each expert output to its own
(token, route) position before summing. This avoids concurrent adds to
the same output element without sorting a second time. Small prefills
now use the same direct route as small decode waves. The 256-pair
cutoff cost 77 ms per prompt versus the baseline. QKV packing did
not show a clear speed advantage in the repeated trials. Neither
change is enabled in the final path. The measured benefit here is
repeatability; total time increased 1.1%. Long inputs using streamed
prefill and cross-batch parity are outside this result.
