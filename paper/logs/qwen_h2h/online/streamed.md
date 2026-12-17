# Sharing streamed experts across requests on one M4 Air

Qwen3-30B-A3B 4-bit, 24 GiB M4 Air, 512 MiB **expert cache**.
Four simultaneous number-copy requests, with 6/8/10/12-token limits.
Each process first completed a separate two-token warmup. Timings use
the FastAPI app via in-process HTTPX ASGI transport, excluding network
and model startup. The 512 MiB figure excludes dense weights and KV.

Run the new benchmark script with each revision's modules on PYTHONPATH:

```sh
PYTHONPATH=. python experiments/qwen_streamed_online.py "$SLAB"
```

[Results](streamed.jsonl) in order: cdf607c, rolling, rolling, cdf607c.
All four answers and finish reasons agreed across all runs.

| Mean of two runs | Serial | Rolling |
|---|---:|---:|
| All requests complete (s) | 23.14 | 9.26 |
| First request complete (s) | 4.71 | 6.51 |
| ExpertStore requested GB | 57.86 | 21.41 |
| Demand wait (s) | 15.72 | 5.61 |

Aggregate completion rate rose 2.50x on this workload. First-request
completion took longer. The prompts have substantial overlap; this does
not measure independent-topic throughput or time to first token. Store
bytes count requested expert records rather than physical SSD traffic.
The first four admissions have no matching history, so this comparison
measures joint execution rather than the affinity policy in isolation.

A separate trial assigning remaining anchor slots by historical reuse
took 9.34 s and requested 21.44 GB. We kept the existing placement policy.
