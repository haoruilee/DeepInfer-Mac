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

## Eight different short questions

Use the current benchmark with each revision's modules on PYTHONPATH:

```sh
PYTHONPATH=. python experiments/qwen_streamed_online.py "$SLAB" --mixed
```

The eight simultaneous prompts cover geography, arithmetic, chemistry,
astronomy, translation, computing, programming and literature. Each asks
for just the answer, capped at eight generated tokens. Scoring ignores
case and surrounding whitespace. All four trials scored 8/8 and stopped
at EOS. This is a short-answer scheduling experiment, not an evaluation
of general reasoning quality or long completions.

[Fresh processes in ABBA order](mixed8.jsonl): A is a735efc, B admits up to
eight compact requests and increases joint prefill to at most 512 tokens
when more than four prompts are being processed. Both changes are measured
together. The same 512 MiB expert budget and ASGI transport apply.

| Mean across two runs | Four slots | Up to eight |
|---|---:|---:|
| All eight complete (s) | 13.90 | 7.43 |
| Mean request completion (s) | 10.75 | 6.65 |
| Earliest completion (s) | 5.03 | 6.12 |
| Requested expert records (GB) | 35.96 | 18.53 |
| Demand wait (s) | 8.73 | 4.25 |

The wider wave completed 1.87x as many answers per second over the burst,
with 48.5% fewer requested bytes. It delayed the earliest completed answer
by 1.09 seconds. Completion times include queueing and are not TTFT.

A [single serial replay](mixed8_serial.json) on cdf607c after ABBA took
26.80 s for the same eight correct answers and requested 72.32 GB. The
new mean rate is 3.61x that single observation. This is a separate
baseline, not a product of speedups from different prompt sets.
