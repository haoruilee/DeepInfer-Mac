# Circulating cohorts for mixed-length requests

Three physical 24 GiB MacBook Airs (M3, M4, M4) on the same Wi-Fi network
loaded the real 748.5B DeepSeek-V4.1-Flash checkpoint. All runs used a
3 GiB expert slab per node, 32 distinct prompts of 23–39 tokens, and
sharded prompt prefill. Eight waves of 16 rows generated ten steps each.
Each distinct greedy prompt occupied four rows. The primary comparison
keeps prompt order unchanged.

| Schedule | Decode tok/s | Second half tok/s | Expert payload across stages per logical wave-step | Matched IDs |
|---|---:|---:|---:|---:|
| Wave, 13/13/14 layers | 5.95 | 5.76 | 17.14 GB | reference |
| Two-wave cohort, 13/13/14 | 7.34 | 7.18 | 14.76 GB | 1,280/1,280 |
| Cohort + affinity, 13/13/14 | 7.78 | 7.48 | 13.90 GB | 1,180/1,280 |
| Two-wave cohort, 14/14/12 | 8.64 | 8.47 | 14.68 GB | 1,280/1,280 |

Cohorts improve throughput by 24% at fixed layer cuts. Moving two layers
off the slow final rank raises the total gain to 45%, with unchanged IDs.
Affinity groups prompts by their end-of-prefill expert overlap. It changes
which requests share a weight sweep and can change tokens. It is optional.

Use the [prompt set](deepseek-cohort-mixed-prompts.jsonl) and the
[raw stage logs and token IDs](deepseek-ragged-cohort.jsonl). On each rank:

```sh
PROMPT_FILE=paper/logs/night18/deepseek-cohort-mixed-prompts.jsonl \
PIPE_SHARDED_PREFILL=1 PIPE_DISTINCT_WAVES=1 PIPE_TEMP=0 CACHE_GB=3 \
PROMPTS=4 PIPE_SCHEDULE=cohort PIPE_COHORT=2 \
python scripts/batch_pipe.py RANK HOST0,HOST1,HOST2 0-13,14-27,28-39 16 8 10
```

Each wave keeps its own positions. For the fixed-stage continuous-slot
benchmark, a returning cohort also propagates each wave's replacement
slots before applying its new KV rows. A three-process regression makes
two replacements in different cohorts and compares all outputs against
independent sequences. The table above uses fixed output lengths.

The subsequent [four-physical-Mac live replacement comparison](README.md#four-physical-macs-with-live-slot-replacements)
uses 24 actual replacements; late throughput improves from 8.95 to 10.74 tok/s
with identical 1,280 output IDs.
