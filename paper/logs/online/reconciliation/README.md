# Output format and token budget

DeepSeek-V4.1-Flash, greedy direct answers, exact decimal match. Each condition
uses IDs 400–495, four warm replicas and 16 clients. The last run (original
prompt, cap 8) followed a restart of one replica and intervening workloads.
This is a diagnostic, not a randomized latency comparison.

| Instruction | Token cap | Correct | Ended by length |
| --- | ---: | ---: | ---: |
| Original | 8 | 54/96 | 40 |
| Original | 24 | 49/96 | 0 |
| Explicit final integer, no equation | 8 | 94/96 | 0 |

More tokens eliminated truncation but did not improve exact answers. The
explicit instruction changed the prompt, not the model or scoring rule.
The fourth condition (explicit, 24) was interrupted during teardown and is
excluded. Reproduce with the commands in the paper README.

With the explicit prompt and cap 8, three replicas processed IDs 600–671
at 12, 18 and 24 clients, scoring 70, 68 and 71 of the same 72 cases.
On one M4, IDs 400–407 scored 8/8 at both one and four clients, taking
425.05 and 116.33 seconds respectively. These HTTP timings exclude startup;
they are not directly comparable with the Qwen3 model-loader timings.
