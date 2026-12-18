# Output format and token budget

DeepSeek-V4.1-Flash, greedy direct answers, exact decimal match. Each condition
uses IDs 400–495, four warm replicas and 16 clients. The last run (original
prompt, cap 8) followed a restart of one replica and intervening workloads.
This diagnostic tests output formatting and token budget.

| Instruction | Token cap | Correct | Ended by length |
| --- | ---: | ---: | ---: |
| Original | 8 | 54/96 | 40 |
| Original | 24 | 49/96 | 0 |
| Explicit final integer, no equation | 8 | 94/96 | 0 |

Increasing the token budget eliminated truncation while exact-answer accuracy remained low. The explicit instruction changes only the prompt; model and scoring remain fixed.
The fourth condition (explicit, 24) was interrupted during teardown and is
excluded. Reproduce with the commands in the paper README.

With the explicit prompt and cap 8, three replicas processed IDs 600–671
at 12, 18 and 24 clients, scoring 70, 68 and 71 of the same 72 cases.
On one M4, IDs 400–407 scored 8/8 at both one and four clients, taking
425.05 and 116.33 seconds respectively. These HTTP timings cover requests after startup. Qwen3 model-loader timing is a separate measure.
