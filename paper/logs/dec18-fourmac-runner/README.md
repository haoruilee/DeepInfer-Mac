# Four-Mac launcher commissioning, December 18

The [reusable campaign](../../../experiments/four_mac/README.md) was exercised
on the development M4 Air (24 GiB) with the committed runtime
[`2c5516b`](https://github.com/haoruilee/DeepInfer-Mac/tree/2c5516b4761938d94d3d669b42cb85dff6378c2d).
The four physical workers will run the complete matrix when the cluster
is assembled. This record covers one worker and the short smoke profile.

The actual Qwen3-30B-A3B checkpoint used a 0.5 GiB expert cache and
activation lookahead 0 → 8 → 8 → 0. Each arm generated 12 greedy IDs.
All eight output sequences matched their respective prompt controls.
The rates exclude each row's first token.

| Prompt | Lookahead 0 (tok/s) | Lookahead 8 (tok/s) | Ratio |
|---|---:|---:|---:|
| Explanation | 2.66 | 3.65 | 1.37× |
| Story | 2.99 | 4.02 | 1.35× |

The released coherent 16-query Layer-2 capture (196,736 compressed
keys, 512 selections per query) gave identical selected IDs in all
three modes. Median times were 15.58 ms tiled, 15.68 ms default,
and 20.46 ms with the early 65,536-key threshold. This supports keeping
the current default admission setting for that capture.

Raw records:
[Qwen continuation](ssd-ordinary-smoke.jsonl),
[DoSA capture](dosa-capture-smoke.jsonl), and
[resources and paired report](commissioning.json).
The development Mac began with existing swap usage of 12,863.50M
(`vm.swapusage` units); both commands recorded zero additional swapouts.

Repeating the controller command with the same results directory
retained both completed attempts and rebuilt the report. The
[CI regression tests](../../../tests/test_four_mac_suite.py) cover the
matrix, saved evidence and worker exit, and the
[Qwen tests](../../../tests/test_qwen_online.py) exercise tiny local MLX
wave/weight-major token alignment, paged growth, and HTTP token capture.
