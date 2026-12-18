# Historical single-device benchmarks

The [current README](../README.md#current-measured-results) emphasizes matched real-model serving, physical-Mac scaling and the long-context results. This page preserves the earlier single-stream operating points and recorded chat demonstration that informed the engine design.

[返回中文版 README](../README_zh.md) · 此页保留最初的单机实测、SSD 时间线及配对性能阶梯，与新版四机结果分开记录。

## Early single-stream measurements

Historical DeepSeek single-stream measurements on one MacBook Air M4,
24 GB, internal SSD, macOS 26. For the latest matched Qwen and distributed
results, see [current measured results](../README.md#current-measured-results).

| | |
| :--- | :--- |
| Decode, historical runs | **1.23 tok/s** at a requested 5.5 GiB cache (actually 7.091 GiB reserved); 1.35 tok/s at requested 6.5 GiB (actually 8.061 GiB) |
| Batch generation | **29.5 tok/s** end to end for 1,024 samples × 32 tokens of one prompt; see [batch generation](../README.md#batch-generation) |
| Idle-window speculation, historical runs | 11–27% faster in the old interleaving; configurations used different token segments and inherited cache state, under the original advancing-token protocol |
| Time to first token: 14-token prompt / 1K / 16K | 10 s / ~49 s / ~9 min |
| Follow-up chat turns | prefill only the new tokens |
| SSD expert reads | 2.7 GB/s with one read in flight, ~3.0 GB/s with several; per token at 5.5 GB: 1.2 GB needed + 0.8 GB read ahead |
| Resident memory | 7.6 GiB dense weights + the expert cache (auto-sized) |

<p align="center"><img src="assets/speed.svg" alt="Decode speed against expert cache size, with and without idle-window speculation" width="100%"></p>

The historical runs suggest SSD contention matters, but their advancing token stream prevents a controlled schedule comparison. The revised benchmark restores identical prompt state, cache warmup and continuation for each configuration. In a short real-model check at 2.493 GiB reserved, all outputs matched; overlap alone was faster than speculation. This short replay checks output agreement at the measured cache capacity.
Reproduce with `python scripts/spec_sweep.py`, `python scripts/spec_ablation.py` and `python -m deepinfer_mac bench`; raw logs are in [paper/logs](../paper/logs).

<p align="center"><img src="assets/progress.svg" alt="Decode speed across the optimizations: milestones and matched ladder" width="100%"></p>

How each optimization adds up. On the right, every configuration replays the same tokens from the same cache state, adding one technique at a time: decode goes from 0.77 to 1.11 tok/s on the M4 Air (+45%) and from 1.05 to 1.42 tok/s on a dedicated M3 Air (+35%) with cycle replacement on top. On the left are the numbers reported at each milestone; machine, cache accounting and token stream differ between them, making the left panel a historical record under different conditions. Decode is bounded by SSD reads (about 2 GB per token at about 3 GB/s), which is why the gains are steady rather than explosive. Figure data: [make_progress.py](../paper/figures/make_progress.py).

## Idle-window trace

<p align="center"><img src="assets/timeline.svg" alt="Historical GPU and SSD trace with and without idle-window read-ahead" width="100%"></p>

Four layers from the original tracing experiment show demand reads, speculative reads and GPU work. The [current architecture](architecture.md) describes demand-first leases, shared expert slabs and multi-wave cohorts.

## Single-device chat transcript

Real output of `python -m deepinfer_mac chat` on the MacBook Air M4 (24 GB), greedy decoding:

<p align="center"><img src="assets/chat.svg" alt="Real chat output on a MacBook Air M4" width="100%"></p>

<details>
<summary>Recorded text</summary>

```text
you> 用一句话介绍一下杭州。
ds>  杭州是中国浙江省的省会，以西湖美景、深厚的历史文化底蕴和蓬勃发展的数字经济而闻名。
     [decode 1.23 tok/s]
you> What is 17 * 23? Answer with the number only.
ds>  391
you> Write a haiku about the sea.
ds>  Waves crash on the shore,
     Salt and endless blue expanse,
     Moon pulls the tide home.
you> /img carrots.jpeg What is in this image? One sentence.
ds>  A small pile of four fresh orange carrots with green stems rests on a white background.
```

</details>

Regenerate the historical and current README figures from the saved inputs with `python scripts/make_figures.py`.
