# Checkpoints — 20261218-185745-1c470e4e (`2daf7b9`)

## 2026-12-18 18:58:19 +0800 | `2daf7b9` | 0/60 | prepare-only inventory
- `m3` (m3.local, Apple M3, 24 GiB): boot=`925D152D`, mlx=0.32.4, mlx-lm=0.32.2, free=18.7 GiB, swap=`total = 2048.00M  used = 702.00M  free = 1346.00M  (encrypted)`, models=['qwen', 'draft', 'qwen14', 'deepseek']
- `m4-local` (m4-local.local, Apple M4, 24 GiB): boot=`F7351810`, mlx=0.32.4, mlx-lm=0.32.2, free=108.6 GiB, swap=`total = 11264.00M  used = 9530.06M  free = 1733.94M  (encrypted)`, models=['qwen', 'draft', 'qwen_raw', 'qwen14', 'deepseek']
- `m4a` (m4a.local, Apple M4, 24 GiB): boot=`E7DD2537`, mlx=0.32.4, mlx-lm=0.32.2, free=19.0 GiB, swap=`total = 2048.00M  used = 504.38M  free = 1543.62M  (encrypted)`, models=['qwen', 'draft', 'qwen14', 'deepseek']
- `m4b` (m4b.local, Apple M4, 24 GiB): boot=`B7FCDDC7`, mlx=0.32.4, mlx-lm=0.32.2, free=12.3 GiB, swap=`total = 2048.00M  used = 475.69M  free = 1572.31M  (encrypted)`, models=['qwen', 'draft', 'qwen_raw', 'qwen14', 'deepseek', 'llama_server', 'llama_gguf']
- 瓶颈判断与下一步：60/60 实验全部就绪（0 blocked），启动 P0 阶段 `links -> paged -> ssd`。


## 2026-12-18 19:59:16 +0800 | `2daf7b9` | 8/60 ok, 5/60 partial | `paged-continuous` (`long-1-contiguous`) on `m4b`
- 已完成：`links` 7/7（全链路 1.87–3.73 GB/s，4 KiB 往返 0.068–0.275 ms），`ssd-ordinary-abba` 4/4；`m4a`、`m3`、`m4-local` 已完成全部 5/5 `ssd` 用例（20 组普通续写 0→8 预读几何平均 **1.343×**，Token ID 100% 一致），`m4a` 完成 6K `paged-continuous`（24.48→44.46 tok/s，1.82×，峰值显存 21.34→17.65 GiB）。
- 当前活跃：`m4b` 正在执行 `paged-continuous` attempt-002 的 `long-1-contiguous`（26,909 prefix tokens × 4 requests，已运行 ~28.5 min）：`gpu_alloc_gib=31.71 GiB`、`wired_gib=17.65 GiB`、`swap_used=12.34 GiB`、`swapouts=75.8M`（增量 ~18.8M 页）、`temp_c=24.7°C`（Nominal，板载功耗 14.8 W）。
- 瓶颈判断与下一步：24 GiB 物理内存下，26.9K 四并发 `contiguous` BF16 KV 复制 4 份前缀并保留 `session.kv`/扩容副本（总分配 31.71–34.51 GiB），导致每步 decode 持续触发 SSD swap 抖动（>1800 s 超时边界），而同机 `paged` 借用共享前缀页峰值仅 19.15 GiB、28.57 s 零 swap 完成（>60× 实际墙钟优势）。待 `m4b` 跑完本批次 `ssd` 剩余 4 项后，回传 GGUF 并立即推进 P0 单路竞品（`native-1-*` / `http-1-*`）及 `deepseek-pipe` / `dosa`。

## 2026-12-18 20:58:55 +0800 | `2daf7b9` | 26/60 ok, 1/60 partial | M3 `spec_ablation.py` (`3.0 GiB` -> `4.5 GiB` policy A/B)
- 已完成：`links` 7/7、`ssd` 5/5（四机 24 对普通续写几何平均 **1.355×**）、`native-1-*` / `http-1-*` 4/4（单路 MLX-LM→resident **1.08×**，单路 HTTP llama.cpp→DeepInfer **1.32×**）、`deepseek-pipe` 9/9（cohort **1.12×**，live refill cohort **1.28×**，packed 激活 **1.07×** 且通信字节 -28.1%，8K KV Mesh `packed` 跨机 KV 传输压缩 **3.55×**）、`dosa` 1/1（四机 60 组捕获全部精确匹配）。
- 当前活跃：`m3` 独立执行 `scripts/spec_ablation.py` 3.0 GiB 专家缓存命中率 A/B（已完成 4/9 prompt-round 对，RSS ~9.06 GiB，`swap_used=702.00M` 零增量），随后自动接续 4.5 GiB 档，预计约 10–12 分钟内完成并拉回 `$RUN/policy/`。
- 瓶颈判断与下一步：DeepSeek 四机流水线在雷电网络下瓶颈已完全聚焦于 `m4a` 首级（`0-11` 共 12 层，`stage_s=1.214s, idle_s=0.0s`，末级 `m4b` 7 层仅 `0.866s`）；26.9K 四并发 `contiguous` 瓶颈为 `RollingKVState._resize` 整图惰性扩容与 4 份前缀副本。P0 专家命中率补测完成后，立即推进 P1（`qwen-pipe`、`peers`、`generality`）与 `endurance`，随后针对上述两处瓶颈提交代码/切分优化并在新 run 做完整配对复测。

## 2026-12-18 21:59:10 +0800 | `2daf7b9` | 57/60 ok, 1/60 partial | `million-wave` (step 19/100, 4 active ranks)
- 已完成：`57/60` 主矩阵用例 + `m3` 3.0/4.5 GiB 专家缓存命中率专项复测全部通过（P0 + P1 全部收官）。
- 当前活跃：`million-wave`（4 波 × 2,560 行 × 100 步 = 1,024,000 Token）进行至 step **19/100**（已生成 ~194,560 Token）；四波单轮周期约 `90.3 s`（全流水实际持续吞吐 **~113.4 tok/s**，高于历史 103.6 tok/s）。
- 四机实时遥测（零新增 swapout，热状态全部 `Fair`）：
  - `m4a` (rank 0, M4, L0-8): `stage=16.7-17.9s, idle=0.8-8.4s, experts=32.0-36.5 GB, SSD wait=1.5-2.9s, peak=18.3 GB, GPU=95%, swap=709M`
  - `m3` (rank 1, M3, L9-17): `stage=20.9-23.5s, idle=0.0s, experts=23.1-28.4 GB, SSD wait=0.8-1.0s, peak=18.3 GB, GPU=98%, swap=694M`
  - `m4-local` (rank 2, M4, L18-28): `stage=15.6-17.2s, idle=3.8-7.8s, experts=36.9-43.3 GB, SSD wait=2.9-5.1s, peak=19.6 GB, GPU=96%, swap=7981M`
  - `m4b` (rank 3, M4, L29-39): `stage=17.4-18.8s, idle=0.5-7.0s, experts=42.7-47.9 GB, SSD wait=3.5-5.8s, peak=19.6 GB, GPU=96%, swap=677M`
- 瓶颈判断与预计完成时间：与窄批（16 行/波，SSD I/O 主导、`m4a` 12 层瓶颈）形成鲜明对比，2,560 行宽批下专家读取已被高度摊销重叠（`m3` 的 SSD wait 仅占 0.8–1.0s / 23.0s = 4%），转为 **96% 纯 GPU 算力受限**，`m3`（M3 GPU，9 层 `stage≈22.6s, idle=0.0s`）成为全流水节拍器，三台 M4（9–11 层 `stage≈16.5-18.7s`）每波等待 `m3` 约 4–8 s（若将 `m3` 减至 7 层可再提速 ~20%）。按当前 ~113.4 tok/s 节拍，`million-wave` 预计 ~00:00 完成，`million-cohort` 预计 ~01:55 完成。

## 2026-12-18 22:59:13 +0800 | `2daf7b9` | 57/60 ok, 1/60 partial | `million-wave` (step 55/100, 563,200/1,024,000 tokens)
- 过去 1 小时增量：由 step 18.5 推进至 step 54.5（净增 **36.0 步 = 368,640 Token**，小时平均持续吞吐 **102.4 tok/s**；当前瞬时四波周期 `101.7 s` ≈ **100.7 tok/s**）。
- 四机实时遥测（`m4a`/`m3`/`m4b` 连续 1 小时 `swapouts` 零增长，全机无重度热降频，`m4b` `Nominal`、其余 `Fair`）：
  - `m4a` (rank 0, L0-8): `stage=17.5-18.7s, idle=3.4-10.1s, experts=40.2-43.9 GB, SSD wait=5.2-6.0s, peak=18.3 GB, GPU=93%, swap=709M`
  - `m3` (rank 1, L9-17): `stage=23.9-26.6s, idle=0.0s, experts=31.3-36.2 GB, SSD wait=1.1-1.3s, peak=18.6 GB, GPU=98%, swap=694M`
  - `m4-local` (rank 2, L18-28): `stage=18.5-20.9s, idle=4.5-6.8s, experts=46.8-53.0 GB, SSD wait=7.0-9.5s, peak=20.4 GB, GPU=92%, swap=10336M`
  - `m4b` (rank 3, L29-39): `stage=20.8-22.5s, idle=1.3-5.7s, experts=53.2-59.0 GB, SSD wait=8.5-10.8s, peak=20.6 GB, GPU=94%, swap=605M`
- 瓶颈判断与下一步：随 `PIPE_TEMP=1` 采样续写发散，单波专家激活覆盖面上升（`m4b` 每波专家读取由早段 40.6 GB 升至 59.0 GB，SSD wait 由 2.5s 升至 10.8s；四机单逻辑 wave-step 总专家读取达 ~184 GB），同时 `m3` 仍以 `idle=0.0s`（25.4s/波）主导流水周期。下一对照项 `million-cohort` 将直接检验双波合并扫掠在后半程高路由熵下对专家读取与 SSD wait 的削减收益。预计 `million-wave` 于 ~00:15 完成（总耗时 ~9,750s，远低于 16,200s 限时），`million-cohort` 于 ~02:05 完成。

## 2026-12-18 23:59:07 +0800 | `2daf7b9` | 57/60 ok, 1/60 partial | `million-wave` (step 88/100, 901,120/1,024,000 tokens)
- 过去 1 小时增量：由 step 54.5 推进至 step 87.75（净增 **33.25 步 = 340,480 Token**，小时平均持续吞吐 **94.6 tok/s**；当前瞬时四波周期 `113.1 s` ≈ **90.5 tok/s**）。
- 四机实时遥测（热状态：`m4b` `Nominal`、其余 `Fair`，连续 2.4 小时满载无重度热降频）：
  - `m4a` (rank 0, L0-8): `stage=18.6-19.5s, idle=6.9-10.1s, experts=40.9-44.6 GB, SSD wait=4.3-6.5s, peak=18.4 GB, compressor=3.9-6.6 GB, swap=693M`
  - `m3` (rank 1, L9-17): `stage=17.9-22.1s, idle=5.1-11.4s, experts=32.4-37.7 GB, SSD wait=1.2-1.8s, peak=19.1 GB, compressor=7.0-8.3 GB, swap=1196M`
  - `m4-local` (rank 2, L18-28): `stage=27.4-30.1s, idle=0.0s, experts=47.9-54.8 GB, SSD wait=7.5-10.2s, peak=21.0 GB, compressor=9.1 GiB, swap=11581M`
  - `m4b` (rank 3, L29-39): `stage=21.5-23.1s, idle=4.7-6.0s, experts=53.9-60.1 GB, SSD wait=8.8-10.9s, peak=21.3 GB, compressor=7.8-7.9 GB, swap=1548M`
- 瓶颈判断与下一步：后半程随 10,240 行 KV 增长至 ~88 步，承载 11 层且兼做控制机的 `m4-local`（`peak=21.0 GB, compressor=9.1 GiB, idle=0.0s, stage=27.4-30.1s`）接替 `m3` 成为晚段最慢级；`million-wave` 仅剩 12 步（预计 ~00:21 收官），随后自动进入 `million-cohort`（双波共享专家权重扫掠预计将显著压缩晚段 ~197 GB/逻辑步的专家读取与 SSD wait，预计 ~02:35 完成）。

## 2026-12-19 00:59:33 +0800 | `2daf7b9` | 58/60 ok, 1/60 partial, 1/60 running | `million-wave` DONE → `million-cohort` (step 19/100)
- `million-wave` 已完整收官（`status: ok`，**1,024,000 Token**，总墙钟 `10,140.3 s` = 2h49m）：全程持续吞吐 **`tok_s_all = 102.11 tok/s`**、后半程 **`tok_s_second_half = 93.69 tok/s`**；四机 `GB_per_stage` 之和为 **187.40 GB/wave-step**（四波单逻辑步合计 **749.59 GB**）。
- 当前活跃：`million-cohort`（双波合并 cohort × 2 组 = 4 波 × 2,560 行 × 100 步 = 1,024,000 Token）已推进至 step **19/100**（~194,560 Token）；单步（10,240 Token）全周期仅 **`~56.9 s`（瞬时持续吞吐 ~180.0 tok/s，较 `million-wave` 同阶段 113.4 tok/s 提速 1.59×）**！
- 四机实时遥测（`m3`/`m4-local`/`m4b` 热状态均回落至 **`Nominal`**，`m4a` 为 `Fair`；`m4a`/`m3` 零新增 swapout）：
  - `m4a` (rank 0, L0-8): `cohort0/1 stage=12.9-13.2s, idle=2.1/28.7s, experts=19.5/21.6 GB, SSD wait=2.3/3.4s, peak=20.0 GB, swap=685M`
  - `m3` (rank 1, L9-17): `cohort0/1 stage=12.2-12.3s, idle=2.8/29.7s, experts=14.4/17.0 GB, SSD wait=0.7/1.2s, peak=20.2 GB, swap=682M`
  - `m4-local` (rank 2, L18-28): `cohort0/1 stage=14.3-15.0s, idle=0.0/27.6s, experts=22.5/26.0 GB, SSD wait=2.8/4.6s, peak=20.8 GB, swap=8238M`
  - `m4b` (rank 3, L29-39): `cohort0/1 stage=15.4-16.4s, idle=0.0/25.3s, experts=25.7/29.5 GB, SSD wait=3.8/5.8s, peak=20.7 GB, swap=514M`
- 瓶颈判断与预计完成时间：双波合并将每波等效专家读取与计算开销大幅压缩（`m3` 处理 10,240 Token 的总 stage 时间由 90.3s 降至 **24.5s**）；由于 4 波合并为 2 个 cohort 在 4 级环上流转，管道占有率为 2/4（每级每步空闲 ~25-29s；若 8 波=4 个 cohort 填满 4 级环吞吐还可再翻近一倍）。按当前 ~57-65s/步速度，`million-cohort` 预计于 **~02:20** 完成，届时第 1 轮隔夜矩阵全部收官并立即进入第 2 轮代码优化与配对复测。

## 2026-12-19 01:59:10 +0800 | `2daf7b9` | 58/60 ok, 1/60 partial, 1/60 running | `million-cohort` (step 50/100, 512,000/1,024,000 tokens)
- 过去 1 小时增量：由 step 19.0 推进至 step 50.0（净增 **31.0 步 = 317,440 Token**，小时平均持续吞吐 **88.2 tok/s**；按 `pipeline.py` 双波平均记账，每步 2 个 super-cohort 完整环周期约 `116 s`）。
- 四机实时遥测（**四台无风扇 MacBook Air 全部处于 `Nominal` (`thermal_code=0`) 热状态**，`m4a`/`m3`/`m4b` 连续整小时 `swapouts` 零增长）：
  - `m4a` (rank 0, L0-8): `stage=13.6-13.7s/wave, idle=3.2/29.9s, experts=22.2-23.2 GB/wave, SSD wait=2.9-3.6s, peak=20.0 GB, swap=685M`
  - `m3` (rank 1, L9-17): `stage=12.8-13.0s/wave, idle=3.8/30.7s, experts=17.7-19.5 GB/wave, SSD wait=1.2-2.4s, peak=20.4 GB, swap=682M`
  - `m4-local` (rank 2, L18-28): `stage=15.3-16.1s/wave, idle=0.5/28.5s, experts=26.0-29.1 GB/wave, SSD wait=4.8-6.3s, peak=21.5 GB, swap=9704M`
  - `m4b` (rank 3, L29-39): `stage=17.0-17.4s/wave, idle=0.0/26.0s, experts=29.0-31.7 GB/wave, SSD wait=5.4-6.6s, peak=21.6 GB, swap=514M`
- 瓶颈判断与预计完成时间：进入中后段高路由熵区间后，双波 cohort 将四机单逻辑 wave-step 专家读取稳定压在 **~99 GB**（对比 `million-wave` 全程均值 **187.40 GB/wave-step** 下降 **~47%**），四机单波有效计算时间亦由 ~22-28s 降至 **12.8-17.4s**；当前吞吐完全受限于 `4 waves / cohort_size 2 = 2 cohorts` 在 4 级流水环中的 50% 环占有率（每步 ~52-60s 环等待气泡）。剩余 50 步预计约 1h36m（**~03:35** 完成，总耗时 ~11,500s < 16,200s 限时），收官后立即执行第 2 轮优化复测。

## 2026-12-19 02:59:03 +0800 | `2daf7b9` | 58/60 ok, 1/60 partial, 1/60 running | `million-cohort` (step 79/100, 808,960/1,024,000 tokens)
- 过去 1 小时增量：由 step 50.0 推进至 step 78.5（净增 **28.5 步 = 291,840 Token**，小时平均持续吞吐 **81.1 tok/s**）。
- 四机实时遥测（`m3`/`m4-local`/`m4b` 保持 `Nominal` 热状态，`m4a` 为 `Fair`）：
  - `m4a` (rank 0, L0-8): `stage=13.9-14.1s/wave, idle=5.7/34.0s, experts=22.4-23.5 GB/wave, SSD wait=3.1-3.7s, peak=20.0 GB, swap=2225M`
  - `m3` (rank 1, L9-17): `stage=13.1-13.4s/wave, idle=6.2/34.8s, experts=18.4-19.9 GB/wave, SSD wait=1.5-2.1s, peak=20.6 GB, swap=2048M`
  - `m4-local` (rank 2, L18-28): `stage=21.0-22.0s/wave, idle=0.0/25.2s, experts=26.9-29.5 GB/wave, SSD wait=4.6-5.9s, peak=22.1 GB, swap=12141M`
  - `m4b` (rank 3, L29-39): `stage=17.4-18.0s/wave, idle=3.3/29.9s, experts=29.5-32.1 GB/wave, SSD wait=5.8-7.0s, peak=22.3 GB, swap=2392M`
- 瓶颈判断与预计完成时间：至第 78 步晚段高熵区，双波 cohort 仍将四机单逻辑 wave-step 专家读取稳定控制在 **~101.2 GB**（对比 `million-wave` 晚段 ~197 GB 削减 **48.7%**）；仅剩最后 21 步（预计 **~03:43** 完成，总耗时 ~12,000s < 16,200s 限时），完成后即刻启动第 2 轮瓶颈修复代码验证并同步 GitHub 报告。

## 2026-12-19 03:47:57 +0800 | `2daf7b9` | 59/60 ok, 1/60 partial | Round 1 (`night-20261218-185745`) COMPLETE
- `million-cohort` 已完整收官（`status: ok`，**1,024,000 Token**，总墙钟 `12,330.2 s` = 3h25m）：全程持续吞吐 **`tok_s_all = 83.92 tok/s`**、后半程 **`tok_s_second_half = 78.44 tok/s`**；四机 `GB_per_stage` 之和由 `million-wave` 的 **187.40 GB/wave-step 降至 100.78 GB/wave-step（-46.2%）**，四机物理 NAND 总读取量由 **68.71 TB 降至 38.71 TB（节省 30.0 TB 物理闪存读取，-43.7%）**！
- 第 1 轮总结：60 项隔夜矩阵中 **59/60 全票通过** + M3 3.0/4.5 GiB 专家命中率复测通过；唯一 `partial` 为 `m4b` 26.9K 四并发 `paged-continuous` 中 `contiguous` 基线因 31.71 GiB 分配触发 1,800s swap 超时（同机 `paged` 仅 19.15 GiB、28.57s 完成）。
- 下一步（第 2 轮瓶颈修复与新 run 配对复测）：针对第 1 轮实测暴露的 3 个核心瓶颈（① `Backend.batch` 宽批驻留 prefill 串行退化；② `RollingKVState._resize`/`rebind` 26.9K `contiguous` 整图惰性扩容内存峰值；③ 雷电网络下 DeepSeek 四机 stage 切分与 cohort 环占有率），修改代码、跑本地回归测试并提交新 commit，建立新 run 做同输入完整 A/B 配对复测。
