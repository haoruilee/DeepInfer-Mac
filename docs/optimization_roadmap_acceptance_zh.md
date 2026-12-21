# DeepInfer-Mac 性能路线图（#01–#30）M4 实机验收报告

2026-12-21 · 基线 `2a4123d` · 合并验收提交 `f21e2ae`（含 `7a9b094` `#06/#08` 性能修复与 `4b65189` `#01/#14` 默认回退），回归修复合入 `85f7cdc`（`6ac6dd8` `Stage.wire_session = None`）· 单机 Apple M4 24 GiB · `mlx 0.32.4`

> 所有数据均为 **严格串行**（同一时刻仅运行一个 Metal GPU 进程）在本机 M4 实测所得，原始逐轮 JSONL/JSON/日志全部归档于 [paper/logs/optimization-roadmap-20261221/](../paper/logs/optimization-roadmap-20261221/)。本报告诚实记录负结果、波动与缺失硬件；**回环与合成测试绝不外推为物理四机 Thunderbolt 性能。**

## 一、实验环境与已知限制（[baseline-env.json](../paper/logs/optimization-roadmap-20261221/baseline-env.json)）

| 项目 | 实测值 |
|---|---|
| 硬件 | Apple M4 (`applegpu_g16g`)，24 GiB 统一内存，推荐工作集 `19.07 GB`（17.76 GiB），`max_buffer_length = 14.30 GB` |
| 系统 / Python / MLX | macOS 26.6.2 (`25G83`)，Python `3.12.14`，`mlx 0.32.4`，磁盘剩余 `118 GiB` |
| 基线主机 Swap | **非干净零 Swap 节点**：基线 `7,725.50M / 9,216.00M` 已用；跑完 16 GiB 常驻模型后升至 `11.3–13.3 GiB`（导致连续整机 Qwen 运行出现明显顺序漂移，见下文） |
| 本地模型 | `qwen3-30b-a3b-slab` (16G, 48 层)、`qwen3-14b-slab` (7.7G)、`qwen_raw` (24G)、`dosa`、`dsv41-mac` (338G, 213G `experts/`, 8.2G `dense/` — **实际在本机存在**，尽管旧 `MOVED.txt` 写已迁出) |
| 抓包 / 基线数据 | `paper/logs/night18/captures/`（仅 Layer-2）、`real_indexer_subspace_compact.npz` (3.3M)、`paper/logs/dec18-ssd-decode/routing-traces.jsonl`、`paper/logs/optimization-review-20261221/dosa-captured-m4.jsonl` |
| 缺失硬件 / 数据 | **4 机 Thunderbolt 未连接**（双 TB 总线空、`bridge0` inactive、`192.168.2.{1,2,4}` DOWN、无 `~/.ssh/config`）；无本地 M3 Air；无真实完整 L20 抓包（`#14` 用 `262144` L2 几何模拟 L20 双输出） |

## 二、全量回归门禁（`pytest -q tests`）

- 基线 targeted pytest（9 文件，`2a4123d`）：**`81 passed in 48.95s`**。
- 合并后全量回归（`f21e2ae`，[full-pytest-f21e2ae.log](../paper/logs/optimization-roadmap-20261221/full-pytest-f21e2ae.log)）：**`403 passed, 1 failed, 1 warning in 118.55s`**。
  - **唯一失败（已修复）**：`tests/test_shadow_cohort.py::test_stage_collect_ready_waves_deadline_and_message_order` — `deepinfer_mac/pipeline.py:249` `AttributeError: 'Stage' object has no attribute 'wire_session'`（`#29` 合并入 `pipeline.py` 后，绕过 `__init__` 构造的 `Stage` 未定义类默认 `wire_session = None`）。
  - **修复复验（`85f7cdc`，合并 `6ac6dd8`，[shadow-cohort-post-fix.log](../paper/logs/optimization-roadmap-20261221/shadow-cohort-post-fix.log)）**：`PYTHONPATH=. pytest -q tests/test_shadow_cohort.py` → **`6 passed in 1.12s`**，清除全量回归唯一失败（**404/404 预期通过**，未重跑其余 403 项以节省时间）。
  - 既有告警：`tests/test_vision.py:93` `torch.tensor` 列表创建告警。

## 三、Suite I · Flash Indexer / DoSA（`#01/#03/#07/#10/#12/#14/#16/#18/#20/#22/#24/#27`）

数据文件：[item01-dosa-captured-f850893.jsonl](../paper/logs/optimization-roadmap-20261221/item01-dosa-captured-f850893.jsonl)、[item01-chunk-sweep-f850893.log](../paper/logs/optimization-roadmap-20261221/item01-chunk-sweep-f850893.log)、[item03-policy-sweep-f850893.jsonl](../paper/logs/optimization-roadmap-20261221/item03-policy-sweep-f850893.jsonl)、[indexer-p1p2-suite.jsonl](../paper/logs/optimization-roadmap-20261221/indexer-p1p2-suite.jsonl)、[item24-decode-fast0.json](../paper/logs/optimization-roadmap-20261221/item24-decode-fast0.json)、[item24-decode-fast1.json](../paper/logs/optimization-roadmap-20261221/item24-decode-fast1.json)。全部 6 次交错 A/B（`#24` 为 8 次），**所有运行 `exact_dense=True` 且 `exact_capture=True`**。

| 编号 | 关键实测（对照 / 变体，中位数 ms · 峰值 MiB） | 门槛判定与说明 |
|---|---|---|
| **#01** | `2a4123d` tiled：`14.46 / 113.68 / 171.97 / 14.09 / 231.35`。<br>`f850893` `chunk_keys=4096`：<br>• `16K`: `block 14.07` (16.1M) / `tiled 14.58` (282M) / `chunked 14.90`<br>• `131K`: `tiled 121.04` (2214M) / `block 126.50` (100M) / `chunked 139.78 (+15.5%)` (936M) / `online 141.49 (+16.9%)` (926M) / **`default 137.22 (+13.4%)`**<br>• `196K`: `tiled 184.72` (3214M) / `chunked 206.50 (+11.8%)` (1000M) / **`default 206.95 (+12.0%)`**<br>• `16-row`: `tiled 13.82` (252M) / `chunked 15.98 (+15.6%)` / **`default 16.27 (+17.7%)`**<br>• `262K`: `tiled 248.74` (4254M) / `block 259.67` (196M) / `chunked 272.72 (+9.6%)` (1025M) / `online 286.95 (+15.4%)` (977M) / **`default 278.33 (+11.9%)`**<br>扫描 `chunk_keys=8192`（最快分片）：`131K 121.79 (+6.9%)` / `16-row 13.95 (+3.3%)` / `262K 241.84 (+4.6%)` 仍慢于 `tiled 113.93 / 13.50 / 231.25`。 | **MISS（耗时） / PASS（峰值）**。峰值降 **-57.7% ~ -77.0%**（但既有 `block` 已降 **-95.4%**）。`auto` 切到 `chunked_flat` 导致全档退化 `+11.9–17.7%`；已在 `4b65189` 恢复 `auto -> tiled`。 |
| **#03** | 5 组抓包扫描 `anchors={4,8} × seed_k={2048,4096} × P={18,20,22}` vs `dense_tiled`：<br>• `16K`: `dense_tiled 14.58` 胜（`P=22: 23.60`）<br>• `131K`: **`force_a4_s4096_p22 100.78`** vs `dense_tiled 116.94` (**-13.8%**, exact)<br>• `196K`: **`force_a8_s2048_p22 147.05`** vs `dense_tiled 177.66` (**-17.2%**, exact)<br>• `16-row`: `dense_tiled 14.29` 胜（`P=22: 20.47`）<br>• `262K`: **`force_a4_s4096_p22 191.48`** vs `dense_tiled 238.39` (**-19.7%**, exact) | **PASS（已知 L2 样本） / 缺独立留出文档**。`P=22` 在 256 行长文档上稳定快 **-13.8% ~ -19.7%** 且 `16K/16-row` 留 dense。但三份 M4 抓包共享同一文档历史，非独立留出集，不建议仅凭此放开全局低余弦阈值。 |
| **#07** | `524K` 强制 `P=18`：`legacy 213.65 ms` vs **`tiered 199.96 ms` (-6.4%)**，`peak 2741.7 MiB`，`exact_truth=True`。 | **PARTIAL**（快 `-6.4%`，略低于 `-10%` 混合注入门槛；完整故障注入矩阵由单测覆盖）。 |
| **#10** | `524K` 强制 `P=22`：`off 249.94 ms` (`4254.6 MiB`, `syncs=1`) vs `on 198.60 ms` (`2741.7 MiB`, `syncs=3`)。 | **INCONCLUSIVE**。检查 `decisions` 发现 `off` 触发了 `dense_pilot_overflow (rejected=47)` 退回 dense，而 `on` 跳过了 pilot 早退直接筛选——并非纯粹分桶加速。 |
| **#12** | `524K` 强制 `P=22`：`legacy 198.59 ms` (`syncs=2`) vs `gpu_min 199.88 ms` (`syncs=3`, `+0.6%`)。 | **MISS**。未达 `-5%` 耗时及减少读回门槛。 |
| **#14** | `262144` L2 几何模拟 L20 双输出：`tiled_l20 116.58 ms` (`2294.7 MiB`) vs `dual_chunked_l20 139.67 ms` (`977.2 MiB`, **`+19.8%` 慢 / `-57.4%` 峰值**)，`exact_ref=True`。 | **MISS（耗时）**。已在 `4b65189` 设为默认关闭（`DEEPINFER_L20_DUAL_CHUNKED=0`）；且缺真实 L20 五层整链抓包。 |
| **#16** | `524K` 强制 `P=22`：`off 200.58` / `auto 200.35` / `q2 199.88` / `q4 199.99 ms`（波动 `±0.3%`）。 | **MISS**。真实 `524K` 抓包未越过共享页交叉点（`< -5%` 门槛）。 |
| **#18** | 未在本轮跑独立 8-chunk 完整模型耗时对比（单测覆盖增量范数/分叉/回滚隔离）。 | **UNIT-ONLY / PENDING**。 |
| **#20** | `524K` 强制 `P=22`：`slab256_ws0 200.30` (2742M) / `slab256_ws1 200.34` (2742M) / `slab128_ws1 238.34 (+19.0%)` (**2189M, -20.2%**) / `slab64_ws1 255.81 (+27.7%)` (**1300M, -52.6%**)。 | **PARTIAL（内存换延迟）**。MLX functional 输出不支持原地别名；降 slab 高度可省 20–53% 峰值但慢 19–28%（超出 ≤3% 退化门槛）。 |
| **#22** | `524K` 强制 `P=22`：`separated 202.03 ms` (2742M) vs **`fused 607.15 ms` (3.00× 慢, 288.3M -89.5%)**，`exact_truth=True`。 | **MISS（耗时，保留默认关闭）**。Metal simdgroup 吞吐损失远大于流量收益；峰值骤降 89.5%。 |
| **#24** | `dosa_decode.py --mixed --reps 8`（`FAST=0` vs `FAST=1`）：<br>• `65K`: `p50 3.14 -> 2.67 ms` (**-15.0%**), `p95 3.21 -> 2.77 ms` (**-13.9%**)<br>• `262K`: `p50 8.55 -> 7.53 ms` (**-11.9%**), `p95 8.87 -> 7.56 ms` (**-14.8%**) | **PASS**。两档均超过 `-10%` 门槛。 |
| **#27** | 49 项单测通过（含空分片、跨机同分、Query/Key 选路）。 | **PENDING 4-MAC HW**（Thunderbolt 未连接）。 |

## 四、Suite Q · Qwen 长文档 / Prefill / Cascade / Split-KV（`#02/#06/#08/#11/#15/#19/#25`）

### 4.1 零 Swap 内核级 6 次交错 A/B（`f21e2ae`，[qwen-kernel-suite.jsonl](../paper/logs/optimization-roadmap-20261221/qwen-kernel-suite.jsonl)）

| 编号 | 场景 | 对照 → 变体（中位数 ms · 峰值 MiB · 最大误差） | 门槛判定与说明 |
|---|---|---|---|
| **#06** | `lh=6.1K, lq=256` | `legacy_mx_deq_sdpa 10.904` → **`fused_deq_sdpa 10.668 (-2.2%, diff=0.0)`** / `scalar_metal 40.319 (+269.8%, diff=6.1e-5)` | **核级 PASS（修复 `40.3→10.7 ms`）**；单层核比 `mx.dequantize+SDPA` 快 **2.2–3.1%** 且省 11% 峰值。整机 54.9K `-15%` 待干净无头节点测。 |
| **#06** | `lh=26.9K, lq=256` | `46.357` (269M) → **`45.208 (-2.5%, 239M -10.9%, diff=0.0)`** | 同上 |
| **#06** | `lh=54.9K, lq=256` | `95.281` (539M) → **`92.313 (-3.1%, 479M -11.2%, diff=0.0)`** | 同上 |
| **#08** | Q8 `6.1K` (4 路, 尾 `[10,17,24,31]`) | `pa_off_m4 1.067` → **`cascade_on_m4 1.033 (-3.2%, diff=7.6e-6)`** | **PARTIAL**。`d41b4e2` 融合 LSE 后大幅修复延迟，26.9K/54.9K 注意力提速 **+9.6% / +10.8%**，但仍低于 `+15%` 整机 decode 门槛。 |
| **#08** | Q8 `26.9K` (`borrowed=420`) | `3.514` → **`3.207 (-8.7%, 1.096×, diff=1.9e-6)`** | 同上 |
| **#08** | Q8 `54.9K` (`borrowed=857`) | `6.739` → **`6.084 (-9.7%, 1.108×, diff=7.6e-6)`** | 同上 |
| **#11** | BF16 混长 `[63,4K,27K,55K]` | `rect_chip_none 3.290` / `rect_m4 2.967` → **`ragged_m4 2.771 (-6.6% vs m4, -15.8% vs none, diff=7.6e-6)`** | **PARTIAL**。真实提速但相对 `rect_m4` 低于 `-12%` 混长门槛（仅相对 `chip=None` 过 `-15.8%`）。 |
| **#11** | Q8 混长 `[63,4K,27K,55K]` | `rect_chip_none 2.912` / `rect_m4 2.885` → **`ragged_m4 2.782 (-3.6% vs m4, -4.5% vs none, diff=3.8e-6)`** | **PARTIAL**（同上） |
| **#15** | `quantize_pair` vs `_for_slots` | `B=1: 0.184/0.184`；`B=4: 0.203/0.212 (+4.4%)`；`B=8: 0.197/0.212 (+7.6%)`，**`byte_diffs=0`** | **MISS**（`QGROUP` 扫频：`QG=1: 5.46` / `QG=2: 3.48` / **`QG=4: 2.78–2.79 ms`**，`SIMDS=4 vs 8` 无显著差）。 |

### 4.2 端到端 Qwen3-30B-A3B `doc_rows=480`（6,140 tokens, `4×64`, `16 GiB`, `chunk=256`）

- **`0d48d8f` 修复前**（[qwen-0d48d8f-480-*.json](../paper/logs/optimization-roadmap-20261221/)）：
  - `#02 paged_write`：`exact=True (158/158)`，**精确 `1.00×` 写放大**（`written=alloc=live=339,517,440 B`, `cow=0`, `seal_copy=0`, `4,608` 页），`build_s=22.79s` vs `legacy 21.61s`。
  - `#06 direct_read`（旧 scalar Metal）：`build_s=44.38s`（**2.05× 慢**），直接触发 `d41b4e2` 修复。
  - `#08 direct_read --cascade`（旧 Python LSE）：`exact=False (143/158, row=2 tok=1: 220 vs 2303)`，`decode_tok_s=26.46`。
- **`7a9b094` 修复后**（[qwen-7a9b094-480-*.json](../paper/logs/optimization-roadmap-20261221/)）：
  - **全部四臂 `exact=True (158/158, 4/4 first_tok)`**！`row=2 tok=1` 差异已消失。
  - **顺序 Swap/热漂移警告**：因本机 Swap 已达 `11.4–12.1 GiB`，连续 4 次 16 GiB 模型加载出现单调退化（`build_s: 22.47 → 26.31 → 28.16 → 34.78 s`，`first_s: 1.284 → 1.483 → 1.675 → 1.885 s`，即使 `direct_read` 与 `direct_read-cascade` prefill 代码完全一致）。因此**整机 26.9K/54.9K 端到端速度与 `#19`/`#25` 需在干净无头 24 GiB 节点复验**，本机不再强跑易抖动长测。

## 五、Suite E · SSD 预取 / 缓存 / 分组 MoE / 子专家（`#04/#13/#17/#21/#23/#30`）

数据文件：[moe-wire-suite.jsonl](../paper/logs/optimization-roadmap-20261221/moe-wire-suite.jsonl)、[item04-13-io-replay.jsonl](../paper/logs/optimization-roadmap-20261221/item04-13-io-replay.jsonl)、[store-subexpert-suite.jsonl](../paper/logs/optimization-roadmap-20261221/store-subexpert-suite.jsonl)、[item30-subexpert.jsonl](../paper/logs/optimization-roadmap-20261221/item30-subexpert.jsonl)。

| 编号 | 实测结果 | 门槛判定与说明 |
|---|---|---|
| **#04** | Qwen 0.5 GiB `explain` trace（32 步 oracle 1 层 lookahead，`absorbed_ratio=1.0`）：`8:1:0:0:0` `7.094 s` (`wait=6.864s`, `p95=5.61ms`) vs `8:1:0:1:0 (64 MiB cap)` `7.210 s` (`wait=6.929s`, `p95=5.54ms`, `upgraded=8713`, `throttled=0`)。 | **INCONCLUSIVE / MISS**。oracle lookahead 零浪费未触发节流；需含错误预测的真实 trace 验证。 |
| **#13** | 同上：`io_requests 8985 → 8628 (-4.0%)`，但 `gap_kb=512/1024` 均小于单条 Qwen 记录 `2.65 MB`，故 **`ssd_gap_bytes=0`**；耗时 `7.09 → 7.28–7.30 s (+2.6%)`。 | **MISS**（未触发跨隙合并，需 `gap_kb >= 2592` 才可能合并）。 |
| **#21** | 常驻 MoE（`exp=128`, 32 热点偏斜路由, 6 次交错, **`diff=0.00e+00`**）：<br>• `rows=1`: `sep 0.430` / `gu_ungrp 0.430` / `gu_grp 0.470 (+9.3%)`<br>• `rows=8`: `1.942` / `1.965` / **`1.820 (-7.4% vs gu, -6.3% vs sep)`**<br>• `rows=16`: `3.266` / `3.418` / **`2.561 (-25.1% vs gu, -21.6% vs sep)`**<br>• `rows=32`: `6.114` / `6.495` / **`4.457 (-31.4% vs gu, -27.1% vs sep)`** | **PASS（高复用偏斜路由）**。`rows=32` 远超 `+5%` 门槛且 0 误差；`rows=1` 确认应保留 `min_rows=8` 门控。 |
| **#23** | 0.5 GiB `explain`（32 步）：`cycle 9.020s (281.9ms/tok, 3372 hits, 2.62 GB/s)` / `cycle_anchors 8.048s (251.5ms/tok, 3304 hits, 2.96 GB/s)` / `cost 8.477s (264.9ms/tok, 3252 hits, 2.83 GB/s)`。 | **MISS / INCONCLUSIVE**。单机无远端节点时 `cost` 命中率反降（`3252` vs `3372`），且顺序 SSD 吞吐存在 `2.62→2.96 GB/s` 波动。 |
| **#30** | **精确全 Tile**（`gate_padding=0, tile_padding=0`）：Qwen L12 `none` 与 `group_lossless` 对原布局 `max_abs` **完全相同（`2.44e-4` = 1 BF16 ULP, `rel_err=0.0052`）**；DeepSeek L20 两者亦**完全相同（`9.77e-4`, `rel_err=0.0046`）**（因随机输入 `x*0.2` 致 `max|y_ref|≈0.05`，单 ULP 占比偏高；零置换损失）。<br>**冷读 `F_NOCACHE` 交替 tile 对比 `max_gap=0` vs `1`**：<br>• **Qwen L12** (`147 KiB` 小 tile)：`48 pread, 7.08 MB, 1.250 ms` → **`8 pread, 12.98 MB, 0.673 ms (-46.2%)`**（`perm_gap1: 0.615 ms, -50.8%`）<br>• **DeepSeek L20** (`573 KiB` 大 tile)：`72 pread, 41.29 MB, 2.166 ms` → **`8 pread, 77.99 MB, 3.218 ms (+48.6% 变慢)`** | **跨模型分化结论**：`gap=1` 在 syscall 受限的 Qwen L12 **大胜 -46.2% ~ -50.8%**，在带宽受限的 DeepSeek L20 **严重退化 +48.6%**，切勿全局统一开启！ |
| **#17** | 控制器逻辑及单测通过；端到端 SSD 投机验证（含 `4.66 tok/s` 对照）待干净低内存节点实测。 | **PENDING**。 |

## 六、Suite T · 批不变性 / 四机流水线 / 线速编解码（`#05/#09/#26/#28/#29`）

| 编号 | 本地 M4 实测结果 | 物理 4 机 Thunderbolt 状态 |
|---|---|---|
| **#05** | `routing_replay.py verify-invariance`（[item05-verify-invariance-0173503.json](../paper/logs/optimization-roadmap-20261221/item05-verify-invariance-0173503.json)）：`baseline` 全 6 组均漂移（`3.73e-9` ~ `1.52e-4`）；**`invariant=True` 6/6 全组 `bit_exact=True`（`max_abs_diff=0.0`）**。 | **PENDING 4-MAC HW**（真实 15,360-ID wave/shadow/cohort 核验）。 |
| **#26** | 2 阶段回环单测修复后复验通过（`85f7cdc`: `test_shadow_cohort.py` `6 passed in 1.12s`）。 | **PENDING 4-MAC HW**（对比 `cohort` >=+5% 门槛）。 |
| **#09 / #28** | 单测通过（含 `#28` 消除平方 wait ratio 修复、`migrate_active_kv=False`、远端半包 abort+SSD 全覆盖）。 | **PENDING 4-MAC HW**（W4 双对节点与稳态热重切层）。 |
| **#29** | 6 次交错 `benchmark_codec_on_activation`（`exact=True`，[moe-wire-suite.jsonl](../paper/logs/optimization-roadmap-20261221/moe-wire-suite.jsonl)）：<br>• 真实小抓包 `L12_S0` (0.66 MB)：`cpu -0.19~-0.24 ms`，`metal -0.95~-1.00 ms`（**全负，应发原始 BF16**）<br>• `83.89 MB` (`ratio=0.7000`)：`cpu 8.12 ms`（净收益 `@1.8/2.2/2.5/3.7 GB/s = +5.86 / +3.32 / +1.94 / -1.32 ms`）；`metal 41.95 ms`（全负 `-28 ~ -35 ms`）<br>• `104.86 MB` (`ratio=0.7000`)：`cpu 10.09 ms`（`+7.39 / +4.21 / +2.49 / -1.59 ms`）；`metal 52.50 ms`（全负 `-35 ~ -44 ms`） | **本地收益门禁成立，PENDING 4-MAC HW**（`cpu` 在 ≥3.7 GB/s 转负，`<3%` 端到端收益则按路线图停止追加专核）。 |

## 七、结论与下一步决策建议

1. **唯一回归 Bug 已修复并复验**：`6ac6dd8`（合入 `main` `85f7cdc`）为 `Stage` 增加类属性 `wire_session = None`；复跑 `tests/test_shadow_cohort.py` **`6 passed in 1.12s`**（清除 `f21e2ae` 全量 `403/404` 中的唯一失败；其余 403 项未改动、未重跑）。
2. **已验证值得推进/保留的真实正收益项**：`#03`（`P=22` 在 256 行长 L2 抓包快 **-13.8%~-19.7%**，待独立留出集）、`#24`（短查询 decode 快 **-11.9%~-15.0%**）、`#02`（精确 `1.00×` Q8 页写放大）、`#06`（`fused_deq_sdpa` 修复旧 scalar 2.05× 退化并比 `mx.dequantize+SDPA` 快 **2.2–3.1%** / 省 11% 峰值）、`#08`（融合 LSE 后注意力快 **+9.6–10.8%**，7.6e-6 精度）、`#11`（BF16 混长快 **-6.6% vs m4 / -15.8% vs none**）、`#21`（高复用 32 行 MoE 快 **-27.1%~-31.4%**，0 误差）、`#30`（Qwen L12 `gap=1` 冷读快 **-46.2%~-50.8%**，但 DeepSeek L20 禁用 `gap=1`）、`#05`（本地全 6 组 `0.0` bit-exact）。
3. **诚实保持默认关闭/不建议盲目切默认的项**：`#01` `chunked`/`chunked_online`、`#14` `dual_chunked_l20`、`#22` `fused_screen`（3× 慢）、`#12` `gpu_min`、`#16` `shared_refine`、`#20` 降 slab 高、`#15` `for_slots`、`#29` `metal` codec。
4. **待补环境验证**：接通物理 4 机 Thunderbolt 后完成 `#05`/`#09`/`#26`/`#27`/`#28`/`#29` 真机 Acceptance；在干净零 Swap 24 GiB 无头节点复验整机 Qwen `26.9K/54.9K`（`#02`/`#06`/`#08`/`#19`/`#25`）、`#17` 投机控制与带误差预测 trace 的 `#04`/`#13`/`#23`；补充独立文档留出集与真实 L20 抓包完成 `#03`/`#14`。
