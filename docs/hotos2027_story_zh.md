# HotOS XXI (2027) 五页论文故事线与写作蓝图

- **目标会议**：HotOS XXI 2027（Burghausen, Germany）
- **截稿日期**：**2027-02-01 AoE**
- **篇幅上限**：正文 **5 页**（不含参考文献）
- **仓库基线**：`origin/main` `cde7b06`
- **主系统论文区隔**：与 `arXiv:2610.36564`（*DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop*，ICLR/主系统论文，聚焦单机 748.5B MoE 流式架构、端到端性能与基础精确索引器）严格区隔；本文不重复主论文的部署教程或整机吞吐榜单，而是聚焦 **OS / 统一内存层次结构 / 跨代微架构分歧 / 稀疏索引驱动 I/O 调度** 这条面向系统研究社区的独立主线。

> **口径说明**：本文引用的全部实测数值均直接来自仓库内可复现日志：[paper/logs/r2-eval-20261222/](../paper/logs/r2-eval-20261222/)、[paper/logs/dosa-pp-full-20261222/](../paper/logs/dosa-pp-full-20261222/)、[paper/logs/fourmac-20261219-ce9396d/](../paper/logs/fourmac-20261219-ce9396d/)、[docs/community_eval_zh.md](community_eval_zh.md)、[docs/fourmac_round2_plan_zh.md](fourmac_round2_plan_zh.md) 及 [paper/sections/roadmap.tex](../paper/sections/roadmap.tex)。尚未在物理四机或真实 L20 上完成的数据一律显式标注 **`[TBD: 4-Mac R2]`**，严禁外推或填补假设值。

---

## 一、三个候选标题

| # | 英文标题 | 中文要点 | 定位侧重 |
|---|---|---|---|
| **1（推荐）** | **When Exact Beats Approximate: Rethinking Memory, Microarchitecture, and I/O Scheduling for Sparse LLM Inference on Unified-Memory Silicon** | 当精确战胜近似：重新思考统一内存芯片上稀疏大模型推理的内存、微架构与 I/O 调度 | 直接打出反直觉结论，同时覆盖统一内存、跨代微架构分歧与 I/O 调度三大系统议题，契合 HotOS “提出尖锐论点与开放议程”的口味 |
| 2 | **The Indexer Is the I/O Scheduler: Treating Sparse Attention, Chip Generation, and Memory Pressure as OS Signals** | 索引器即 I/O 调度器：将稀疏注意力、芯片代际与内存压力视为操作系统一等信号 | 强化 “OS 接口重构” 视角，容易让 OS 审稿人一眼抓住系统抽象 |
| 3 | **One Kernel Fits None: Lessons from Seven Apple Silicon Generations Running 750B-Class Sparse MoEs** | 没有通吃的单一核函数：七代 Apple Silicon 运行 750B 稀疏 MoE 的系统启示 | 实证戏剧性强，但对近似/精确边界翻转与 NVMe/Thunderbolt 调度的覆盖偏弱 |

---

## 二、核心论点（1-Paragraph Pitch）

长上下文与万亿级稀疏 MoE 推理正从独立显存数据中心下沉到统一内存（Unified Memory）终端与桌面集群，但现有 LLM 推理栈仍隐含三项来自 CUDA/HBM 时代的旧假设：**稀疏注意力必须在“高内存精确稠密”和“低内存近似筛选”之间二选一、同一套算子核能在同架构各代芯片上通用、注意力索引器只是 GPU 内部的计算前端**。基于在 **M1 Max → M6 七代 Apple Silicon** 与 **四机 24 GiB Thunderbolt 集群**（`748.5B` DeepSeek-V4.1-Flash、`338 GiB` SSD slab）上的跨代系统实验，我们提出并论证三个反直觉的系统判断：
1. **统一内存翻转了精确与近似稀疏注意力的边界**：在 `262K` 压缩键、`256` 查询下，借助“同分小位置优先”下 `512 ≤ 2048` 的精确 `block-first` L20 定理（新增峰值较 `block` 降 **−81.6%**、较 `tiled` 降 **−99.3%**，M4 Pro 上快 **−14.1%**）、有界异步队列（`DEEPINFER_INDEXER_QUEUE=1`，M4 `auto` 下峰值 **−67.5% ~ −68.7%**）与带状精确 radix（`DEEPINFER_RADIX_BANDS=1`，独立选择快 **−29.3% ~ −41.5%**），精确路径已能把显存打到几十 MiB 量级；近似路径（DoSA++）不再是“为了省内存不得不牺牲精确”，而是必须在 **3.1–3.4× 延迟收益** 与 **动态种子 62.5–74.1% 命中/重合率及 0.963–0.988 召回代价** 之间按任务精度预算显式权衡。
2. **同家族跨代微架构分歧击碎了“单一最优核”假设**：同一份 Metal 源码在 M1 Max（4-key 归约 −5.1%..−9.5%）、M1 Pro（成对 `eval` 省 3 GiB 峰值）、M2（逐 tile `eval` −83.6% 峰值）、M4（`reggroup` 全面击败 `direct GQA`，`block_prescreen recompute` 省 **98.1%** 峰值）、M4 Pro（L20 `block-first` −14.1%）、M5/M5 Pro（MPP 融合 `23.89 vs 111.75 ms`，且短 prefill 暴露批形状精度断崖）与 M6（带状 radix 完整路径 −7.3%、MPP 可复用）之间出现符号反转甚至精度分歧——运行时/OS 分发器必须把 **芯片代际、当前内存压力与历史序列置信度** 作为一等调度信号，而非编译期静态调参。
3. **索引器即 I/O 调度器**：稀疏注意力的候选页/块选择（类似 SparDA / AttentionIndex 的跨层索引抽象）天然先于大体积 KV/权重读取，若将其与 `F_NOCACHE` 字节门控 NVMe 子专家流（`256 KiB` 门控消除跨模型放大反转）及异构 Thunderbolt 集群分片（PR #17 每节点独立缓存预算）统一到同一调度原语下，稀疏索引就从“算力节省技巧”升级为贯穿统一内存、本地闪存与对等互联的 **统一 I/O 预取与驱逐接口**。

---

## 三、五页逐节大纲（正文合计 5.00 页）

| 章节 | 页数 | 核心内容与论点推进 | 关联图表 |
|---|---:|---|---|
| **§1 Introduction** | **0.75** | 从“24 GiB 笔记本运行 750B 级 MoE”的约束出发，点破 HBM/CUDA 三大旧假设在统一内存与异构个人集群上的失效；简洁列出 3 条反直觉论点与本文定位（相对 `arXiv:2610.36564` 的增量视角）。末尾用 3 条 bullet 给出可核验贡献与开放问题。 | **Fig. 1**（首页架构/动机缩略概念图） |
| **§2 Background & Why Old Assumptions Break** | **0.75** | (a) 统一内存 + `F_NOCACHE` 流式 MoE 的物理约束（24 GiB 节点、`338 GiB` SSD、NVMe `~3.0–3.1 GB/s` vs Thunderbolt `1.7–3.7 GB/s`）；(b) 稀疏注意力双角色：L2 token Top-512 vs L20 候选块 Top-2048（独立 8-key block-max）；(c) 七代 Apple Silicon 微架构演进与社区实证暴露的核函数分化（引出“为何不能把优化静态写死”）。 | **Table 1**（跨代 Apple Silicon 核函数符号反转与内存/延迟汇总） |
| **§3 Three Systems Principles & Design** | **1.50** | 按 3 条原则展开（每条 0.50 页）：<br>• **§3.1 Exact-First vs. Explicit Approximation Boundary**（`0.50p`）：给出 L20 `block-first` 精确性定理（同分小 ID 优先下，任一 Top-512 token 所属块前最多 511 个自然更优块 + 至多 1 个强制末块，`512+1 ≤ 2048` 零漏检）、有界异步评分队列（PR #15）、带状精确 radix（PR #22），以及与近似 DoSA++（bitpack MMA + Appendix A 动态种子投票 + Sec. 7 自适应 2G/2L + FP8 E4M3 方向仿真）的显式合同隔离（`exact_guarantee=False`）。<br>• **§3.2 Hardware-, Pressure-, and History-Aware Dispatch**（`0.50p`）：运行时三维调度状态 `(chip_gen, mem_pressure, history_conf)`，说明为何 `auto` 不能硬切 `chunked`（M4 上反慢 +4.6–15.5%）或 `direct GQA`（M4 上慢于 `reggroup`），却需在 `M4 Pro` / `M5` / `M6` / 高压 `16 GiB` 下自动切换；包含 `DEEPINFER_DOSA_PP` 的 `B`/`S` 与动态种子开销拐点。<br>• **§3.3 Indexer-as-I/O-Scheduler**（`0.50p`）：将稀疏索引器前瞻信号统一对接 NVMe 子专家流（`256 KiB` 字节门控消除 `560 KiB` 间隙放大反转）、缓存替换（`cycle`/`cost` 策略 + 逐扫描项缓存降持锁 CPU 耗时 2.4–3.35×）与异构 Thunderbolt 集群（PR #17 per-rank cache budget + `ce9396d` 阶段切分消除 12 层悬崖）。 | **Fig. 2**（Indexer-as-I/O-Scheduler 统一数据流与精确/近似分界图） |
| **§4 Empirical Evidence & Open Gaps** | **1.25** | 分三段诚实报告现有证据与 `[TBD: 4-Mac R2]` 缺口：<br>• **§4.1 Memory & Latency Flip on Exact vs. Approximate Sparse Attention**（`0.50p`）：M4 / M4 Pro / M5 对比（`tiled`、`block`、`block_prescreen recompute`、`block-first` L20、PR #15、PR #22、`DoSA P=22`、DoSA++ `B=4K/8K`、`4×64` 动态种子与 FP8 E4M3）；显式标注 Layer-2 代理 L20 与 `[TBD: 4-Mac R2]` 真实 L20 / e2e TTFT / NIAH。<br>• **§4.2 Cross-Generation Divergence & Negative Results**（`0.40p`）：汇总 M1 Max..M6 差异与负结果（chunked dense +9.6–15.5%、fused dot-to-ballot 3.00× 慢、M4 `direct GQA` +1.3–8.2% vs `reggroup`、M5 Pro 短 prefill 批形状精度断崖），强调“负结果是调度器存在的直接证据”。<br>• **§4.3 Storage, Cache, and Heterogeneous Cluster Evidence**（`0.35p`）：`256 KiB` 字节门控（Qwen L12 −41.7% vs DS L20 由 +48.6% 回到 −2.0%）、`victim cache` 2.39–3.35×、Q8 `keep_holes` 48 层合成重绑减少 335.76–338.41 MB 存活行复制、四机 `ce9396d` 12.85/15.11 tok/s 与百万 token 耐力（68.71 → 38.71 TB NAND 读），以及 `[TBD: 4-Mac R2]` 异构节点实测。 | **Fig. 3**（精确 vs 近似帕累托前沿：峰值 MiB × 延迟 ms，标注各代芯片与 `[TBD]`）<br>**Table 2**（`4×64` 动态种子消融 + 端到端/NIAH/异构 4-Mac R2 汇总表） |
| **§5 Open Systems Challenges & Research Agenda** | **0.50** | 提炼 4 个面向 OS / 体系结构 / ML-Systems 社区的开放问题：<br>1. **跨代 GPU/NPU 能力描述符与安全退回 ABI**（OS 如何暴露 SRAM/MPP/MMA 吞吐与舍入契约，而不让每个框架写 `device_name` 字符串判断？）；<br>2. **统一内存下 ML 张量与页缓存/swap 的联合准入**（为何 `16 GiB` 模型在 `24 GiB` 主机上触发 `9.3 GiB` swap 抖动，OS 缺少显式“可重算/可淘汰缓冲”hint）；<br>3. **面向异步精确性的调度协议**（如何在硬件不支持确定性 GEMM 归约时保证可复现路由与跨机验证，cf. `#05`）；<br>4. **跨设备语义级 I/O 预取接口**（将 SparDA/AttentionIndex 风格的稀疏预测、NVMe `preadv` 与 RDMA/Thunderbolt 远程 RAM 合并为统一 OS 原语，并给出延迟/读放大违约撤回机制）。 | — |
| **§6 Conclusion** | **0.25** | 用简洁一段收束三条论点与对未来统一内存推理系统的设计准则；声明实验可复现性及精确/近似双口径隔离原则。 | — |
| **合计** | **5.00** | *（参考文献不计入 5 页上限）* | **2 图 + 1 概念图 + 2 表**（共 4–5 个紧凑视觉元素，严控在 5 页预算内） |

> **图表预算说明**：建议最终排版控制为 **3 图 + 2 表**（或将 Fig. 1 与 Fig. 2 合并为一张跨双栏架构图，即 **2 图 + 2 表**，确保正文留足论证密度，符合 HotOS 5 页风格）：
> - **Fig. 1（跨栏，§1/§3）**：`Indexer-as-I/O-Scheduler` 与 `(chip_gen, mem_pressure, history_conf)` 分发管线示意（标出 Exact 契约区与 Approximate 隔离区）。
> - **Fig. 2（单/双栏，§4.1）**：`262K` 压缩键、`256` 查询下的 **延迟 ms × 新增峰值 MiB 帕累托图**，叠加精确点（`tiled`、`block`、`PR #15 queue`、`PR #20 recompute`、`block-first L20`、`PR #22 bands`、`M5 MPP`、`DoSA P=22`）与近似点（`DoSA++ static/dyn B=4K/8K`、`L20 batched`），明确虚线边界区分 `exact=True` 与 `approximate=True`。
> - **Table 1（§2/§4.2）**：七代 Apple Silicon（M1 Max / M1 Pro / M2 / M4 / M4 Pro / M5 / M5 Pro / M6）微架构优化符号反转矩阵（延迟变化、峰值变化、是否出现精度/性能反转、触发开关）。
> - **Table 2（§4.1/§4.3）**：`4×64` 多块 DoSA++ 消融（静态 vs 动态种子、自适应 2G/2L、FP8 E4M3）+ 存储/缓存/四机基线与 `[TBD: 4-Mac R2]` 槽位。

---

## 四、已核验核心数据摘录（供正文与图表直接取用）

### 4.1 精确路径 vs 近似路径（262K 压缩键 / 524,288 原始 tokens，256 查询）

| 路径 / 开关 | 精确性 | 机型 / 来源 | 延迟 (ms) | 峰值 MiB | 相对对照变化 |
|---|---|---|---:|---:|---|
| `tiled` 基线 | Exact | M4 (`r2-eval-20261222`) | 235.10–244.23 | 4,253.6–4,253.7 | 基线 |
| `block` | Exact | M4 (`results_roadmap`) | 259.67 *(f850893)* | 196.1 | 峰值 **−95.4%**（vs `tiled`） |
| `PR #22` (`RADIX_BANDS=1`) | Exact | M4 (`r2-eval-20261222`) | 236.05 *(radix 3.70)* | 4,253.7 | 完整 **−3.4%** / 独立 radix **−41.5%** |
| `PR #15` (`INDEXER_QUEUE=1`, `auto`) | Exact | M4 (`pr15-auto-0c35da8`) | 286.94 *(ctrl 294.03)* | **1,380.8** | 峰值 **−67.5%**（`131K`: **−68.7%**） |
| `PR #20` (`BLOCK_PRESCREEN=recompute`) | Exact | M4 (`community_eval_zh`) | 225.01 *(ctrl 234.66)* | **82.3** | 延迟 **−4.1%** / 峰值 **−98.1%** |
| `PR #20` (`M5_EXACT_TILES=1`) | Exact | Base M5 24G (`community_eval_zh`) | 37.80 / 39.32 | **85.4** | 延迟 **−73.55%** / 峰值 **−97.99%** |
| `PR #16` (`M5_DENSE=1`) | Exact | M5 Pro 48G (`community_eval_zh`) | 23.89 *(ctrl 111.75)* | 196 | 延迟 **−78.6%** / 峰值 **−95.4%** |
| `xieshubin2020` L20 `block-first` | Exact | M4 Pro 24G (Issue #12 评论) | **184.577** *(default 214.2 / block 214.907)* | **+27.018** *(新增峰值; block +146.579 / default +4,186.064)* | 较 `block` **−81.6%** 峰值、**−14.1%** 延迟；较 `default` **−99.35%** 峰值 |
| `DoSA P=22` (`#03`) | Exact | M4 (`results_roadmap`) | 191.48 *(ctrl 238.39)* | 2,998 | 延迟 **−19.7%**（`16K/16r` 留稠密） |
| `DoSA++` (`B=S=4096`, 单批 256r) | **Approx** | M4 (`r2-eval-20261222`) | **75.32** *(ctrl 235.10)* | **446.1** | **3.12×** 加速 / 峰值 **−89.5%** / `tokR=0.9638` |
| `DoSA++ L20` (`gpu_batched_bitpack_mma`) | **Approx** | M4 (`r2-eval-20261222`, L2 代理) | **156.48** *(ctrl 239.54)* | **454.6** | **1.53×** 加速 / 峰值 **−89.3%** / `tokR=0.9776` / `blkR=0.9433` |

> 注：M4 本地 `r2-eval-20261222` 期间主机处于 `9.3/10.2 GiB` swap 占用状态；`DoSA++` 的 `262K` 基线对比在不同批次下介于 `3.12×–3.39×`。表中所有 `xieshubin2020` 与 `r2-eval-20261222` L20 数据均以 **Layer-2 捕获作为 L20 接口代理**，不可视为真实 L20 权重分布数据。

### 4.2 `4×64` 多块 DoSA++ Appendix A / Section 7 消融（M4, `310b52e`, `dosa-pp-full-20261222`）

| 负载 | `tiled_exact` (ms / MiB) | `static_seed` (ms / c13R / ovlp) | `dyn_seed` (ms / c13R / ovlp) | `dyn_seed+adapt_mix` (`nG`) | `dyn_seed+fp8_scan` (c13R) |
|---|---|---|---|---|---|
| `131K` `B=4K` | `118.4` / `580M` | `74.2` (`1.60×`) / `0.9809` / `12–13%` | `89.5` (`1.32×`) / **`0.9819`** / **`67–72%`** | `87.1` (`2→3`) | `87.3` / `0.9815` |
| `196K` `B=4K` | `181.7` / `868M` | `88.8` (`2.05×`) / `0.9643` / `6.5–7.3%` | `98.7` (`1.84×`) / **`0.9666`** / **`64–72%`** | `98.1` (`2→3`) | `100.3` / `0.9658` |
| `262K` `B=4K` | `237.1` / `1156M` | `97.9` (`2.42×`) / `0.9626` / `8.5–10.6%` | `105.7` (`2.24×`) / **`0.9643`** / **`63–65%`** | `106.4` (`2→2`) | `109.0` / `0.9632` |
| `262K` `B=8K` | `235.9` / `1156M` | `258.0` (`0.91×`) / `0.9766` / `9.6–12.1%` | **`177.6` (`1.33×`)** / **`0.9799`** / **`69–71%`** | `205.3` (`2→3`) | `185.8` / `0.9791` |
| `262K` L20 代理 `B=4K` | — | `175.47` / tokR `0.9772` / blkR `0.9427` / ovlp `8.5–10.5%` | `228.48` / tokR **`0.9788`** / blkR **`0.9466`** / ovlp **`71.4–74.1%`** | — | — |

关键观察：动态种子投票将 chunk 1–3 种子重合率提升 **6×–10×**（`6.5–13.3% → 62.5–74.1%`），并全线提升召回 **+0.10 ~ +0.33 pp**；在 `B=8K` 时反降耗时 **−31.2%**，但在 `B=4K`（及 L20 代理）仍存在 **+7.9%–30.2%** 的 gather/reorder 开销（正在进行的 Round-3 优化目标）；FP8 E4M3 扫描仿真与 BF16 召回差仅 **0.04–0.11 pp**。

### 4.3 跨代微架构分歧与存储/集群支撑证据

- **跨代算子反转（[docs/community_eval_zh.md](community_eval_zh.md)）**：
  - `M1 Max 32G`（PR #21）：`[256, 32, 16384]` 4-key 归约，全档 **−4.3% ~ −9.5%**（96/96 对胜）。
  - `M1 Pro 32G`（PR #24）：成对 `eval`，`524K` 峰值 `4.15 → 1.11–1.19 GiB`（耗时 `+3.3% / −0.9%`）。
  - `M2 16G`（PR #23）：逐 tile `eval`，`524K` 峰值 `4,245 → 699 MiB`（**−83.5%**）。
  - `M4 24G`：PR #19 `direct GQA` 相对 `staged_8to1` 快 **−28% ~ −46%**，但相对 `reggroup_default` 全档反慢 **+1.3% ~ +8.2%**；`#01 chunked dense` 相对 `tiled` 慢 **+4.6% ~ +15.5%**；`#22 fused dot-to-ballot` 慢 **3.00×**。
  - `M5 Pro 48G`（PR #18）：短 Q4 prefill 出现 `76/176` 超容差与 `59/3,660` greedy 差异（仅 M5 生效，修复后归零）；`mHC` 同样仅 M5 Pro 受影响（`140 → 0` 超容差，代价 `3.72 → 6.20 ms`）。
  - `M6 16G`（PR #22 / #25）：`DEEPINFER_RADIX_BANDS=1` 在 `16-row` 完整路径较默认快 **−7.3%**（较 `scan4` 快 **−3.7%**）。
- **存储、缓存与四机基线（[paper/sections/roadmap.tex](../paper/sections/roadmap.tex)、[paper/logs/fourmac-20261219-ce9396d/README.md](../paper/logs/fourmac-20261219-ce9396d/README.md)）**：
  - `#30` 字节门控间隙合并（`256 KiB`）：无门控时 `Qwen L12` 快 **−46.2%** 但 `DS L20` 慢 **+48.6%**（读放大 36.7 MB）；加入 `256 KiB` 门控后，`Qwen L12` 保持 **−41.7%**（`1.236 → 0.721 ms`），`DS L20` 回到 **−2.0%**（`1.737 → 1.702 ms`，`0` gap bytes）。
  - Issue #12 `#14` 精确淘汰项缓存（`store.py`）：M4 离线路由 `202` 槽 **2.39–2.49×**、`1,618` 槽 **3.35×**、`3,236` 槽 **3.09–3.12×**（M3 Pro 原报 ~1.48–1.56×）。
  - Issue #35 Q8 [`keep_holes` 重测](review_qwen_1228_zh.md)：M4，48 层合成 KV，16→12→16 行退出和补槽；保留 60.75 MiB 空槽至补满，`len=255` 的存活行复制量从 338,411,520 B 降为 0，重绑中位数 119.83→36.47 ms；`len=251..255` 为 91.41→27.08 ms。仅计重绑，不推算整模加速。
  - `#05` 规范 FP32 路由重放：M4 上 6/6 置换 `bit_exact`（`0.0` vs 基线 `3.73e-9..1.52e-4`）。
  - 四机 `ce9396d` 基线（`11,11,10,8` 无断崖切分）：`deepseek-fixed-wave` **12.85 tok/s**、`deepseek-fixed-cohort` **13.79–14.04 tok/s**、`deepseek-refill-cohort` **15.11 tok/s**；`8K` 实测 KV mesh 传输 `1,051.24 → 296.13 MB`（**3.55×** 更小）。
  - 百万 token 耐力（`2 × 1,024,000` tokens，四台无风扇 Air 全程 `Nominal/Fair`）：`million-wave` **102.11 tok/s** / **68.71 TB** NAND 读 vs `million-cohort` **83.92 tok/s** / **38.71 TB**（**−30.0 TB，−43.7%**），暴露 2 cohort × 4 stage 的 50% 占空比瓶颈。
  - `M3` 专家缓存策略（`3.0 GiB`）：`LRU 7.2% / 0.92 tok/s` → `Cycle 41.0% / 1.24 tok/s`（**1.35×，−31.4% GiB/tok**）。

---

## 五、缺失数据与 `[TBD: 4-Mac R2]` 占位清单

以下数据尚未获得物理机实测，蓝图与初稿中**必须保留占位符**，待 [docs/fourmac_round2_plan_zh.md](fourmac_round2_plan_zh.md) 执行后原地替换：

| 占位符标签 | 缺失内容 | 对应 R2 入口 | 论文落位 |
|---|---|---|---|
| **`[TBD: 4-Mac R2 — real L20 capture]`** | 真实 DeepSeek-V4.1 **L20** 索引输入（取代当前 Layer-2 代理）下 `exact tiled`、`L20 block-first` 与 `DoSA++ L20` 的召回与耗时 | `r2-capture-l20-opt-in` + `dosa_captured_ab.py` | §4.1, Fig. 2 |
| **`[TBD: 4-Mac R2 — e2e TTFT & peak]`** | `128K` / `262K` 上下文下 `DEEPINFER_DOSA_PP=0` vs `1`（`B=S=4K/8K/12K`）端到端 `ttft_s`、`decode_tok_s`、`peak_mlx_bytes` 与 `swap` | `r2-dosapp-e2e-{128k,262k}-*` | §4.1, Table 2 |
| **`[TBD: 4-Mac R2 — NIAH quality]`** | `16K/32K/64K/128K` 长上下文精确口令检索率（exact vs `DoSA++ B=4K/8K`） | `r2-niah-{exact,dosa_pp_4k,dosa_pp_8k}` | §4.1, Table 2 |
| **`[TBD: 4-Mac R2 — hetero 4-Mac scaling]`** | PR #17 异构内存预算（如 `64 GiB + 3×24 GiB`）实机阶段耗时、通信等待与吞吐对比 | `r2-hetero-plan-export` + 实机 `four_mac` | §4.3, Table 2 |
| **`[TBD: 4-Mac R2 — exact wave regression]`** | `main` 合入 Round-2/Round-3 后的四机精确 `wave`（对比 `ce9396d` `12.85 tok/s`）与 `step0/full/first_divergence` | `r2-reg-deepseek-exact-4mac` | §4.3 |
| **`[TBD: 4-Mac R2 — clean-swap dyn_seed R3]`** | `@qwen-kv` Round-3 降低动态种子 gather/reorder 开销后的 `262K 4×64` 与 L20 净延迟 | `dosapp-full-4x64` 复跑 | §4.1, Table 2 |

---

## 六、预期审稿人质疑与反驳策略

| 预期 HotOS 审稿质疑 | 核心反驳要点 |
|---|---|
| **Q1：与主系统论文 `arXiv:2610.36564` 相比是否只是增量工程？** | 严格划清边界：主论文证明“24 GiB 笔记本能以实用速度跑 750B 级 MoE”（模型架构、流式 slab、基础 DoSA）；本文提出并回答主论文未触及的 **三个系统抽象问题**：(1) 统一内存如何翻转 exact/approx 稀疏注意力帕累托边界（精确 L20 `block-first` 定理 + 队列/带状选择把内存打至 27–85 MiB）；(2) 七代芯片微架构分歧为何要求运行时三维分发；(3) 稀疏索引器与 NVMe/Thunderbolt I/O 如何合流。所有主论文数字仅作 1–2 句背景引用，核心图表全为新增证据。 |
| **Q2：结论是否过于绑定 Apple Silicon？对 GPU/CXL/未来 SoC 有何普遍意义？** | Apple Silicon 只是当前最易获取且同时横跨 7 代微架构与统一内存量级的真实实验床。我们的三条论点直接适用于 **AMD Strix Halo、NVIDIA Grace/DGX Spark、Intel Core Ultra 及未来 CXL 内存池**：凡是共享物理内存、缺乏独立 HBM 容量缓冲、且跨代 GPU/NPU 并存的系统，都会遇到“精确省内存可赢近似”“单核跨代符号反转”以及“索引器应驱动跨层/跨介质 I/O 调度”的共性问题。 |
| **Q3：近似 DoSA++ 的 0.963–0.988 召回是否掩盖了端到端质量损失？** | 本文**绝不将近似结果混入精确榜**（强制分离报告 `exact_guarantee=False` 与独立质量检验）。我们同时报告精确替代方案（`block-first` / `recompute` / `DoSA P=22`）及 `[TBD: 4-Mac R2]` NIAH 检索率；若长上下文端到端检索在 `B=4K` 下显著掉点，直接将该发现作为 **精确-近似不可无条件互换** 的正面实证，强化 “按任务精度预算显式调度” 的论点。 |
| **Q4：HotOS 需要“未解决的开放争议”，而不是已经完结的优化报告——什么真正“hot”？** | 本文不是“把 30 个优化都做完了”的总结，而是用实测反例指出当前 OS 与 ML 运行时之间 **四道尚未闭合的契约缺口**（§5）：(1) 无标准硬件能力/舍入描述符导致开发者手写芯片名分叉；(2) 统一内存缺乏“可重算/可淘汰 GPU 张量”的 OS 提示，致使 `16 GiB` 模型仍触发严重 swap 抖动；(3) 异步并行下的可复现归约协议缺失；(4) 跨 GPU/NVMe/Thunderbolt 的语义级 I/O 预取接口尚属空白。 |
| **Q5：为什么 `r2-eval-20261222` 用 Layer-2 代理 L20，且主机存在 `9.3 GiB` swap 占用？** | 在 §4.1 明确披露实验局限：本地单机暂无完整 L20 捕获且桌面主机带背景 swap；所有关键 A/B 均采用同轮交错采样并给出范围，正式定稿前必须以 `[TBD: 4-Mac R2]` 的干净节点真实 L20 捕获与端到端 TTFT 替换占位符。 |

---

## 七、周度推进时间表（`2026-12-23 → 2027-02-01`）

| 周次 / 日期 | 里程碑 | 关键交付与退出条件 |
|---|---|---|
| **W1** `12-23 ~ 12-29` | 补齐本地数据与初稿骨架 | 合并 Round-3 分支（`dyn_seed` 去开销、`L20 block-first`、PR #26/#27）；在 M4 补跑一次干净低 swap 的组件复测；完成 `§1–§3` 英文初稿（LaTeX 5 页模板，预留 `[TBD]` 槽位）。 |
| **W2** `12-30 ~ 01-05` | 物理四机 Round-2 数据采集 | 按 [docs/fourmac_round2_plan_zh.md](fourmac_round2_plan_zh.md) 执行 `regression`（含 `r2-capture-l20-opt-in` 真实 L20 捕获）、`dosa_pp` 端到端 `128K/262K`、`niah` 与 PR #17 `hetero` 实测；归档全部原始日志。 |
| **W3** `01-06 ~ 01-12` | 图表生成与 `§4` 填充 | 用脚本从原始 JSONL 自动生成 Fig. 1–2 与 Table 1–2，全部 `[TBD: 4-Mac R2]` 替换为实测值；如发现负结果（如近似 NIAH 掉点或异构通信瓶颈），直接如实写入并强化论点边界。 |
| **W4** `01-13 ~ 01-19` | 完整 5 页稿与内部严审 | 补齐 `§5 Open Challenges` 与 `§6 Conclusion`；请内部读者按 HotOS 视角（尖锐度、可推广性、与 `arXiv:2610.36564` 区隔）做一轮模拟审稿，删减冗余实现细节，严格压至 **5.00 页以内**。 |
| **W5** `01-20 ~ 01-26` | 论点打磨与数字逐项核对 | 针对模拟审稿意见收紧 Pitch 与 Q1–Q4 回应；逐个核对正文、图、表中的每个百分比/单位/提交号与 JSONL 原始日志一致性；检查匿名化要求（如双盲）与参考文献格式。 |
| **W6** `01-27 ~ 02-01` | 最终校验与提交（**02-01 AoE**） | 终版 PDF 页数/字体/图表清晰度校验，提前 ≥24 小时完成提交备份并确认回执。 |
