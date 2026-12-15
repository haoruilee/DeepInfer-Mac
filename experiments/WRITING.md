# 写作方案（WRITING）

两篇论文，两个故事，共用一套实验：

- **HotOS（5 页）**：working set 决定吞吐 → 模型能预测 → 部署规则 → 一晚跑完一整套基准。引擎是实现细节和消融对象。
- **完整论文（SOSP '27 / EuroSys '28）**：DeepInfer-Mac 引擎让 batch 成为 SSD 流式读取的单位 → 同一台 24 GB Air 上
  总吞吐远超现有引擎、4 台 Air 对同价位机器 → working-set 模型解释它并替引擎选配置 → 一晚跑完一整套基准。

投稿结构和 K5 见 `PLAN.md` §1.3，模型见 `THEORY.md`（§2.6 设计原理，§3.1 配置器）。

---

## 1. 标题

### HotOS

按 E1 的结果三选一：

1. 默认：**Pool or Replicate? Serving a 750B-Class MoE from Laptop SSDs**
2. 若想突出模型：**The Working Set Decides: Out-of-Core MoE Inference on Commodity Laptops**
3. 若 K2 触发（流水线从没赢过）：**Replicate, Don't Pool: Out-of-Core MoE Inference on Commodity Laptops**

不要再用「Running a 750B-Class MoE on a 24 GB Laptop」：它描述的是单机 0.2–1.4 tok/s 的结果，而论文主体是多机吞吐。

### 完整论文

按 E5 h2h 的结果选：

1. 默认：**Read Once, Serve Many: Batched Serving of a 750B-Class MoE from Laptop SSDs**
2. 想把系统名放前面：**DeepInfer-Mac: High-Throughput Serving of a 750B-Class MoE on 24 GB Laptops**
3. 若 K5 触发（同一台 Air 上不到 ds4 的 3 倍，或同价位输了）：**Serving a 750B-Class MoE on Machines with a Fourteenth of
   Its Memory**，不出现任何和现有引擎比较的字眼。

## 2. 英文摘要（≤ 200 词，≤ 5 个数字；方括号由实验填）

### HotOS

> Mixture-of-experts language models have outgrown the memory of consumer devices, yet each token touches only a few
> experts. We study the extreme case: a 750B-class MoE served from the internal SSDs of 24 GB MacBook Airs. We show that
> throughput is governed by one quantity, the set of distinct experts a decoding step needs. It grows with the batch,
> shrinks when rows share a prompt, and fixes how much a cache of a given size can save. A trace-calibrated model built
> on this working set predicts throughput across one to four laptops, batch sizes, workloads and topologies with a median
> error of [X]% on runs whose predictions we committed before running them. The model yields a deployment rule that runs
> against the intuition behind device pooling: chaining laptops into a pipeline pays only while each stage's working set
> fits its cache, so for distinct requests, replicating the model on every laptop is as fast or faster. Following the
> rule, four laptops finish a full benchmark suite overnight, in [H] hours, within [D] points of the vendor API's
> accuracy. We release the engine, the routing traces and the model.

188 词；数字是 750B、24 GB、[X]%、[H]、[D]。按结果改写的地方：

- K1 触发：删掉 "predicts ... median error"，改为 "explains"，把预注册的决策准确率作为唯一定量结果。
- K2 触发："is as fast or faster" 改为 "is faster at every batch size we test"。
- C4 成立且 ≥ 3×：可以把 "shrinks when rows share a prompt" 换成具体倍数，但总数字不能超过 5 个，就得删掉一个别的。
- K3 触发且升级后仍不过：最后一句改为 "at a measured accuracy cost of [D] points"，不要藏。

### 完整论文（草稿，E5 h2h 之后定稿）

> Mixture-of-experts models have outgrown the memory of the machines most people own. Local engines cope by streaming
> experts from the SSD, but they serve one request at a time while streaming, so adding requests adds no throughput.
> We present DeepInfer-Mac, which serves a 750B-class MoE from the internal SSDs of 24 GB MacBook Airs by making the
> batch the unit of streaming: each decoding step reads every expert its rows need once and applies it to all of them,
> so the bytes read per token fall as the batch grows. A slab cache that bypasses the OS page cache, replacement for
> the fixed layer order, and a ragged multi-request pipeline across laptops keep the SSD busy. A working-set model of
> the engine predicts its throughput across batch sizes and topologies and chooses its configuration from one short
> trace. On one laptop, DeepInfer-Mac produces [X]× the tokens per second of the strongest existing engine on the same
> machine; four laptops deliver [Z]× the throughput of a similarly priced Mac running that engine, and finish a full
> benchmark suite overnight within [D] points of the vendor API's accuracy. We release the engine, the routing traces
> and the model.

196 词；数字是 750B、24 GB、[X]、[Z]、[D]。按结果改写的地方：

- ds4 在 24 GB 上起不来：倒数第二句的前半句改为 "On one laptop, where the strongest existing engine does not load,
  DeepInfer-Mac sustains [X] tokens per second"，主比较换成 4 台对同价位。
- 同价位输了（K5）：删掉 [Z] 那半句，换成 4 台 Air 的总吞吐 [Y] tok/s，不写比较。
- 设计里某个机制没过 E4/E6：从摘要第 4 句删掉它。
- K1 触发：模型那句改为 "explains its throughput"，删掉 "predicts" 和 "chooses"。

## 3. HotOS 版（5 页 + 参考文献）

| 节 | 篇幅 | 内容 | 证据 |
|---|---|---|---|
| 1 引言 | 0.75 页 | 问题：N 台设备、模型比单台内存大，串还是复制？为什么不显然（串联合并缓存，复制省掉流水线开销）。三条贡献：working-set 模型；预注册检验；部署规则和它在完整基准上的应用 | — |
| 2 设置 | 0.75 页 | 模型与量化（338 GiB）、SSD 流式加载与 slab 缓存（一段，配一张小示意图）、4 台异构 Air、负载定义（C、S、distinct/shared） | — |
| 3 模型 | 1.25 页 | THEORY §2 的四个式子（U、n、R、T）；§3 的 ρ 和规则；参数表（测量 vs 拟合） | 图 2 的预测曲线 |
| 4 评估 | 1.5 页 | E1 预测 vs 实测（图 1）、ρ 随 C（图 2）、Pareto（图 3，可省）；E2 一段；E3 + E5 的表 1；E5 h2h 一句（同一台 Air 上对 ds4）；E4/E6 一段（哪些机制在噪声内）；E9 一句 | E1、E2、E3、E5、E4、E6、E9 |
| 5 讨论 | 0.5 页 | 规则对别的设备意味着什么（E8 的方向；SSD 更快或内存更大时交叉点怎么移动，用模型算）；局限（延迟以分钟计，只适合离线任务；量化精度） | E8、模型 |
| 6 相关工作 | 0.25 页 | offloading 引擎（FlexGen、MoE-Lightning、MoE-Gen、Klotski、Fiddler、HOBBIT、ds4、flash-moe）；设备合并（Exo、prima.cpp）；缓存替换（Belady、LIRS、ARC） | — |

## 4. 完整系统论文版（SOSP / EuroSys，约 12 页）

卖点是引擎。三条贡献：① 以 batch 为单位的 SSD 流式解码及其实现（只列通过 `PLAN.md` §1.3 入选规则的机制）；
② working-set 模型作为引擎的设计原理和配置器；③ 与 ds4 在同一台 Air 和同价位机器上的正面对比，加完整基准。

| 节 | 篇幅 | 内容 | 证据 |
|---|---|---|---|
| 1 引言 | 1 页 | 模型约为内存的 14 倍；现有 Mac 引擎在 SSD 流式时逐条服务（引 ds4 文档和版本）；我们让 batch 成为流式的单位；三条贡献；主数字 | E5 h2h |
| 2 背景与动机 | 1 页 | V4.1-Flash 结构与 338 GiB 量化；SSD 带宽；每 token 要读的专家数随 batch 下降（THEORY §2.6 的表）；逐条执行为什么不随会话数提速 | THEORY §2.6 |
| 3 设计 | 3 页 | batch 为单位的解码路径；slab 缓存与 F_NOCACHE；层循环访问下 LRU 的崩溃（观察）与 cyclic 替换；预取；ragged 批处理与 sharded prefill；跨机多 wave 流水线与 EOS 热替换。每个机制给 E4/E6 的配对比值，噪声内的（预计包括 cross-wave anchor）只在消融里出现 | E4、E6 |
| 4 模型与配置器 | 1.5 页 | THEORY §2–3 的式子、交叉点、§3.1 配置器；预注册 | E1 |
| 5 实现 | 0.5 页 | 代码规模、Metal kernel、Thunderbolt mesh | — |
| 6 评估 | 4 页 | 6.1 正面对比（主表：同一台 Air 上我们 batch 1…最大对 ds4 1/8 会话；4 台 Air 对同价位机器；失败的配置也列）；6.2 随 batch 和 Mac 数扩展（E1 Pareto）；6.3 模型精度与配置器 regret（E1、E2）；6.4 完整基准（E3 精度对 API、makespan、能耗；小模型对照）；6.5 消融（E4、E6）；6.6 第二个模型（E8）；6.7 热（E9） | E1–E6、E8、E9 |
| 7 讨论与局限 | 0.5 页 | 延迟以分钟计，只适合离线任务；ds4 单流更快；量化精度；换硬件时用模型算交叉点怎么移动 | 模型、E5 |
| 8 相关工作 | 0.5 页 | Mac 引擎（ds4、flash-moe、llama.cpp）；GPU offloading（FlexGen、MoE-Lightning、MoE-Gen、Klotski、Fiddler、HOBBIT）；设备合并（Exo、prima.cpp）；缓存替换（Belady、LIRS、ARC） | — |
| 附录 | — | 长上下文 prefill：Lemma 1；Lemma 2 写成「DoSA 证书移植到 FTZ 硬件时，把最后一次 BF16 舍入放进阈值」；E7 真实文档上的精确性、加速比、TTFT，Gaussian key 高估了多少（512K–2M 标为合成压力测试）。缓存不变量、字节表 | E7 |

## 5. 必须删除或改写的说法

| 现在的说法 | 改成 |
|---|---|
| 超线性扩展 / super-linear | 删。相同总并发下比较：4 台在 C=64 约为单机 2.7 倍 |
| MFU > 100% | 删 MFU，或按正确峰值重算；只报时间和加速比 |
| generalizing untouched / 证明了通用性 | 「也能运行」+ E8 的具体结果 |
| exact O(1) decode plateau | 删（实测差约 −0.3%，不是定理） |
| outperforming EP, Exo rings, FlexGen, LRU+FIFO | 逐项写清条件：「在 C=…、distinct prompt、64 步下，比我们实现的单 wave 流水线快 …」 |
| 「Exo」「FlexGen」作为 baseline 名字 | 「单 wave 流水线（类 Exo 环，我们的实现）」「权重优先扫描（类 FlexGen 调度，我们的实现）」；真正的外部引擎只在 E5 出现，用它们的真名 |
| v3 / v4 / … / v8 | 用机制名；每一级的变化写成一句话 |
| 共享 prompt 的 180.6 tok/s 作为主数字 | distinct prompt 的数字作主数字；共享 prompt 单列并说明是同一 prompt 的多次采样 |
| 16–24 步窗口的吞吐 | ≥ 64 步；报告前半与后半 |
| +96.4% cross-wave hits | 每 wave 实际省下的字节（原日志约 0.6%） |
| 405B dense、Non-YOCO 700B | 删（前者是同一 checkpoint 的合成模式，后者改了没训练过的结构） |
| Qwen parity「bit-exact」 | 写最大 logit 差 |
| fanless（用了外部风扇的 run） | 写明散热条件和环境温度 |
| 512K–2M 的 indexer 加速比 | 「Gaussian key 上的合成压力测试」；真实 key 的数字来自 E7 |
| 「DoSA 原版的启发式 BF16 slack 不成立」（反例 64.75 × 0.31640625） | 删。论文已删，arXiv 版下次更新时同步 |
| 「ds4 不支持 batch」「现有引擎都不能 batch」 | 「ds4 的文档写明，SSD 流式下 V4.1 的多会话逐条执行；权重常驻时支持 2–8 个会话的原生 batch」，注明 ds4 的 commit 和文档日期 |
| 「最快的 Mac 引擎」 | 删。只说在哪台机器、什么负载下总吞吐是多少，和谁比、比的是什么 |

## 6. 写作规则

- **每个吞吐数字都带上下文**：distinct 还是 shared、总并发 C（不是每 wave 的 B）、步数、缓存大小、重复次数或置信区间。
- 比较一律在**相同总并发**下进行；「matched-B」只在每 wave 行数相同、且明确说明时使用。
- 摘要 ≤ 200 词、≤ 5 个数字；引言里不放命题。
- 表格不加粗（最多标出每列最好的一个）；没有重复的结果不进主表。
- 所有被「噪声内」标记的机制不出现在贡献列表里。
- 预注册要写清楚：预测文件的 git 提交哈希和日期，E1 在之后才开始。

## 7. 图表

| 编号 | 内容 | 来源 |
|---|---|---|
| 图 1 | 预测 vs 实测 tok/s（log-log），按拓扑着色，标出预注册；小图为误差分布 | `validation_e1.json` |
| 图 2 | ρ = pp/dp 随 C，distinct 与 shared 两条预测曲线 + E1/E2 实测点（带区间），阴影标出「串联区域」 | `predictions_e1.json`、`validation_e1.json`、`validation_e2.json` |
| 图 3 | 吞吐–TPOT Pareto（完整论文必有，HotOS 可省） | `results/fig_e1_pareto.*` |
| 表 1 | 完整基准：逐数据集精度与 API 的配对差、finish rate、makespan、kWh、J/token；小模型一行；maj@8 一行 | `e3_base.cost.json`、`e3_majk.summary.json`、`e5_baselines.json` |
| 图 4 | 兄弟采样：U 随 S（仅 C4 成立时） | `e2_siblings.json` |
| 表 2（完整论文主表） | 正面对比：系统、机器与价格、并发、端到端吞吐（到 EOS）、单请求速度、TTFT、J/token、每千美元吞吐；起不来的配置也列一行 | `e5_baselines.json` 的 `head_to_head` |
| 附录 | 消融森林图、策略对比与 Belady 上限、indexer 表、Qwen3-235B、1 小时热漂移 | E4、E6、E7、E8、E9 |

## 8. 审稿人会问什么，答案在哪

| 问题 | 回答 | 证据 |
|---|---|---|
| 这不就是「batch 摊薄专家加载」吗（MoE-Gen、Klotski）？ | 那些是单机引擎；我们给出跨拓扑的预测模型和串/复制规则，并预注册检验 | 图 1、图 2 |
| 为什么不直接用小模型？ | 同样时间预算下，小模型 maj@8 与大模型 greedy 的精度对比 | 表 1、E5 |
| 谁会在笔记本上跑 750B？ | 离线批任务（评测、数据合成、打分），在意总吞吐、能耗、隐私，不在意单条延迟；规则适用于任何「模型大于内存」的设备 | E3、E8、讨论 |
| 模型是不是过拟合？ | 最多 9 个参数，只在 E0 上拟合；E1 的 30 个 run 预注册、全部 held-out；同时报告 in-sample 和 held-out | THEORY §2.5、§4 |
| 2-bit 专家会不会让答案变差？ | 逐题与 API 配对，K3；必要时 3-bit 升级及其吞吐代价 | E3、E3' |
| 4 台机器不一样，结论可信吗？ | 主机系数进模型；消融与策略对比用拉丁方抵消机器差异；每轮前等降温 | E0 hosts、E4、E6 |
| 热会不会污染结果？ | 每轮开始前等所有机器降到阈值以下；E9 量化 1 小时的漂移并检验热模型 | E9 |
| 延迟太差（一个 token 要几十秒） | 承认；论文只主张离线吞吐，并报告 TPOT 和 Pareto | 图 3 |
| baseline 够吗？ | ds4 在同一台 Air 上（1 和 8 个会话）和同价位机器上；llama.cpp、flash-moe 不能加载 V4.1 就写明；真正的 Exo 跑不起来也写明原因 | E5 h2h |
| ds4 单流比你们快，凭什么说你们更好？（完整论文） | 引擎主张的是总吞吐，单流数字照登；离线任务（评测、数据合成、打分）看的是总吞吐和总能耗 | E5 h2h |
| ds4 不是为「batch + SSD 流式」设计的，这样比公平吗？（完整论文） | 比的是用户手上同一台机器能得到多少吞吐；同时给出 ds4 发挥最好的同价位配置（256 GB 常驻、8 会话原生 batch）；ds4 的版本和参数全部写明 | E5 h2h |
| 引擎里的机制（batching、预取、LRU 的问题）都有前作，新在哪？（完整论文） | 新在把它们组合成以 batch 为单位的 SSD 流式，在内存约为模型 1/14 的机器上；每个机制的贡献用 E4/E6 配对比值量化；模型解释它为什么有效并替它选配置 | E4、E6、E1 |
| 为什么不比两台 128 GB Mac 跑 ds4 张量并行？（完整论文） | 价格约为 4 台 Air 的两倍，不是同价位；借得到就加一行 | E5 h2h |
| 换到别的硬件还成立吗？ | 模型参数（SSD 带宽、计算常数、缓存大小）都可在新硬件上测出；用模型展示交叉点如何移动 | 讨论 |
| indexer 部分相对 DoSA 新在哪？（完整论文） | 不主张新算法：只是把 DoSA 移植到 Apple GPU，Lemma 2 处理 FTZ 下的最后一次舍入，并测出 Mac 上何时划算；真实 key 的数字来自 E7 | 附录、E7 |
