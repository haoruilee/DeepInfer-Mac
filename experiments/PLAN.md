# 实验计划（PLAN）

本文件是整套实验的唯一入口：论文要证明什么、每个实验证明哪一条、怎么跑、跑多久、什么结果算过、不过怎么办。
理论推导见 `THEORY.md`，写作方案见 `WRITING.md`。所有脚本都在 `experiments/` 下，结果写到 `experiments/results/`。

---

## 1. 核心 claim

两篇论文共用一套实验（结构见 §1.3）：HotOS 短文的主 claim 是下面这条 working-set 规律；完整论文的卖点是
DeepInfer-Mac 引擎本身（SSD 流式下的大 batch 吞吐），这条规律在那里是引擎的设计原理和配置器。

> **在消费级笔记本上做 out-of-core MoE 推理，吞吐由「每一步要用到的不同专家的集合」（per-step distinct-expert
> working set）决定。基于这一个量、用路由 trace 标定的模型，能在 1–4 台 Mac、不同 batch、不同负载、不同拓扑下
> 预测吞吐（held-out 中位误差约 10%，预注册检验）。由此得到一条部署规则：只有当每个流水线 stage 的 working set
> 装得进「合并后的缓存」时才把笔记本串成流水线（pool）；否则每台独立跑一份（replicate），并把 batch 开到最大。**

配套的实用结论：

> 按这条规则部署，4 台 24 GB MacBook Air 一个晚上跑完约 3.2K 题的完整基准（GSM8K、MMLU-Pro 子集、GPQA Diamond、
> MATH-500、HumanEval），精度与官方 API 相差不超过 3 个百分点，同时报告 makespan 与 J/token。

### 1.1 为什么选这个 claim

**创新性。** 现有 offloading 系统（FlexGen、MoE-Lightning、MoE-Gen、Klotski、Fiddler、ds4、flash-moe）都是「引擎论文」：
给定一个配置，报告它有多快。没有人给出一个能跨拓扑预测吞吐的、可证伪的规律。我们的模型只有一个核心变量，
在实验前把预测提交进 git（预注册），再拿实测去检验它。它的结论和直觉相反：Exo、prima.cpp 等系统的出发点是
「设备凑在一起内存更大」，而模型预测**对互不相同的请求，在我们测的所有 batch 下复制都不比串联差**；串联的收益
来自请求之间共享专家（同一 prompt 的多次采样、小 batch），而不是来自容量。

**实际价值。** 任何手里有 N 台设备、模型比内存大的人，都可以用一次短的路由 trace 算出 working set，直接决定
「串还是复制、batch 开多大」，不用把整个部署矩阵跑一遍。实用结果（一晚跑完一整套基准、精度和 API 相当）给了一个
具体的使用场景：离线评测、数据合成、批量打分，这类任务不在乎单条延迟，只在乎总吞吐、总能耗和答案对不对。

**为什么不选别的。**

| 候选 claim | 不选的原因 |
|---|---|
| 「笔记本上单流最快的 750B 推理」 | 单流只有 0.2–1.4 tok/s，和 ds4/flash-moe 同一量级，ds4 调得更久，很可能更快。引擎的卖点是 SSD 流式下的总吞吐，不是单流延迟（§1.3） |
| 「cyclic 替换策略更好」 | replay 里比 decayed LFU / per-layer partition 只高 1–2 个点，没有一个 baseline 有把握赢；留作 E6 的支撑证据 |
| 「FlashIndexer / DoSA-Metal 加速长上下文」 | 只适用于 DSA 类 indexer；DoSA 原文已在 GPU 上用真实 1M 文档测过，我们的增量（Metal 移植、Lemma 2、只在合成 key 的 1M–2M 多出约 1.2×）不够当主 claim，也不够单独成文；见 §1.3 |
| 「4 台 Mac 超线性扩展」 | 在相同总并发下比较是亚线性（C=64 时约 2.7×），原来的「超线性」来自并发不等；这条必须删掉 |

引擎里的机制（slab 缓存、cross-wave anchor、loop-cut、FlashIndexer）在 HotOS 版里是**让模型成立的实现**和**消融的对象**；
在完整论文里，引擎本身是卖点，通过 E4/E6 的机制写成设计贡献（§1.3）。E4/E6 会如实标出哪些机制的效果落在噪声内。

### 1.2 条件性 claim C4（是否保留由数据决定）

同一 prompt 的 S 个采样（best-of-n、多数投票）共享专家，working set 远小于 S 个不同 prompt。
**只有 E2 测得 U(S=1)/U(S=16) ≥ 2（K4）时才写进论文，≥ 3 才放进摘要。** 不要写「比均匀假设小 2–3 倍」：试点只测到 1.7 倍。

### 1.3 投稿结构：HotOS 讲 working set，完整论文以引擎为卖点

| 版本 | 卖点 | 贡献列表 | working-set 模型 | 外部引擎对比 | indexer / DoSA-Metal |
|---|---|---|---|---|---|
| HotOS（5 页，2027-02-01） | working set + 串/复制规则 | 模型；预注册检验；规则与完整基准 | 主角 | 一句话（E5 有数字就写） | 不写 |
| 完整论文（SOSP '27 / EuroSys '28） | DeepInfer-Mac：内存约为模型 1/14 的笔记本从 SSD 流式读专家，同时解码成百上千条请求 | ① 以 batch 为单位的 SSD 流式解码及其实现；② working-set 模型作配置器；③ 与 ds4 在同一台 Air 和同价位机器上正面对比，加完整基准 | 设计原理 + 配置器 | 主表（E5 h2h） | 附录一节 |

**为什么引擎能当卖点。** Mac 上最强的现成引擎 ds4（github.com/antirez/ds4）支持 V4.1-Flash 和 SSD 流式，但它的文档
（`docs/SERVER.md`、`docs/MODELS.md`，2026-12 版）写明：

- SSD 流式下，V4.1 的多会话是 ordered fallback：逐条执行，总吞吐不随会话数增加；
- 原生 batch 只在权重常驻时才有：2–8 个会话，要把约 152 GiB 主权重放进内存（256 GB 以上的 Mac），或两台 128 GB Mac
  走 RDMA 张量并行（3–8 个会话）；
- V4.1 没有流水线并行；推荐配置是一台 128 GB Mac，没有说 24 GB 能不能跑。

所以「一边从 SSD 流式读专家、一边对一个大 batch 解码」在 Mac 上没人做。它的好处可以直接算：每步每层只读一次用到的
不同专家，每个 token 要读的专家数从 batch 1 的 k = 6 个（未计缓存命中）降到 U(b)/b 个（THEORY §2.6）。这正是
working-set 模型描述的量，所以模型在完整论文里既是设计原理，也是引擎的配置器：一次短 trace 决定 batch、dp/pp 和缓存。

**引擎卖点要成立，E5 h2h 必须给出（K5，§3）：**

1. 同一台 24 GB Air 上，我们最佳 batch 的端到端吞吐（只数到 EOS 的 token）≥ ds4 总吞吐的 3 倍；或 ds4 在 24 GB 上
   跑不起来（失败日志写进论文）。最佳 batch 指 E0 给出的 `QUALITY_ROWS`。互不相同的请求下，batch ≤ 64 几乎不比单流快，
   256 约 3 倍，1024 以上才拉开（THEORY §2.6）。小 batch 不占优是预期结果，照实报告。
2. 4 台 Air 对同价位机器上的 ds4：如实报告总吞吐和每千美元吞吐。最强的同价位对手是权重常驻、8 会话原生 batch 的
   256 GB 以上 Mac Studio，能借到就跑。输了就不写「同价位更快」，引擎定位改成「内存远小于模型的机器」。
3. 单流延迟 ds4 更快就照写：引擎主张的是总吞吐。

**设计贡献的入选规则**：E4/E6 的 95% 区间不含 1，并且对照是合理的 baseline（不能只和 LRU 或 padding 比）。候选：

1. F_NOCACHE 零拷贝 slab（比 mmap 快 5.94×）：观察加设计经验。
2. 层的固定循环顺序让 LRU 失效（诊断，引 Belady、LIRS、ARC）和 cyclic 替换。E6 要和 decayed LFU、per-layer 分区比；
   赢不了就只保留诊断，不说是新策略。
3. 跨机 ragged 流水线（in-flight EOS 热替换、多请求 prefill）：工程贡献，写清楚对照组。

不进贡献列表：cross-wave loop-cut anchor（命中率 +96.4%，吞吐只 +0.4%）、「超线性」、集群能耗下降（单机开 batch 就能做到）。

**两篇的关系**：完整论文把 HotOS 短文当前作引用（匿名评审时按第三方写），并在它之上有实质扩展（引擎设计、ds4 对比、
E4/E6/E8/E9）。投稿前核对 SOSP/EuroSys 当年 CFP 对已发表 workshop 论文的规定。

**DoSA-Metal 为什么不当贡献、也不单独成文**：DoSA 原文（arXiv 2610.13990，作者含本文的 Taosong Fang）已经在 GPU 上用真实
1M token 文档测到 TTFT 1.86–1.94×，附录 C 也已要求用向上舍入包住原始打分器的运算。我们的增量是 Metal 移植、Lemma 2
（FTZ 下把最后一次 BF16 舍入放进阈值的闭式）和 Mac 上的交叉点 K_τ/T ≤ 2⁻⁹；加速只在合成 key 的 1M–2M 出现，
相对只用两级 gather 约 1.2×（1M：7.15× 对 5.94×；2M：7.89× 对 6.34×）。

---

## 2. Claim → 证据矩阵

| Claim | 实验 | 指标 | 通过标准 | 不通过时 |
|---|---|---|---|---|
| C1 模型能预测吞吐 | E0 标定 → **E1** 检验（预注册），E2、E8 补充 | 每个 run 的 \|预测−实测\|/实测；中位数 | 中位误差 ≤ 25%（K1）；论文报告实际数值，目标约 10% | K1：模型降级为描述性模型，论文改讲「测量研究 + 部署规则」 |
| C2 pool vs replicate 规则 | **E1**（4 档 C × dp/pp/hybrid）、E2（共享负载）、E8（第二个模型） | 决策准确率；按模型选拓扑损失的吞吐（regret） | 报告实际值；regret 越小越好 | K2：流水线从没赢过，就写成「模型预测到的负面结果」 |
| C3 实用：一晚跑完基准 | **E3**，E5 作对照 | 精度（逐题配对）、makespan、kWh、J/token | 加权精度与 API 差距 ≥ −3 个点（K3） | K3：跑 `e3_quant_upgrade.sh` 把 2-bit 层升到 3-bit 再测 |
| C4 兄弟采样折扣 | **E2** | U(1)/U(16)，dp | ≥ 2 保留（K4），≥ 3 进摘要 | 删掉 C4 |
| C5 引擎：SSD 流式下的大 batch 吞吐（完整论文） | **E5 h2h** | 端到端吞吐（只数到 EOS）、单请求速度、TTFT、J/token、每千美元吞吐 | 同一台 Air 上 ≥ ds4 的 3 倍，或 ds4 跑不起来（K5） | K5：不写「比现有引擎快」，只报数字；同价位输了就不写同价位更快 |
| 支撑：哪些机制有用 | E4（逐个关闭，重复）、E6（4 种策略 × 2 缓存 × 2 负载） | 配对比值 + 95% t 区间 | 无硬性标准 | 区间包含 1 的机制标为「噪声内」，不能当贡献 |
| 支撑：长上下文 indexer | E7（真实文档、真实 key） | 精确性、真实 key 加速比、TTFT | 所有 index 与穷举完全一致 | 不一致就是 bug，修好前不写 |
| 支撑：热模型 | E9（1 小时长跑） | 稳态步时的预测误差、降速随 C 增大 | 中位误差 ≤ 15% 且方向一致 | 热模型降为观察，不作预测 |

## 3. Kill criteria（提前定好，不事后改）

- **K1**：E1 中位误差 > 25% → 模型只作描述；标题和摘要去掉「predicts」。
- **K2**：E1 里 4-stage 流水线一次都没最快 → 照样报告，这是模型事先预测到的结论（`predictions_e1.json` 已提交）。
- **K3**：E3 加权精度比 API 低超过 3 个点 → 量化升级（§5 E3'）后重测；升级后仍不过，论文明确写出精度代价。
- **K4**：E2 兄弟折扣 < 2× → 删 C4。
- **K5**（只影响完整论文）：E5 h2h 里 ds4 在同一台 Air 上跑得起来，且我们最佳 batch 的端到端吞吐不到它的 3 倍 → 完整论文
  不以「比现有引擎快」为卖点，改讲「内存远小于模型时的大 batch 服务」并给出数字；4 台 Air 输给同价位机器上的 ds4 →
  不写同价位更快。

---

## 4. 开跑前的准备（环境搭建清单）

### 4.1 每台 Mac

1. 仓库在 `~/DeepInfer-Mac`，`.venv` 可用；模型在 `~/models/dsv41-mac`（338 GiB）。`sync_code` 会把控制机的
   `deepinfer_mac/ scripts/ experiments/` 同步过去，所以只需第一次装好。
2. 接电源；关闭低电量模式；暂停 Time Machine；在「系统设置 → Spotlight → 搜索隐私」里排除 `~/models`；
   退出其他应用。脚本用 `caffeinate -is` 防睡眠。
3. 时钟同步：`sudo sntp -sS time.apple.com`（preflight 要求 4 台时钟差 ≤ 2 s 量级）。
4. Thunderbolt mesh 地址与 `config.sh` 一致：`HOSTS_IP=192.168.2.1–.4`，`HOSTS_SSH` 中控制机自己写 `LOCAL`。
   从控制机到其他 3 台 `ssh -o BatchMode=yes` 免密可达。网络变了就写 `experiments/config.local.sh`（不进 git）。
5. 集群是异构的：.2 是 M3，.3 是 m4_dev，其余 M4。E0 会测出每台的步时系数（`results/e0_hosts.json`），模型据此修正；
   某台比中位数慢 10% 以上会被标出来，论文里要写明集群异构。

### 4.2 控制机（.3，`HOSTS_SSH` 里的 `LOCAL`）

```bash
cd ~/DeepInfer-Mac
uv pip install datasets                                   # 一次
huggingface-cli login                                     # GPQA 是 gated 数据集，先在 Hub 上同意条款
.venv/bin/python experiments/datasets.py --pool 19000     # pool.jsonl（吞吐用）+ eval_mix.jsonl（评测用）
.venv/bin/python experiments/datasets.py --only '' --long 4 --long-min-chars 600000   # E7 的长文档（也可由 E7 自己做）
```

本机自检（不占集群，1 分钟）：

```bash
experiments/tests/smoke_tiny.sh                           # tiny 随机模型走完 single / 2-rank pipeline / 打分 / routing / collect
.venv/bin/python -m pytest -q experiments/tests/test_analysis.py   # 分析代码的单元测试（20 个）
```

两者都应以 `smoke OK` / `20 passed` 结束。

### 4.3 其他准备

- **API 参考答案（E3）**：`export DEEPSEEK_API_KEY=...`，只从环境变量读，不写进任何文件。不占集群，可以随时先跑：
  `experiments/e3_quality.sh reference`。注意记录 API 当天映射到的模型版本（每行都存了 `model` 字段）。
- **外部引擎（E5 h2h）**：在 `E5_HOST`（默认是控制机）上装 ds4 并下载 V4.1 Q2，第一周搭环境时做，不要和测量重叠：

  ```bash
  git clone https://github.com/antirez/ds4.git ~/ds4 && cd ~/ds4 && make
  ./download_model.sh ds41f-q2          # 341 GiB → gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf
  cd ~/DeepInfer-Mac && cp experiments/e5_engines.example.json experiments/e5_engines.json
  ```

  `e5_engines.json` 里保留 `ds4_air`，填 `mac_price_usd`（一台 Air 的价格）和 `note`（ds4 commit、Air 型号、价格来源与日期）。
  可选的同价位机器（`ds4_128g`：128 GB、SSD 流式；`ds4_256g`：256 GB 以上、权重常驻）要装好 ds4、下载同一个 GGUF、
  从控制机免密 ssh，填 `ssh`、`base_url`（控制机能访问到的地址）、`price_usd`。没有就删掉这两项，脚本照常跑。
  llama.cpp、flash-moe 只有确认能加载 DeepSeek-V4.1-Flash 时才加，否则论文写明为什么没比。
- **磁盘**：`E5_HOST` 要同时放我们的 338 GiB 和 ds4 的 341 GiB，先 `df -h ~` 确认空间；E5 跑完可删 ds4 的 GGUF。
  E3' 量化升级每台需约 100 GB（只有 K3 触发才需要）；E8 转换机需约 270 GB（原始文件放外置盘则 140 GB），
  其余每台 40 GB。各脚本的 `space` 阶段会检查。`E5_HOST` 和 E8 的转换机 `QWEN_HOST` 默认都是控制机，磁盘不够时把
  `E5_HOST` 设成另一台 M4（不要选 M3 那台，h2h 的单机数字会代表整个集群的机型）。
- **下载不要和测量同时进行**：E8 下载/转换、E3' 转换都很吃 SSD 和网络，安排在两轮测量之间或第一周搭环境时。

---

## 5. Runbook（按顺序）

总集群时间约 85 小时，加上下载转换。每个脚本都能断点续跑：已完成的 tag（`manifest.json` 里 `status: ok`）会被跳过；
`Ctrl-C` 会杀掉所有 Mac 上的作业。全程日志在 `results/SUITE.log`。

### E0 冒烟与标定（约 9 h）

```bash
experiments/e0_smoke.sh            # = preflight + hosts + sharded + limits + cal
```

- **preflight**：4 台代码哈希、mlx/Python/macOS 版本、`layout.json` 哈希一致，模型文件大小对得上布局，电源、磁盘、
  swap、时钟、mesh 连通、prompt 文件齐全。任何 PROBLEM 都要先修。
- **hosts**：4 台同时跑同一个 64 行 greedy 作业 → `results/e0_hosts.json`（步时系数、跨机 token 一致性）。
- **sharded**：2/4-stage 流水线 sharded prefill 开/关，再加一组「关、但 prefill 重新分批」作为噪声底。重复跑是逐位
  一致的，只有改变 batch 组成才会让 greedy token 漂移，所以噪声底必须是重新分批，而不是简单重复。
  FAIL 时在 `config.local.sh` 里加 `EXTRA_ENV="PIPE_SHARDED_PREFILL=0"`。
- **limits**：prefill chunk、每台最多几行（KV 按 `QUALITY_STEPS` 和 64 步各测一次）、各拓扑最大缓存 →
  `results/e0_limits.json` 和 `results/config.local.suggested.sh`。**检查后复制进 `experiments/config.local.sh`。**
- **cal**：8 个单机 batch（含兄弟采样）+ 2 个 hybrid，带路由 trace → `working_set.py calibrate` + `predict` →
  `experiments/model/params.json`、`experiments/model/predictions_e1.json`。

**预注册（必须）**：

```bash
git add experiments/model/params.json experiments/model/predictions_e1.json
git commit -m "E1 pre-registration"
```

E1 启动时会检查这个文件已提交且未改动（`FORCE=1` 可跳过，但论文就不能说预注册）。

### E1 部署矩阵（约 22 h）—— 论文主图

```bash
experiments/e1_deploy_matrix.sh plan      # 只打印要跑什么、预计多久
experiments/e1_deploy_matrix.sh           # main + seeds + maxcache + validate
```

- C = 64 / 256 / 1024 / 4096 × {dp, pp, hybrid}，每行一个不同的 prompt，greedy，64 步（C=4096 为 48 步）；
  C=256、1024 再用两组新 prompt 重复（seeds）；各拓扑在自己能用的最大缓存下再跑一遍（maxcache：stage 层数少，
  能给缓存更多内存）。
- 产出：`results/summary_e1.jsonl`、`experiments/model/validation_e1.json`（逐 run 误差、K1、决策准确率、regret、K2）、
  `results/fig_e1_pareto.{png,pdf}`、`results/routing_stats_e1.json`。
- **通过**：所有 run `status: ok`；K1 ≤ 25%。决策准确率和 regret 无论多少都报告。

### E2 负载（约 12 h）

```bash
experiments/e2_workload.sh
```

- C=256，S = 1/4/16/64 个兄弟采样，dp 与 pp，T=1.0；外加 S=16、T=0.6。256 步，全程路由 trace。
- 产出：`results/summary_e2.jsonl`、`experiments/model/validation_e2.json`、`results/e2_siblings.json`（含 K4）。
- **通过**：误差按 K1 同样报告；K4 决定 C4 去留。

### E3 质量与成本（run 约 7 h；reference 走 API）

```bash
export DEEPSEEK_API_KEY=...                # 只用于 reference 阶段
experiments/e3_quality.sh                  # run + reference + score + majk
SCORE_EXEC_CODE=1 experiments/e3_quality.sh score   # 需要给 HumanEval 打分时（会执行模型写的代码）
```

- 全部约 3.2K 道题按 dp 分给 4 台，greedy，prompt 不截断，`QUALITY_STEPS` 个 token（默认 768），每台每轮最多
  `QUALITY_ROWS` 行（E0 limits 给出）。majk：GSM8K、MATH-500 各 128 题 × 8 个采样（T=0.6）。
- 产出：`results/e3_base.score.json`（逐数据集精度、与 API 配对差值）、`results/e3_base.cost.json`（wall/busy makespan、
  kWh、J/decoded token、J/useful token、**K3**）、`results/e3_majk.summary.json`。
- **通过**：K3 不触发。逐数据集差值和 finish rate 无论多少都报告。

**E3'（仅当 K3 触发）量化升级**：把 15 个 2/2/3-bit 专家层（4–7、9–13、15–19）重转成 3/3/3，用 APFS 克隆，每台只多约 89 GB。

```bash
experiments/e3_quant_upgrade.sh            # space + convert（控制机，按带宽算要几小时，可续传）+ distribute + verify
VARIANT=q3 MODEL_DIR='~/models/dsv41-mac-q3' experiments/e3_quality.sh run    # 引号必须保留：由各台 Mac 自己展开 ~
VARIANT=q3 experiments/e3_quality.sh score
```

### E4 机制消融（约 10 h）

```bash
experiments/e4_waterfall.sh
```

- 单机：完整引擎、每个机制单独关闭、全部关闭，共 9 个配置；拉丁矩形安排，每个配置在每台 Mac 上各跑一次，
  机器差异和时间漂移在配对比值里抵消。流水线：只在流水线里起作用的机制，C=1024，两次交错重复。
- 产出：`results/e4_single.json`、`results/e4_pp.json`、`results/fig_e4_ablation.{png,pdf}`。
- **通过**：无硬性标准。区间包含 1 的机制在论文里写「在噪声内」。

### E6 替换策略 A/B（约 8 h）

```bash
experiments/e6_policy_ab.sh
```

- lru / cycle（我们的）/ decayed LFU / 按层均分，缓存 3.0 和 4.5 GB，负载 dist（256 个不同 prompt）和 sib16；
  拉丁方安排。再用 trace 回放所有策略和 Belady MIN（离线最优），看任何在线策略还剩多少空间。
- 产出：`results/e6_live.json`、`results/fig_e6_policies.*`、`results/e6_replay_{dist,sib16}.json`。
- **通过**：无硬性标准。cycle 只有在区间不含 1 且优于 LFU/partition 时才能当贡献；否则论文只保留「LRU 在层循环访问下
  崩溃」这个机制解释。

### E9 热（约 3 h）

```bash
experiments/e9_thermal.sh
```

- 两轮，每轮约 1 小时 decode，冷启动。第 0 轮 Mac 0、1 跑 C=64，Mac 2、3 跑 C=`QUALITY_ROWS`；第 1 轮互换。
  步数由 E0 标定步时算出（`E9_STEPS_SMALL` / `E9_STEPS_LARGE` 可覆盖）。
- 产出：`results/e9_thermal.json`、`results/fig_e9_thermal.{png,pdf}`。E9 不拟合任何参数。
- **通过**：稳态步时中位误差 ≤ 15%，且实测降速 T∞/T0 在大 batch 时更大（与模型方向一致）。

### E5 基线与正面对比（小模型约 4 h；h2h 约 6–8 h）

```bash
experiments/e5_baselines.sh                # setup + small + smallmajk + h2h + analyze
experiments/e5_baselines.sh h2h            # 只跑正面对比（完整论文的主表）
```

- **小模型**（默认 Qwen3-30B-A3B 4-bit，能放进内存）跑同一整套基准，看「换个小模型」是否就够了；小模型 maj@8 对比
  大模型 greedy（相同时间预算）。
- **h2h**：所有 run 用同一个文件 `data/e5_h2h.jsonl`（不同的 GSM8K 题）的前缀，每条请求 `H2H_TOKENS`=256 个新 token，
  greedy，不开 thinking：
  - 我们，`E5_HOST` 一台：batch 1（`LLM.stream`）和 `H2H_BATCHES`（默认 8/64/256，再加 E0 给出的 `QUALITY_ROWS`）。
    没设 `QUALITY_ROWS`、`H2H_BATCHES` 里也没有 ≥ 1024 的档时，h2h 拒绝启动；
    否则 K5 只能在 batch 256 判，而那里的优势刚好在 3 倍附近；
  - 我们，4 台：dp 和 pp，`H2H_CLUSTER_C`（默认 256、1024）；
  - `e5_engines.json` 里的每个引擎、每个并发档（ds4 默认 1 和 8）：脚本启动它的 server（`--batched-session N`），
    等到能应答，先发一个不计时的短请求，再计时跑，跑完关掉。server 加载失败（比如 24 GB 内存不够）记为失败 run，
    连同 server 日志进结果表。一个 run 超过 `H2H_MAX_WALL_S`（默认 1.5 h）就不再发新请求。
- **口径**：吞吐是端到端的（prefill、排队、解码都算），只数到 EOS 为止的 token。我们的 batch run 固定解码 255 步，
  EOS 之后的 token 不算，所以对我们是偏保守的；ds4 的 completion tokens 本来就停在 EOS。同一台 Air 上的 run 都测整机功率。
- 产出：`results/e5_baselines.json`（`head_to_head` 一节：每个 run 的吞吐、单请求速度、TTFT、J/token、价格、每千美元吞吐、
  前几题的答对率，以及失败 run 的日志尾部）。
- **通过**：K5 只决定完整论文怎么写（§1.3），结果无论如何照实报告。ds4 单流更快就写更快。

### E7 长上下文 indexer（约 3 h，单机）

```bash
E7_HOST=2 experiments/e7_indexer.sh        # 只占一台 Mac；可在其他 3 台空闲时跑
```

- 真实文档的 prefill（32K/64K 开关交错，128K，另两篇 64K），保存每个 indexer 层最后一个 chunk 的真实输入；
  在这些输入上对比穷举 indexer 与 FlashIndexer，并用按每层 key 统计量拟合的 Gaussian key 作对照。
- 产出：`results/e7_summary.json`（TTFT 开/关、真实 key 加速比、Gaussian/真实 的高估倍数）。
- **通过**：真实输入上所有被选 index 与穷举一致。512K–2M 只能标为合成压力测试。

### E8 第二个模型：Qwen3-235B-A22B（下载转换数小时；run 约 3–4 h）

```bash
experiments/e8_qwen235b.sh                 # = space + download + convert + distribute + run + analyze
experiments/e8_qwen235b.sh download        # 也可以分阶段：download / convert 放在不测量的时段
```

- 124 GiB，约为单机内存的 5 倍。单机 batch 16/64/256；4-stage 流水线 C=64/256/1024。复制拓扑由单机 C/4 的结果乘以
  E0 主机系数估算（只有转换机有完整模型），论文里标为估算。
- 产出：`results/e8_qwen235b.json`。
- **通过**：无硬性标准；报告交叉点方向是否与 E1 一致。

---

## 6. 决策树

```
E0 preflight 有 PROBLEM ─────────────→ 修好再跑；不要带病开 E1
E0 sharded FAIL ─────────────────────→ EXTRA_ENV="PIPE_SHARDED_PREFILL=0"，E1 流水线 prefill 变慢但结果干净
E0 某台被标为慢 ──────────────────────→ 保留，主机系数进模型；论文写明异构
预测已提交？否 ───────────────────────→ 先提交，再开 E1
E1 K1 不过（>25%）────────────────────→ 模型降级为描述；主线改为「测量研究 + 规则」；检查是哪类 run 偏差大
E1 K2（流水线从不最快）────────────────→ 照写，标题改成 "Replicate, Don't Pool"
E1 regret 大但 K1 过 ──────────────────→ 看 ρ 接近 1 的点：模型误差小于两种拓扑的差距时规则才可靠；论文按此表述
E2 K4 < 2 ────────────────────────────→ 删 C4；E2 只作模型的又一组验证
E3 K3 触发 ───────────────────────────→ E3'；q3 仍不过 → 论文写精度代价，并给出 q3 的吞吐代价（E3' makespan）
E5 K5 触发 ───────────────────────────→ 完整论文改讲「内存远小于模型时的大 batch 服务」，对比表照登；HotOS 不受影响
E5 ds4 在 24 GB 上起不来 ─────────────→ 失败日志进论文；同价位对比（128 GB / 256 GB Mac）就成了主对比，尽量借到一台
E4/E6 某机制在噪声内 ──────────────────→ 移出贡献列表，放附录
E7 真实输入不精确 ────────────────────→ 是 bug，修复后重跑；修好前论文不写 indexer
E9 不过 ───────────────────────────────→ 热模型只作观察；E1 的预测仍用（短 run 受热影响小，E9 会给出量级）
```

## 7. 时间线（今天 2026-12-15，目标 HotOS，截止日以官方 CFP 为准，暂按 2027-02-01）

| 周 | 日期 | 集群 | 其他 |
|---|---|---|---|
| 1 | 12-15 → 12-21 | 搭环境、本机自检、**E0**、**提交预注册** | 准备数据、API reference（不占集群）；在 E5_HOST 上装 ds4、下载 V4.1 Q2；如磁盘够，先下 E8 |
| 2 | 12-22 → 12-28 | **E1**、**E2** | 看 K1/K2/K4，决定标题和主图 |
| 3 | 12-29 → 01-04 | **E3**（必要时 E3'）、**E4** | 起草方法和模型两节 |
| 4 | 01-05 → 01-11 | **E6**、**E9**、**E5**、**E7** | 出主图 |
| 5 | 01-12 → 01-18 | **E8**；补跑失败项 | 全文初稿 |
| 6 | 01-19 → 01-25 | 只补跑 | 内部模拟审稿（按 WRITING.md §6 的问题清单），改稿 |
| — | 01-26 → 02-01 | — | 缓冲、投稿 |

HotOS 之后写完整系统论文投 SOSP '27（约 4 月）或 EuroSys '28（约 5 月）：以引擎为卖点，主表是 E5 h2h，working-set 模型
作设计原理和配置器，加上通过 E4/E6 的设计贡献、E8 泛化、E9 热；E7 indexer 放附录（结构、K5 和入选规则见 §1.3）。
同价位机器（128 GB 或 256 GB Mac）要在 3 月前借到，h2h 的同价位部分在 HotOS 投出后补跑即可。

## 8. 结果文件 → 论文

| 文件 | 论文里的位置 |
|---|---|
| `experiments/model/predictions_e1.json`（已提交）+ `validation_e1.json` | 图 1：预测 vs 实测（预注册）；正文中位误差、决策准确率、regret |
| `validation_e1.json` 的 picks + `existing_fit.json` 的 ρ | 图 2：ρ = pp/dp 随 C 变化，分 distinct / shared，曲线为预测、点为实测 |
| `results/fig_e1_pareto.*` | 图 3：吞吐–TPOT Pareto |
| `results/e2_siblings.json`、`validation_e2.json` | 图 4（或文字）：兄弟采样与 working set；C4 |
| `results/e3_base.cost.json`、`e3_majk.summary.json`、`e5_baselines.json` | 表 1：精度（vs API）、makespan、kWh、J/token；小模型对照 |
| `e5_baselines.json` 的 `head_to_head` | 完整论文主表：同一台 Air 上我们（batch 1…最大）对 ds4（1/8 会话），4 台 Air 对同价位机器；HotOS 里一句话 |
| `results/e4_*.json`、`e6_live.json`、`e6_replay_*.json` | 图 5：消融森林图；策略对比（完整论文） |
| `results/e7_summary.json` | 表：indexer 真实 vs Gaussian（完整论文） |
| `results/e8_qwen235b.json` | 段落：第二个模型上的交叉点方向（完整论文） |
| `results/e9_thermal.json` | 附录图：1 小时热漂移 |
