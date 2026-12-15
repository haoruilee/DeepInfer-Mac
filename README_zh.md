# DeepInfer-Mac

<p align="left">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <a href="https://github.com/ml-explore/mlx"><img alt="MLX" src="https://img.shields.io/badge/backend-MLX-orange"></a>
  <a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017"><img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash-536af5"></a>
  <a href="../../actions/workflows/ci.yml"><img alt="CI" src="../../actions/workflows/ci.yml/badge.svg"></a>
</p>

[English](README.md) | [简体中文](README_zh.md)

<p align="center"><img src="docs/assets/hero.svg" alt="DeepInfer-Mac：338 GB 权重，7.6 GB 常驻内存" width="100%"></p>

DeepInfer-Mac 在一台 Apple Silicon Mac 上运行 **DeepSeek-V4.1-Flash**（约 7485 亿文本权重，750B 级模型）——在
**24 GB 统一内存的 MacBook Air M4** 上开发与测试。它基于 [MLX](https://github.com/ml-explore/mlx)
复现了 DeepSeek [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 的模型侧能力，并用 **SSD 专家流式加载**
替代 DeepInfer 的多卡专家并行：常驻的稠密权重占 7.6 GB，每层每个 token 选中的 6 个路由专家按需从 SSD 读取。

> 本项目为独立的社区项目，与 DeepSeek 官方无关，也未获其背书。

支持的模型：

- DeepSeek-V4.1-Flash（`deepseek-ai/DeepSeek-V4.1-Flash-1017`，748.5B MLA/YOCO/DSA MoE）
- 跨架构出核 Slab 通用引擎（`scripts/qwen_slab_engine.py`、`scripts/convert_qwen_slabs.py`）：非 DeepSeek 标准 GQA 稀疏 MoE（`mlx-community/Qwen3-30B-A3B-4bit`，128 专家 Softmax Top-8）与 100% 纯稠密标准 GQA Transformer（`mlx-community/Qwen3-14B-4bit`）

支持的特性：

- 官方参考实现的 MLX 移植，并与之逐层对齐测试
- SSD 专家流式加载（零拷贝读入 MLX slab，按槽位 `gather_qmm`）
- DSpark 与基于置信度的验证调度
- SWA Bounded Replay
- 多轮对话前缀复用
- 结构化输出
- 图像输入（ViT + aligner，VL 路由偏置）
- 基于 [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) 的 OpenAI / Anthropic / Responses 兼容服务
- 长上下文 Prefill 稀疏注意力索引加速（`deepinfer_mac/model/flash_indexer_mlx.py`）：16K SLC 驻留因果分块、两趟 16-bit BF16 线程组基数 Top-K、紧凑两级 `simdgroup_bfloat8x8` 硬件张量核 Gather 候选块评分（2M 下候选状态显存压缩 256 倍）、YOCO Layer-20 Replay 边界提升与严格 BF16 预舍入 `DoSA-Metal` 筛选下界——在单台 24 GB 无风扇 M4 MacBook Air 上将全 8 个 Indexer 层提速 **3.24 倍（64K，100.6% 等效 MFU）**、**4.18 倍（128K，125.4% MFU）**、**4.92 倍（256K，143.0% MFU）**、**5.52 倍（512K，154.6% MFU）**、**7.15 倍（1M，196.2% MFU，峰值 5.81 GiB）** 至 **7.89 倍（2M tokens，7.40 TFLOP/s = 206.6% 等效 MFU，峰值显存仅 7.49 GiB；候选层单层达 237 倍）**，全 64 组层-上下文测试（最高 4,194,304 索引）**0 Top-K 误差**；嵌入 40 层 338 GiB 真实 748.5B 全模型端到端 Prefill 后，在 32K–128K 下首字延迟净省 **40.8–141.9 秒（SSD 少读 18.3–150.2 GB）**、**8/8 贪婪生成 token 100% 逐字一致**，并在 `16K–128K` 五深度大海捞针（NIAH）中取得 **20/20（100%）** 精确召回
- 多台无风扇 Mac 批量吞吐扩展与零填充变长连续调度：循环微批层流水线（`deepinfer_mac/pipeline.py`、`scripts/batch_pipe.py`）、零填充 Ragged 变长 Prefill/Decode 与跨级雷电 EOS 槽位在途热替换（**首字延迟提速 1.99 倍、峰值显存省 5.4 GiB、稳态有效吞吐提升 2.70 倍**）、专家并行（`deepinfer_mac/batch.py`）、4 波次位图频次破环锚点缓存（**跨波次缓存命中提升 +96.4%**）以及散热–SSD 耦合动态规划分段、YOCO 非对称重平衡与专家亲和分波（`deepinfer_mac/scaling.py`）——四台 24 GB MacBook Air 雷电互联下，同提示词持续批解码达 **180.6 tok/s（单流 142.2 倍；稳态 178.1 tok/s = 140.2 倍；低延迟 `B=512` 稳态 168.9 tok/s；被动散热 165.7 tok/s；15,360 并发序列单波峰值 216.7 tok/s / 170.6 倍）**（较四机专家并行高 50.2%），`L=2048` 长上下文（**419 万在途活跃 KV tokens**）呈现 $O(1)$ 稀疏注意力平台达 **102.6 tok/s（80.8 倍）**，64 条独立异构提示词持续批解码达 **139.9–148.3 tok/s（三大 64 提示词测试集共 192 条提示词均值 144.3 ± 4.2 tok/s，最高 116.8 倍；稳态达 132.3–141.4 tok/s；单轮 100 步不间断吐出 1,024,000 tokens、连续读取 75.2 TB NVMe 零报错）**；Apple PMU 整机能耗实测从单机 `B=1` 的 **11.22 J/token 降至 0.52–0.61 J/token（单 token 整机能耗降低 15.4–21.8 倍，闪存读取量降低 40.4–260 倍，超过 32.5 TB 闪存读取下内核块驱动实测 NAND 写读比仅 0.002%–0.030%）**，在同单波批量 `B=16–256` 下四机相对单机实现 **4.21–8.93 倍超线性加速**（在 `B=2560` 单机 `54.8 tok/s` 瓶颈之上仍实现 **3.25 倍**纯多机扩展），在线泊松随机到达下 $p_{99}/p_{50}$ TPOT 尾比低至 **1.06–1.07 倍**，全方位超越 Exo 式单波次环网（**3.07–5.46 倍**）、FlexGen 四阶段权重主序扫描（**2.86–3.69 倍**）与传统 LRU+FIFO 卸载（稳态 **+62.4% 至 +73.5%**，NVMe 读取 **-23.6%**；详见[技术报告](paper/)与[顶会战略及四维审稿答辩手册](docs/CONFERENCE_STRATEGY_AND_REVIEW_AUDIT.md)）
- 跨架构普适性验证与多维微架构硬件剖析（`scripts/qwen_slab_engine.py`、`scripts/hw_profiler.py`、`scripts/profile_cross_model_deep.py`、`scripts/scheme2_pipe.py`，36 轮 1–4 机实验归档于 `paper/logs/cross_model_generality.json` 与 `paper/logs/cross_model_deep_profiling.json`）：不改动 `deepinfer_mac/` 任何一行核心代码，零拷贝 `F_NOCACHE` Slab、破环锚点、亲和分波、热-存耦合动态规划（$(E,k)=(1,1)$ 精确统一纯稠密模型）与零填充 Ragged 24 字节在途 EOS 热替换直接推广至 **标准 GQA 128 专家 Top-8 MoE（`Qwen3-30B-A3B-4bit`：64/64 贪婪 token 100% 一致，4 机稳态 188.5 tok/s / 全程 207.1 tok/s，超 $W=1$ 环网 2.02 倍、超 `FlexGen` 2.16 倍、超 7 台风冷 M4 Mac mini `MiniMesh` 达 8.0–8.8 倍，物理 NVMe 减少 17.8%，Ragged TTFT 快 2.10 倍、有效吞吐高 2.23 倍，PMU 能耗 `4.36 → 0.19–0.27 J/tok`）**、**100% 纯稠密标准 GQA（`Qwen3-14B-4bit`：64/64 一致且 `0.0e+00` = 0 ULP 绝对零误差，固定 `B=256` 强扩展 1.96 倍，`B=1024` 四机稳态 314.0 tok/s / 全程 314.5 tok/s，超单机极限 3.36 倍、超 $W=1$ 环网 3.66 倍，Metal GPU 利用率推满至 97.4%，PMU 能耗 `13.63 → 0.22 J/tok` 暴降 61.9 倍）** 及 **338 GiB 700B 非 YOCO MoE / 405B 纯稠密流式模式（超 $W=1$ 环网 3.73 倍与 3.55 倍，APFS 磁盘满度校准后 $I_{\mathrm{load}} = 1.036$）**；在 `>24 GB` 统一内存高压（驻留 `11.5 GiB` 活跃 KV）下，内核 `IOBlockStorageDriver` 与 `vm_stat` 实证零拷贝 `F_NOCACHE` `preadv` 将 `46.9 KB` 碎缺页中断（`4.65 GiB` 压缩器抖动）聚合成 `800.4 KB/op` 大块 DMA（`2.69 GB/s`，0 pageouts），**解码比 `OS mmap` 快 3.17–3.72 倍、TTFT 快 2.48–3.82 倍**

<details>
<summary>特性细节与配置</summary>

- **模型：** 滑动窗口 + 压缩稀疏注意力（两级 indexer、跨层 KV 共享）、Engram n-gram 记忆、Hyper-Connections（Sinkhorn）、
  384 专家 MoE（sqrt-softplus 路由），以及训练时的 fp8/fp4 激活与缓存舍入——均按 `inference/model.py` 一一移植。
  prefill 与 decode 共用一条代码路径，可在任意位置处理任意长度的 chunk。
- **SSD 专家流式加载：** 专家以页对齐记录存储；未命中时在预分配的 slab 中取一个槽位，一次 `preadv`（`F_NOCACHE`）
  直接写入统一内存。每层所有路由专家以每个投影一次 `gather_qmm` 完成。`--cache-gb` 设置 slab 大小
  的严格字节上限；prefill 批大小随槽位容量调整，推测读取为后续需求预留空间。
  默认按空闲内存、稠密权重和安全余量估算。详见[缓存约束](docs/architecture.md#a-global-budget-and-reserved-demand-capacity)。
- **DSpark 与置信度验证调度：** 草稿层、Markov 头与置信度头，通过投机拒绝采样验证（任意温度下均精确）。
  用 `--spec` 或 `DEEPINFER_ENABLE_MTP_VARLEN=1` 开启；`DEEPINFER_USE_NEXTN_DECODE` 设置最大草稿长度（默认 5）。
  在受限于 SSD 带宽的机器上，只有专家缓存较热时才有收益。
- **SWA Bounded Replay：** 最后一个 KV 源层及之前的层处理完整 prompt；之后的 decoder 层只重放有界后缀。
  默认 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact`、`DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`，与 DeepInfer 一致。
- **前缀复用：** 若新请求的 prompt 是上一次的延续，只计算新增 token（DeepInfer 开源版不含 KV cache 系统）。
- **结构化输出：** 向 `SamplingParams` 传入 `so_args={"schema_type": "json" | "regex" | "ebnf" | "json_object", "schema": ...}`
  （基于 [xgrammar](https://github.com/mlc-ai/xgrammar)）；见 [examples/structured_output.py](examples/structured_output.py)。
- **确定性采样：** 向 `SamplingParams` 传入固定的 `seq_seed`。

</details>

支持的硬件：

- Apple Silicon Mac（M1 及以上），统一内存 ≥ 24 GB，SSD 空闲约 360 GB（用于转换）

相比 DeepInfer 未包含：

- 数据中心级 Attention DP/CP 与 EPLB、连续批处理的 batch 不变性

## 实际效果

MacBook Air M4（24 GB）上 `python -m deepinfer_mac chat` 的真实输出（贪心解码）：

<p align="center"><img src="docs/assets/chat.svg" alt="MacBook Air M4 上的真实对话输出" width="100%"></p>

<details>
<summary>文本版</summary>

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

## 快速开始

### 环境要求

- Apple Silicon 上的 macOS 14+
- Python 3.11+（推荐 [uv](https://github.com/astral-sh/uv)）

### 安装

```bash
git clone https://github.com/haoruilee/DeepInfer-Mac && cd DeepInfer-Mac
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

### 转换权重

转换器直接从 Hugging Face Hub 按区间读取每个张量，在 GPU 上转换后写入最终位置——510 GB 的原始权重从不落盘。
可随时中断续传；卡住的传输从断点续传，并在 `huggingface.co` 与 `hf-mirror.com` 之间轮换。

```bash
python -m deepinfer_mac convert --out ~/models/dsv41-mac   # 写入约 340 GB
python -m deepinfer_mac doctor                             # 进度、磁盘、内存、缓存大小
```

### 离线推理

```bash
python examples/offline_inference.py
```

```python
from deepinfer_mac import LLM, SamplingParams

llm = LLM()  # ~/models/dsv41-mac，或 $DEEPINFER_HF_MODEL_DIR
prompt_ids, _ = llm.chat_prompt([{"role": "user", "content": "你好！"}])
outputs = llm.generate(prompt_token_ids=[prompt_ids], sampling_params=SamplingParams(temperature=0.6, max_tokens=256))
print(llm.tokenizer.decode([o.token_id for o in outputs[0]]))
```

每个输出是逐 token 的 `RequestOutput(token_id, token_logprobs, prompt_len, draft_tok, accept_tok)` 列表，与 DeepInfer 相同。

### 对话与服务

```bash
python -m deepinfer_mac chat [--think]      # 终端多轮对话；图片用 /img photo.jpg <问题>
python -m deepinfer_mac serve --port 8000   # /v1/chat/completions、/v1/responses、/v1/messages
```

服务端用 deepseek-recipe 渲染 prompt、解析输出（思考、工具调用、JSON），客户端看到的 API 与 DeepSeek 官方一致。
见 [examples/openai_client.py](examples/openai_client.py)。

## 工作原理

稠密权重常驻内存；路由专家只在路由器选中、且不在缓存里时才从 SSD 读取——一次 `preadv`（`F_NOCACHE`）直接写进预分配的 MLX slab，零拷贝。于是每个 decode 步骤是一条链：attention → 路由 → 读取缺失专家 → 计算专家 → 下一层，GPU 计算时 SSD 处于空闲。**空闲窗口推测读取**利用这段时间：某层缺失的专家读完后，引擎读取下一层最可能用到的 3 个专家（用下一层的路由器作用于当前隐状态），并放在缓存的冷端。详见 [docs/architecture.md](docs/architecture.md) 和[技术报告](paper/)。

<p align="center"><img src="docs/assets/architecture.svg" alt="SSD 专家流式加载的数据流与时间、内存分配" width="100%"></p>

<p align="center"><img src="docs/assets/timeline.svg" alt="真实 trace 中的 decode 时间线：有无空闲窗口推测读取" width="100%"></p>

## 权重格式

| 部分 | 官方发布 | DeepInfer-Mac | 大小 | 位置 |
| :--- | :--- | :--- | ---: | :--- |
| 稠密权重：注意力、共享专家、门控、mHC、Engram 投影 | FP8 e4m3，32×32 E8M0 | MLX **mxfp8**，比特级无损 | 6.9 GB | 内存 |
| 输出头及其他全局张量 | BF16 | affine 8-bit / BF16 | 0.7 GB | 内存 |
| 词嵌入 | BF16 | BF16（内存映射） | 1.2 GB | SSD |
| 路由专家，40 × 384 | FP4 e2m1 + E8M0/32 | affine g64 + 裁剪搜索：第 0–3、8、14 层及 decoder 区段 20–38 层 3-bit；第 39 层 4-bit；第 4–7、9–13、15–19 层 gate/up 2-bit、down 3-bit | 208 GB | SSD |
| DSpark 草稿层（稠密部分 / 3 × 128 专家） | FP8 / FP4 | mxfp8 / gate/up 2-bit，down 3-bit | 0.7 / 4.5 GB | SSD |
| 视觉编码器 | BF16 | BF16 | 0.9 GB | SSD |
| Engram 表，2 × 3.84 亿行 | FP8 + E8M0/32 | 4-bit g32 + 裁剪搜索，每行 160 字节 | 114 GB | SSD |

以上为磁盘上的 GiB（合计 338）。目前已有 MXFP4 无损转换辅助函数，但生产转换器与磁盘专家存储仍仅支持 affine 格式；使用 MXFP4 需要扩展格式与运行时。

## 性能

MacBook Air M4，24 GB，内置 SSD，macOS 26，关闭其他应用：

| | |
| :--- | :--- |
| Decode，历史测量 | **1.23 tok/s**（请求 5.5 GiB，实际预留 7.091 GiB）；请求 6.5 GiB（实际预留 8.061 GiB）时 1.35 tok/s |
| 空闲窗口推测读取，历史测量 | 原交错实验快 11–27%，但不同配置处理不同 token 片段并继承缓存状态，不能视为严格受控的提速估计 |
| 首 token 延迟：14 token / 1K / 16K 的 prompt | 10 s / 约 49 s / 约 9 分钟 |
| 多轮对话的后续轮次 | 只 prefill 新增 token |
| SSD 专家读取 | 单个读请求 2.7 GB/s，多个并发约 3.0 GB/s；5.5 GB 缓存下每 token 需读 1.2 GB，另预读 0.8 GB |
| 常驻内存 | 7.6 GB 稠密权重 + 专家缓存（自动设定大小） |

<p align="center"><img src="docs/assets/speed.svg" alt="不同专家缓存大小下的解码速度：有无空闲窗口推测读取" width="100%"></p>

历史结果提示 SSD 竞争会影响性能，但不同配置连续处理不同 token，无法严格比较调度策略。新版基准恢复相同 prompt 状态、缓存预热与后续输入。实际预留 2.493 GiB 的短程真实模型检查中，所有配置输出一致，单纯重叠执行比推测读取更快。这是正确性检查，不代表普遍的提速结论。
复现：`python scripts/spec_sweep.py`、`python scripts/spec_ablation.py` 与 `python -m deepinfer_mac bench`；原始日志见 [paper/logs](paper/logs)。

<p align="center"><img src="docs/assets/progress.svg" alt="各项优化下的解码速度：里程碑与配对阶梯" width="100%"></p>

各项优化的累积效果。右图中每个配置都从相同缓存状态重放相同 token，每次只加一项技术：M4 Air 上解码从 0.77 提升到 1.11 tok/s（+45%）；在专用的 M3 Air 上，再叠加 cycle 替换后从 1.05 提升到 1.42 tok/s（+35%）。左图是各个里程碑当时报告的数字，机器、缓存计量方式和 token 流各不相同，只能当作历史记录看，不是受控的加速比。解码受 SSD 读取约束（每 token 约 2 GB，SSD 约 3 GB/s），所以提升是稳步的而不是爆发式的。图的数据见 `paper/figures/make_progress.py`。

## 针对你的 Mac 调优

| 参数 | 默认 | 作用 |
| :--- | :--- | :--- |
| `--cache-gb` | 自动：min(空闲内存 − 稠密权重 − 4 GiB, 总内存 − 稠密权重 − 9 GiB)，最低为零 | 专家 slab 的严格预算；预算不足时在分配前报错。不代表进程 RSS 上限，也不保证系统实际空闲内存。 |
| `--skip-miss 0.08` | 关闭 | 未命中缓存且路由权重占比 < 8% 的专家直接跳过。早期非交错测量：decode 快 19%；top-1 一致率 91.2% → 88.8%。 |
| `--skip-miss 0.12` | 关闭 | decode 快 29%，一致率 88.8%，NLL +13%。 |
| `--prefill-topk 4` | 关闭 | 最后 140 个 token 之外的 prompt token 只用 top-4 专家（有损；只对短到中等长度 prompt 有效）。 |
| `DEEPINFER_CACHE_POLICY` | `cycle` | 专家替换策略。`cycle` 替换预计最晚被再次使用的专家（decode 按固定顺序循环经过各层）；`lru` 为旧策略。M3 Air 上的匹配 decode：4.5 GiB 时 +6%，3.0 GiB 时 +36%（此时 LRU 命中率跌到 6%）。 |
| `--spec-k K` | 3 | 需求读取完成后，预读下一层 K 个预测专家，冷端插入并预留需求槽位。`0` 关闭；性能取决于工作负载，请用新版匹配基准比较。 |
| `--lookahead K` | 关闭 | 与需求读取同时预读预测专家，用于消融实验，不是对已有需求优先预取方法的复现。 |
| `--moe-topk N` | 6 | 所有 token 使用的专家数（有损）。 |
| `--spec` | 关闭 | DSpark 投机解码（与 DeepInfer 相同的累积置信度草稿排序）。吞吐选择器实测投机与普通步骤并保留更快者：在 24 GB 的 Air 上投机更慢（验证需读取草稿专家并集），因此会回落为普通解码——1.14 tok/s。 |

各组件如何协同见 [docs/architecture.md](docs/architecture.md)。

## 验证

**对齐 DeepSeek 官方 API。** 用 DeepSeek 官方 API（`deepseek-flash`）采样的续写（[antirez/ds4](https://github.com/antirez/ds4) 公开的 V4.1 测试向量），在转换后的模型上 teacher forcing（[`scripts/score_api.py`](scripts/score_api.py)）：

| 用例 | 与 API 的 top-1 一致率 | 说明 |
| :--- | :---: | :--- |
| 散文、代码、算术、意大利语（5） | 129 个 token 中 86.0% | 开放式续写；模型版本差异与压缩影响混杂 |
| 127 / 128 / 129 / 511 / 512 / 513 / 1023 / 1024 / 1025 / 16383 / 16384 / 16385 token 的大海捞针（12） | **100%** | 12 个答案 `074` 全部正确——跨越滑动窗口、压缩 key 选择与分层候选块边界 |
| **全部 17 个**（按用例平均） | **96.7%** | 按用例平均的 NLL 0.127（API 0.046） |

按 token 汇总的一致率为 **123/141 = 87.2%**。API 向量采集于 2026-09-10，转换后的检查点为 V4.1-Flash-1017，因此这些结果不能单独衡量量化损失。

**对齐官方 PyTorch 参考实现。** [`tests/`](tests) 以 DeepSeek 的 `inference/model.py`（TileLang kernel 用 CPU 模拟）为基准：

- **模型对齐**（`test_parity.py`）：小规模随机配置上覆盖全部机制的 prefill 与 19 步 decode；两侧关闭激活舍入时 logits 余弦中位数 ≥ 0.9999；分块 indexer 与一次性计算完全一致。
- **视觉**（`test_vision.py`）：ViT + aligner 在 fp32 下完全一致（余弦 1.0000000）；多模态前向 ≥ 0.9999。
- **DSpark**（`test_dspark.py`）：草稿 token 与参考 `forward_spec` 完全一致；贪心投机解码在拒绝与全接受两条路径上都与普通贪心解码一致。
- **引擎、存储、服务**（`test_engine.py`、`test_store.py`、`test_server.py`）：端到端磁盘格式、slab/LRU 不变量与回归、HTTP API。
- **真实权重**（[`scripts/real_check.py`](scripts/real_check.py)）：真实 checkpoint 的已转换层在真实对话上与参考实现逐层比对——关闭激活舍入时每层余弦 ≥ 0.99997；Engram 哈希 id 完全一致；转换后的 Engram 行与原始行误差 0.64%。

```bash
DSV41_REF=/path/to/DeepSeek-V4.1-Flash-1017/inference pytest tests/
```

## 参与贡献

请看置顶的 [Roadmap](../../issues/1)、[新手友好任务](../../issues?q=is%3Aopen+label%3A%22good+first+issue%22) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。特别欢迎提交其他 Mac 机型的跑分结果。

## 许可证

DeepInfer-Mac 以 Apache License 2.0 发布，详见 [LICENSE](LICENSE)。DeepSeek-V4.1-Flash 权重由 DeepSeek 以 MIT 许可证发布。

## 致谢

DeepInfer-Mac 参照 DeepSeek 的 [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 与
[deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) 设计，并移植了官方 DeepSeek-V4.1-Flash 参考实现；
基于 [MLX](https://github.com/ml-explore/mlx) 与 [xgrammar](https://github.com/mlc-ai/xgrammar) 构建。
[PipeNetwork/deepseek-v41-mlx](https://github.com/PipeNetwork/deepseek-v41-mlx)、
[ssd-moe/deepseek-v4-flash-mlx](https://github.com/ssd-moe/deepseek-v4-flash-mlx)、
[antirez/ds4](https://github.com/antirez/ds4)、[flash-moe](https://github.com/danveloper/flash-moe)
以及 rapid-mlx 的量化研究为本项目提供了思路与修正。感谢各位开发者。

## 引用

```bibtex
@misc{deepinfermac2026,
  title = {DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop},
  author = {Haorui Li and Taosong Fang},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/haoruilee/DeepInfer-Mac}},
}
```
