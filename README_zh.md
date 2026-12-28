# DeepInfer-Mac

<p align="left">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <a href="https://github.com/ml-explore/mlx"><img alt="MLX" src="https://img.shields.io/badge/backend-MLX-orange"></a>
  <a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017"><img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash-536af5"></a>
  <a href="https://arxiv.org/abs/2610.36564"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.36564-b31b1b.svg"></a>
  <a href="../../actions/workflows/ci.yml"><img alt="CI" src="../../actions/workflows/ci.yml/badge.svg"></a>
</p>

[English](README.md) | [简体中文](README_zh.md)

<p align="center"><img src="docs/assets/hero.svg" alt="DeepInfer-Mac：338 GiB 权重仅 7.6 GiB 常驻，四台 Mac 完成百万 token 生成" width="100%"></p>

DeepInfer-Mac 是面向 Apple Silicon 的大模型推理引擎，覆盖单台笔记本到四台物理 Mac 的分层流水线。它在
**24 GB 统一内存的 MacBook Air** 上运行 **DeepSeek-V4.1-Flash**（约 7485 亿文本权重，转换后 338 GiB）。它基于 [MLX](https://github.com/ml-explore/mlx)
复现了 DeepSeek [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 的模型侧能力，并用 **SSD 专家流式加载**
替代 DeepInfer 的多卡专家并行：常驻的稠密权重占 7.6 GiB，每层每个 token 选中的 6 个路由专家按需从 SSD 读取。

同一套存储引擎也支持 **Qwen3-30B-A3B** 和 **Qwen3-14B** 的 4-bit 检查点。驻留 Qwen 适合并发对话与缓存文档问答；
SSD 流式波次适合排队提取和批量生成；DeepSeek 可用于超大模型和离线采样。多个请求在同一层可以共享读入的专家，
因此每 token 的 SSD 成本随行数增大而降低，但计算和 KV 内存仍会增长。

> 本项目为独立的社区项目，与 DeepSeek 官方无关，也未获其背书。

## 当前实测

以下为 24 GB MacBook Air 真实模型实测（最新数据同步自 [55 页论文](paper/main.pdf)）：

| 工作负载 | 实测结果 | 对照条件 |
| :--- | :--- | :--- |
| Qwen3-30B，四台 Thunderbolt Air（40 Gbps） | **358.13 tok/s**（**4.63×**） | **3.03×** 于 FlexGen（`113.87 tok/s`）；开 W3 shadow 达 **355.66 tok/s**（较 wave +4.8%） |
| DeepSeek-V4.1，四台 Thunderbolt Air，cohort | **15.11 / 15.415 tok/s** | 实时补位 cohort（8K KV 线流量缩 **3.55×**）；2.05M token 累计省 **30.0 TB（43.7%）** 闪存读 |
| DeepSeek-V4.1，四机 W5 无损激活压缩 | **13.858 tok/s（+1.3%）** | 线字节 **−28.4%**（0-ULP 精确，2,176/2,176 ID 全同）；GCD ARM64 C 编解码比 NumPy 快 **20.4×** |
| Qwen3-30B，四路 26.9K 共享续写（干净 M4） | **28.47 秒（19.15 GiB）** | 连续 BF16 在 **1,800 秒**处 swap 阻塞（31.7 GiB）；Paged-Q8 峰值压至 **17.78 GiB（0 MB swap）** |
| Qwen3-30B，54,909-token 长文档（干净 M4，Paged-Q8） | **10.70 tok/s（19.22 GiB）** | BF16 prefill 直接 OOM；Q8 完成 `4×64` 续写且 **decode 0.00 MB swap** |
| Qwen3-30B 驻留，32 路续写 | **143.86 tok/s** | 同台 M4、同权重的 MLX-LM 为 130.07 tok/s |
| Qwen3-30B，32 路流式 HTTP | **30.05–30.20 秒** | 调优 llama.cpp 为 46.67–50.21 秒，均生成 4,096 token，权重量化格式不同 |
| Qwen3-30B，128 个 SSD 短答请求 | **17.15 秒** | 默认 16 路为 99.01 秒；512 MiB 专家缓存 |
| Qwen3-30B，单路普通 SSD 续写 | **3.85 / 4.21 tok/s** | 预测前 2.99 / 3.18，ID 全同；加小型神经草稿（1 GiB）达 **4.66 tok/s** |
| DeepSeek-V4.1，真实长前缀与 2M 索引 | **524K @ 16.52 GiB；7.89×** | 有界重放精确续接；**Certified DoSA-Metal** 使 2M token 索引提速 7.89× |
| DeepSeek-V4.1，四机百万 token 连续解码 | **103.6 tok/s** | 64 prompt × 160 采样 × 100 步（共 1,024,000 token）；后半段 90.6 tok/s |
| 四机 W4 远端供体 RAM（L00–L15，2,048 专家） | **−34.1% 本地 SSD** | 硬杀 `kill -9` 供体仍零崩溃完成（16/16 精确 ID）；单供体墙钟相对本地 NVMe 为 0.86–0.87× |

MLX-LM 对照采用同一 4-bit MLX 权重，llama.cpp 对照采用 GGUF Q4_K_M。详见 [arXiv:2610.36564](https://arxiv.org/abs/2610.36564)（[PDF](paper/main.pdf)）、[W1–W5 验收数据](docs/next_gen_acceptance_results.json) 以及 [12 月 17–18 日实验档案](paper/logs/night18/)。

<p align="center">
  <img src="paper/figures/fourmac_qwen_scale.png" alt="四机 Thunderbolt Qwen3-30B 扩展至 358 tok/s（4.63x，FlexGen 的 3.03x）及 Qwen3-14B" width="49%">
  <img src="paper/figures/fourmac_deepseek_cohort.png" alt="四机 DeepSeek-V4.1 双波 cohort 实时补位 15.1 tok/s，2.05M token 节省 30.0 TB 闪存读取" width="49%">
</p>

四机 Thunderbolt 扩展（**Qwen3-30B-A3B** 达 **358.13 tok/s**，为 FlexGen 的 **3.03×**）与 **DeepSeek-V4.1** 双波 cohort（实时补位 **15.11 tok/s**，2.05M token 省 **30.0 TB** 闪存读）。

<p align="center">
  <img src="paper/figures/nextgen_tb_w3_ds.png" alt="四机 Thunderbolt W3 DeepSeek-V4.1 调度对比：cohort 实时 15.4 tok/s 并减少 10.3% 本地 SSD 读" width="49%">
  <img src="paper/figures/nextgen_w5_wire.png" alt="W5 无损 BF16 激活压缩：线流量 -30.1%、0-ULP 精确、GCD ARM64 C 提速 19.7-20.4x" width="49%">
</p>

**W3** 四机 Thunderbolt 调度实测（`cohort` 实时 **15.4 tok/s**，本地 SSD **−10.3%**，100% 精确 ID）与 **W5** 无损 BF16 激活压缩（流量 **−30.1%**，0-ULP 精确，GCD ARM64 C 比 NumPy 快 **20.4×**）。

## 批量生成

使用 `deepinfer-mac batch` 进行 **DeepSeek 离线生成**。单个 prompt 大量短采样时加上 `--coalesce`。
相同前缀只跑一次 Transformer，每个样本仍独立抽取下一个 token。`--rows` 至少等于 `--samples`。内存随不同前缀的数量增长，长生成或高温采样建议从小批量起步。两级采样会改变相同种子下的输出序列。

```bash
python -m deepinfer_mac batch paper/logs/batch_cli_1024x32_m4.prompt.jsonl -o story.jsonl \
  --coalesce --samples 1024 --rows 1024 --max-tokens 12 --temperature 0.6 --seed 42
```

24 GB MacBook Air 上 DeepSeek-V4.1-Flash 的完整运行：

| 配置 | 工作负载 | 同时在跑的行数 | 每行 token 数 | 实测 tok/s |
| :--- | :--- | ---: | ---: | ---: |
| 一台 M4 Air，单路 | 对话 | 1 | | 1.27（decode） |
| 一台 M4 Air，`deepinfer-mac batch`（[日志](paper/logs/batch_cli_1024x32_m4.log)） | 1 个 prompt × 1,024 个样本，温度 0.6 | 1,024 | 32 | **29.5**（端到端） |
| 四台 Air，`scripts/batch_pipe.py`（[技术报告](paper/)） | 64 个 prompt × 160 个样本 | 10,240 | 100 | **103.6**（decode，后半段 90.6） |

每步多快，取决于这一步的各行路由到多少个不同的专家。刚生成时，同一 prompt 的样本路由几乎相同；样本越写越不一样，
每步读得越多。上表的单机运行中，第 1 个 token 那一步读 3 GB、第 8 步 42 GB、第 31 步 96 GB，耗时分别是 18.5 秒、
30 秒和 46 秒，所以更长的生成平均每行会比这次 32 token 的运行慢。读取量接近整个专家库之后，增加行数会继续提高
吞吐（下表历史 2,560 行实测约 55 tok/s）。不同 prompt 的小批量没有收益：16 个不同 prompt、
16 行时只有 0.94 tok/s。

单台 Air 上 prompt 之后前 8 个 decode 步骤，按批大小
（[`paper/logs/single_mac_batched_m4.json`](paper/logs/single_mac_batched_m4.json)）：

| 工作负载 | 同时在跑的行数 | tok/s | J/token（整机） | 每步 SSD 读取 |
| :--- | ---: | ---: | ---: | ---: |
| 同一 prompt 的 16 个样本 | 16 | 2.69 | 2.78 | 15.7 GB |
| 16 个不同 prompt | 16 | 0.94 | 11.03 | 54.0 GB |
| 同一 prompt 的 256 个样本 | 256 | 28.8 | 0.42 | 22.2 GB |
| 同一 prompt 的 1,024 个样本 | 1,024 | 54.9 | 0.39 | 25.3 GB |
| 同一 prompt 的 2,560 个样本 | 2,560 | 54.8 | 0.47 | 30.9 GB |
| 16 个 prompt × 160 个样本 | 2,560 | 48.1 | 0.51 | 111.2 GB |

```bash
python -m deepinfer_mac batch prompts.jsonl -o answers.jsonl --samples 64 --rows 1024 --max-tokens 1024 --temperature 0.6
```

输入每行是 `{"id": ..., "prompt": ...}` 或 `{"id": ..., "messages": [...]}`，可单独指定 `"n"`、`"max_tokens"` 和
`"thinking"`。每个 prompt 只 prefill 一次，它的样本共享这份状态；序列结束后让出所在行给下一个样本，没有新样本可补时
丢弃已结束的行。答案在完成时追加写入 `answers.jsonl`（`id`、`sample`、`text`、`n_tokens`、`finished`），重跑同一
命令即可续跑。分配内存前，命令会检查这些行的 KV 状态能否放下，放不下时给出最多能放几行。运行统计写入
`answers.summary.json`。

## 支持的模型与功能

- DeepSeek-V4.1-Flash（`deepseek-ai/DeepSeek-V4.1-Flash-1017`，748.5B MLA/YOCO/DSA MoE）：对话、HTTP 服务、批量 CLI、多机流水线。
- Qwen3-30B-A3B（128 专家 MoE）和 Qwen3-14B（稠密）：本地 MLX 4-bit 权重转换后，支持贪心文本 HTTP 服务和独立 Qwen 引擎的回放及多机流水线（`scripts/qwen_slab_engine.py`、`scripts/convert_qwen_slabs.py`）。

支持的特性：

- 官方参考实现的 MLX 移植，并与之逐层对齐测试
- SSD 专家流式加载（零拷贝读入 MLX slab，按槽位 `gather_qmm`）
- DSpark 与基于置信度的验证调度
- SWA Bounded Replay
- 多轮对话前缀复用
- 结构化输出
- 图像输入（ViT + aligner，VL 路由偏置）
- 基于 [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) 的 OpenAI / Anthropic / Responses 兼容服务
- 离线批量生成（`deepinfer-mac batch`、`deepinfer_mac/batch_job.py`）：单机连续批处理；每个 prompt 只 prefill 一次、由它的样本共享，结束的行被补位或丢弃。见[批量生成](#批量生成)
- 长上下文 Prefill 索引器（`deepinfer_mac/model/flash_indexer_mlx.py`）：按系统级缓存大小切分的因果 key 分块、两趟 16-bit 基数 Top-K、用 `simdgroup_bfloat8x8` 评分的两级候选块、YOCO Layer-20 Replay 边界提升，以及移植到 Metal 的 DoSA 式可证明筛选。所有基准选出的 Top-K 与穷举索引完全一致。24 GB M4 Air 上端到端冷启动 Prefill：32K 从 568.9 秒降到 528.1 秒，128K 从 2613 秒降到 2471 秒，贪婪输出不变；16K–128K 大海捞针 20/20
- 多机批量解码（`deepinfer_mac/pipeline.py`、`deepinfer_mac/batch.py`、`deepinfer_mac/scaling.py`、`scripts/batch_pipe.py`）：成千上万行组成的同步 wave 在雷电互联的多台 Mac 之间沿层流水线循环，支持变长 Prefill/Decode、在途 EOS 替换、专家并行、loop-cut 锚点 slab、按散热和 SSD 划分流水级，以及按专家亲和分 wave。四台 24 GB MacBook Air 上：64 个 prompt × 160 个样本跑满 100 步、共 1,024,000 个 token，平均 103.6 tok/s；10,240 行对同一个 prompt 采样 16 步时 180.6 tok/s；整机能耗从单机 batch 1 的 11.22 J/token 降到 0.52–0.61 J/token。详见[技术报告](paper/)
- 其他架构（`scripts/qwen_slab_engine.py`、`paper/logs/cross_model_generality.json`）：四台 Air 上，把 slab 限制在模型大小以下、让权重从 SSD 流式读取，Qwen3-30B-A3B 解码 188.5 tok/s，Qwen3-14B 314.0 tok/s（B=1024）
- 测量套件（`experiments/`）：[四机实验可复用入口](experiments/four_mac/README.md)和[新一轮实验操作手册](experiments/four_mac/RUNBOOK_zh.md)（SSD、分页注意力、流水线、DoSA、竞品配对对照及巡检），按路由 trace 标定的出核 MoE 吞吐 working-set 模型（[`experiments/THEORY.md`](experiments/THEORY.md)），以及和 [ds4](https://github.com/antirez/ds4) 等其他引擎正面对比的工具，覆盖不同 prompt（`e5_baselines.sh h2h`）和采样（`e5_baselines.sh h2hs`）两种负载

<details>
<summary>特性细节与配置</summary>

- **模型：** 滑动窗口 + 压缩稀疏注意力（两级 indexer、跨层 KV 共享）、Engram n-gram 记忆、Hyper-Connections（Sinkhorn）、
  384 专家 MoE（sqrt-softplus 路由），以及训练时的 fp8/fp4 激活与缓存舍入——均按 `inference/model.py` 一一移植。
  prefill 与 decode 共用一条代码路径，可在任意位置处理任意长度的 chunk。
- **SSD 专家流式加载：** 专家以页对齐记录存储；未命中时在预分配的 slab 中取一个槽位，一次 `preadv`（`F_NOCACHE`）
  直接写入统一内存。路由专家按 slab 能容纳的组执行量化矩阵乘。`--cache-gb` 设置 slab 大小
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

- 数据中心级 Attention DP/CP 与 EPLB；batch 不变性（同一序列的贪心输出可能随同批其他序列而变）

## 实际效果

<p align="center"><img src="docs/assets/showcase.svg" alt="四台 Mac 上的真实多语言生成片段：64 个独立 prompt、13,312 路并发、319,488 个输出 token、139.9 tok/s" width="100%"></p>

图中的数学、中文历史、日文问答和英文故事片段来自同一场[真实 token trace](paper/logs/live_64prompt_v5_trace.jsonl.gz)。这场四机实验以 13,312 行执行 24 个解码步，实测聚合吞吐 139.9 tok/s。另见[20 秒 trace 可视化回放](https://github.com/haoruilee/DeepInfer-Mac/blob/28b2a44072f4255c13a994927a01577735c3c80f/docs/showcase_64prompt_multilingual_60fps.mp4)。

<details>
<summary>单机交互对话（原终端实录）</summary>

以下为 24 GB M4 Air 上运行 `python -m deepinfer_mac chat` 的实际输出，包含文本与图像输入：

<p align="center"><img src="docs/assets/chat.svg" alt="单台 M4 MacBook Air 上的真实 DeepSeek 对话输出" width="100%"></p>

[原始文字记录](docs/benchmark_history.md#single-device-chat-transcript)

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

### DeepSeek 对话、服务与批量生成

```bash
python -m deepinfer_mac chat [--think]      # 终端多轮对话；图片用 /img photo.jpg <问题>
python -m deepinfer_mac serve --port 8000   # /v1/chat/completions、/v1/responses、/v1/messages
python -m deepinfer_mac batch in.jsonl -o out.jsonl --samples 16   # 离线批量生成，见“批量生成”
```

服务端用 deepseek-recipe 渲染 prompt、解析输出（思考、工具调用、JSON），客户端看到的 API 与 DeepSeek 官方一致。
见 [examples/openai_client.py](examples/openai_client.py)。

短文本并发可用 `python -m deepinfer_mac serve --rows 4`。服务根据预计重复读取量和预填充带宽，给突发请求留出 5–100 毫秒的合批时间，在 token 之间用新请求替换已结束的行。命中前缀缓存、带图片、语法约束、推测解码，或输入加请求输出上限超过 4,096 token 时走串行路径。默认 `--rows 1`。每个请求独立使用随机种子，但批量内核的数值差异可能改变采样文本。通过 `/stats` 的 `scheduler` 查看队列、首 token 时间、峰值行数和补位次数。分别启动新服务后，用 `python experiments/serve_load.py results.json` 做同机对比。

**四客户端独立请求。** 在[流式实测](paper/logs/online)中，四台 MacBook Air 各自完成同一组 12 道合成装箱单查询，两种配置均全部答对。使用 4 GiB 专家缓存，单机整轮耗时中位数从串行的 470.0 秒降至四路合批的 109.9 秒。首段可见文本仍需约 34.6 秒，更适合排队处理的提取任务。

多机部署时，用 SSH 将各台机器的服务端口转发到本机不同端口。例如两个副本分别位于 8101 和 8102：

```bash
python -m deepinfer_mac gateway --port 8000 8101 8102
python experiments/serve_load.py comparison.json --clients 4
```

客户端访问 `http://127.0.0.1:8000/v1`。网关用消息字节数除以四加请求输出预算（调度时上限 4,096）估算工作量，并按各副本近期单位工作耗时分流。这是调度估计，不是实际 token 数。可选请求头 `X-DeepInfer-Session` 传入不含敏感信息的会话编号，优先使用上次服务该会话的副本。网关仅在请求提交前的连接失败时换机重试。`GET /stats` 可查看各副本和整体计数。

文档问答时，把固定文档放在前面，把变化的问题放到最后。文本引擎在第二次遇到相同的长前缀时保存状态，第三次起可复用。用 `/stats` 查看 `reused_tokens` 和 `prefill_expert_bytes`；`LLM(shared_prefix=False)` 只保留原有对话缓存。

### Qwen3 服务与长文档

将本地 MLX 4-bit 检查点转换成 slab 后启动驻留 MoE 服务：

```bash
python scripts/convert_qwen_slabs.py "$RAW" "$SLAB"
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 16
```

Qwen 服务支持 `/v1/chat/completions` 的贪心文本生成（`temperature=0`），支持流式和普通 JSON 响应。
驻留 MoE 默认四路，可用 `--resident-compact-rows 8|16|32` 扩大并发，各请求保留独立因果 KV。
连续 KV 缓存保留活跃请求的物理槽位，结束请求释放槽位供新请求使用，按生成进度扩展时间维度。
实际四层的 4,096-token 交错补位实验中，补位时间缩短为原来的 27.2%，存活历史拷贝量为原来的 16.7%。
`/stats` 通过 `scheduler.refills`、`scheduler.mixed_steps`、`scheduler.contiguous_kv_copy_bytes` 与 `scheduler.peak_contiguous_kv_bytes` 报告补位、混合扫描及 KV 开销。
30B 专家缓存设置为 16 GiB 可使专家全驻留。

多个独立短请求需要从 SSD 流式执行时，可用：

```bash
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 0.5 --compact-rows 128
```

流式模式默认 16 路，`--compact-rows` 可选 32、64、128、256 或 512。紧凑请求为单条消息（最多 256 UTF-8 字节），请求输出最多 128 token。较长请求会等待波次缩小后再进入。
[512 路实测](paper/logs/night18/#512-streamed-qwen-requests)中，整批 16,384 个输出 token 从 406.03 秒降到 231.02 秒；首个完整回复从 188.35 秒延后到 230.98 秒。
当新 prompt 与活跃解码请求同时存在时，专家扫描合并两者的专家并集，各请求的注意力仍独立计算。
完整 48 层、512 MiB 缓存下，8 路解码与 2 路新请求的混合阶段从 3.894 秒降到 3.340 秒，专家读取量从 9.765 GB 降到 8.967 GB，输出 ID 全同。

驻留 MoE 可选 `--paged-attention`：从共享前缀的完整 64-token 页直接读取，只为各分支分配可写尾部。
长文档已缓存、最多八个短后缀同时到达时，可合并预填充；`/stats` 提供 `peak_shared_pages`、`peak_borrowed_pages`、
`reused_tokens` 和 `scheduler.refills`。该模式默认关闭。

经常超过 Qwen3 [原生 32,768 token 上下文](https://huggingface.co/Qwen/Qwen3-30B-A3B#processing-long-texts)时，可在转换后的模型配置副本中设置 `"rope_scaling": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768}`；常规短请求保留原配置。见 [41K 冷启动与暖查询实测](paper/logs/night18/#qwen-41k-context)。其中无损 BF16 前缀压缩仍为实验补丁，不是正式服务缓存路径。

长上下文或高并发受 KV 容量限制时，连续贪心 MoE 可使用 `--kv-bits 8`。每 32 个通道含 Q8 编码及 BF16 缩放、偏置，容量为 BF16 的 56.25%，由融合 Metal 注意力直接读取。30B 全模型的四路 16K 文档有效 KV 从 6 GiB 降到 3.375 GiB；实际四层四路解码快 1.12 倍。BF16 仍是默认精度，预填充和持久前缀页保留 BF16。

单路 SSD 版 Qwen3-30B-A3B 默认使用当前激活与上一 token 的门控偏移预测下一层专家，保留即将用到的驻留专家，在当前层确定性读取之后预读 4–8 个高置信候选。512 MiB 专家缓存下，解释、故事分别从 2.99 提升到 3.85、从 3.18 提升到 4.21 tok/s，输出 ID 全同。见[普通续写对照](paper/logs/dec18-ssd-decode/)。`/stats` 中的 `expert_io` 统计累计专家读盘量、读操作和等待时间，`route_forecast` 统计预测与实际命中的专家数。

Qwen 的稠密模型和投机解码走单请求路径。SSD 复制与结构化提取可开启历史匹配验证：

```bash
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 0.5 --spec --spec-k 48
```

验证块中的多个候选 token 共用一次专家扫描，提交已验证的 KV 前缀。数字与 JSON 复制解码分别提速 5.24 倍和 3.97 倍，整请求提速 3.32 倍和 2.52 倍，输出 ID 全同；普通解释续写为 1.04 倍。`/stats` 的 `streamed_lookup` 提供候选、接受、输出 token 及专家读取量。详见[真实模型对照](paper/logs/dec18-five-optimizations/#5-prompt-lookup-verification-on-ssd)。
普通续写中预测性较强的任务还可使用同词表的小型神经草稿，共享相邻位置的专家读取：

```bash
uv pip install -e '.[draft]'
DRAFT=/path/to/Qwen3-0.6B-4bit
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 0.5 \
  --draft-model "$DRAFT" --spec-k 8
```

SSD 神经草稿按置信度与实测专家扫描成本选择候选长度，以单位置的计算顺序验证目标 token，共享 Q4 权重读取，并根据已提交的真实路由更新复用历史。相近 Metal 峰值下，512 MiB 专家 slab＋0.6B 草稿的解释续写为 4.66 tok/s，1 GiB 直接专家缓存为 4.13；代码均约 4.31，中文与故事受益于更大的直接缓存。混合对话和多请求波次优先使用默认直接解码；见[单路 SSD 实测与专家缓存容量实验](paper/logs/dec18-ssd-decode/)。驻留复制可用 `--spec --spec-k 12`，驻留神经草稿可试 `--draft-model PATH --spec-k 4`，见[驻留草稿实验](paper/logs/qwen_h2h/online/)。

### 分布式索引与流水线

完整 DeepSeek 副本可在可信 TCP 网络中分担索引评分。
通过 `python -m deepinfer_mac.distributed_index --help` 查看启动参数，各 rank 使用相同 checkpoint、输入与参数。
宽预填充按 query 分片，窄解码按 key 分片；`--index-axis key` 可用于对照。
[物理双机和三机实验](paper/logs/night18/deepseek-query-axis.jsonl)中，query 分片减少索引通信且输出 ID 全同。

所有 rank 加 `--shard-kv --packed-kv` 可按页分片压缩 KV 并传输原始 FP4；单机 DeepSeek 也可用 `--packed-kv`。
链路受限时可在各 rank 设 `DEEPINFER_PACK_INDEX_IDS=1` 对排序后的 Top-K 做无损差分编码。
独立的分层流水线通过 `scripts/batch_pipe.py` 启动；`PIPE_SCHEDULE=cohort PIPE_COHORT=2` 合并两波专家读取，支持固定 stage 的变长请求与在途补位。
可选 `PIPE_PACK_ACTIVATIONS=1` 减少 BF16 激活通信量。实际链路收益和限制见[架构说明](docs/architecture.md#distributed-execution)。

## 工作原理

需求优先租约先锁定当前专家组再预读；SSD 专家记录直写 MLX slab，驻留 Qwen 则直接使用同一存储结构。DeepSeek 的前缀合并让相同 token 历史共享 Transformer 计算，各采样保持独立；Qwen 分页让文档的完整 KV 页在不同分支之间共享。多机流水线沿连续层分片传递波次，两波 cohort 共享专家读盘，同时保留各自的序列状态。

<p align="center"><img src="docs/assets/architecture.svg" alt="DeepSeek 单层统一内存与 SSD 调度示意图，以及四机双波 cohort 流水线" width="100%"></p>

详见[架构说明](docs/architecture.md)、[分布式执行](docs/architecture.md#distributed-execution)和[配对 cohort 实测](paper/logs/night18/#circulating-cohorts-share-reads-and-keep-the-stages-busy)。

<p align="center">
  <img src="paper/figures/nextgen_tb_w4_wall.png" alt="W4 跨机供体 RAM 实测：减少 34.1% 本地 SSD 读取并支持硬杀 kill -9 恢复" width="56%">
</p>

跨机 **W4** 供体 RAM slab 在真实 Thunderbolt 配对链路上减少 **34.1%** 本地 SSD 读取（零拷贝 `recv_into` 达 `2.28–2.29 GB/s`），并在硬杀 `kill -9` 供体进程时无崩溃恢复（`16/16` 精确 ID）。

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

<details>
<summary>同台 M4 的竞品对照图</summary>

<p align="center"><img src="docs/assets/serving.svg" alt="同台 M4 的 Qwen3-30B 竞品对照：驻留 143.86 对 MLX-LM 130.07 tok/s，HTTP 30.05–30.20 对 llama.cpp 46.67–50.21 秒" width="100%"></p>

[MLX-LM 与 llama.cpp 完整实测](paper/logs/night18/)

</details>

### 小专家缓存下的排队任务

128 个短答在各测试宽度下回复全同，125/128 正确。512 路续写在两种宽度下均达到 16,384 个输出 token，351 个全文一致；扩大波次缩短整批完成时间，首个完整回复相应延后。详见 [128 路配对实验](paper/logs/night18/#one-hundred-twenty-eight-compact-requests-share-a-streamed-wave)和 [512 路持续生成](paper/logs/night18/#512-streamed-qwen-requests)。

<details>
<summary>展开 SSD 波次性能图</summary>

<p align="center"><img src="docs/assets/streaming.svg" alt="512 MiB 专家缓存下 Qwen 128 个短答 17.15 秒，512 路 × 32 token 为 231.02 秒，以及 32,768-token 持续生成" width="100%"></p>

</details>

### 长上下文与暖文档

DeepSeek 实验记录每个 4,096-token 有界重放块的 Metal 峰值，最终三路 256-token 续接的八个索引层与 logits 一致。Qwen 比较文档已构建后的暖查询耗时，通过完整页借用减少重复 KV。详见[真实长前缀](paper/logs/night18/#real-half-million-token-deepseek-prefix)和[共享页实验](paper/logs/night18/#read-qwen-prefix-pages-in-place)。

<p align="center">
  <img src="paper/figures/fourmac_paged_kv.png" alt="24 GiB M4 Air 上共享前缀 Paged Attention：28.5 秒（>60x，19.2 GiB，0 swap）对比连续 KV >1800 秒" width="49%">
  <img src="paper/figures/nextgen_w1_q8.png" alt="Paged-Q8 与寄存器分组 GQA Metal 内核：KV 省 43.8% 并快于旧 BF16 1.15x" width="49%">
</p>

**Paged Attention** 在 **28.5 秒**（`19.2 GiB`，0 swap）完成四路 26.9K 共享前缀续写，而连续 BF16 在 **1,800 秒**后仍阻塞；**W1 Paged-Q8** 再省 **43.75%** KV 内存（峰值 `17.78 GiB`，0 swap），并在单台 24 GiB Air 上打通 **54,909-token** 长文档（`19.22 GiB`，decode `0.00 MB` swap）。

<details>
<summary>展开 DeepSeek 524K 长前缀与历史单机基准</summary>

<p align="center"><img src="docs/assets/context.svg" alt="真实 DeepSeek 半百万 token 前缀，Metal 峰值 16.52 GiB；Qwen 25,776-token 暖文档四问 3.05–3.22 秒" width="100%"></p>

[历史单机基准](docs/benchmark_history.md)记录原始机器、缓存大小与对照协议。

</details>

全部图表由 `python scripts/make_figures.py` 读取发布的实验记录生成。

## 针对你的 Mac 调优

| 参数 | 默认 | 作用 |
| :--- | :--- | :--- |
| `--cache-gb` | DeepSeek 自动；Qwen 服务 4 GiB | 专家 slab 的严格预算。DeepSeek 自动值为 min(空闲内存 − 稠密权重 − 4 GiB, 总内存 − 稠密权重 − 9 GiB)，最低为零；不是进程 RSS 上限。 |
| `--prefill-chunk N` | DeepSeek 单请求 4,096；驻留 Qwen 单请求 256（宽波次自适应） | 增大预填充块可减少重复权重读取，也会增加临时内存。见[16K DeepSeek 与 mHC 对照](paper/logs/night18/#prefill-width-on-a-16k-deepseek-prompt)。 |
| `--packed-kv` | 关闭，DeepSeek | 保留原始 FP4 压缩 KV 编码，仅解包选中行。 |
| `--paged-attention` | 关闭，驻留 Qwen | 共享完整 KV 页、按需扩展私有尾部；要求驻留贪心 MoE。 |
| `--kv-bits 8` | 16（BF16），Qwen MoE | 连续解码 KV 采用仿射 Q8 编码、融合注意力直接读取，适合 KV 容量受限的贪心服务。 |
| `--resident-compact-rows` / `--compact-rows` | Qwen：4 / 16 | 驻留上限可达 32 路，流式上限 512 路。 |
| `--skip-miss 0.08` | 关闭 | 未命中缓存且路由权重占比 < 8% 的专家直接跳过。早期非交错测量：decode 快 19%；top-1 一致率 91.2% → 88.8%。 |
| `--skip-miss 0.12` | 关闭 | decode 快 29%，一致率 88.8%，NLL +13%。 |
| `--prefill-topk 4` | 关闭 | 最后 140 个 token 之外的 prompt token 只用 top-4 专家（有损；只对短到中等长度 prompt 有效）。 |
| `DEEPINFER_CACHE_POLICY` | `cycle` | 专家替换策略。`cycle` 替换预计最晚被再次使用的专家（decode 按固定顺序循环经过各层）；`lru` 为旧策略。M3 Air 上的匹配 decode：4.5 GiB 时 +6%，3.0 GiB 时 +36%（此时 LRU 命中率跌到 6%）。 |
| `DEEPINFER_KEEP_WARM=1` | 关闭 | Qwen 流式层。计算线程等待 Metal 期间，辅助线程每次休眠 20 µs，不做其他事（无 I/O、无计算）。在 16 GiB 的 M1 上，性能核全部空闲约 0.2 ms 后，macOS 会让两次 Metal 等待之间的短暂 CPU 计算以 1.2 GHz 运行；专家缓存增大后预读线程不再唤醒性能核，这一现象才显现。辅助线程可保持 3.1 GHz：decode 在 9 GiB 下 7.59 → 12.12 tok/s，4 GiB 下 7.31 → 7.80，输出 ID 相同。仅在一台机器上实测；`scripts/bench_cpu_idle_gap.py` 可在 45 秒内、无需模型地检查其他 Mac。见 [M1 16 GiB 日志](paper/logs/m1-16-clock-idle-gap/)。 |
| `PIPE_GPU_IDLE_GAP_MS=200` | 关闭，Qwen `single` / `pipe` | 在 decode 步之前休眠 200 ms，每 `PIPE_GPU_IDLE_GAP_EVERY_S`（10 秒）最多一次。基础版 M4 在流式 decode 约 20 秒后降低 GPU 频率，一次这样的空闲即可恢复。单台 M4、256 路、0.6 GiB slab、128 步：63.0 → 71.7 tok/s，p50 4.06 → 3.55 秒，p99 4.9 → 5.3 秒。流水线中只在 M4 上设置，基础版 M1 不降频。休眠计入步时间，也计入 stage 规划器的采样。[观测记录](paper/logs/m4-m1-gpu-idle-gap/)。 |
| `--spec-k K` | 3 | DeepSeek：需求读完后预读下一层 K 个预测专家。Qwen 投机：最大候选宽度，SSD 复制可选 48，小神经草稿可试 8。`0` 关闭对应功能。 |
| `--lookahead K` | 关闭 | 与需求读取同时预读预测专家，用于消融实验，不是对已有需求优先预取方法的复现。 |
| `--moe-topk N` | 6 | 所有 token 使用的专家数（有损）。 |
| `--spec` | 关闭 | DeepSeek：DSpark 累积置信度草稿排序与实测吞吐选择；Qwen：驻留或 SSD 专家路径的历史匹配验证。 |

各组件如何协同见 [docs/architecture.md](docs/architecture.md)。

## 验证

**对齐 DeepSeek 官方 API。** 用 DeepSeek 官方 API（`deepseek-flash`）采样的续写（[antirez/ds4](https://github.com/antirez/ds4) 公开的 V4.1 测试向量），在转换后的模型上 teacher forcing（[`scripts/score_api.py`](scripts/score_api.py)）：

| 用例 | 与 API 的 top-1 一致率 | 说明 |
| :--- | :---: | :--- |
| 散文、代码、算术、意大利语（5） | 129 个 token 中 86.0% | 开放式续写；模型版本差异与压缩影响混杂 |
| 127 / 128 / 129 / 511 / 512 / 513 / 1023 / 1024 / 1025 / 16383 / 16384 / 16385 token 的大海捞针（12） | **100%** | 12 个答案 `074` 全部正确——跨越滑动窗口、压缩 key 选择与分层候选块边界 |
| **全部 17 个**（按用例平均） | **96.7%** | 按用例平均的 NLL 0.127（API 0.046） |

按 token 汇总的一致率为 **123/141 = 87.2%**。API 向量采集于 2026-09-10，转换后的检查点为 V4.1-Flash-1017，得分同时反映版本差异及量化影响。

**对齐官方 PyTorch 参考实现。** [`tests/`](tests) 以 DeepSeek 的 `inference/model.py`（TileLang kernel 用 CPU 模拟）为基准：

- **模型对齐**（`test_parity.py`）：小规模随机配置上覆盖全部机制的 prefill 与 19 步 decode；两侧关闭激活舍入时 logits 余弦中位数 ≥ 0.9999；分块 indexer 与一次性计算完全一致。
- **视觉**（`test_vision.py`）：ViT + aligner 在 fp32 下完全一致（余弦 1.0000000）；多模态前向 ≥ 0.9999。
- **DSpark**（`test_dspark.py`）：在相同 Markov 历史下对照参考草稿 logits、置信度和超过数值误差的 Top-1 排序；验证拒绝与全接受路径的贪心续写。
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
@article{deepinfermac2026,
  title = {DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop},
  author = {Haorui Li and Taosong Fang and Ruiyan Ma},
  year = {2026},
  eprint = {2610.36564},
  archivePrefix = {arXiv},
  primaryClass = {cs.PF},
  url = {https://arxiv.org/abs/2610.36564},
}
```
