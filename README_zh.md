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

<p align="center"><img src="docs/assets/hero.svg" alt="DeepInfer-Mac：338 GiB 权重，7.6 GiB 常驻内存" width="100%"></p>

DeepInfer-Mac 是面向内存受限的 Apple Silicon Mac 的推理引擎，在
**24 GB 统一内存的 MacBook Air** 上运行 **DeepSeek-V4.1-Flash**（约 7485 亿文本权重，转换后 338 GiB）。它基于 [MLX](https://github.com/ml-explore/mlx)
复现了 DeepSeek [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 的模型侧能力，并用 **SSD 专家流式加载**
替代 DeepInfer 的多卡专家并行：常驻的稠密权重占 7.6 GiB，每层每个 token 选中的 6 个路由专家按需从 SSD 读取。

同一套存储引擎也支持 **Qwen3-30B-A3B** 和 **Qwen3-14B** 的 4-bit 检查点。驻留 Qwen 适合并发对话与缓存文档问答；
SSD 流式波次适合排队提取和批量生成；DeepSeek 可用于超大模型和离线采样。多个请求在同一层可以共享读入的专家，
因此每 token 的 SSD 成本随行数增大而降低，但计算和 KV 内存仍会增长。

> 本项目为独立的社区项目，与 DeepSeek 官方无关，也未获其背书。

## 当前实测

以下均在 24 GB MacBook Air 上使用真实模型完成。

| 工作负载 | 实测结果 | 对照条件 |
| :--- | :--- | :--- |
| Qwen3-30B 驻留，32 路续写 | **143.86 tok/s** | 同台 M4、同权重的 MLX-LM 为 130.07 tok/s |
| Qwen3-30B，32 路流式 HTTP | **30.05–30.20 秒** | 调优 llama.cpp 为 46.67–50.21 秒，均生成 4,096 个 token，权重量化格式不同 |
| Qwen3-30B，128 个 SSD 短答请求 | **17.15 秒** | 当前默认 16 路为 99.01 秒，历史 8 路为 176.99 秒；512 MiB 专家缓存 |
| Qwen3-30B，512 路 × 32 个输出 token | **231.02 秒** | 256 路上限为 406.03 秒；512 MiB 专家缓存 |
| Qwen3-30B，25,776-token 文档四个暖查询 | **3.05–3.22 秒** | 页借用前 12.94 秒，MLX-LM 8-bit KV 为 4.46 秒 |
| DeepSeek，4,096-token 预填充 | 首 token **71.54 秒** | 需求优先双缓冲前 124.96 秒，输出 ID 全同 |
| DeepSeek 真实长前缀 | **524,288 token，16.52 GiB** | 有界重放；Metal 峰值；256-token 续接校验一致 |
| DeepSeek 四台物理 Mac | **103.6 tok/s** | 64 个 prompt × 160 个采样 × 100 步，共 1,024,000 个 token |

[12 月 17–18 日完整实验记录](paper/logs/night18/)提供配对对照、答案检查、夜间全部结构化记录和真实索引输入；
[当前论文](paper/main.pdf)说明算法与适用范围。大波次以更晚的首个回复换整批吞吐；
DeepSeek 的半百万 token 实测使用有界重放，冷构建耗时约 3.9 小时。

## 批量生成

使用 `deepinfer-mac batch` 进行 **DeepSeek 离线生成**。单个 prompt 大量短采样时加上 `--coalesce`。
相同前缀只跑一次 Transformer，每个样本仍独立抽取下一个 token。`--rows` 至少等于 `--samples`。内存随不同前缀的数量增长，长生成或高温采样建议从小批量起步。两级采样会改变相同种子下的输出序列。

```bash
python -m deepinfer_mac batch paper/logs/batch_cli_1024x32_m4.prompt.jsonl -o story.jsonl \
  --coalesce --samples 1024 --rows 1024 --max-tokens 12 --temperature 0.6 --seed 42
```

24 GB MacBook Air 上 DeepSeek-V4.1-Flash 的完整运行：

| 配置 | 工作负载 | 同时在跑的行数 | 每行 token 数 | 端到端 tok/s |
| :--- | :--- | ---: | ---: | ---: |
| 一台 M4 Air，单路 | 对话 | 1 | | 1.27 |
| 一台 M4 Air，`deepinfer-mac batch`（[日志](paper/logs/batch_cli_1024x32_m4.log)） | 1 个 prompt × 1,024 个样本，温度 0.6 | 1,024 | 32 | **29.5** |
| 四台 Air，`scripts/batch_pipe.py`（[技术报告](paper/)） | 64 个 prompt × 160 个样本 | 10,240 | 100 | **103.6**（后半段 90.6） |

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
- 测量套件（`experiments/`）：多台 Mac 的实验启动脚本、按路由 trace 标定的出核 MoE 吞吐 working-set 模型（[`experiments/THEORY.md`](experiments/THEORY.md)），以及和 [ds4](https://github.com/antirez/ds4) 等其他引擎正面对比的工具，覆盖不同 prompt（`e5_baselines.sh h2h`）和采样（`e5_baselines.sh h2hs`）两种负载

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
驻留 MoE 默认四路，可用 `--resident-compact-rows 8|16|32` 扩大并发，各请求保留独立因果 KV，结束的行可补位。
30B 专家缓存设置为 16 GiB 可使专家全驻留。

多个独立短请求需要从 SSD 流式执行时，可用：

```bash
python -m deepinfer_mac serve --backend qwen --model "$SLAB" --cache-gb 0.5 --compact-rows 128
```

流式模式默认 16 路，`--compact-rows` 可选 32、64、128、256 或 512。紧凑请求为单条消息（最多 256 UTF-8 字节），请求输出最多 128 token。较长请求会等待波次缩小后再进入。
[512 路实测](paper/logs/night18/#512-streamed-qwen-requests)中，整批 16,384 个输出 token 从 406.03 秒降到 231.02 秒；首个完整回复从 188.35 秒延后到 230.98 秒。

驻留 MoE 可选 `--paged-attention`：从共享前缀的完整 64-token 页直接读取，只为各分支分配可写尾部。
长文档已缓存、最多八个短后缀同时到达时，可合并预填充；`/stats` 提供 `peak_shared_pages`、`peak_borrowed_pages`、
`reused_tokens` 和 `scheduler.refills`。该模式默认关闭。

经常超过 Qwen3 [原生 32,768 token 上下文](https://huggingface.co/Qwen/Qwen3-30B-A3B#processing-long-texts)时，可在转换后的模型配置副本中设置 `"rope_scaling": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768}`；常规短请求保留原配置。见 [41K 冷启动与暖查询实测](paper/logs/night18/#qwen-41k-context)。其中无损 BF16 前缀压缩仍为实验补丁，不是正式服务缓存路径。

Qwen 的稠密模型和投机解码走单请求路径。复制类任务可试用 `--spec --spec-k 12`；神经草稿需要安装 `draft` 扩展，并显式传入 `--draft-model PATH`。见[实验记录](paper/logs/qwen_h2h/online/)。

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

历史 DeepSeek 单路测量：MacBook Air M4，24 GB，内置 SSD，macOS 26。
最新配对 Qwen 与分布式结果见[当前实测](#当前实测)。

| | |
| :--- | :--- |
| Decode，历史测量 | **1.23 tok/s**（请求 5.5 GiB，实际预留 7.091 GiB）；请求 6.5 GiB（实际预留 8.061 GiB）时 1.35 tok/s |
| 批量生成 | 同一 prompt 1,024 个样本 × 32 个 token，端到端 **29.5 tok/s**；见[批量生成](#批量生成) |
| 空闲窗口推测读取，历史测量 | 原交错实验快 11–27%，但不同配置处理不同 token 片段并继承缓存状态，属于旧版非配对实验记录 |
| 首 token 延迟：14 token / 1K / 16K 的 prompt | 10 s / 约 49 s / 约 9 分钟 |
| 多轮对话的后续轮次 | 只 prefill 新增 token |
| SSD 专家读取 | 单个读请求 2.7 GB/s，多个并发约 3.0 GB/s；5.5 GB 缓存下每 token 需读 1.2 GB，另预读 0.8 GB |
| 常驻内存 | 7.6 GiB 稠密权重 + 专家缓存（自动设定大小） |

<p align="center"><img src="docs/assets/speed.svg" alt="不同专家缓存大小下的解码速度：有无空闲窗口推测读取" width="100%"></p>

历史结果提示 SSD 竞争会影响性能，但不同配置连续处理不同 token，无法严格比较调度策略。新版基准恢复相同 prompt 状态、缓存预热与后续输入。实际预留 2.493 GiB 的短程真实模型检查中，所有配置输出一致，单纯重叠执行比推测读取更快。这是正确性检查，不代表普遍的提速结论。
复现：`python scripts/spec_sweep.py`、`python scripts/spec_ablation.py` 与 `python -m deepinfer_mac bench`；原始日志见 [paper/logs](paper/logs)。

<p align="center"><img src="docs/assets/progress.svg" alt="各项优化下的解码速度：里程碑与配对阶梯" width="100%"></p>

各项优化的累积效果。右图中每个配置都从相同缓存状态重放相同 token，每次只加一项技术：M4 Air 上解码从 0.77 提升到 1.11 tok/s（+45%）；在专用的 M3 Air 上，再叠加 cycle 替换后从 1.05 提升到 1.42 tok/s（+35%）。左图是各个里程碑当时报告的数字，机器、缓存计量方式和 token 流各不相同，只能当作历史记录看，不是受控的加速比。解码受 SSD 读取约束（每 token 约 2 GB，SSD 约 3 GB/s），所以提升是稳步的而不是爆发式的。图的数据见 `paper/figures/make_progress.py`。

## 针对你的 Mac 调优

| 参数 | 默认 | 作用 |
| :--- | :--- | :--- |
| `--cache-gb` | DeepSeek 自动；Qwen 服务 4 GiB | 专家 slab 的严格预算。DeepSeek 自动值为 min(空闲内存 − 稠密权重 − 4 GiB, 总内存 − 稠密权重 − 9 GiB)，最低为零；不是进程 RSS 上限。 |
| `--prefill-chunk N` | DeepSeek 单请求 4,096；驻留 Qwen 单请求 256（宽波次自适应） | 增大预填充块可减少重复权重读取，也会增加临时内存。见[16K DeepSeek 与 mHC 对照](paper/logs/night18/#prefill-width-on-a-16k-deepseek-prompt)。 |
| `--packed-kv` | 关闭，DeepSeek | 保留原始 FP4 压缩 KV 编码，仅解包选中行。 |
| `--paged-attention` | 关闭，驻留 Qwen | 共享完整 KV 页、按需扩展私有尾部；要求驻留贪心 MoE。 |
| `--resident-compact-rows` / `--compact-rows` | Qwen：4 / 16 | 驻留上限可达 32 路，流式上限 512 路。 |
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

按 token 汇总的一致率为 **123/141 = 87.2%**。API 向量采集于 2026-09-10，转换后的检查点为 V4.1-Flash-1017，得分同时反映版本差异及量化影响。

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
