# 新一轮四机实机实验操作手册

**任务交接：** 四台 Mac 接通后，由一名执行 Agent 负责从当前 `main` 启动实验、定位性能瓶颈、修改代码并复测；巡检 Agent 每小时读取实际运行数据，汇报最慢环节和下一步。目标是提高真实模型的持续生成吞吐、降低每 Token 专家读取及通信成本，并在同一机器上建立对 MLX-LM、llama.cpp 的可复现优势。跑完一轮后，用实测结果决定下一轮优化。

本轮保留两条主线：

- **Qwen3-30B-A3B：** 商用单机推理、普通续写、长文档并发及同机竞品。
- **DeepSeek-V4.1-Flash：** 748.5B 级、转换后约 338 GiB 权重的 SSD 推理，专家复用、四机流水线、DoSA-Metal 长上下文索引，以及百万 Token 持续生成。

先执行高价值任务，再跑完整矩阵。标准配置的核心档为 34 项，隔夜档为 57 项；另做 M3 两档缓存的 DeepSeek 单路命中率对照，启用直连链路时增加对应链路对照。核心实验预计 2–3 小时，含两组百万 Token 的隔夜实验预计约 8 小时或更长，以本轮实际吞吐决定。现有[本机启动、续跑和真实模型验证记录](../../paper/logs/dec18-fourmac-runner/README.md)可供交接。

## 1. 接通环境：只在控制机配置一次

在控制机仓库根目录执行：

```sh
git status --short --branch
git pull --ff-only origin main

PY=.venv/bin/python
CONFIG=experiments/four_mac.local.toml
[ -f "$CONFIG" ] || cp experiments/four_mac.example.toml "$CONFIG"
```

按照[配置模板](../four_mac.example.toml)填写实际环境：

| 配置 | 填写内容 |
|---|---|
| `[[nodes]]` | 四个物理 Mac 的名字、SSH 地址、机器间通信 IP；控制机本身参与时将其 SSH 设置为 `LOCAL` |
| `python`、`pythonpath` | 每台已安装 MLX 的项目 Python，依赖目录按节点覆盖 |
| `run_root` | 每台保存独立实验 runtime 和日志的目录 |
| `models.qwen`、`models.deepseek` | 各自转换后的 Qwen3-30B 和 DeepSeek-V4.1-Flash slab 路径 |
| `models.draft`、`models.qwen_raw` | 同词表 0.6B MLX 草稿和同源 Qwen 30B MLX 权重 |
| `models.llama_server`、`models.llama_gguf` | reference Mac 上的 llama-server 可执行文件和对应 Qwen3-30B GGUF |
| `models.qwen14` | 14B dense slab |
| `cluster`、`direct_links` | reference、分页长短上下文节点、2/4 机层切分；已接通的直连返回链路及 IP |

独立 SSD 与驻留实验需要各节点完整 Qwen slab；Qwen 层流水线可以使用布局匹配的分层 slab。DeepSeek 流水线和 KV mesh 实验使用各节点当地的完整 DeepSeek checkpoint。DoSA 实际捕获输入随代码快照一起分发。SSH 使用现有密钥或别名，数据面使用已连接的私有高速网络。

每台有 Apple Silicon Python 3.11+、同版本 MLX 和对应依赖即可；新环境可按项目约定在仓库根目录执行 `uv venv --python 3.12`、`uv pip install -e '.[draft]'`。已经搭好的环境直接复用。

### 创建本轮记录并检查环境

第一次建立 run 时直接选择隔夜档，后面根据阶段选择子集。

```sh
mkdir -p experiments/results/four_mac
RUN="$PWD/experiments/results/four_mac/night-$(date +%Y%m%d-%H%M%S)"

# 查看真实命令、层切分、参数和任务矩阵，此步纯本地。
"$PY" -m experiments.four_mac --config "$CONFIG" --profile overnight \
  --plan > /tmp/deepinfer-four-mac-plan.json

# 固定本轮 Git 版本、分发 runtime、采集机器和模型清单。
"$PY" -m experiments.four_mac --config "$CONFIG" --profile overnight \
  --out "$RUN" --prepare-only

[ -f "$RUN/manifest.json" ] && printf '%s\n' "$RUN" > experiments/results/four_mac/current-run.txt
```

查看控制台的 `ready/blocked` 和 `$RUN/inventory/`：四个不同 boot session、各自芯片/内存/电源状态、模型记录及软件版本。先处理影响 P0 的具体缺件。某项竞品权重尚在准备时，其他已具备条件的阶段照常执行。run 的 manifest 已固定配置和代码；修改地址、模型路径、工作量或代码版本时建立新 run，已有数据留作配对基线。

如首次联机需快速试通，可用单独的 `--profile smoke` run 跑 `--phase links`，再用 `--case ssd-ordinary-abba --node m4-local` 跑本机短序列。节点名以配置为准。

## 2. 实际运行顺序

在可持续运行的控制机终端中执行（有 tmux 时可以使用独立 tmux 会话）。每台 Mac 同一时段只有一个计时实验；runner 自己调度独立节点及全部通信 rank，巡检读取其输出。

重新打开终端或交给另一名 Agent 时：

```sh
PY=.venv/bin/python
RUN="$(cat experiments/results/four_mac/current-run.txt)"
set -o pipefail
campaign() {
  "$PY" -m experiments.four_mac --out "$RUN" "$@" 2>&1 | tee -a "$RUN/campaign.log"
}
```

按下列顺序执行。每条命令结束后查看 `summary.md`；若有未完成或配对差异，记录具体 case 并推进其余实验。

```sh
# P0：链路、30B 分页长上下文、SSD 连续生成。
campaign --phase links --phase paged --phase ssd

# P0：先补上同机单路普通生成的竞品实验。
campaign --case 'native-1-*' --case 'http-1-*'

# P0：DeepSeek 四机流水线、真实 8K KV mesh，以及 DoSA-Metal。
campaign --phase deepseek-pipe --phase dosa

# 按下文“补做 DeepSeek 专家缓存命中率的直接对照”执行 M3 两档缓存 A/B。

# P1：Qwen 1/2/4 机扩展、全宽度竞品、14B 泛化。
campaign --phase qwen-pipe --phase peers --phase generality

# 长时间持续生成：同一设置下 wave / cohort 各 1,024,000 Token。
campaign --phase endurance
```

当环境、时间窗口都已准备好，也可直接运行 `campaign`，按 manifest 的默认阶段序完整执行。上面的分阶段顺序优先拿到本轮缺口的数据。重复任何命令会跳过成功的独立节点或完整 rank 组，继续未完成的实验。

需要重跑某一项时：

```sh
campaign --case paged-continuous
campaign --case 'deepseek-fixed-*'
campaign --phase ssd --node m4-local
```

`--node` 适用于独立任务；流水线以完整 rank 组运行。若需重复一组已完成的 A/B、调整模型/缓存/代码，另建 run，并选中该组的**全部对照 arm**。每组百万 Token 按历史 103.6 tok/s 约需 2.75 小时，实际以本轮持续速率估计两组完成时间。

## 3. 每一阶段重点看什么

下面的旧值是已发布的实测参考点，用于找性能退化和选择优化方向；本轮使用实际配对结果。

### P0：Qwen 30B 的 Paged Attention 与 SSD

| 实验 | 工作量及关键证据 |
|---|---|
| `paged-continuous` | 约 6K/25K 共享文档，4 个不同长续写，最多 128 个输出 Token；分别 contiguous → paged → paged → contiguous。记录真实上下文长度、输入/输出 ID、`page_growth` 中已有容量之后的扩容、前缀构建时间、TTFT、持续 decode tok/s、Metal 峰值、进程 RSS 及 swap 增量。 |
| `ssd-ordinary-abba`、`ssd-ordinary-heldout` | 512 MiB 专家缓存，真实解释、故事、代码、中文、科学、历史续写各 64 Token。保持实际生成 ID 一致，对比预读 0/8：持续 tok/s、专家 GB/token、阻塞 wait ms/token、预测及有用预读比例。 |
| `ssd-neural`、`ssd-larger-cache` | 同一普通续写，512 MiB＋0.6B 草稿与 1 GiB 直接缓存对照；比较同一输入、输出、实际峰值和每 Token 读取。按任务选择草稿还是直接执行。 |
| `ssd-read-geometry` | 从真实路由 trace 回放专家读取，比较读取线程、split、coalesce；同时看 GB/s、请求次数及有效字节，选出能提高端到端吞吐的几何。 |

Paged Attention 保持 opt-in，优先把上次因内存压力未完成的长上下文试验做完整。若增长事件未出现，单独配置较长生成或不同文档长度再配对；若某个 arm 产生提前 EOS，记录实际输出并对齐后再决定同工作量速度。观察页增长前后的时延峰值及 swap，解决实际内存或 kernel 问题后重做两边。

旧的六类普通 SSD 续写：[实测几何平均 1.28×](../../paper/logs/dec18-ssd-decode/README.md)，专家读取少 7.3%、阻塞等待少 30.4%。98.1% 是被选入预测列表的真专家比例，97.5% 是预读字节随后被需求访问的比例；实际 cache hit 另计。当前已验证的本机短 smoke 中解释 2.66→3.65 tok/s，故事 2.99→4.02 tok/s。

### P0：同机竞品，重点补单路

`native-{1,4,8,16,32}-*` 比较同一 MLX 权重的 MLX-LM 与 DeepInfer；对应的 `http-*` 比较实际 loopback HTTP 的 llama.cpp 与 DeepInfer。每个固定续写请求 128 Token，检查真实输入 ID、生成数量、单路持续 tok/s、多路聚合 tok/s、首 Token、整批完成时间、峰值内存和独立短答案检查。

先看 **1 路**，再看 8/16/32 路收益是否扩大。MLX-LM 使用同源 affine Q4 权重；llama.cpp 单独记录 GGUF 量化、KV 精度和上下文容量，32 路采用模板中的 Q4 KV 测试设置。参考 [之前的同机数据](../../paper/logs/dec18-metal-followup/README.md)：M4 单路 DeepInfer 约 53.1–53.2 tok/s、MLX-LM 约 50.4；32 路 HTTP 完成时间 30.05 vs llama.cpp 46.67 s。单槽 llama.cpp 的配对数据是本轮重点缺口。

### P0：DeepSeek 与专家复用、DoSA

- `deepseek-fixed-*`：8 波 × 16 行 × 16 步，在同一缓存和 stage 切分下 wave 与双波 cohort；旧的四机实测晚段 11.82→24.02 tok/s、专家 GB/逻辑 wave-step 10.55→4.85，当前以实际路由和完整 ID 再对照。
- `deepseek-activations-*`：BF16/packed 激活，同输入，关注每 rank 的 `activation_wire_bytes`、`stage_s`、`idle_s` 和最终吞吐。
- `deepseek-refill-*`：同一固定替换计划，24 次 live refill 的输出与在途吞吐；比较长短请求混合时的专家复用。
- `deepseek-mesh-*`：真实 8K 上下文，replicated、striped BF16、striped packed KV 三组，目标输出 12 个 Token（首个 + 后续 11 个），记录 TTFT、后续生成时间、实际 ID、索引/KV 字节和显存。
- `dosa-real-index`：发布的 32K–524K 实际 Layer-2 索引输入，包括 196,736 keys 的 16-query 相干子集，比较 tiled、default、early 三组的 Top-K 全同、耗时和 admission/recovery。这里的速度是索引内核；DeepSeek mesh 的 8K 数据另给真实整模预填充和生成的结果。

#### 补做 DeepSeek 专家缓存命中率的直接对照

四机 cohort 已经测了每逻辑 wave-step 的读取量和等待。为回答缓存命中本身的贡献，用现有 `scripts/spec_ablation.py` 在 M3 独立复现实测 LRU/cycle，分别 3 和 4.5 GiB，各 3 个 prompt × 3 轮 × 16 Token/arm，共 144 Token/arm。把这项 P0 补测安排在完成 DeepSeek 阶段后、M3 空闲时，与其他计时负载错开。

控制机从 manifest 取得 `run_id`：

```sh
RUN_ID=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$RUN/manifest.json")
printf '%s\n' "$RUN_ID"
```

在 M3 的终端中使用本轮 staged runtime；下列路径为模板默认值，按 manifest 中 M3 的实际 `run_root`、`python`、`pythonpath` 和 DeepSeek 路径填写：

```sh
RUN_ID='<控制机打印的 run_id>'
set -o pipefail
cd "$HOME/runs/deepinfer-fourmac/$RUN_ID/runtime"
PY="$HOME/DeepInfer-Mac/.venv/bin/python"
DS="$HOME/models/dsv41-mac"
EXTRA_PYTHONPATH="" # 节点使用依赖 overlay 时，填配置中的目录，以冒号连接。
OUT="$HOME/runs/deepinfer-fourmac/$RUN_ID/policy"
mkdir -p "$OUT"

for gb in 3.0 4.5; do
  /usr/bin/caffeinate -is /usr/bin/time -l env \
    DEEPINFER_HF_MODEL_DIR="$DS" DEEPINFER_ENABLE_MTP_VARLEN=0 \
    DEEPINFER_PAGE_CACHE=0 PYTHONPATH="$PWD:$PWD/scripts${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" \
    "$PY" scripts/spec_ablation.py "$OUT/lru-cycle-$gb.json" "$gb" 3 16 \
    idle-window,idle-window-cycle \
    2>&1 | tee "$OUT/lru-cycle-$gb.log"
done
```

回到控制机，将 `policy/` 拉回本轮目录（下列使用模板的 M3 SSH 与 run_root，根据实际配置替换）：

```sh
scp -r "deepinfer@192.168.2.2:runs/deepinfer-fourmac/$RUN_ID/policy" "$RUN/"
```

按实际已完成 Token 汇总：

- 命中率 = `(hits + prefetch_hits) / (hits + prefetch_hits + misses)`；
- tok/s = 所有 block 的 token 数 / 所有 block 总时间；`ms` 转成秒；
- GiB/token = 专家请求字节之和 / Token 总数 / 2³⁰。

可以直接用以下命令检查配对并计算两组实际结果：

```sh
"$PY" - "$RUN/policy" <<'PY'
import json, sys
from pathlib import Path
for budget in ("3.0", "4.5"):
    f = Path(sys.argv[1]) / f"lru-cycle-{budget}.json"
    runs = json.loads(f.read_text())["runs"]
    arms = ("idle-window", "idle-window-cycle")
    pairs = {(r["prompt"], r["round"], r["config"]): r for r in runs}
    assert len(runs) == len(pairs) == 18
    for p, q in {(r["prompt"], r["round"]) for r in runs}:
        a, b = (pairs[p, q, arm] for arm in arms)
        assert a["input_ids"] == b["input_ids"]
        assert a["output_ids"] == b["output_ids"] == a["expected_ids"] == b["expected_ids"]
    for arm in arms:
        rs = [r for r in runs if r["config"] == arm]
        n = sum(len(r["ms"]) for r in rs)
        h = sum(r["hits"] + r["prefetch_hits"] for r in rs)
        m = sum(r["misses"] for r in rs)
        print(f.name, arm, n, "tokens",
              f"hit={h/(h+m):.1%}", f"tok/s={1000*n/sum(sum(r['ms']) for r in rs):.2f}",
              f"GiB/tok={sum(r['bytes'] for r in rs)/n/2**30:.3f}")
PY
```

历史 M3 [3 GiB 配对](../../paper/logs/policy_ab_m3_3p0.json)为 6.0%→40.7%、0.94→1.28 tok/s；[4.5 GiB 配对](../../paper/logs/policy_ab_m3_4p5.json)为 43.9%→50.8%、1.33→1.41 tok/s。如有变化，先看实际保留的专家槽位、cycle 淘汰、预读命中和 SSD 等待，再决定是否改策略。这个直接复现和 DoSA 索引精度是不同指标。

### P1：扩展与持续生成

- `qwen-strong-*` 固定总 256 rows、64 个 prompt 和总 1.2 GiB 专家预算；`qwen-weak-*` 固定每 wave 256 rows、16 prompt 和每节点 0.6 GiB；分别看总 tok/s、TPOT 和跨 rank 的瓶颈。
- `qwen-schedule-*`、`qwen-affinity-*`、`qwen-stages-*` 与可选的 direct-return：同一控制条件下比较 expert GB、SSD wait、每 stage 时间、网络 bytes 和 ID。优化最慢 stage 而非平均值。
- `qwen14-four-mac`：dense 14B 层流水线，验证通用性。
- `million-wave` / `million-cohort`：4 波 × 2,560 行 × 100 steps，每 arm 1,024,000 个后续输出 Token，64 个 prompt。记录前/后半吞吐、TPOT、专家读取、热稳定性、总时间和实际输出计数；采样 arm 的 ID 差异单独记录，固定相同输入、seed、温度与工作量比较持续效率。

## 4. 巡检 Agent：每小时一次，遇到问题按实际瓶颈推进

控制机当前 run：

```sh
PY=.venv/bin/python
RUN="$(cat experiments/results/four_mac/current-run.txt)"
date
tail -n 20 "$RUN/campaign.log"
[ -f "$RUN/health.jsonl" ] && tail -n 8 "$RUN/health.jsonl"

# 只读查看已经收回的 case 状态和完成节点。
"$PY" - "$RUN" <<'PY'
from collections import Counter
import sys
from experiments.four_mac.report import rebuild
r = rebuild(sys.argv[1])
print(r["revision"], dict(Counter(c["status"] for c in r["cases"])))
for c in r["cases"]:
    if c["status"] != "pending":
        print(c["id"], c["status"], ", ".join(
            f"{name}:{info['status']}" for name, info in c["nodes"].items()))
PY
```

某个长任务活跃时，通过 `health.jsonl` 取得 case、活跃节点；通过 manifest 取得 `run_id`，从对应的 `attempt.json` 取得 attempt 名。worker 实时日志在该 Mac 的 `run_root/RUN_ID/cases/CASE/attempt-NNN/`。登录实际节点查看最新的 `*.stdout.log` 和 `*.telemetry.jsonl`；每分钟记录 NAND、VM、swap、GPU/温度。收尾后 runner 自动拉取这些数据。

每小时在控制机的 `$RUN/checkpoints.md` 追加一行或一小段：

```text
时间 | revision | 已完成/本轮总项 | 当前 case / arm / 活跃 rank
实际步数/Token、持续 tok/s、SSD wait/字节、内存及温度变化
瓶颈判断；正在做的修复或接下来的一项实验；预计完成时间
```

**遇到问题的下一步：**

| 现象 | 执行动作 |
|---|---|
| SSH/模型缺件/路径不符 | 定位该节点的 inventory reason，补齐实际环境；独立的其他节点和阶段继续。 |
| 单个 case 未完成、rank 退出、计时超时 | 查看具体 attempt 的 controller/stderr、远端进度及 telemetry；在同一 run 用 `--case` 重跑未完成组。物理链路有变化时先测 links。 |
| Paged 25K 内存压力 | 分解 prefix/私有 KV/扩容峰值及 swap；在合适的空闲节点或新内存预算上做完整 paired replay。 |
| SSD 仍慢 | 优先看 GB/token、wait、真实命中和浪费预读，研究驻留/复用/读任务优先级、专家读取与计算重叠。 |
| pipeline 仍慢 | 对比每 rank stage/idle/SSD wait，区分最慢 SSD 或 GPU、通信路径、wave/权重扫掠；以同负载改 stage cuts、cohort、packed transport 或 affinity 后重测。 |
| 竞品或输出差距 | 先对齐实际输入和输出计数、权重/量化及 KV 条件；用 profile 定位 dispatch、带宽、prefill、decode 中的主要差距，改 shared cause，重新跑完整 A/B。 |

如修改了算法/代码，执行 Agent 先做针对性本地检查并提交版本，使用**新 run** 测同一输入和全部相关对照 arm，保留上一版本原始结果。持续迭代有收益的方向。

## 5. 最终交付与 GitHub 同步

```sh
"$PY" -m experiments.four_mac.report "$RUN"
```

主要产物：

- `manifest.json`：实际代码 revision、配置、模型和逐 case 命令；`source.tar.gz` 保存执行快照。
- `inventory/`、`health.jsonl`、`checkpoints.md`：物理机器清单及连续巡检。
- `cases/*/attempt-*/`：所有 rank 原始日志、退出状态、时间/内存/NAND、实际 Token NPZ；`policy/`：补充专家命中率实验。
- `summary.json` / `summary.md`：完整结果、配对、速率和未完成项目。对于 DeepSeek 取同一 arm 所有 rank 的 `GB_per_stage` 求和描述每逻辑 wave-step 的专家请求量；Qwen 使用 `ssd_gb_per_wave`（单机为 `ssd_gb_per_step`）。NAND 为机器级读量，单独保留。

在 `paper/logs/fourmac-<日期>-<revision>/` 保存本轮可公开复现的数据、完整配对证据和简明 README；保留本地完整 run（包括失败与重试记录）。同步远端 `main` 时以实验版本、机器/模型、工作量、实际数值与原始记录为准。代码优化、重要结果及相应文档及时提交 GitHub；多模型、索引组件和真实整模结果分别描述。

最后给用户四部分摘要：P0/P1 完成情况；与旧版本和竞品相比的真实加速比；哪个指标限制当前极限、下一步值得改什么；GitHub commit 和数据位置。

**交接入口：** 运行目录见 `experiments/results/four_mac/current-run.txt`；[下一代 W1–W5 四机验收手册](NEXT_GEN_RUNBOOK_zh.md)；[通用 CLI 与数据格式](README.md)；[近期真实实验总记录](../../paper/logs/night18/README.md)；[当前 SSD 续写实验](../../paper/logs/dec18-ssd-decode/README.md)。
