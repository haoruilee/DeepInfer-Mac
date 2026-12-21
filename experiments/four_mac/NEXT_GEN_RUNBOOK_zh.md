# 下一代深度优化（W1–W5）四机实机实验手册

本文档面向 Thunderbolt 网格重新接通后的 **W1–W5 联合实机验收与性能对比**，配套 `experiments/four_mac/plan.py`（新增 `nextgen` profile）与 `experiments/four_mac/report.py`（新增 `paged_q8`、`shield_hits`、`ssd_bytes`、`remote_*`、`activation_wire_bytes`/`activation_raw_bytes` 解析与汇总）。常规核心/隔夜实验流程仍见 [RUNBOOK_zh.md](RUNBOOK_zh.md) 与 [README.md](README.md)。

---

## 1. 前置条件与联机自检清单（Preflight）

> **当前集群状态提醒：** 截至最近一次探测，3 台远端 Mac（`m4a`、`m3`、`m4b`）SSH 关闭，`m4-local` 暂无 `192.168.2.3` 地址/路由，Thunderbolt 网格（`192.168.2.1–.4` 与直连返回链路 `10.77.30.1`）处于离线状态。重接物理线缆后按下列步骤逐项打勾。

### 1.1 必查清单

- [ ] **物理链路与地址**：确认 `192.168.2.1–.4` 互通，如启用直连返回链路则确认 `10.77.30.1` 可达；四台 Mac 均已开启 SSH 免密登录。
  - **防环与 MAC-flap 永久提示**：若 4 条线缆成环，须断开一端避免 `bridge0` 广播风暴；在 `m4b:en1` 已断开时，建议同时在 `m4-local` 执行 `sudo ifconfig bridge0 deletem en1` 防止 `m4b:en1` 广播造成 `m4-local:bridge0` MAC-flap。macOS 26 上使用 `scripts/_tb_ring_endpoint.sh restore` 现已内置 `ipconfig set "$IFACE" NONE` 清理残余 L3 绑定（并支持 `--no-bridge` 保留断环口）。
- [ ] **先提交 W1–W5 改动再分发**：`experiments/four_mac/__main__.py` 使用 `git archive --format=tar.gz revision` 打包分发代码，**未提交的改动与新文件（如 `remote_slab.py`、`subexpert.py`、`activation_wire.py`、`plan.py`、`report.py`）不会同步到远端节点**。启动前务必在控制机执行 `git status --short` 确认工作树干净且 `HEAD` 已包含 W1–W5。
- [ ] **原生 C 编译器 `cc` 可用（W5 必需）**：四台 Mac 上均须能找到 `cc`（Xcode Command Line Tools），以在运行时编译 W5 的 GCD/ARM64 无损激活编解码动态库。
- [ ] **磁盘余量**：`m4-local` 最近探测余量约 `109 GiB / 926 GiB`（88% 已用）。若执行 W2 子专家重排冷读测试，临时大文件统一放在 `~/runs/nextgen-verify/` 并在测后及时清理。
- [ ] **模型与环境矩阵一致**：参考最近一次完整 `inventory`（`round4-kvalign6`），确认各节点依赖均为 `mlx 0.32.4`、`mlx-lm 0.32.2`、Python 3.12：

| 节点 | SSH / Mesh IP | 硬件 / OS | 已就绪模型 | 缺失项 | 适用角色 |
|---|---|---|---|---|---|
| `m4a` | `test-ds-2@192.168.2.1` | M4, 24 GiB, macOS 26.6.2 | `qwen`, `draft`, `qwen14`, `deepseek` | `qwen_raw`, `llama_*` | Pipeline r0, Paged short, W4 donor |
| `m3` | `deepinfer@192.168.2.2` | M3, 24 GiB, macOS 26.6.2 | `qwen`, `draft`, `qwen14`, `deepseek` | `qwen_raw`, `llama_*` | Pipeline r1, W4 worker/donor |
| `m4-local` | `LOCAL` / `192.168.2.3` | M4, 24 GiB（余量 ~109 GiB） | `qwen`, `draft`, `qwen_raw`, `qwen14`, `deepseek` | `llama_*` | Pipeline r2, 控制机 |
| `m4b` | `deepinfer@192.168.2.4` | M4, 24 GiB, macOS 26.6.1 | 全部 7 项就绪 | 无 | Pipeline r3, Paged long/frontier, W4 worker |

### 1.2 单命令预检（纯本地计划 + 集群分发与环境盘点）

```sh
PY=.venv/bin/python
CONFIG=experiments/four_mac.local.toml
RUN="$PWD/experiments/results/four_mac/nextgen-$(date +%Y%m%d-%H%M%S)"

# 1. 确认四机网格与 cc 编译器
for host in test-ds-2@192.168.2.1 deepinfer@192.168.2.2 deepinfer@192.168.2.4; do
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" 'which cc && cc --version | head -n 1 && df -h ~ | tail -n 1'
done
which cc && cc --version | head -n 1 && df -h ~ | tail -n 1

# 2. 纯本地导出完整 nextgen 矩阵（不触发 SSH / GPU）
"$PY" -m experiments.four_mac --config "$CONFIG" --profile nextgen \
  --plan > /tmp/nextgen-plan.json

# 3. 固定当前 Git HEAD、打包分发并采集 4 机实时 inventory（单命令预检）
"$PY" -m experiments.four_mac --config "$CONFIG" --profile nextgen \
  --out "$RUN" --prepare-only
```

看到 `0 jobs blocked` 后，记录 `$RUN`：

```sh
printf '%s\n' "$RUN" > experiments/results/four_mac/current-nextgen-run.txt
```

---

## 2. 实验矩阵、执行命令与硬性验收门禁

统一启动包装（支持断点续跑）：

```sh
PY=.venv/bin/python
RUN="$(cat experiments/results/four_mac/current-nextgen-run.txt)"
set -o pipefail
ng() {
  "$PY" -m experiments.four_mac --out "$RUN" "$@" 2>&1 | tee -a "$RUN/campaign.log"
}
```

### 2.1 总览表（`Gate 0` + `W1`–`W5`）

| 阶段 / 项 | Case / 入口 | 节点拓扑 | 预算 / 负载 | 关键产物 | 硬性门禁（参考基线） |
|---|---|---|---|---|---|
| **Gate 0** | `link-*`, `direct-*` + `cc` 检查 | 全 6 对 + 可选 `direct-m4a-m4b` | 4 KiB–8 MiB 往返 | `summary.md` Physical links | 全链路通过；`m4a-m3` **~3.7 GB/s**，其余 **~1.7–2.2 GB/s**（基线 `night-20261218-185745`）；4 台 `cc` 就绪 |
| **W1** | `nextgen-paged-q8-ab`, `nextgen-paged-q8-frontier` | `m4a` (short) / `m4b` (long & frontier) | 16 GiB 常驻；480 / 2000 (~26.9K, `4×128`) / **4000 (~54.9K, `4×64`)** | `*.stdout.log`, `summary.md` Paged-Q8 表 | 26.9K：KV 池 **-43.75%**，峰值 `< 18.2 GiB`，`paged_q8` ≥ BF16 `paged` tok/s，重复 `q8_exact_repeat=True`；4000 行 frontier：峰值 `< 21.0 GiB`、**0 swapouts** |
| **W2** | `experiments/verify_next_gen_optimizations.py --suite w2`（逐节点冷读） | `m4a`/`m3`/`m4-local`/`m4b` 单机独立 | Qwen L12 / DeepSeek L20 冷 `F_NOCACHE` | `~/runs/nextgen-verify/`, JSON 结果 | 16 KiB 对齐 `padding=0`；明确区分 `layer_output_cosine >= 0.990` 与 `moe_delta_cosine`（`0.785–0.908`）及 `pread` 碎片化 |
| **W3** | `nextgen-qwen-schedule-*`, `nextgen-deepseek-fixed-*`, `nextgen-deepseek-live-*` | 4 机全链路 (`qwen_balanced`, `deepseek_stages`) | Qwen：`4×256`, 0.6 GiB/node, 14 steps；DS：`8×16`, 3.9 GiB/node, 16/10 steps | `tokens_*.r*.npz`, `shield_hits`, `ssd_bytes` | 贪心 Token ID **100% 一致**；保持 `W=N=4` 满占空比；对比 `wave` / `cohort` / `shadow` 的 `tok/s` 与每步 `ssd_bytes` |
| **W4** | 双机手动（`REMOTE_DONOR_TOPOLOGIES`） | 快链 `m4a→m3` (~3.7 GB/s)；环链 `m3→m4b` (~1.8 GB/s) | Worker 0.5 GiB L1；Donor ~5.5 GiB L2 RAM | `remote_hits`, `remote_bytes`, `remote_fallbacks`, `ssd_bytes` | 贪心 Token ID **100% 一致**；**donor 覆盖层**本地 SSD miss 趋近 0（与全模型总 `ssd_bytes` 分开汇报）；断连回退零丢包 |
| **W5** | `nextgen-deepseek-wire-*` | 4 机全链路 (`deepseek_stages`, `cohort`) | `8×16×16`, 3.9 GiB/node；`bf16` vs `cpu` vs `metal` | `activation_wire_bytes`, `activation_raw_bytes`, 压缩比 | Token ID **100% 一致**；线速体积下降 **~28%–30%**；`cpu`（GCD/ARM64）在 1.8–2.2 GB/s 链路上端到端快于 `bf16` |

### 2.2 分项运行命令与关键口径说明

#### Gate 0：链路与编解码投产

```sh
ng --phase links
```

如需同步验证真实捕获 DoSA 索引内核，可追加 `--phase dosa`（在另建的 `core` run 中执行，或单独跑 `experiments/dosa_captured_ab.py`）。

#### W1：Paged-Q8 KV Cache 与 54.9K 边界

```sh
ng --case 'nextgen-paged-q8-*'
```

- **`53.8K` vs `54.9K` 口径澄清**：`docs/optimization_acceptance_zh.md` 与内核微基准中的 `53,818`（`53.8K`）是 `26,909 × 2` 的精确翻倍长度；而实机共享文档脚本参数 `--document-rows 4000` 生成约 **`54.9K`** tokens。报告时请直接引用日志中的实际 `shared_prefix_tokens`。
- **`--prefill-chunk` 差异说明**：`experiments/verify_next_gen_optimizations.py` 单机脚本使用默认 `--prefill-chunk 256`，而本 harness 中 `long`（2000 行）与 `frontier`（4000 行）统一采用 `--prefill-chunk 1024`（与 `paged-continuous` 对齐）且超时设为 `2400 s`（历史上 `night-20261218-185745` 中 `m4b` 的 `long-1-contiguous` 曾触发 1800 s 超时）。
- **已测单机基线参考（归档：`experiments/results/four_mac/nextgen-wifi-20261221/` 与 `docs/next_gen_acceptance_results.json`）**：
  - **干净无头 `m4b`（24 GiB M4, `91e259e`）**：
    - `26,909` tokens（`4×128`, `16 GiB`）：`contiguous` BF16 触发 Swap 抖动（`586.25→12,558.50 MB / 13,312 MB`，`14m45s` 中止）；BF16 `paged` `19.22 tok/s`（`19.15 GiB`, swap `+94.69 MB`）→ `paged_q8` **`19.29 / 19.11 tok/s`（吞吐持平）**、**`17.78 GiB`（`-1.37 GiB`）**、swap **`0.00 / -24.00 MB`**，`exact_ids=True`、`first_tok=4/4`。
    - `54,909` tokens（`doc_rows=4000`, `4×64`, `16 GiB`）：`extend_resident_q8()` 峰值 Metal **`19.22 GiB`（`< 21.0 GiB`）**、**`10.70 tok/s`**（`complete_s=26.83s`）、**decode swap `0.00 MB`**（prefill `+158.87 MB`, `356.69→515.56 MB`）。
  - **干净无头 `m3`（24 GiB M3, `91e259e`）**：`26,909` tokens `paged` `17.86 tok/s`（`19.15 GiB`, swap `+332.81 MB`, `first_s 3.27–3.49s`）→ `paged_q8` `13.97 tok/s`（`0.782×`, `17.78 GiB`, `-1.37 GiB`, swap **`-16.00 MB`**, `first_s 1.896s`, `first_tok=4/4`）。
  - **共享桌面 `m4-local`（~5 GiB 应用常驻）**：`26.9K` `paged` `14.76 → paged_q8 18.96 tok/s`（`1.285×`；因桌面内存竞争压迫 BF16）；`54.9K` `19.22 GiB`, `0.33 tok/s`, swap `+557.4 MB`。
  - 短文档历史参考：`m4a`（6149 tokens）`contiguous` 24.53/24.42 tok/s（21.34 GiB）vs `paged` 44.50/44.42 tok/s（17.65 GiB）。

#### W2：16 KiB 零填充子专家活跃 Tile 冷读（逐节点手动）

> **接线状态说明**：`deepinfer_mac/subexpert.py` 尚未接入 `store.py` / `qwen_slab_engine.py` / `batch_pipe.py` / `experiments/four_mac/` 自动矩阵。当前在四台 Mac 上分别以单机脚本验证冷 `F_NOCACHE` 读取行为：

```sh
# 在每台目标 Mac 上执行（运行前确认 ~/runs 可用空间充足）
PYTHONPATH=. .venv/bin/python experiments/verify_next_gen_optimizations.py \
  --suite w2 --out ~/runs/nextgen-verify/w2-$(hostname -s).json
```

- **已测单机基线与验收口径澄清**（参见 `docs/next_gen_acceptance_results.json`）：
  - **Qwen3-30B L12**（`padding=0`）：
    - `gate_top8of12`（动态门控）：I/O `-15.8%`、`1.15×`（`115.58 ms` vs `132.61 ms`）、`pread=293`（基线 `93`，碎片化 **3.15×**）、`moe_delta_cos=0.908`、`layer_out_cos=1.000`。
    - `contig_prefix8of12`（离线静态前缀）：I/O `-33.3%`、`1.24×`（`107.36 ms`）、`pread=83`、`moe_delta_cos=0.874`、`layer_out_cos=1.000`。
    - `contig_prefix6of12`：I/O `-45.2%`、`1.40×`（`94.65 ms`）、`pread=80`、`moe_delta_cos=0.785`、`layer_out_cos=0.99999`。
  - **DeepSeek L20**（`w2.deepseek_v41_L20_real`, `padding=0`, 真实 `L00..L19` + `SSDEngramTable` + `Block._hc_post` + `L20` gate, `8 tok`, `25` 专家）：
    - `gate_top12of18`：I/O `-25.9%`（`325.14 MB` vs `438.68 MB`）、`1.13×`（`181.00 ms` vs `205.30 ms`）、`pread=185`（基线 `55`）、`moe_delta_cos=0.882`、`moe_total_cos=0.938`、`layer_out_cos=0.997`。
    - `contig_prefix10of18`：I/O `-37.9%`（`272.38 MB`）、`1.32×`（`156.01 ms`）、`pread=50`、`moe_delta_cos=0.762`、`moe_total_cos=0.880`、`layer_out_cos=0.995`。
- 判定时**不得混淆 `layer_output_cosine`、`moe_total_cosine` 与 `moe_delta_cosine`**，并优先排查动态 `gate_topK` 带来的 `pread` 次数膨胀。

#### W3：Shadow-Cohort 预取耦合亲和双波护盾

```sh
ng --case 'nextgen-qwen-schedule-*'
ng --case 'nextgen-deepseek-fixed-*'
ng --case 'nextgen-deepseek-live-*'
```

- **配置映射**：Qwen 使用 `--schedule shadow` 与 `PIPE_SHADOW_COHORT=1`；DeepSeek 因 `batch_pipe.py` 仅接受 `wave|flexgen|cohort`，`shadow` 臂使用 `PIPE_SCHEDULE=wave` 与 `PIPE_SHADOW_COHORT=1`。
- **Live vs Replay 重要区分**：
  - 本地 4 进程回环 live（`W=N=4`，100% 占空比）：`13.84 → 14.27 tok/s`（`+3.1%`），`1.084 → 1.064 GB/step`（`-1.8%`），**但命中率 25.96% → 25.96%（持平）**，`112/112` exact。
  - 阶段回放（`0.65 GiB`）：`10545.17 → 9337.50 MB`（**`-11.5%`**），命中率 `33.05% → 40.71%`（**`+7.66 pp`**），`shield_hits=1075`。
  - 历史四机基线：`round2` DeepSeek fixed cohort `1.34×`、live cohort `1.35×`；`round4-wide6` 百万 Token cohort 回退至 `0.80×`（`128.22 → 102.61 tok/s`）。因此**必须先通过短程 fixed/live 门禁，再考虑追加 `million-shadow` 耐力对照**。

#### W4：L2 跨机内存专家池（手动双机拓扑）

> **Runner 限制说明**：`experiments/four_mac/worker.py` 为顺序命令执行器，尚未内置长驻 `ExpertCacheServer` 生命周期管理与就绪栅栏，因此 W4 暂不放入 `--profile nextgen` 自动调度，而是在 `plan.py` 中记录为 `REMOTE_DONOR_TOPOLOGIES`，按以下双机步骤实测。

1. **两组目标拓扑**：
   - `w4-fast-link`：`m4a`（donor，`192.168.2.1:5950`，~5.5 GiB L2 RAM）→ `m3`（worker，0.5 GiB L1），物理链路 **~3.7 GB/s**。
   - `w4-ring-link`：`m3`（donor，`192.168.2.2:5950`，~5.5 GiB L2 RAM）→ `m4b`（worker，0.5 GiB L1），物理链路 **~1.8 GB/s**。
2. **启动 donor 服务**（在 donor Mac 上，预加载 `L00–L15` 等指定层）：
   ```sh
   PYTHONPATH=. .venv/bin/python - <<'PY'
   from deepinfer_mac.remote_slab import ExpertCacheServer
   # 按实际层范围与端口启动 ExpertCacheServer，保持前台运行至 worker 结束。
   PY
   ```
3. **启动 worker 对照**（先跑本地基线，再挂载 `PIPE_REMOTE_DONOR`）：
   ```sh
   # 基线（无远端 L2）
   PIPE_REMOTE_DONOR="" PIPE_TEMP=0 PIPE_TOKEN_DUMP=/tmp/w4_local.npz \
     .venv/bin/python scripts/qwen_slab_engine.py single ~/models/qwen3-30b-a3b-slab \
     --rows 16 --steps 24 --cache-gb 0.5

   # 开启远端 L2 Donor（以 m4a 为例）
   PIPE_REMOTE_DONOR="192.168.2.1:5950" PIPE_TEMP=0 PIPE_TOKEN_DUMP=/tmp/w4_remote.npz \
     .venv/bin/python scripts/qwen_slab_engine.py single ~/models/qwen3-30b-a3b-slab \
     --rows 16 --steps 24 --cache-gb 0.5
   ```
   - *(注：如需单机一键复现及故障回退验证，可在任意节点运行 `experiments/verify_next_gen_optimizations.py --suite w4`。)*
   - **基线参考与验收口径**：
     - 本地回环预加载 `2048` 专家（`L00–L15`，共 16/48 层，`5.44 GiB` RAM）：总本地 SSD `25498.98 → 16809.10 MB`（**`-34.1%`**，并非全模型清零），远端命中 `3273`（`8687.22 MB`），`recv_into` **5.28 GB/s**，耗时 `9.22 → 7.85 s`（**`1.17×`**），`exact_24tok=true`，`remote_fallbacks=1`。
     - `PIPE_REMOTE_DONOR=host:port` 现已接入 `scripts/batch_pipe.py` 与 `scripts/qwen_slab_engine.py`（`single`/`pipe`），且 `ExpertCacheServer.close()` 已修复为关闭全部活跃已接受客户端 socket；必须**分别汇报 donor 覆盖层的 SSD miss 降幅与全模型总 `ssd_bytes`**。

#### W5：无损 BF16 阶段激活线速编解码（3-way A/B）

```sh
ng --case 'nextgen-deepseek-wire-*'
```

- 三个 arm 使用完全相同的 `deepseek_stages` 与 `cohort` 调度（`8×16×16`，3.9 GiB/node）：
  - `nextgen-deepseek-wire-bf16`：原始无压缩 BF16
  - `nextgen-deepseek-wire-cpu`：`PIPE_PACK_ACTIVATIONS=1 PIPE_PACK_BACKEND=cpu`（GCD/ARM64 C 动态库）
  - `nextgen-deepseek-wire-metal`：`PIPE_PACK_ACTIVATIONS=1 PIPE_PACK_BACKEND=metal`（混合路径：`pack` 使用 Metal `di_bf16_wire_pack` + CPU NumPy 直方图/逃逸表；`unpack` 使用 GCD ARM64 C `di_unpack_bf16_batch` 写入 `mx.zeros`，当前无 `di_bf16_wire_unpack` Metal 内核）
- **跨芯片实测编解码门禁区分**（`docs/next_gen_acceptance_results.json`；日志归档于 `experiments/results/four_mac/nextgen-wifi-20261221/`，0-ULP 精确、体积 `-30.1%`）：
  - **`m3`（Apple M3, clang 21）**：`83.89 / 104.86 MB` — GCD ARM64 C **`10.13 / 12.20 ms`（`16.82–16.97×`, `16.56–17.19 GB/s`）达标**；混合 Metal/CPU `35.80 / 41.89 ms`（`4.76–4.94×`）未达 `5.0×`。
  - **`m4a`（Apple M4, clang 17）**：`83.89 / 104.86 MB` — GCD ARM64 C **`9.11 / 11.29 ms`（`18.32–18.55×`, `18.42–18.58 GB/s`）达标**；混合 Metal/CPU `33.01 / 44.53 ms`（`5.12× / 4.64×`）。
  - **`m4-local`（Apple M4, clang 21）**：`83.89 / 104.86 MB` — GCD ARM64 C **`8.18 / 9.92 ms`（`19.71–20.35×`, `20.52–21.15 GB/s`）达标**；混合 Metal/CPU `33.19 / 43.15 ms`（`4.86–4.68×`）未达 `5.0×`。
  - **历史四机基线**：`round2` 中旧编解码 `wire packed` 仅 `0.975×`（`14.04 → 13.69 tok/s`）。本轮要求 **`cpu`（GCD/ARM64）端到端快于 `bf16`**（净正收益），并与 `metal` 实测数据对比定位瓶颈。

---

## 3. 结果核验与故障排查

### 3.1 读取汇总报告

```sh
"$PY" -m experiments.four_mac.report "$RUN"
cat "$RUN/summary.md"
```

更新后的 `report.py` 会按需自动生成以下章节（旧日志缺失对应字段时自动隐藏，不影响向后兼容）：

- **`## Paged attention`** 与 **`### Paged-Q8 paired comparisons`**：展示 `contiguous` / `paged` / `paged_q8` 的 `Decode tok/s`、`Peak MLX GiB`、`Expansions`、`Swap Δ (MiB)`，并把 `paged_q8` 分别与 `contiguous`、`paged` 配对，标注 `q8_exact_repeat`。
- **`## Next-gen telemetry (W3–W5)`**：汇总跨 rank 的 `shield_hits`、`ssd_bytes`（local SSD MB）、`remote_hits`、`remote_bytes`、`remote_fallbacks` 及 `activation_wire_bytes / activation_raw_bytes`（压缩比与节省百分比）。

### 3.2 关键指标核验清单

1. **Greedy token dumps 核对**：检查 `summary.json` 中每个 pipeline comparison 的 `exact_ids`、`matching_ids / total_ids`、`identical_rows / total_rows`；原始 NPZ 位于 `cases/<case>/attempt-NNN/h*-<node>/tokens_*.r*.npz`。
2. **Swapouts 与内存边界**：W1 `frontier`（4000 行）必须同时检查 `summary.md` 的 `Swap Δ (MiB)` 与 `summary.json` 中各命令 `resources.*.swapouts`（目标 `0`），不能只看 `peak_mlx_gib`。
3. **区分 `stats["bytes"]` 与 `ssd_bytes`**：挂载 W4 远端 L2 时，旧字段 `stats["bytes"]` 统计的是所有 miss 填充量（`ssd_bytes + remote_bytes`）；核验本地磁盘读量必须看 **`ssd_bytes`**。
4. **关注 `remote_fallbacks`**：稳态测试应为 `0`；若非 `0`，排查 donor 进程是否 OOM/断开或端口冲突。
5. **检查 `pread` 碎片化**：W2 中对比 `pread_calls` 与 `total_mb`，若 `pread_calls` 暴涨（如 `gate_top8` 的 `293` vs `93`），记录冷读延迟与请求合并收益。

### 3.3 常见故障与恢复

| 现象 | 排查要点 | 恢复动作 |
|---|---|---|
| `ModuleNotFoundError`（缺少 `remote_slab` / `subexpert` 等） | 检查 `manifest.json` 的 `revision` 是否已提交 W1–W5 文件 | 提交改动后使用**新 `--out` 目录**重新 `--prepare-only` 并执行 |
| SSH 断开 / 链路无响应 | `ping 192.168.2.{1..4}` 与 `arp -a`；重插 Thunderbolt 线缆 | 恢复后重跑 `--phase links`，确认带宽正常再用相同 `--out` 续跑未完成 case |
| `nextgen-paged-q8-ab` 中 `long-1-contiguous` 超时 | 查看 `stderr.log` 与 `telemetry.jsonl` 中 `swapouts` | 若 2400 s 仍不够，在本地 TOML 提高 `timeout_scale` 并另建 run |
| W5 `cpu` 与 `bf16` 字节比显示 `1.000` 或报编译失败 | 检查目标节点 `which cc` 及 stderr 编译日志（`_native_lib()` 已改为原子临时文件编译） | 确认 Xcode Command Line Tools 完整后，先单进程导入 `deepinfer_mac.activation_wire` 验证编译，再重跑 |
| Pipeline 某 rank 卡死或退出 | 查看 `$RUN/health.jsonl`、`attempt.json` 及对应节点 `*.stderr.log` | Runner 会自动关闭同组其他 rank；排查后用 `ng --case <case-id>` 重跑完整 rank 组 |

### 3.4 实验后环境复原（避免下次重踩）

每次四机实验结束后，确保无残留 `tb_ring_guard_loop` 或推理进程，并让四边环保持**唯一断开点且两端均静默**（避免 MAC 抖动与广播风暴）：

```sh
# 1. 在环路断开端（当前为 m4b:en1）清除旧守卫脚本与静态 IP，并保持 --no-bridge
sudo bash ~/DeepInfer-Mac/scripts/_tb_ring_endpoint.sh restore en1 10.77.30.4 'Rank 3 (.4)' --no-bridge
sudo ipconfig set en1 NONE; sudo ifconfig en1 down

# 2. 在其直连对端（当前为 m4-local:en1）移除 bridge0 成员并关闭该口
sudo ifconfig bridge0 deletem en1; sudo ipconfig set en1 NONE; sudo ifconfig en1 down
```

验收标准：四台机器均满足 `guard=0`、`infer=0`，`m4a`/`m3` 保持 `en1+en2` 在 `bridge0`、`m4-local`/`m4b` 仅留 `en2` 在 `bridge0`，`ping 192.168.2.{1,2,4}` 丢包率 `0.0%`、RTT `< 1.1 ms`。
