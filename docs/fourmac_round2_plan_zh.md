# 四机 Thunderbolt Round-2 联合实验计划与运行手册

基线参考：[fourmac-20261219-ce9396d](../paper/logs/fourmac-20261219-ce9396d/README.md)（`m4a / m3 / m4-local / m4b`，DeepSeek 无断崖阶段切分 `0-10,11-21,22-31,32-39`）。本轮配套入口为 [experiments/fourmac_round2.py](../experiments/fourmac_round2.py) 与异构节点配置示例 [experiments/four_mac_hetero.example.toml](../experiments/four_mac_hetero.example.toml)（基于 PR #17 schema）。

## 1. 联机前置检查（Preflight）

- **网络与防环**：确认私有网格 `192.168.2.1–.4` 互通、无 `bridge0` 广播风暴；各节点 `cc` 与免密 SSH 就绪。
- **代码一致性**：控制机 `git status --short` 干净且已合入目标提交（`experiments/four_mac` 通过 `git archive` 分发）。
- **主机资源**：记录每台节点的 `vm.swapusage`、可用磁盘、芯片型号与统一内存容量（`inventory-latest.json`）；16 GiB / 338 GiB 负载前尽量避免桌面内存竞争。
- **本地零硬件预演**：在没有物理 Thunderbolt 线缆时，先在单机验证完整计划生成：

```bash
PYTHONPATH=. .venv/bin/python experiments/fourmac_round2.py --suite all --dry-run
```

## 2. 实验矩阵

| 套件 (`--suite`) | 用例 | 默认环境 / 参数 | 采集指标与口径 |
|---|---|---|---|
| `regression` | `r2-reg-wire-session` | `DEEPINFER_DOSA_PP=0`；`test_activation_wire*` + `test_shadow_cohort.py` | 全部 65,536 BF16 位模式、`Stage.wire_session` 协议锁与 `__new__` 回归 |
| `regression` | `r2-reg-scaling-hetero` | `test_four_mac_suite.py` | `#28` `scaling.py` 后半程校准、`#05` 首差报告、PR #17 2/3/4/6 节点计划 |
| `regression` | `r2-reg-subexpert-gap-256k` | `test_subexpert.py` | `DEFAULT_MAX_GAP_BYTES = 256 KiB` 间隙丢弃缓冲与无损置换 `rel_err < 1e-4` |
| `regression` | `r2-reg-victim-cache` | `qwen_victim_sort_replay.py --slots 202 1618 3236` | Issue #12 #14 精确淘汰缓存一致性（`exact_match=True`）与耗时 |
| `regression` | `r2-reg-batch-invariance` | `routing_replay.py verify-invariance` | `#05` 槽位/行序/分组宽度/hit-first 置换验证 |
| `regression` | `r2-reg-radix-bands` | `DEEPINFER_DOSA_PP=0 DEEPINFER_RADIX_BANDS=1`，`--mode tiled` | PR #22 精确分段 radix（M4 选择核 -29%..-41.5%，逐 ID 精确） |
| `regression` | `r2-reg-indexer-queue` | `DEEPINFER_DOSA_PP=0 DEEPINFER_INDEXER_QUEUE=1`，`--mode default`（`auto`） | PR #15 精确分块队列（M4 峰值显存 -68%，注意需 `auto` 模式） |
| `regression`（可选） | `r2-reg-l20-block-first` | `DEEPINFER_DOSA_PP=0 DEEPINFER_L20_BLOCK_FIRST=1` | `xieshubin2020` 精确 L20 block-first 双输出（`cand_topk_blocks >= topk+1` 精确；-81.6% vs block / -99.3% vs tiled）；优先用真实 L20 捕获，否则仅作 L2 代理 |
| `regression` | `r2-reg-deepseek-exact-4mac` | `0-10,11-21,22-31,32-39`，`DEEPINFER_DOSA_PP=0`，`wave` | 四机 16×8×16 精确回归，对比 `ce9396d` Round-3 基线（12.85 tok/s） |
| `regression`（可选） | `r2-capture-l20-opt-in` | `scripts/capture_indexer.py OUT.npz 8192` | 仅在缺失真实 L20 输入时手工执行；不修改 `flash_indexer_mlx.py` / `dosa_plus_plus.py` |
| `dosa_pp` | `r2-dosapp-replay-{128k,262k}-*` | `DEEPINFER_DOSA_PP=0` vs `1`（`B=S=4096 / 8192 / 12288`） | 真实 Layer-2 捕获（`262144` / `524288`）：延迟、峰值 Metal、相对精确集合召回率 |
| `dosa_pp` | `r2-dosapp-ablation-262k-*` | `DYN_SEED=0`（静态前缀）vs `DYN_SEED=1`（动态投票）、`ADAPT_MIX=1`（自适应 2G/2L）、`FP8_SCAN=1`（E4M3 方向仿真） | Appendix A / Section 7 单变量消融：seed 重合率、按来源救援率与 `n_global` 迁移、FP8 扫描召回率 |
| `dosa_pp` | `r2-dosapp-e2e-{128k,262k}-*` | `deepseek_mesh_replay.py --shard-kv --packed-kv`，同上 4 组开关 | 端到端 `ttft_s`、`decode_tok_s`、`peak_mlx_bytes`、`swap` 与逐 ID 对比 |
| `niah` | `r2-niah-{exact,dosa_pp_4k,dosa_pp_8k}` | `bench_quality_and_niah.py --only-niah --niah-contexts 16384,32768,65536,131072 --chunk 8192` | 长上下文精确口令检索率（exact vs 近似 `DoSA++ B=4K/8K`） |
| `hetero` | `r2-hetero-plan-export` | `experiments/four_mac_hetero.example.toml`，`--profile core --plan` | PR #17 异构集群 per-rank `deepseek_cache_gib` / `qwen_cache_gib` 与总预算验证 |

> **口径约束**：`DEEPINFER_DOSA_PP=0` 为精确路径；`DEEPINFER_DOSA_PP=1` 为近似路径，**必须单独成表**，不得混入精确榜。本地单机 `--dry-run` 或回环测试不能替代物理 4-Mac Thunderbolt 链路验收。

### 芯片条件开关（仅在对应芯片上启用，默认关闭）

| 芯片 | 环境变量 | 来源 | 说明 |
|---|---|---|---|
| Apple M4 Max | `DEEPINFER_M4_MAX_DENSE=1` | PR #26 | 稠密打分专核（非 M4 Max 严格回退） |
| Apple M4 Pro | `DEEPINFER_M4_PRO_GATHER=1` | PR #27 | 候选 gather 专核（配套 `experiments/m4_pro_gather_ab.py`） |
| Apple M1 Pro | `DEEPINFER_M1_PRO_PAIRS=1` | PR #24 | `auto` 模式下按偶对分批退役 tile（仅 `Apple M1 Pro`） |
| Apple M5 | `DEEPINFER_M5_EXACT_TILES=1` / `DEEPINFER_M5_DENSE=1` | PR #20 / PR #16 | M5 MPP 精确分块 / 融合稠密打分 |
| Apple M6 | `DEEPINFER_M6_MPP=1` | PR #25 | M6 MPP 复放路径（复用 PR #16/#20 内核） |

## 3. 执行清单（预计 60–90 分钟）

1. **T+0–5 min · 预检与计划固化**：确认四机网格与 swap，运行 `fourmac_round2.py --suite all --dry-run --out $OUT` 固化 `round2-plan.json` 与 PR #17 `inventory-latest.json`。
2. **T+5–20 min · 本地精确回归与 Round-3 精确基线**：运行 `fourmac_round2.py --suite regression --execute-local`（含 `wire_session`、`scaling.py`、`subexpert 256 KiB`、victim cache、`#05` 置换、PR #22 `RADIX_BANDS=1`、PR #15 `INDEXER_QUEUE=1`）。
3. **T+20–30 min · 可选 L20 捕获与精确双输出**：若无真实 L20 捕获，执行 `r2-capture-l20-opt-in`，再用 `DEEPINFER_L20_BLOCK_FIRST=1` 对真实 L20（或 proxy）验证双输出精确性与显存峰值。
4. **T+30–45 min · 四机精确基线**：执行 `r2-reg-deepseek-exact-4mac`（`0-10,11-21,22-31,32-39`，`DEEPINFER_DOSA_PP=0`），与 `ce9396d` Round-3 基线对照。
5. **T+45–75 min · DoSA++ 端到端 TTFT / 峰值矩阵 & 消融**：依次跑 `128K` / `262K` 的 `exact / 4K / 8K / 12K`（`r2-dosapp-e2e-*`）与 262K 消融（`static_seed / dyn_seed / adapt_mix / fp8_scan`）。
6. **T+75–90 min · 长上下文 NIAH**：跑 `r2-niah-{exact,dosa_pp_4k,dosa_pp_8k}`（16K–128K），核对口令检索准确率。

## 4. 典型命令

```bash
# 1. 导出完整计划（写入 round2-plan.json，不触发 SSH / GPU）
PYTHONPATH=. .venv/bin/python experiments/fourmac_round2.py \
  --suite all \
  --config experiments/four_mac.local.toml \
  --hetero-config experiments/four_mac_hetero.example.toml \
  --out experiments/results/fourmac-round2-$(date +%Y%m%d) \
  --dry-run

# 2. 仅执行非 opt-in 的本地回归检查（pytest、victim cache、#05 置换）
PYTHONPATH=. .venv/bin/python experiments/fourmac_round2.py --suite regression --execute-local

# 3. 导出异构多机 PR #17 计划（示例：1×64 GiB + 3×24 GiB）
PYTHONPATH=. .venv/bin/python -m experiments.four_mac \
  --config experiments/four_mac_hetero.example.toml \
  --profile core --plan

# 4. （可选）补采真实 L20 索引输入
PYTHONPATH=. .venv/bin/python scripts/capture_indexer.py \
  experiments/results/fourmac-round2/captures/l20-real-8192.npz 8192
```

## 5. HotOS 2027 产物与验收记录要求

每组四机/单机实验固定权重、输入、种子、预算与顺序（至少 3 对交错运行或 6 轮组件交错），同时落盘以下用于论文 `[TBD: 4-Mac R2]` 填表的原始产物：
- 原始 JSONL / `round2-plan.json` / `summary.json` / `tokens_*.r*.npz`；
- 精确路径（`DEEPINFER_DOSA_PP=0`、`RADIX_BANDS=1`、`INDEXER_QUEUE=1`、`L20_BLOCK_FIRST=1`）的 `step0`、全长一致 ID 数、`first_divergence` 与峰值显存；
- 真实 L20 捕获（`captures/l20-real-*.npz`）及双输出精确性校验；
- `DoSA++` 近似路径（`4K / 8K / 12K` 与 4 组消融）的端到端 `ttft_s`、`peak_mlx_bytes`、swap 增量与 `niah/*.json` 口令检索率；
- PR #17 异构四机各节点实际缓存预算、芯片、统一内存与物理链路方向速率（缺失项留空）。
