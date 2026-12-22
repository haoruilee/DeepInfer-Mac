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
| `regression` | `r2-reg-deepseek-exact-4mac` | `0-10,11-21,22-31,32-39`，`DEEPINFER_DOSA_PP=0`，`wave` | 四机 16×8×16 精确回归，对比 `ce9396d` Round-3 基线（12.85 tok/s） |
| `regression`（可选） | `r2-capture-l20-opt-in` | `scripts/capture_indexer.py OUT.npz 8192` | 仅在缺失真实 L20 输入时手工执行；不修改 `flash_indexer_mlx.py` / `dosa_plus_plus.py` |
| `dosa_pp` | `r2-dosapp-replay-{128k,262k}-*` | `DEEPINFER_DOSA_PP=0` vs `1`（`B=S=4096 / 8192 / 12288`） | 真实 Layer-2 捕获（`262144` / `524288`）：延迟、峰值 Metal、相对精确集合召回率 |
| `dosa_pp` | `r2-dosapp-ablation-262k-*` | `DYN_SEED=0`（静态前缀）vs `DYN_SEED=1`（动态投票）、`ADAPT_MIX=1`（自适应 2G/2L）、`FP8_SCAN=1`（E4M3 方向仿真） | Appendix A / Section 7 单变量消融：seed 重合率、按来源救援率与 `n_global` 迁移、FP8 扫描召回率 |
| `dosa_pp` | `r2-dosapp-e2e-{128k,262k}-*` | `deepseek_mesh_replay.py --shard-kv --packed-kv`，同上 4 组开关 | 端到端 `ttft_s`、`decode_tok_s`、`peak_mlx_bytes`、`swap` 与逐 ID 对比 |
| `niah` | `r2-niah-{exact,dosa_pp_4k,dosa_pp_8k}` | `bench_quality_and_niah.py --only-niah --niah-contexts 16384,32768,65536,131072 --chunk 8192` | 长上下文精确口令检索率（exact vs 近似 `DoSA++ B=4K/8K`） |
| `hetero` | `r2-hetero-plan-export` | `experiments/four_mac_hetero.example.toml`，`--profile core --plan` | PR #17 异构集群 per-rank `deepseek_cache_gib` / `qwen_cache_gib` 与总预算验证 |

> **口径约束**：`DEEPINFER_DOSA_PP=0` 为精确路径；`DEEPINFER_DOSA_PP=1` 为近似路径，**必须单独成表**，不得混入精确榜。本地单机 `--dry-run` 或回环测试不能替代物理 4-Mac Thunderbolt 链路验收。

## 3. 典型命令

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

## 4. 验收记录要求

每组四机/单机实验固定权重、输入、种子、预算与顺序（至少 3 对交错运行或 6 轮组件交错），同时落盘：
- 原始 JSONL / `summary.json` / `tokens_*.r*.npz`；
- 精确路径的 `step0`、全长一致 ID 数与 `first_divergence`；
- `DoSA++` 近似路径的 TTFT、峰值 Metal 节省、swap 增量与 NIAH 检索率；
- 各节点实际缓存预算、芯片、内存与物理链路方向速率（PR #17 自动汇总，缺失项留空）。
