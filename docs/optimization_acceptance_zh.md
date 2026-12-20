# DeepInfer-Mac 下一代深度优化验收规范与实测报告

本文档定义 [optimization_plan_zh.md](optimization_plan_zh.md) 中全部五项深度优化（`W1`–`W5`）的硬性验收门禁、验证命令与实测结果记录表。任何子项必须同时通过 **正确性/不变式门禁** 与 **24 GB Apple M4 实机性能/资源门禁** 方可判定为通过。

---

## 一、全局回归门禁（`G0`）

- **G0.1 现有全量测试零退化**：仓库原有 `pytest` 测试集 100% 通过，所有原有默认模式（`contiguous`、`q8`、`paged`、标准 `ExpertStore`、未开启 ` pack_activations` / `remote_slab` / `wave_shield` 的路径）API 与输出保持不变。
- **G0.2 零非预期内存/文件残留**：所有实机冷读或子专家重排测试的临时大文件统一放在 `~/runs/nextgen-verify/` 并在测试收尾或固定配额内管理，不污染仓库工作树，主机零异常 Swap 暴涨。

---

## 二、分项验收门禁（`G1`–`G5`）

### G1：Paged-Q8 KV Cache 与寄存器分组多头 Metal GQA（`W1`）

| 验收项 | 硬性通过标准 | 验证手段 |
|---|---|---|
| **G1.1 数值精度与页生命周期** | 在任意序列长度（`1..8192`）、跨页边界（`63→64→65`）、多行前缀共享、引用计数释放复用及 `>=8192` 负页号借用前缀下，`PagedQ8Wave` 输出与解包仿射 Q8 稠密参考注意力的最大绝对误差 `< 2.5e-2`；寄存器分组 BF16 Paged GQA 与原内核最大误差 `< 1e-2` | `pytest tests/test_paged_q8.py`（已通过 `9/9`；`QGROUP<=4` + `uchar4`/`fma` 修复后，Q8 微基准 `1.15×` / BF16 reggroup `1.36–1.39×` vs legacy） |
| **G1.2 26.9K 真实共享长文档降内存与提速** | 在 24 GB M4、16 GiB 常驻 `Qwen3-30B-A3B`、`26,909` token 共享文档（`4 × 128` 并发续写）上：`paged_q8` 相比原 BF16 `paged`（基线 `19.15 GiB`、`14.76 tok/s`）**KV 页池内存精确下降 `43.75%`**，峰值 Metal 内存降至 **`< 18.2 GiB`**，解码吞吐高于同机原 BF16 `paged`，且重复运行输出 Token 100% 确定性一致 | `experiments/verify_next_gen_optimizations.py --suite w1` |
| **G1.3 54.9K（`54,909` tokens，超五万 Token）单机 24 GB 边界** | 在同一台 24 GB M4、16 GiB 常驻 `Qwen3-30B-A3B` 上，使用 `--document-rows 4000` 生成 **`54,909` tokens（`54.9K`）** 共享文档并并发执行 `4 × 64` 续写（注：`53,818` / `53.8K` 为内核微基准 `2×26,909` 翻倍长度）：`paged_q8` 通过分块增量量化 `extend_resident_q8()` 在 **`< 21.0 GiB` 峰值 Metal 内存、0 Swap 写出** 下跑完（突破原 BF16 24 GB 容量上限）；无头干净节点（`m4a`/`m4b`）用于复验零 Swap | `experiments/verify_next_gen_optimizations.py --suite w1`；4 机无头复验见 `experiments/four_mac/NEXT_GEN_RUNBOOK_zh.md` |

---

### G2：16 KiB 零填充页对齐的子专家活跃 Tile 流式引擎（`W2`）

| 验收项 | 硬性通过标准 | 验证手段 |
|---|---|---|
| **G2.1 16 KiB 零填充整除与 100% Tile 代数等价** | `Qwen3-30B-A3B`（`ΔI=64, T=12`）与 `DeepSeek-V4.1 (3,3,3)`（`ΔI=128, T=18`）的 `W1` 头及每个 `(W3_t, W2_t)` Tile 束字节数均为 `16,384` 的精确整数倍（`padding == 0`）；当活跃比例 $\rho = 1.0$（$k_t = T$）时，输出与原 `ExpertLayout` 整专家 `qmm` 最大相对误差 `< 1e-4`（BF16 累加精度内等价） | `pytest tests/test_subexpert.py` |
| **G2.2 真实模型层冷 `F_NOCACHE` 降 I/O 与保真度** | 基于真实 `Qwen3-30B-A3B` 与 `DeepSeek-V4.1`（`dsv41-mac`）专家权重及真实隐藏态分布：在门控累积能量阈值 $\eta \in [0.97, 0.99]$（或活跃 Tile 比 $\rho \in [0.50, 0.67]$）下，**每路由专家实际 SSD 读取字节数下降 `30%–45%`**，冷 `F_NOCACHE` 执行延迟显著低于整专家冷读，且输出隐藏态余弦相似度 **`>= 0.990`** | `experiments/verify_next_gen_optimizations.py --suite w2` |

---

### G3：Shadow-Cohort 预取耦合亲和双波护盾（`W3`）

| 验收项 | 硬性通过标准 | 验证手段 |
|---|---|---|
| **G3.1 最小容量零死锁安全不变式** | 在最小合法预算 $M_{\min} = 4 D \sum_g c_g$ 及随机并发预取压力下，`set_wave_shield` 永不挤占当前层需求槽位与前两轮 `async_eval` 钉住槽位（0 次 `MemoryError`，生成输出与无护盾 **100% bit-exact**） | `pytest tests/test_shadow_cohort.py` |
| **G3.2 跨波降 Miss 与多进程满占空比流水线验证** | 在多波循环负载下，相比无护盾 `W=4` 独立波循环，`Shadow-Cohort` 显著降低跨波专家未命中读取量，同时在本地 4 进程回环 TCP 流水线（`Qwen3-30B-A3B`）中保持 **`W = N = 4` 全阶段满在途波数**（消除同步 `g=2` Cohort 的 50% 结构性环等待，且贪心 Token ID 100% 一致） | `experiments/verify_next_gen_optimizations.py --suite w3` |

---

### G4：L2 跨机内存专家池（`W4`）

| 验收项 | 硬性通过标准 | 验证手段 |
|---|---|---|
| **G4.1 零拷贝数值一致性、O(1) 短路与断连自愈** | L2 远端 RAM 命中写入 `Slab` 的 9 个权重/缩放/偏置张量与本地 `preadv` **100% 逐字节一致**；L2 命中时本地 SSD 读取增量为 `0`；未在目录中的专家 `0` 网络请求；当远端 `ExpertCacheServer` 中途强制关闭时，`ExpertStore` 自动无缝回退本地 SSD 且不丢数据、不报错 | `pytest tests/test_remote_slab.py` |
| **G4.2 真实 `Qwen3-30B-A3B` Donor + Worker 端到端实测** | 启动真实权重 Donor 进程 + `0.5 GiB` 受限缓存 Worker 进程：输出贪心 Token ID 与纯本地 SSD 模式 **100% 一致**，L2 覆盖层的本地磁盘未命中读取降至 `0`，回环 TCP `recv_into` 传输速率达到高吞吐线速 | `experiments/verify_next_gen_optimizations.py --suite w4` |

---

### G5：无损激活线速编解码（`W5`：GCD/ARM64 C vs 混合 Metal/CPU）

| 验收项 | 硬性通过标准 | 验证手段 |
|---|---|---|
| **G5.1 全位域 0-ULP 无损兼容** | 覆盖全部 `65,536` 种 `uint16`/BF16 位模式（含正负零、次正规数、极值、NaN/Inf 边界）以及随机高动态范围激活张量：`pack_activation_mlx` ↔ `unpack_activation_mlx` 与原 `pack_activation` ↔ `unpack_activation` **双向交叉编解码 100% 逐比特无损还原（0 bit diff）** | `pytest tests/test_activation_wire_metal.py` |
| **G5.2 DeepSeek `83.89 / 104.86 MB` 阶段激活实机加速比** | 在真实 DeepSeek-V4.1 阶段边界规模（`2048 × 4 × 5120` = `83.89 MB` / `2560 × 4 × 5120` BF16 = `104.86 MB`）上：保持 `~28–30%` 无损体积压缩率（0-ULP）的同时，加速路径端到端耗时相比原 NumPy 实现 **提速 `>= 5.0×`**（须明确区分 **GCD ARM64 C** 与混合 **Metal/CPU `pack_activation_mlx`** 两条后端；当前不存在 `di_bf16_wire_unpack` Metal 内核） | `experiments/verify_next_gen_optimizations.py --suite w5` |

---

## 三、实测验收结果汇总表

> 数据来源：`docs/next_gen_acceptance_results.json`（设备 `Device(gpu, 0)`，`m4-local` 24 GB M4，时间戳 `2026-12-20T16:20:07Z`）。
> `G0` 全量 `pytest tests/` 回归已通过（`286 passed, 1 warning in 117.73s`；W1–W5 专项 5 文件 `22 passed in 2.11s`）。

| 门禁 | 关键指标 | 基线（优化前） | 优化后实测 | 达标判定 |
|---|---|---|---|---|
| **G0** | 全量 `pytest` 回归（原有 + 新增） | — | **`286 passed, 1 warning in 117.73s`**（仅 `tests/test_vision.py:93` 既有 `torch.tensor` 告警；5 文件专项 `22 passed in 2.11s`） | **PASS** |
| **G1.1** | `tests/test_paged_q8.py` + 内核微基准（`26.9K` / `53.8K`） | `legacy` BF16：`3.903 / 7.421 ms`；KV `53.0 / 105.5 MiB`（旧 `QGROUP=8` 退化至 `0.32–0.33×`） | `9/9` 通过；KV `29.81 / 59.34 MiB`（**`-43.75%`**）；`reggroup_bf16` **`2.864 / 5.337 ms`（`1.36× / 1.39×`）**；`paged_q8` **`3.392 / 6.436 ms`（`1.15× / 1.15×`）** | **PASS** |
| **G1.2** | `Qwen3-30B` `26,909` tokens（`4×128`, `16 GiB`） | BF16 `paged`：`14.76 tok/s`, `19.15 GiB`, prefill `185.68s` (`18.39 GiB`), swap `-1766.0 MB` | `paged_q8`：**`18.96 tok/s`（`1.285×`）**, **`17.78 GiB`（`-1.37 GiB`）**, prefill `192.14s` (`17.43 GiB`), swap `-184.1 MB`；repeat `18.90 tok/s`, `17.78 GiB`, swap `-56.0 MB`；`exact_ids=True`, `first_tok=4/4` | **PASS** |
| **G1.3** | `Qwen3-30B` **`54,909` tokens（`doc_rows=4000`, `4×64`, `16 GiB`）** | 超出 BF16 Paged 24 GB 上限；修复前 `from_seq_kv` 预填充全 BF16 触发 OOM/Swap 抖动 | `extend_resident_q8()` 跑通：**峰值 Metal `19.22 GiB`（`< 21.0 GiB`）**, prefill `850.3s` (`19.04 GiB`)；但在驻留 ~5 GiB 桌面应用的 `m4-local` 上（`19.22+5 > 24 GiB`），decode 发生 Swap（**`+557.4 MB`**, `768.28s`, `0.33 tok/s`） | **PARTIAL**（峰值 Metal **PASS**；共享桌面机 0-swap **MISS**，待无头 `m4a`/`m4b` 复验） |
| **G2.2** | Qwen3-30B L12 冷 `F_NOCACHE`（`padding=0`） | `full_12of12`: `129.17 MB`, `130.26 ms`, `pread=93` | `gate_top8of12`: `108.82 MB` (**`-15.8%`**), `106.37 ms` (`1.22×`), **`pread=293` (3.15× 碎片化)**, `moe_delta_cos=0.908`, `layer_out_cos=1.000`；`contig_prefix8of12`: `86.11 MB` (**`-33.3%`**), `92.25 ms` (`1.41×`), `pread=83`, `moe_delta_cos=0.874`, `layer_out_cos=1.000`；`contig_prefix6of12`: `70.78 MB` (**`-45.2%`**), `78.13 ms` (`1.67×`), `pread=80`, `moe_delta_cos=0.785`, `layer_out_cos=0.99999` | **PARTIAL**（动态 `gate_top` 未达 `30–45%` 且 `pread` 膨胀；仅离线 `contig_prefix` 达 `33.3–45.2%`；`cos >= 0.990` 仅指 **`layer_out_cos`**，非 `moe_delta_cos`） |
| **G2.2** | DeepSeek-V4.1 L20（32 专家, `padding=0`；**合成随机激活/路由**） | `full_18of18`: `449.0 MB`, `188.08 ms`, `pread=55` | `gate_top12of18`: `338.33 MB` (**`-24.6%`**), `157.54 ms` (`1.19×`), `pread=150`, `moe_delta_cos=0.872`, `layer_out_cos=1.000`；`contig_prefix10of18`: `262.06 MB` (**`-41.6%`**), `128.88 ms` (`1.46×`), `pread=48`, `moe_delta_cos=0.819`, `layer_out_cos=1.000` | **PARTIAL**（合成 `mx.random.normal` 输入/路由，非真实 DeepSeek 分布；同上 `contig_prefix` / `layer_out_cos` 说明） |
| **G3.2** | Shadow-Cohort **Live** 4 进程回环 TCP（`W=N=4`） | `wave`: `13.84 tok/s`, `1.084 GB/step`, 命中率 `25.96%` | `shadow`: `W=N=4` **100% 占空比**, `112/112` exact（vs `single B=16` `100/112`）, **`14.27 tok/s` (`+3.1%`)**, `1.064 GB/step` (`-1.8%`), **命中率 `25.96%`（`0.00 pp` 持平）** | **PARTIAL**（占空比与 exact parity **PASS**；live 命中率持平） |
| **G3.2** | Shadow-Cohort **Stage Replay**（`0.65 GiB`） | `plain_w4`: `10545.17 MB`, 命中率 `33.05%`, `shield_hits=0` | `shadow_cohort_w4`: `9337.50 MB` (**`-11.5%`**), 命中率 **`40.71%`（`+7.66 pp`）**, **`shield_hits=1075`**（`store.py` 已改为驻留优先轮询实施 `max_shield_frac=0.5` 上限） | **MET** |
| **G4.2** | L2 Donor+Worker（`2048` 专家 / `5.44 GB` RAM，仅预加载 `L00–L15` = 16/48 层） | 本地 SSD: `25498.98 MB`, `9.22 s` | 本地 SSD **`16809.10 MB`（`-34.1%`）**, 远端拉取 `8687.22 MB`（`3273` hits）, `recv_into` **`5.28 GB/s`**, wall **`7.85 s` (`1.17×`)**, `exact_24tok=true`, `exact_kill_16tok=true`, `fallbacks=1` | **MET (with caveat)**（`-34.1%` 对应 16/48 层预加载；早期故障测试手动触发 client close，`ExpertCacheServer.close()` 现已断开活跃客户端 socket 且 `remote_slab.py` 在 donor `OSError` 时完整回收 `_pool`/`_all_socks`） |
| **G5.2** | `83.89 MB`（`2048×4×5120`）无损编解码 | NumPy: `161.21 ms`（`80.34+80.86`） | 压缩 **`-30.1%`** (`58.60 MB`), 0-ULP 精确。**GCD ARM64 C**: **`8.18 ms`（`19.71×`, `20.52 GB/s`）**；**Metal/CPU 混合 `pack_activation_mlx`**: `33.19 ms`（`4.86×`, `5.05 GB/s`；无 `di_bf16_wire_unpack`） | **GCD: MET / Metal: MISS**（`4.86× < 5.0×`） |
| **G5.2** | `104.86 MB`（`2560×4×5120`）无损编解码 | NumPy: `201.79 ms`（`100.35+101.44`） | 压缩 **`-30.1%`** (`73.25 MB`), 0-ULP 精确。**GCD ARM64 C**: **`9.92 ms`（`20.35×`, `21.15 GB/s`）**；**Metal/CPU 混合 `pack_activation_mlx`**: `43.15 ms`（`4.68×`, `4.86 GB/s`） | **GCD: MET / Metal: MISS**（`4.68× < 5.0×`） |

> **口径备注：** `G1.3` 中 `doc_rows=4000` 生成精确 `54,909` tokens（`54.9K`），不同于内核微基准翻倍长度 `53,818`（`2×26,909`）。`G2.2` 与 `G5.2` 的实测差异（`layer_out_cos` vs `moe_delta_cos`、合成输入、`GCD ARM64` vs `Metal/CPU 混合路径`）均已如实列出，供后续 4 机实验与论文撰稿直接引用。
