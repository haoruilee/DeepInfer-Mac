# Qwen：先判断能否免搬，再优化必须搬的字节

2026-12-28，基线 `cfabcb3`，复测采用 [#43](https://github.com/haoruilee/DeepInfer-Mac/pull/43) 的 `59674b3` 和 [#35](https://github.com/haoruilee/DeepInfer-Mac/issues/35) 修复。Apple M4 24 GiB，macOS 26.6.2，MLX 0.32.4。以下本机数据为合成 KV 回放，不需要完整权重。

## 48 层重绑：用 60.75 MiB 空槽换掉两次复制

连续布局 Q8 的 Metal 核按物理槽号寻址，存活行不必连续。16 行中的第 2、5、8、11 行退出后（从 0 起算），余下 12 行分成五段。默认按碎片数压紧，四个新请求到达时再扩回。开启 `DEEPINFER_Q8_KEEP_HOLES=1` 可以暂留空槽，直接补位。

旧策略把整个阶段的预算定为 2 MiB；48 层即使只有四个空槽、容量 32 也需 6.75 MiB。新策略在碎片超过四段时要求：无新行、时间容量不变、占用率至少 75%、每层空槽最多 2 MiB，整个阶段最多 64 MiB。最后一项避免层数增加导致预算无界增长。开关默认关闭。

- Qwen3-30B-A3B 每个槽位、每个时间步：K/V 两份 × 48 层 × 4 个 KV 头 × 36 个 `uint32` × 4 B = **55,296 B**。
- 初始长度 255，预留下一个 token 和 32 个位置后容量为 288。四个空槽占 4 × 288 × 55,296 = **63,700,992 B**；若容量为 320，需 70,778,880 B，超过预算，照常压紧。
- 等长情况下存活行共需复制 2 次 × 12 行 × 255 × 55,296 = **338,411,520 B**。按已提交长度计数，排除新请求上传、尾部清零、临时缓冲和缓存效应；不能据此推断 DRAM 实际读写字节。

| 退出后再补满 | 压紧 → 留槽，存活行复制量 (B) | 重绑中位数 (ms) | 留槽更快 | MLX 峰值最大值 (B) |
|---|---:|---:|---:|---:|
| 等长 255 | 338,411,520 → 0 | 119.83 → 36.47 | 8/8 | 575,031,760 → 273,547,280 |
| 混长 251–255 | 335,757,312 → 0 | 91.41 → 27.08 | 8/8 | 364,297,368 → 273,547,280 |
| 混长 251–255，两边均开启 #43 | 335,757,312 → 0 | 62.50 → 42.07 | 8/8 | 463,077,520 → 273,547,280 |

[原始记录](../paper/logs/q8-rebind-1228/m4.jsonl)。每组先做一对校验，再交替做 8 对计时。每次测量分别同步退出、补位两次 `rebind`，取两段耗时之和；峰值包含合成数据。补位后两种策略的槽位顺序不同，按返回的请求映射对照原始 K/V 的量化结果。每组两臂共校验 2 × (12 + 16) × 48 × 2 = 5,376 个已提交张量切片，逐字相同。各组顺序执行，仅比较同一行内的两臂；表中第三行的留槽路径不调用 resize。

## 必须扩容时，#43 将每个张量的多次复制合成一个 Metal 调度

`DEEPINFER_Q8_RAGGED_RESIZE=1` 会把源槽号和每头有效字数写入一个共享表。八行仅需 8 × 2 × 4 = 64 B。对 48 层八种长度、容量 256→320 的扩容，K/V 共 96 个张量；单次保留 85,542,912 B 有效内容，生成 141,557,760 B 新缓冲。该优化减少分组赋值，**不减少存活行的复制字节数**。

[独立扩容回放](../paper/logs/q8-rebind-1228/resize-m4.jsonl)两轮各预热 3 对、交替计时 12 对，第二轮反转顺序。混长中位数 6.424→3.580、6.090→3.141 ms（24/24 对更快），等长对照 10.308→10.164、10.404→10.538 ms（12/24）。每轮每个形状对照 96 个完整张量，包括未写入尾部。

```bash
export PYTHONPATH=.:scripts
.venv/bin/python -m experiments.q8_keep_holes_ab
.venv/bin/python - <<'PYTHON'
from experiments import q8_ragged_resize_ab as bench
bench.mx.random.seed(260126)
for repeat in range(2):
    for case in bench.CASES[::1 if not repeat else -1]:
        if case[0] in ("mixed", "uniform-control"):
            bench.run(case, repeat, bench.RollingKVState)
            bench.mx.clear_cache()
PYTHON
.venv/bin/python -m pytest -q tests/test_qwen_q8_keep_holes.py tests/test_qwen_ragged_resize.py
```

## 社区 PR 取舍

表中 #19 的 M4 数字来自[早期回放](community_eval_zh.md)，其他机型数据由各 PR 作者提供。以 `cfabcb3` 为基线，#18 部分移植、#19 已移植、#43 本轮新增，其余为候选。不同芯片、MLX 版本和缓存预算的结果不能直接相加。

| PR / 评审版本 | 代码与证据 | 处理建议 |
|---|---|---|
| [#18](https://github.com/haoruilee/DeepInfer-Mac/pull/18) `e63d440` | `5fab320` 已移植 M5 ≤32 token 的 Q4 分 prompt 投影；DeepSeek mHC 分组投影未移植。 | 单独重放 M5 Pro 的 mHC 修复，核对短尾与 2,048 行代价；作者报 3.72→6.20 ms。 |
| [#19](https://github.com/haoruilee/DeepInfer-Mac/pull/19) `fe33c13` | `5fab320` 已移植 8:1 BF16 直接读取，限制 ≥4 行、最短位置 ≥4096。M4 对当前寄存器分组默认路径慢 1.3–8.2%。 | 按已移植处理；保留显式选择。 |
| [#30](https://github.com/haoruilee/DeepInfer-Mac/pull/30) `45e65c2` | M2 Pro 54,909+256，固定原生因果遮罩后，直接组装对比拼接为 105.55→104.08 ms、217→110.25 MiB。 | 优先按降峰值评估。将作者的 2×2 对照纳入基准，补测分段数变化的首编译代价。 |
| [#32](https://github.com/haoruilee/DeepInfer-Mac/pull/32) `2664b66` | 128 维分页 Q8 成对预取保留 token 顺序，已有 partial/LSE 与借用前缀测试。M4 Pro 12×8,193 单层约 −19%；0.6B 两行 4,096 仅 −3.3% 至 −6.2%。 | 保持可选，补测自适应分区与成对读取的组合，短上下文单列。 |
| [#33](https://github.com/haoruilee/DeepInfer-Mac/pull/33) `9d799d7` | 真值开关触发额外 16 KiB 无缓存读。M1 作者报整板 7.5→13.3 W、1.05→1.13 J/token；20 µs 唤醒模式是另一条路径。 | 将读盘和忙等留在诊断实验，独立报告纯唤醒的能耗与无风扇持续性能。 |
| [#34](https://github.com/haoruilee/DeepInfer-Mac/pull/34) `db304d6` | M1 单个 8,266 token 请求预填充读量 76.1→25.2 GB。但服务端 `streamed_prefill_limit=max(2048,32*compact_rows)`，512 行设置会把单请求块放大到 16,384。 | 限制单请求自动值至 2,048，保留手动覆盖，测长请求中途插入短请求的等待。 |
| [#39](https://github.com/haoruilee/DeepInfer-Mac/pull/39) `481ca91` | M4 的 200 ms 空闲间隔在 64 步回放中 64.7→70.9 tok/s。只设间隔时，周期默认零，每步均可能休眠。 | 分离观测与调速，统计额外等待、端到端 p99 和能耗，避免把休眠遗漏在阶段耗时之外。 |
| [#41](https://github.com/haoruilee/DeepInfer-Mac/pull/41) `d30f9c0` | 通过缩小权重槽窗口或重复路由对改变 `gather_qmm` 调度。0.6 GiB、256 行时 M1 51.2–53.8→69.0–69.2 tok/s，M4 69.2–69.5→61.5–61.6。 | 按芯片区分；计入权重聚集字节和重复对，验证与同预算基线的 ID 一致性，不能只比不同预算之间。 |
| [#43](https://github.com/haoruilee/DeepInfer-Mac/pull/43) `59674b3` | 本轮已合入可选混长扩容；有双增长边界、空槽和合成 MoE logits/ID 对照。 | 仅在确需搬移时启用，等长和 BF16 继续使用原路径。 |
| [#49](https://github.com/haoruilee/DeepInfer-Mac/pull/49) `e0b0293` | 常驻 Q4 每次加载一个 16 B 的 `uint4` 路由表项，同时变更线程组。M5 Max 16 行 +7.04% / +7.53%；MLX 0.33.0 的 32 行只赢 3/6 对。 | 优先验证 16 行，拆分向量加载与线程组效应；不要外推到 SSD 流式路径。 |
| [#50](https://github.com/haoruilee/DeepInfer-Mac/pull/50) `bda83b9` | 2×2 Cascade 将显式线程组数组从 16,640 降到 8,320 B。M5 Max 54,909 前缀、四请求相对常规分页解码 +3.96% / +4.32%，计入建前缀只缩短 0.49% / 0.70%。 | 按同 ID 对照旧 Cascade；常规分页只匹配 48/144 条序列，另报奇数行退化。 |
| [#51](https://github.com/haoruilee/DeepInfer-Mac/pull/51) `9ad563b` | 连续 Q8 四行用谓词替代峰值分支；M4 32,768 单层回放配对中位数 −12.20%，混长 4,096 有一组 +13.04%。 | 先复核混长和分区边界，再看真实 48 层的解码收益。 |
