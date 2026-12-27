# 多机推理：校正流量估计，省去一次激活复制

2026-12-28 · Apple M4，24 GiB，macOS 26.6.2，Python 3.12.14，NumPy 2.5.4，Apple Clang 21。以下分别测量本机 CPU 编解码、本机套接字和历史多机日志，不能据此推算物理集群的生成吞吐。

| 项目 | 结论及依据 |
|---|---|
| [#17](https://github.com/haoruilee/DeepInfer-Mac/pull/17) / [#14](https://github.com/haoruilee/DeepInfer-Mac/issues/14) | 已移植至 `6b1f26e`，无需重复合并草稿。2、3、6 节点的预算与分层测试、2 和 3 节点的报告测试通过，补跑 8、9 节点 core 计划断言也通过。无覆盖的四机配置保留 1/2/4 对照。异构示例四机 Qwen 强扩展预算为 4/0.6/0.6/0.6 GiB，DeepSeek pipeline 和 KV mesh 均为 18/3.9/4.5/4.5 GiB。链路栏报告各方向 8 MiB 探针结果，缺测留空。 |
| [#40](https://github.com/haoruilee/DeepInfer-Mac/pull/40) | 采纳原提交 `18935f9`。时间仍取后半程；激活和远端读取的累计字节按全程 `steps × waves` 平摊。显式的单波次远端流量不再除一次。 |
| [#37](https://github.com/haoruilee/DeepInfer-Mac/pull/37) | 采纳原提交 `f1b7686`。Apple ARM64 使用 NEON，每 8 个 BF16 打包 3 个指数码字节，256 种转义掩码共用 4 KiB 查表。跨 CPU / NumPy / MLX 检查覆盖 65,536 种 BF16 位型、全部转义掩码和 8 元素尾块。x86_64 macOS 标量分支通过交叉语法检查。 |

## 两次改进分别省掉了什么

**编解码。** 将[六份真实激活](../paper/logs/night18/captures/activation-wire-ma4.npz)按文件顺序拼接，用 NumPy `resize` 重复至目标行数，每行 4 × 5,120 个 BF16。原生 GCD（`cfabcb3`）和 GCD + NEON 各热身两次，交替顺序测 16 对，计时包含打包和解包。两种原生库均实际加载，计时外检查与 NumPy 的逐块字节一致性及交叉解码。六份原始输入、一次拼接、三次扩展共 160 对，NEON 全胜。[原始纳秒记录](../paper/logs/cluster-20261228/codec.jsonl)

**发送。** `eb73697` 把 CPU 发送线程在出队后生成的各块有效前缀直接交给 `Mesh.send`，同步发送完即释放。每帧省掉一次与压缩载荷同大的复制；网络传输字节数不变。2,048 行的 160 个块共用 99,614,880 B 暂存区，省去另建 61,269,377 B 的紧凑副本。暂存区会一直保留到发送结束，因此对外接口仍默认返回独立紧凑数组。这里核算的是数组长度，非硬件总线流量或 RSS。

| 行数 | 原始 → 压缩载荷 (B) | 仅编解码：原生 → NEON (ms) | NEON 单帧：复制 → 视图 (ms) | 视图胜 / 18 | 裸 BF16 单帧 (ms) |
|---:|---:|---:|---:|---:|---:|
| 512 | 20,971,520 → 15,321,601 | 3.817 → 1.722 | 4.031 → 3.854 | 14 | 2.966 |
| 2,048 | 83,886,080 → 61,269,377 | 13.178 → 7.150 | 15.533 → 13.393 | 17 | 10.365 |
| 2,560 | 104,857,600 → 76,576,201 | 16.380 → 8.341 | 22.599 → 21.750 | 15 | 15.034 |

单帧从 Stage 入队计到接收端出队，包括发送与接收线程、Mesh 消息头、额外的每行 16 B 混合系数和本机 Unix socket，表中载荷只计激活。每轮三臂，六种顺序各三次，另有两轮热身。按 Mesh 设为 [8 MiB 收发缓冲](../paper/logs/cluster-20261228/iov-8m.jsonl) 时，2,048 行中位延迟降低 13.8%，但裸 BF16 在本机仍然最快。16、96 行首次试验视图分别慢 27.3%、19.5%；[同缓冲下的短帧复测](../paper/logs/cluster-20261228/iov-crossover.jsonl)各 72 轮，分别胜 64、60 轮。短帧收益在两次试验中不稳定。[默认 8 KiB 缓冲](../paper/logs/cluster-20261228/iov-8k.jsonl)甚至会改变裸传和压缩的排序，不能据此强开压缩。三轮共 1,830 帧（含热身、不可压缩对照）头部、位型、混合系数和计数均一致。

## 流量校正何时改变切分

[回放记录](../paper/logs/cluster-20261228/planner.jsonl)覆盖四机历史摘要和 night18 的两个 DeepSeek 日志，24 组中 70 个非零计数（含 8 个压缩计数）均能还原原始流量，24 个末级计数仍为零。首轮 `million-wave` 的 rank 0 发送 41,943,040,000 B，除以 100 步 × 4 波后得到 104,857,600 B，原估计高出一倍。按 1.8 GB/s 算，原估计每波每步虚增 58.25 ms；历史 24 组的最优切分均未变。合成回归用例中，校正可避免把预估瓶颈从 28 ms 增至 30 ms。

从仓库根目录复现当前发送路径和回归测试：

```sh
export PYTHONPATH=.:scripts
.venv/bin/python experiments/activation_wire_iov.py
.venv/bin/python -m pytest -q tests/test_four_mac_suite.py tests/test_activation_wire*.py \
    tests/test_index_wire.py tests/test_batch.py::test_mesh_scatter_gather_partial_frames
```
