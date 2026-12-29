# 基础款 M5 上的 4 B 选择器

在 [#12](https://github.com/haoruilee/DeepInfer-Mac/issues/12) 的 16 GiB 机器上复用现有打包选择器。基线为 `13205ab504733acaede645abb7767fc522b23395`。设备为 Apple M5，16 GiB，macOS 27.2.1，Python 3.14.5，MLX 0.33.0，NumPy 2.6.0。仅回放仓库 Layer 2 捕获，未测整模型、生成吞吐或换页。

**建议保留为独立实验开关。** 设置 `DEEPINFER_M5_RADIX_SPLIT=1` 后，仅在基础款 Apple M5 的 Metal GPU 上，对 1–16 行、131072–262272 键的 BF16 Top-512 生效。原评分、并列次序、分区数量和其他机型的设置不变。显式 SCAN4 或 BANDS 仍优先。去掉开关恢复默认。

## 单层耗时

复用 [A/B 驱动](../experiments/m4_radix_split_ab.py)。三份长输入各取末尾 1、2、4、8、9、16 行，另加裁至 196693 键的 coherent16。两个进程分别正向和完整逆向遍历这 19 组。每个计时项预热 4 对，再交替 AB/BA 各 20 对，计到 `mx.eval(ids)`。每次都在计时外检查捕获的有序 ID。每组计算 `1 − median(split) / median(stock)`，下表取各组等权中位数。峰值差为两路径在该组最大的 MLX 额外分配量相减，正值表示打包多用内存。

| 测量项 | 顺序 | 耗时降幅 | 更快的组 | 更快的配对 | 峰值差范围（字节） |
| --- | --- | ---: | ---: | ---: | ---: |
| 仅选择 | 正 | 41.26% | 18/19 | 731/760 | −2361924 至 +262152 |
| 仅选择 | 逆 | 40.09% | 19/19 | 735/760 | −2361924 至 +262152 |
| 完整索引器 | 正 | 6.26% | 19/19 | 577/760 | −2361908 至 +666206 |
| 完整索引器 | 逆 | 6.75% | 19/19 | 603/760 | −2361908 至 +262152 |

两处波动值得单列。每处另起三个进程，各只测该形状 80 对，不并入上表。

- 4 行 × 262272 键的完整索引器在[直接调用内核的预试](https://github.com/haoruilee/DeepInfer-Mac/issues/12#issuecomment-8186250100)中慢了 18.11%。本次走开关，正序从 3681.45 到 3679.25 µs，差距仅 0.06%，逆序降 3.47%。三次单测分别降 3.05%、3.45%、2.31%。
- 1 行 × 131200 键单测选择器，正序从 276.00 到 484.75 µs，慢 75.63%，逆序降 26.15%。三次单测降 13.15%、7.22%、11.11%。该组完整索引器正逆序分别降 11.51%、15.83%。单项回退没有稳定重现，不能保证每次都更快。

## 正确性与边界

[分流观察](../experiments/m5_pro_verify_dispatch.py)与计时分开。19 组完整索引器关闭开关均未走打包路径，开启后每组走一次。26,755,408 个 BF16 分数逐位相同，69,632 个有序 ID 均与捕获一致。两行共分配 131200 键、第一行可见 511 键时，将第二行可见数从 131071 逐一增加至 131073，打包次数依次为 0、1、1，第一行末位始终为 −1。

[全行复查](../paper/logs/m5-base-1229/coverage.py)将每份未裁剪捕获的 256 行分别按 1 到 16 行连续分批，末批不足也保留。共 2616 批，每批都实际进入打包路径，累计对照 2,416,729,932 个 BF16 分数和 6,291,456 个有序 ID，未发现差异。这里按批大小重复计数，原始查询共 768 行。

6 组 FP4 构造共 19 个评分结果，其中 9 个触发开关，38,912 个有序 ID 在相同评分下均一致。更换评分方式仍有风险。例如两行、131073 键时，ID 511 得 2⁻²⁷，尾键在默认评分下为 0，在 block 下为 2⁻²⁶，末位胜者随之从 511 变为 131072。因此保留本机评分。

## 复现

仓库根目录运行，开始前清除 `DEEPINFER_*` 覆盖项。下列命令将新输出写入临时目录。最后一行复算[随附数据](../paper/logs/m5-base-1229/)，不覆盖原始记录。

```bash
export PYTHONPATH=.:experiments:scripts
log=paper/logs/m5-base-1229
tmp=$(mktemp -d)
python experiments/unpack_frontier_captures.py "$tmp"
for order in forward reverse; do
  python "$log/replay.py" "$tmp" "$order" > "$tmp/$order.jsonl"
done
for case_name in focus first; do
  for i in 1 2 3; do
    python "$log/replay.py" "$tmp" "$case_name" > "$tmp/$case_name$i.jsonl"
  done
done
python experiments/fp4_index_cutoff.py > "$tmp/fp4.jsonl"
python experiments/m5_pro_verify_dispatch.py > "$tmp/dispatch.jsonl"
python "$log/coverage.py" "$tmp" > "$tmp/coverage.jsonl"
python "$log/summary.py"
```
