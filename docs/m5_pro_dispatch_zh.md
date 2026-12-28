# M5 Pro 实测 #61 的选择器分流与 FP4 边界

对应 [#12 的复测请求](https://github.com/haoruilee/DeepInfer-Mac/issues/12#issuecomment-8135807956)。基于 `f22774ef8c14226a1533ef21b2d040245e4d5ded`，包含 [#61](https://github.com/haoruilee/DeepInfer-Mac/pull/61) 和 #63。Apple M5 Pro，48 GiB，macOS 27.3，Python 3.12.16，MLX 0.32.4，Metal GPU。使用仓库中的 Layer 2 捕获，无整模型推理。

**建议保留按芯片选择、默认关闭的开关。** 在 19 组捕获上，新路径的有序 ID 全部相符，完整索引器通常更快。8 行长输入的收益较小且有波动。FP4 对照仍能复现改变评分顺序导致的末位反转。

## 实际分流

[独立检查脚本](../experiments/m5_pro_verify_dispatch.py)复用原驱动的输入和调用方式，在计时以外观察最外层 `radix_topk_sorted` 的分数及 `_packed_radix_topk` 的调用次数，保留原实现和真实设备标识。默认路径没有调用打包选择器。启用 `DEEPINFER_M5_PRO_RADIX_SPLIT=1` 后，选择器与完整索引器的 19 组各调用一次。仅统计完整索引器，开关两侧 26,755,408 个 BF16 分数逐位相同，69,632 个有序 ID 也都与捕获一致。

另取分配宽度为 131200 的两行输入，第一行仅可见 511 键。第二行可见 131071、131072、131073 键时，短查询进入打包路径的次数依次为 0、1、1。分流使用裁剪后的宽度。三组有序 ID 均一致，第一行末位均补 -1。

## 配对耗时

每组预热 4 对，再交替运行 AB 和 BA 各 10 对，计至 `mx.eval(ids)`。两轮使用独立进程，只颠倒每份捕获的行数顺序，末尾均追加裁剪到 196693 键的 coherent16。降幅为各组的 `1 − median(split) / median(stock)` 再取中位数，各组等权。峰值差取该组两种模式的 MLX 最大额外分配字节数之差，正值表示打包路径使用更多内存。

| 范围 | 行数顺序 | 耗时降幅 | 更快的形状 | 更快的配对 | 峰值差范围（字节） |
|---|---|---:|---:|---:|---:|
| 仅选择 | 升序 | 39.70% | 19/19 | 364/380 | −2361924 至 +262152 |
| 仅选择 | 降序 | 40.92% | 19/19 | 366/380 | −2361924 至 +262152 |
| 完整索引器 | 升序 | 12.80% | 19/19 | 316/380 | −2361908 至 +1316190 |
| 完整索引器 | 降序 | 9.22% | 18/19 | 315/380 | −3189466 至 +262152 |

8 行、262272 键的完整索引器，升序耗时中位数从 5755.80 降至 5364.30 µs，降序却从 5549.70 升至 5936.15 µs。另起三个进程，各只跑 8 行，每组 50 对。这一形状的耗时分别降低 3.85%、1.22%、1.58%。绝对耗时有明显的进程间波动，无法据此给出稳定的最低收益或生成速度结论。

## FP4 截止位置

沿用 `fp4_index_cutoff.py` 的 6 组构造。Q 和 K 在 FP4 量化前后的 BF16 位模式不变。ID 511 的分数固定为 2⁻²⁷。下表各格为第一行争议键的分数及排在末位的 ID。其余 4 组及其他评分方式见[逐项记录](../paper/logs/m5-pro-dispatch-1228/dispatch.jsonl)。

| 行数 / 键数 | 本机默认 | block | 仅替换尾键 | MPP |
|---|---|---|---|---|
| 1 / 65537 | 2⁻²⁶ → 65536 | 2⁻²⁶ → 65536 | 0 → 511 | 2⁻²⁶ → 65536 |
| 2 / 65537 | 0 → 511 | 2⁻²⁶ → 65536 | 未测 | 2⁻²⁶ → 65536 |

这两例低于开关的长度门槛。原脚本还在同一分数上直接调用打包选择器作对照。6 组共 25 个评分结果中，实际打开开关后有 12 个触发打包路径，另外 13 个仍走默认路径。所有 51,712 个开关前后的有序 ID 一致。评分方式本身仍会影响结果，尤其 2 行、131073 键时默认选 511，MPP 选 131072。

## 复现

在没有任何 `DEEPINFER_*` 环境变量的仓库根目录执行。各命令的标准输出依次对应 [原始记录](../paper/logs/m5-pro-dispatch-1228/) 中的 `fp4`、`forward`、`descending`、`rows8-1` 到 `rows8-3`、`dispatch`。最后一行在已有 JSONL 上复算。

```bash
export PYTHONPATH=.:scripts
python experiments/fp4_index_cutoff.py
python experiments/m4_radix_split_ab.py --rows 1 2 4 8 9 16 --pairs 20
python experiments/m4_radix_split_ab.py --rows 16 9 8 4 2 1 --pairs 20
for i in 1 2 3; do
  python experiments/m4_radix_split_ab.py --rows 8 --pairs 50
done
python experiments/m5_pro_verify_dispatch.py
python paper/logs/m5-pro-dispatch-1228/summary.py
```
