# M5 Pro 上 17–32 行的打包 Top-512

[任务 #12](https://github.com/haoruilee/DeepInfer-Mac/issues/12#issuecomment-8179413785) · 基线 `13205ab504733acaede645abb7767fc522b23395`。Apple M5 Pro，24 GiB，macOS 26.7.4，Python 3.11.16，MLX 0.32.4，Metal，MLX 缓存上限 96 MiB。

原本第 17 行开始回到每行一个线程组。现在打开 `DEEPINFER_M5_PRO_RADIX_SPLIT=1` 后，17–32 行也可复用 9–16 行的 8 个连续分区。保持原评分、131,072–262,272 键、BF16 和 K=512 限制。默认关闭。

## 核对调度和结果

[独立核对](dispatch.jsonl)用三份 Layer 2 捕获，分别有 131,200、196,736、262,272 个键。对每份输入取最后 17 至 33 行逐一回放，不改设备标识。

- 只统计完整索引器，17–32 行的 48 组开启后均调用打包选择器一次。开关两侧 231,361,536 个 BF16 分数逐位一致，602,112 个有序 ID 均与捕获一致。33 行的三组均未调用打包路径。
- 另在 20 行尾键和 32 行完整分块末键构造 FP4 抵消，四个评分实现分别与自身对照。8 组开关前后的 106,496 个 ID 全部相同。不同评分实现仍可能选出不同的末位 ID。

## 配对计时

分别用独立进程按[行数升序](ascending.jsonl)和[降序](descending.jsonl)回放。每轮 3 种键数 × 5 种行数。每组预热 4 对，再交替 AB/BA 计时 20 对，计至 `mx.eval(ids)`，计时外逐次对照捕获。对每组计算 `100 × (1 − split 中位耗时 / stock 中位耗时)`，下表取 15 组的中位数。只测内存中的索引输入，未测整模型吞吐或 SSD。

| 组件 | 升序耗时降幅 | 降序耗时降幅 | 升序更快的配对 | 降序更快的配对 |
|---|---:|---:|---:|---:|
| 选择器 | 63.85% | 64.30% | 299/300 | 298/300 |
| 完整索引器 | 7.40% | 7.66% | 246/300 | 250/300 |

完整索引器每组的耗时中位数都下降，降幅为 1.90%–12.84%。选择器额外 MLX 峰值随行数增加 278,536–524,296 字节。完整索引器有两处例外，都在 262,272 键。升序 32 行增加 17,383,436 字节，降序 28 行减少 14,303,228 字节。表中峰值来自各自 20 次计时的最大值。

[单独复测](repeat.jsonl)按 32、28、28、32 行各测 40 对，完整索引器的耗时中位数分别降低 5.11%、7.83%、7.46%、5.89%，峰值分别增加 524,296、458,760、458,760、524,296 字节。首次测量的两处峰值差异没有复现，原因未确定。

## 复现

在没有 `DEEPINFER_*` 环境变量的仓库根目录运行。

```sh
export PYTHONPATH=.:scripts
python experiments/m5_pro_verify_dispatch.py --wide
python experiments/m4_radix_split_ab.py --pairs 20 --rows 17 20 24 28 32
python experiments/m4_radix_split_ab.py --pairs 20 --rows 32 28 24 20 17
PYTHONPATH=.:scripts:experiments python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import m4_radix_split_ab as ab

ab.mx.set_cache_limit(96 << 20)
with TemporaryDirectory() as tmp:
    ab.unpack(ab.DEFAULT, Path(tmp))
    for rows in (32, 28, 28, 32):
        ab.replay(Path(tmp) / "m4-layer2-524288.npz", rows, 40)
PY
```
