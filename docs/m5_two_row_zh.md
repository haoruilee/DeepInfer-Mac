# 基础款 M5 上的两行长上下文评分

[任务 #12](https://github.com/haoruilee/DeepInfer-Mac/issues/12) 的 Tier 1 回放，基线 `13205ab504733acaede645abb7767fc522b23395`。Apple M5，16 GiB，macOS 27.2.1，对照两套环境，分别为仓库锁定的 MLX 0.32.4、Python 3.12.16、NumPy 2.5.4 和 MLX 0.33.0、Python 3.14.5、NumPy 2.6.0。只测 Layer 2 的完整索引器调用，未测整模型生成或 SSD。

`DEEPINFER_M5_TWO_ROW=1` 仅用于基础款 M5 的 Metal GPU、MLX 0.32.4 或 0.33.0 的 thin NAX 路径、短查询、自动 dense 模式、2 行、32 头 × 128 维、BF16、Top-512、无候选掩码、裁剪后 131072–262272 个键。默认关闭。选择器不变，可单独验证这个开关。

## 为什么限定两行

MLX 0.33.0 把连续的两行查询展成 64 行。在这个形状下，转置键矩阵的乘法走 [thin NAX 分支](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/matmul.cpp#L1032-L1048)。该内核以 [64 维为一组](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h#L39)，把 [FP32 部分和相加](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h#L120-L190)。128 维只有两组非空。单行长查询已有独立的块评分，三行展开后又超出 64 行，此处均保持原路。

在 #16 的 MPP 内核上增加一个编译变体。分别计算两个 32 × 32 × 64 乘积，FP32 相加后才舍入到 BF16。保持原有的逐头 ReLU、乘权、舍入和求和顺序。只处理完整的 16384 键分块。余下的键沿用原分块评分，即使尾长是 32 的倍数。这样也保留了只有一个键时 MLX 对矩阵向量乘法的选择。

每次符合条件时用一个线程检查三份输入的步幅和 Q/K 的 16 字节对齐，计入一次主机同步。布局不符就回到原路。这里依赖当前版本的归约顺序，没有假设任意重排都精确，也没有全量扫描 Q/K 做整数范围认证。更换 MLX 分支、设备或系统后应先重跑对照。

### 如何确认本机的归约路径

MLX 0.33.0 直接查询 `mx.metal.is_nax_available()`。锁文件中的 [0.32.4 同样有 thin NAX 分支](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/matmul.cpp#L994-L1001)，但没有这个 Python 接口。该版本还需满足实测架构 `applegpu_g17g`。首次符合条件时，用原分块评分计算下面两组输入，要求结果依次为 0 和 2⁻²⁶。

- 坐标 0、64、96。第二分块的 −1 与 2⁻²⁶ 相加后舍入成 −1，两块之和为 0。
- 坐标 0、32、64。第一分块内的 1 和 −1 先抵消，留下第二分块的 2⁻²⁶。

检查结果缓存为一个布尔数组，与布局检查共用一次主机同步。架构、探针、版本或布局不符时沿用原评分。探针只检查这两个边界。下表的预热后计时不包含首次探针的分配和计算。

## 临界反例

第一头的查询和权重取 1，其余头为零。前 511 个键得 1，编号 511 得 2⁻²⁷。另一个键在下列三个坐标上依次取 1、−1、2⁻²⁶。表中是第二行最后一个入选的编号。中间列直接调用原有 K=128 的 `_mpp_dense_scores` 作对照，未将它选为两行的默认路径。

| 键数 | 测试位置 | 坐标 | 原分块 | 直接 K=128 | 本开关 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 65664 | 65663 | 0,64,65 (#31) | 511 | 511 | 511（范围外） |
| 65664 | 65663 | 0,64,66 (#47) | 511 | 65663 | 511（范围外） |
| 131200 | 131071 | 0,64,66 | 511 | 131071 | 511 |
| 131200 | 131071 | 0,64,96 | 511 | 131071 | 511 |
| 131073 | 131072 | 0,64,96 | 131072 | 131072 | 131072 |
| 131073 | 131072 | 0,32,64 | 511 | 131072 | 511 |

最后三组的查询和键都经 `fp4_act_quant` 逐位验证不变。坐标相同的两组在完整分块与单键尾部的答案相反。测试以本机原分块评分为准，逐位比较分数并比较全部有序编号。

## 实测

两版 MLX 分别回放。三段原始捕获共 768 行，另测其中的 16 行 coherent16 子集。按每两行的实际可见宽度裁剪，392 批的 154,190,650 个 BF16 分数逐位相同。开关两侧各 401,408 个有序编号均匹配捕获，也逐批核对了实际分流。

每份捕获取首、中、末三对，共 12 组。独立进程反转组顺序和首轮顺序。每组预热 4 对，AB/BA 各 20 对，从调用 `run_flash_indexer` 到 `mx.eval(ids)`，含布局检查、同步和选择。每次在计时外核对结果。对每组计算 `1 − median(split) / median(stock)`，再按组等权取中位数。内存使用每次调用前的 MLX 活跃分配作基数，取该组测量期间最大的额外峰值。

| MLX | 顺序 | 耗时降幅中位数 | 各组范围 | 更快的组 | 更快的配对 | 额外峰值降幅中位数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.32.4 | 正序 | 18.34% | 6.44%–25.43% | 12/12 | 438/480 | 89.69% |
| 0.32.4 | 逆序 | 19.98% | 12.13%–28.97% | 12/12 | 442/480 | 89.44% |
| 0.33.0 | 正序 | 19.06% | 15.29%–30.50% | 12/12 | 454/480 | 89.69% |
| 0.33.0 | 逆序 | 20.50% | 12.78%–29.65% | 12/12 | 447/480 | 89.45% |

0.33.0 的计时保留自 `e88e8cf`，新增锁定版本支持后重新核对了全部捕获。以 0.33.0 有效宽度 262272 为例，正序耗时 2591.9 → 1801.4 µs，额外峰值 34.59 → 2.54 MiB。逆序耗时 2093.0 → 1472.5 µs，额外峰值 34.54 → 2.54 MiB。绝对时间会漂移，应按同轮配对看。记录见 [原始数据与汇总](../paper/logs/m5-two-row-1229/)。

## 复现

在仓库根目录使用干净的环境，不预设 `DEEPINFER_*`。已有解包目录时可加 `--captures 目录`。

```bash
export PYTHONPATH=.
python experiments/m5_two_row_ab.py --pairs 0
python experiments/m5_two_row_ab.py --pairs 40
python experiments/m5_two_row_ab.py --pairs 40 --reverse
python paper/logs/m5-two-row-1229/summary.py --locked  # 0.32.4 存档
python paper/logs/m5-two-row-1229/summary.py           # 0.33.0 存档
python -m pytest -q tests/test_m5_two_row.py
```

两套环境各通过新增的 16 项测试。

在 0.33.0 按 CONTRIBUTING 配置官方参考 `08c8657f`，在 pytest 启动前设 `mx.random.seed(0)`，按顺序运行 `test_m4_radix_split`、`test_m5_pro_radix_split`、`test_m5_two_row`、`test_m5_candidates`、`test_short_radix`、`test_fp4_index_cutoff`、`test_flash_indexer`、`test_parity`。开关两侧各 129 项通过、4 项限 M4 跳过、1 项失败。基线移除新增的测试文件后为 113 项通过、同样 4 项跳过、1 项失败。三者都在 `test_fused_refine_dense_empty_and_partial_tiles` 的第 393 行失败。该测试直接比较单行 compact refine 与 einsum，未调用本次的短查询入口。未改动这项测试。

在 0.32.4 使用 `uv.lock` 的测试依赖、同一份官方参考和 tokenizer，设 `PYTHONPATH=.:scripts:experiments`，限制本机 Python 套接字只走回环地址，默认关闭开关运行 `python -m pytest -p no:cacheprovider -q -rs --tb=short tests/`。基线 653 项通过，本分支 669 项通过，均 7 项跳过、9 项失败。两次失败的用例和参数相同，分别为 `test_prefix_fork`（1）、`test_packed_query_keeps_the_original_unaligned_tail`（4）、`test_short_dense_all_switches`（3）和 `test_row_queue_parity`（1）。这是本机结果。
