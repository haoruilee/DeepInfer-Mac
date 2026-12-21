# DeepInfer-Mac 下一代深度优化规划文档

本文档在 12 月 18–19 日四机 Thunderbolt 实验基线（`b0653c3`）之上，针对实测暴露的五个核心物理瓶颈，给出完整、可独立验证的架构设计与代码落地方案。所有改造严格保持现有 CLI、磁盘格式、网络协议与 API 向后兼容。

---

## 一、实测瓶颈与总体架构判断

上一轮 60 项实验与 205 万 Token 长稳测试将瓶颈收敛到了五个具体位置：

| 编号 | 实测暴露的物理瓶颈 | 根因定位 | 本轮实施方案 |
|---|---|---|---|
| **W1** | `Qwen3-30B-A3B` 26.9K 共享前缀在 BF16 Paged 下占用 `19.15 GiB`，超过 ~35K 即逼近 24 GB 上限；长上下文 GQA decode 受限于逐头标量点积与页带宽 | `deepinfer_mac/paged_attention.py` 仅支持 BF16 页且单 SIMD 组只算 1 个 Query 头；`qwen_quantized_kv.py` 的仿射 Q8 仅支持连续私有槽位 | **Paged-Q8 页表 KV + 寄存器分组多头融合 Metal GQA 内核**（支持负页号只读量化前缀借用与 54K+ 共享文档零 Swap 运行） |
| **W2** | 单流/小并发（`B=1..4`）SSD 解码每次未命中必须整块读入专家全部 `(w1, w3, w2)`（Qwen `2.65 MB` / DeepSeek `15.48 MB`），受限于单盘带宽墙 | `deepinfer_mac/store.py` 以完整专家为最小 I/O 粒度，未利用 SwiGLU 门控 $\operatorname{SiLU}(x W_1^\top)$ 的中间通道能量稀疏性 | **16 KiB 零填充页对齐的子专家活跃 Tile 流式引擎（`subexpert.py`）**：利用 `GROUP=64` 仿射量化在线性拆分下的代数精确性，按门控能量只读活跃 `(w3, w2)` 页束 |
| **W3** | `million-cohort` 双波合并省下 `30.0 TB (-43.7%)` 物理闪存读取，但 4 机环内仅有 `W/g=2` 个在途包，产生 50% 阶段空泡（`102.11 → 83.92 tok/s`） | `deepinfer_mac/pipeline.py` 将“专家复用窗口”与“同步网络传输包”强绑定 | **Shadow-Cohort（预取耦合、计算解耦亲和波对）**：保持 `W=N` 满占空比独立流转，同时用下一亲和波的路由集合建立受安全槽位上限约束的驱逐护盾 |
| **W4** | 异构集群（如 `64/128 GB Studio/Pro + 24 GB Air`，Issue `#13`）中，24 GB 节点本地 Slab 未命中只能读本地 SSD，无法借用隔壁节点的空闲统一内存 | `ExpertStore._fetch` 只有 L1 本地 Slab → 本地 NVMe 两级路径，缺少低开销远程内存层 | **L2 跨机内存专家池（`remote_slab.py` + `ExpertStore` 分级拉取）**：本地 O(1) 位图过滤 + 持久连接 `recv_into` 零拷贝直写本地 Metal Slab 槽位 + 断连自动回退本地 SSD |
| **W5** | `deepseek-activations` 无损 3-bit 指数偏移编码省下 `28.1%` 跨机流量（`83.89 → 60.30 MB/rank`），但在高速 Thunderbolt 上因 CPU NumPy 12 遍扫描损失约 2.5% 速度 | `deepinfer_mac/activation_wire.py` 在 CPU 上串行执行 `bincount`、`convolve`、布尔索引与位移拼装 | **GCD/ARM64 原生 C（默认 `auto`/`cpu`，`19.71–20.35×`）+ 混合 Metal/CPU 后端（`metal`，`4.68–4.86×`）**：保留 0-ULP 兼容字节格式，支持 `PIPE_PACK_BACKEND=auto\|cpu\|numpy\|metal` |

```mermaid
flowchart TB
    subgraph W1_KV["W1 · Paged-Q8 & Register-Grouped Metal GQA"]
        PQ["单步 Q8 页写入内核<br/>9×uint32 / 32-dim (省 43.75%)"] --> PA["页表 + 负页号借用前缀<br/>寄存器分组多 Query 头在线 Softmax"]
    end
    subgraph W2_SUB["W2 · 16 KiB 子专家活跃 Tile 流式 I/O"]
        G1["常驻/先读 W1 Gate<br/>g = SiLU(x W1^T)"] --> G2["按 Tile L2 能量筛选 Top-kt<br/>相邻页合并 F_NOCACHE pread"]
        G2 --> G3["精确分组线性累加<br/>sum_t (g_t * (x W3_t^T)) W2_t^T"]
    end
    subgraph W3_W4_W5["W3–W5 · 跨波/跨机流水线与无损线速编码"]
        SC["W3 Shadow-Cohort 驱逐护盾<br/>100% 环占空比 + 跨波专家复用"] --> RS["W4 L2 远程 RAM Slab<br/>O(1) 位图 + recv_into 零拷贝"]
        RS --> AW["W5 Metal 无损 BF16 激活编解码<br/>0-ULP 精确还原 · -28.1% 流量"]
    end
```

---

## 二、各模块详细技术设计

### W1：Paged-Q8 页表 KV 与寄存器分组多头 Metal GQA

1. **物理页格式与内存算术**
   - 沿用 `deepinfer_mac/qwen_quantized_kv.py` 已对齐 MLX 仿射零点定义的 `GROUP = 32, WORDS = 9` 编码：每 32 个 BF16 通道编码为 8 个 `uint32`（32 个 `uint8` 量化码）加 1 个 `uint32`（低 16 位 BF16 `scale`，高 16 位 BF16 `bias`）。
   - 对于 `DIM = 128`（`Qwen3-30B-A3B` 与 `Qwen3-14B`），单个 KV 头每 token 占 `36 × 4 = 144 B`（BF16 为 `256 B`，**精确节省 `43.75%`**）。
   - 物理页池 `k_cache[layer], v_cache[layer]` 形状为 `[capacity * PAGE, KV_HEADS, DIM // 32 * 9]`，类型为 `mx.uint32`（`PAGE = 64`）。
   - **只读借用前缀（`page < 0`）**：当长前缀 `base.length >= 8192` 时，`PagedQ8Wave` 在首次绑定或共享文档分块预填充（`extend_resident_q8`）时按层流式调用 `quantize_pair` 生成紧凑只读前缀 `[1, KV_HEADS, L_prefix, WORDS_PER_HEAD]` 并立即释放临时 BF16 块，使 `26.9K–54.9K` 共享前缀本身也享受 `43.75%` 内存缩减。
2. **融合单步页槽写入内核（`_write_q8_page_pair_kernel`）**
   - 解码每步产生形状为 `[B, KV_HEADS, 1, DIM]` 的 BF16 `(k, v)`。编写专用 `mx.fast.metal_kernel`（或直接对 `(k, v)` 执行单 pass SIMD 量化后按 `self.writes` 写入物理页槽），避免整页重排。
3. **寄存器分组多头 Paged GQA 内核（`_paged_q8_gqa_kernel` & BF16 寄存器多头增强）**
   - 在 `Qwen3-30B-A3B`（`HEADS=32, KV_HEADS=4`）和 `Qwen3-14B`（`HEADS=40, KV_HEADS=8`）中，每个 KV 头服务 `R = HEADS / KV_HEADS`（8 或 5）个 Query 头。
   - 每个 `simdgroup` 将同一 KV 头下的 `QGROUP`（上限 **`<= 4`**，如 `dim=128` 选用 `(4, 4)`；实测 `QGROUP=8` 会触发寄存器溢出退化至 `0.32–0.33×`）个 Query 头向量常驻寄存器 `qr[QGROUP][4]`；`_paged_q8_attention` 在 `DIM==128` 下使用 `uchar4` + `fma` 拆分 K/V 活跃范围，反量化后立刻完成 `QGROUP` 个头的点积与在线 Softmax 更新，消除每 tile 共享内存往返。
   - 分区规约采用基于每个请求自身 `length` 的确定性分段结合 `_merge_parts`，保证批次内混入不同长度请求时不改变单行规约结果。
4. **接口集成**
   - 在 `deepinfer_mac/paged_attention.py` 中新增 `PagedQ8Wave`（复用既有 `PageCursor`，保留原 `PagedWave` 不变）。
   - `experiments/qwen_shared_document_ab.py` 支持 `paged_q8` 模式；`deepinfer_mac/qwen_server.py` 通过 `paged=True, kv_bits=8` 启用。

---

### W2：16 KiB 零填充页对齐的子专家活跃 Tile 流式引擎（`deepinfer_mac/subexpert.py`）

1. **代数精确性与 16 KiB 硬件页整除性（核心定理）**
   - 现有专家权重采用 `GROUP = 64` 的输入轴仿射量化：
     - $W_1, W_3 \in \mathbb{R}^{I \times D}$ 沿输入轴 $D$ 分组量化，因此按输出轴 $I$ 切分为宽度 $\Delta I$ 的 $T = I / \Delta I$ 个行块完全独立；
     - $W_2 \in \mathbb{R}^{D \times I}$ 沿输入轴 $I$ 分组量化！只要 **$\Delta I$ 是 `GROUP = 64` 的整数倍**（$\Delta I = 64 m$），$W_2$ 的量化权重 `q [D, I*bits/32]`、`scales [D, I/64]`、`biases [D, I/64]` 沿列块 $t \in \{0,\dots,T-1\}$ 精确解耦：
       $$\operatorname{qmm}(h, W_2) \equiv \sum_{t=0}^{T-1} \operatorname{qmm}\!\big(h_{:, t\Delta I:(t+1)\Delta I},\; W_{2, :, t\Delta I:(t+1)\Delta I}\big).$$
       当选取全部块（$k_t = T$）时，子块求和与原始整专家 `qmm` **代数完全等价（0 量化损失）**。
   - **零填充 16 KiB 苹果物理页整除**：将每个专家重排为 `[W1 门控头 | Tile_0 (W3_0, W2_0) | ... | Tile_{T-1} (W3_{T-1}, W2_{T-1})]`：
     - **`Qwen3-30B-A3B`（`D=2048, I=768, 4-bit, ΔI=64, T=12`）**：
       - `W1` 头：`768×1024 + 2×768×32×2 = 884,736 B = 54 × 16,384 B`（精确 54 页，0 字节填充！）
       - 单个 `(W3_t, W2_t)` Tile 束：`(65,536 + 8,192) × 2 = 147,456 B = 9 × 16,384 B`（**精确 9 个 Apple Silicon 16 KiB 物理页，0 字节填充！**）
     - **`DeepSeek-V4.1` `(3,3,3)`（`D=5120, I=2304, 3-bit, ΔI=128, T=18`）**：
       - `W1` 头：`2304×5120×3/8 + 2×2304×80×2 = 5,160,960 B = 315 × 16,384 B`（精确 315 页，0 字节填充！）
       - 单个 `(W3_t, W2_t)` Tile 束：`(245,760 + 40,960) × 2 = 573,440 B = 35 × 16,384 B`（**精确 35 个 16 KiB 物理页，0 字节填充！**）
2. **两阶段门控引导 `F_NOCACHE` 流式执行（`SubExpertLayout` & `SubExpertStore`）**
   - 提供重排器 `convert_layer_to_subexpert(src_bin, dst_bin, layout, tile_inter)` 与 `repack_expert_record`（仅 `sort_by_importance=False` 为逐比特无损；`sort_by_importance=True` 会反量化并重新量化）。当前 `SubExpertStore` 为独立模块验证状态，尚未接入 `store.py` / 引擎 CLI。
   - 执行路径：
     1. 从 `W1` 门控缓存（或一次 `54/315` 页顺序 `preadv`）加载路由专家的 `W1`，在 Metal GPU 上计算 $g = \operatorname{SiLU}(x W_1^\top)$。
     2. 计算各 Tile 的精确能量 $e_t = \sum_{b} \|g_{b, t\Delta I:(t+1)\Delta I}\|_2^2$，选取满足累积能量阈值 $\eta \in (0, 1]$（或固定活跃比 $\rho = k_t / T$）的活跃 Tile 集合 $\mathcal{S}$。
     3. 将 $\mathcal{S}$ 中相邻的 Tile 自动合并为最少次数的 16 KiB 对齐 `F_NOCACHE preadv` 请求，直接读入预分配的 `TileSlab` Metal 缓冲并累加 $\sum_{t\in\mathcal{S}} (g_t \odot \operatorname{qmm}(x, W_{3,t})) W_{2,t}^\top$。

---

### W3：Shadow-Cohort（预取耦合、计算解耦的亲和双波护盾）

1. **核心机制**
   - 在 `deepinfer_mac/store.py` 中新增**单波前瞻驱逐护盾** `_wave_shield: dict[str, set[int]]` 及接口 `set_wave_shield(routes_by_layer, max_shield_frac=0.5)`：
     - 护盾永远服从 `Slab` 的硬死锁安全边界（附录 Proposition 1）：任一 `Slab` 被护盾保护的槽位数上限严格限制为 $\max(0, \text{slots} - 3 B_g - |\text{anchors}|)$，且当 `spare` 为空时自动退让给当前层的真实需求集 `_needed`，**绝对不会引发 `MemoryError` 或破坏双缓冲 `pins` 生命周期**。
   - 在流水线层（`deepinfer_mac/pipeline.py` 与多阶段 Qwen 流水线）：
     - `W = N` 个波按初始路由亲和度配对为 $(0,1), (2,3)$，但仍以单波粒度异步进出各阶段（保持 **100% `N` 阶段满占空比**，零结构性等待空泡）。
     - 在 `scripts/qwen_slab_engine.py` 的 `--schedule shadow`（或 `PIPE_SHADOW_COHORT=1`）中，优先护盾紧邻后继波 `nxt_w = (w + 1) % waves`，仅对缺失层键回退读取 `partner = w ^ 1`；波 $w$ 算完最后一层立刻发往阶段 $s+1$，而刚读入的交集专家原地保留给后继波直接命中。

---

### W4：L2 跨机内存专家池（`deepinfer_mac/remote_slab.py` + `ExpertStore` 分级拉取）

1. **协议与零拷贝设计**
   - **`ExpertCacheServer`（大内存捐赠节点）**：将指定层与热门专家预加载或按需缓存在统一内存页对齐 `bytearray/memoryview` 池中，监听持久 TCP/Thunderbolt 连接。支持两条极简二进制指令：
     - `DIR`：返回当前驻留的 `(layer_key, expert_id)` 紧凑目录，供客户端构建本地 O(1) 驻留集合 `_directory: set[tuple[str, int]]`；
     - `GET`（定长请求头：`layer_id + expert_id + offset + length`）：服务端通过 `socket.sendall` 直接发送对应专家切片，无 JSON/Pickle 序列化。
   - **`RemoteExpertClient`（24 GB 计算节点 L2 客户端）**：
     - **O(1) 本地短路**：若 `(key, e)` 不在本地 `_directory` 中，**0 网络系统调用**，立即走本地 `F_NOCACHE preadv`；
     - **零拷贝直写 Metal Slab**：命中目录时，从连接池取出持久 socket，直接对 `slab.iovecs(slot)` 的 9 个 `memoryview` 循环调用 `sock.recv_into(mv)`，字节从内核 socket 缓冲区直接落入 Metal 统一内存 Slab，**0 中间 `bytes` 拷贝、0 本地 NAND 读取**；
     - **无感容错回退**：一旦远端超时、断连或校验长度不足，自动摘除该连接并无缝回退到本地 `self._read_records` 从本地 SSD 补齐该槽位，推理不中断、结果完全一致（通过 `PIPE_REMOTE_DONOR=host:port` 在 `scripts/batch_pipe.py` 与 `scripts/qwen_slab_engine.py` 中挂载，`ExpertCacheServer.close()` 断开全部已接受客户端 socket）。

---

### W5：Metal GPU 融合无损激活线速编解码（`deepinfer_mac/activation_wire.py`）

1. **瓶颈剖析与字节格式兼容**
   - 原 `pack_activation` 将每个 `262,144` 元素（`512 KiB`）的 BF16 分块编码为：`[1B base_exp | N bytes sign+mantissa | 3N/8 bytes packed 3-bit exp deltas | M bytes escaped exponents]`。
   - 慢的根源在于 CPU 上对 4,000 万个元素做多趟 NumPy 临时数组分配和 `8` 路位移拼接。
2. **加速后端实现与实测边界（`PIPE_PACK_BACKEND=auto|cpu|numpy|metal`）**
   - **GCD/ARM64 原生 C 动态库（`auto`/`cpu` 默认路径）**：多线程并行执行尾数拆分、3-bit 指数偏移打包与解包，在 `83.89 / 104.86 MB` 上实现 **`19.71–20.35×`（`20.52–21.15 GB/s`）** 加速与 `-30.1%` 体积缩减，0-ULP 精确兼容；编译已通过唯一临时文件 + 原子 `os.replace` 修复竞态。
   - **Metal/CPU 混合路径（`metal`，`pack_activation_mlx` / `unpack_activation_mlx`）**：编码阶段使用 Metal 内核 `di_bf16_wire_pack` 配合 CPU NumPy 直方图/逃逸表提取；解码阶段当前**无 `di_bf16_wire_unpack` Metal 内核**，而是调用 GCD/ARM64 C `di_unpack_bf16_batch` 写入已求值的 `mx.zeros` 缓冲（实测 `4.68–4.86×`、`4.86–5.05 GB/s`）。

---

## 三、外部依赖边界声明（不在单机伪造的部分）

- **四机及异构多机物理连线复测（如 64/128 GB Mac Studio + 24 GB Air、M5 新芯片）**：本轮在单台 24 GB M4（`m4-local`）上通过真实模型权重 + 多进程本地回环 TCP Mesh 完成功能、精确性与单机/回环吞吐验收；跨机物理 Thunderbolt 线速收益留待物理机群重连或社区 Issue `#12` / `#13` 实机跑分。
- **ANE（CoreML）草稿卸载**：当前 `.venv` 未安装 `coremltools` 且不引入额外重型外部依赖包，本轮优先把纯 MLX/Metal 原生栈内收益确定性最高的 **W1–W5** 全部做深做透。

---

## 四、实施顺序

1. **阶段 1（W1）**：实现 `PagedQ8Wave`、单步页槽量化写入与寄存器分组多头 Metal GQA，接入 `qwen_shared_document_ab.py`（`extend_resident_q8`）与 `qwen_server.py`，跑通单测与 26.9K / 54.9K（`54,909` tokens，`doc_rows=4000`；干净无头 `m4b` 实测 `19.22 GiB` / `10.70 tok/s` / `0.00 MB` decode swap）真实 `Qwen3-30B-A3B` 共享长文档实验（内核微基准含 `53,818` = `2×26,909`）。
2. **阶段 2（W2）**：实现 `deepinfer_mac/subexpert.py`（16 KiB 零填充页对齐转换器、`TileSlab`、门控能量筛选与相邻页合并 `F_NOCACHE preadv`），跑通代数精确性单测及真实 `Qwen3-30B-A3B` L12 / `DeepSeek-V4.1` L20（`w2.deepseek_v41_L20_real` 真实 `L00..L19` 前向与路由）层级冷读硬件实验。
3. **阶段 3（W3 + W4）**：实现 `ExpertStore` 的 `Shadow-Cohort` 前瞻驱逐护盾与 `deepinfer_mac/remote_slab.py` 跨机 RAM 专家池，完成防死锁、断连回退单测及真实 `Qwen3-30B-A3B` 多进程 TCP 流水线与 Donor-Worker 实测。
4. **阶段 4（W5）**：实现 Metal GPU 融合无损激活编解码器，完成全 `65,536` BF16 位模式无损测试与 `83.89 MB` DeepSeek 阶段激活张量实测对比。
5. **阶段 5（总验收）**：运行全量 `pytest` 回归与本轮硬件验收脚本 `experiments/verify_next_gen_optimizations.py`，将全部实测数据回填至 [optimization_acceptance_zh.md](optimization_acceptance_zh.md)。
