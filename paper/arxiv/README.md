# DeepInfer-Mac arXiv 更新材料（v2）

准备日期：2026-12-07。这是对 2026-10-26 版本的**替换（replacement）**，材料已在本地准备；尚未上传或提交。

## 使用哪几个文件

- **上传到 arXiv：`deepinfer-mac-arxiv-upload.zip`**（约 3.1 MB）。根目录包含 `main.tex`、`main.bbl`、两个结果宏文件、样式和图；`anc/` 中包含代码快照、测试、测量脚本和全部测量记录。
- **复制提交字段：`submission_fields.txt`。** 标题、作者、摘要和 Comments 已准备好；摘要为 ASCII，展开了全部自定义宏，共 1,520 字符（上限 1,920）。
- **本地预览：完整材料包中的 `paper.pdf`，或项目的 `paper/main.pdf`**（22 页，6 张图）。arXiv 最终 PDF 由源码生成，仍需在提交界面检查。
- **核对打包与编译：`VALIDATION.json`、`BUILD_VALIDATION.json`、`CHECKSUMS.sha256`。**

`paper/deepinfer-mac-arxiv-kit.zip` 是完整材料包（上传包 + 预览 + 说明）。请解压后上传其中的 `deepinfer-mac-arxiv-upload.zip`，不要上传整个材料包。`paper/deepinfer-mac-source.zip` 与上传包内容相同。

## v2 相对 v1 的变化

- 新增第 6 节 “Replacement for a layer cycle”：用路由轨迹回放检验 MFlashKV 的缓存设计在 expert 上是否适用；指出 LRU 在逐层循环访问下的失效；提出按“期望下次使用”替换的规则，并在第二台笔记本（M3，24 GB）上做配对实测。新增图 4–5、表 4–6；图 5 汇总各项优化的累积效果（受控的配对阶梯，以及各里程碑当时报告的数字）。
- 第二台机器上复现了配对调度比较和五个端到端请求；五个请求的输出 token 与 M4 完全一致。
- 引言、相关工作（MFlashKV）、设计、indexer（DoSA 向上取整）、结论与附录相应更新；全文按 humanize-ml-paper 的规则修订了措辞。
- 代码快照的默认替换规则改为 cycle；`DEEPINFER_CACHE_POLICY=lru` 恢复 v1 行为。回归测试 80 项通过。

## 提交步骤（替换已有论文）

1. 登录 [arXiv 用户页面](https://arxiv.org/user)，在已发布的文章旁选择 **Replace**。不要新建提交，否则会产生一个新的 arXiv 编号。
2. 上传 **`deepinfer-mac-arxiv-upload.zip`**，删除上一版残留的文件（替换时 arXiv 会带入旧文件列表，需清空后再上传）。
3. 在文件检查页确认顶层文件是 `main.tex`，处理器选 `xelatex`，TeX Live `2025`；确认 `anc/` 被识别为附件。
4. 运行编译，打开 arXiv 生成的 PDF。检查：22 页、6 张图、表 4–6、引用和附录分页。**本地编译成功不代替这一步。**
5. 从 `submission_fields.txt` 更新摘要和 Comments（Comments 中已写明 v2 的变化）。替换时分类沿用原文；如需更改主分类，需另行向 arXiv 申请。
6. 授权沿用 v1 已选择的协议即可；协议不可撤回，也不能在替换时降低开放程度。
7. 核对预览与元数据后，由作者本人点击提交。审核通过后会以 v2 发布，v1 仍可访问。

[替换说明](https://info.arxiv.org/help/replace.html)、[TeX 提交要求](https://info.arxiv.org/help/submit_tex.html)、[附件规则](https://info.arxiv.org/help/ancillary_files.html)。

## 本地验证与其局限

- 本机没有 TeX Live，这次用 Tectonic（XeTeX 引擎）构建；v1 用的是 TeX Live 2025 的 xelatex。两者引擎相同但宏包版本可能不同，所以必须看 arXiv 生成的 PDF。
- 从上传包独立解压后重新编译：22 页，提取文本与审阅过的 PDF 完全一致；无未定义引用、无 overfull box。
- `anc/verify_artifact.py` 校验了 125 个文件，以及三类日志的代码指纹：
  - M3 的生成、配对和容量扫描日志对应本次代码快照；
  - 两次 LRU/cycle 对比日志对应“默认策略仍为 LRU”的那一行差异（两种规则在每个块中都显式设置）；
  - M4 日志对应 v1 代码。v1 与本快照只差 `deepinfer_mac/store.py`（和两个测量脚本），`anc/provenance/v1/` 保存了这三个 v1 文件，可直接复算 v1 指纹。
- 用附件中的脚本和日志重新生成 `results_replacement.tex`、`results_progress.tex`、`replacement.png` 和 `progress.png`，与论文中的版本逐字节一致。

## 论证边界（v2 新增）

- cycle 规则的收益来自 M3 上的配对比较：4.5 GiB 时 +6.1%（9 块中 8 块更快），3.0 GiB 时 +35.8%（9/9），2–8 GiB 的 7 个容量下都更快。不推广到其他模型或硬件。
- 两台机器之间的速度差同时包含芯片、SSD、调度、替换规则和后台负载，论文没有把它归于任何单一因素。
- 离线回放显示，与 Belady 最优之间仍有大部分差距没有缩小。
- 保留 AI 使用声明。

## 作者需要确认

署名、单位和邮箱沿用论文（共同一作，Equal contribution）：
- **Haorui Li\***（第一共一）：Southeast University / `haoruileee@gmail.com`
- **Taosong Fang\***（第二共一）：Dots Studio, Xiaohongshu Inc. / `fangtaosong@xiaohongshu.com`

注：arXiv 提交界面的 `Authors` 栏按规范填写 `Haorui Li (Southeast University), Taosong Fang (Dots Studio, Xiaohongshu Inc.)`（arXiv 元数据框内不加星号，星号与 `*Equal contribution.` 已印在 PDF 首页署名下方）。提交前请核对。
