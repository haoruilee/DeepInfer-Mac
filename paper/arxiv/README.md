# DeepInfer-Mac arXiv 提交材料

本版包含最新论文、完整公开实验数据、源代码和复现脚本。生成日期、页数、图数、代码提交号与包大小见 [VALIDATION.json](VALIDATION.json)。

## 使用文件

- **上传包：`deepinfer-mac-arxiv-upload.zip`**。顶层为 `main.tex`、参考文献、结果宏、样式和所用图，`anc/` 为代码及实验附件。
- **完整套件：`paper/deepinfer-mac-arxiv-kit.zip`**。包含上述上传包、PDF、元数据、编译记录与校验清单。
- **投稿字段：[submission_fields.txt](submission_fields.txt)**。直接复制 Title、Authors、Abstract、Comments。
- **预览：[最新论文](../main.pdf)**。套件内同一份 PDF 命名为 `paper.pdf`。

项目目录的 `paper/deepinfer-mac-source.zip` 与上传包相同。
正文引用的图全部随 TeX 源文件提交；附件保留图表 PDF、生成脚本和完整实验数据。同名 PDF 对应的 PNG 预览图保留在 GitHub 仓库，上传包只收录一套图表输出。

## 本轮新增证据

- 单机 338 GiB DeepSeek 真实模型、524,288-token 前缀及三路精确续接验证。
- 同机同权重的 Qwen3-30B-A3B / MLX-LM 对照，以及同模型不同量化格式的调优 llama.cpp HTTP 对照。
- 512 MiB 专家缓存下 128–512 路流式波次、25K 暖文档页共享、41K 静态 YaRN 与实验性无损 BF16 KV。
- 同一 M4 的混合专家扫描、KV 槽位复用、Q8 KV、融合解码图与 SSD 历史匹配验证。数字与 JSON 复制解码分别提速 5.24 倍、3.97 倍，输出 ID 全同。
- 512 MiB 专家缓存下六类普通续写几何平均提速 1.28 倍，真实路由和 1–24 层预测记录、成本自适应神经草稿、相近内存预算对照与真实聊天接口验证。
- 四台物理 Mac 的实时补位、需求优先读和分布式通信实验。
- 八小时原始结构化记录、每小时巡检、六组真实索引及激活输入的重建包。

数据与配对条件集中在 [12 月 17–18 日实验记录](../logs/night18/)、[五项服务优化实测](../logs/dec18-five-optimizations/)及[普通 SSD 续写实测](../logs/dec18-ssd-decode/)。

## 提交步骤

1. 登录 [arXiv 用户页面](https://arxiv.org/user)。更新已有论文时选择该文章的 **Replace**。
2. 从完整套件中取出 `deepinfer-mac-arxiv-upload.zip` 上传；替换时清理上一版文件列表。
3. 处理器选择 **XeLaTeX**，TeX Live **2025**，顶层文件为 `main.tex`，确认 `anc/` 识别为附件。
4. 复制 [提交字段](submission_fields.txt)，核对摘要、作者顺序及共同一作标注。已有论文沿用其分类和授权；新提交的建议主分类为 cs.PF，可选 cs.LG。
5. 打开 arXiv 生成的 PDF，与本地预览核对页数、图表和引用，然后由作者确认提交。

参考：[替换说明](https://info.arxiv.org/help/replace.html) · [TeX 提交](https://info.arxiv.org/help/submit_tex.html) · [附件规则](https://info.arxiv.org/help/ancillary_files.html)。

作者：Haorui Li（Southeast University）和 Taosong Fang（Dots Studio, Xiaohongshu Inc.）共同一作，Ruiyan Ma（NVIDIA）为第三作者。首页保留三位作者邮箱及 Haorui Li、Taosong Fang 的 Equal contribution 标注。新提交的许可由作者选择。

## 从当前提交重新构建

在仓库根目录运行以下命令。编译已提交的源码，将生成的 PDF 更新并提交到同一版本后，构建器以该 Git 提交为准。

```sh
BUILD=$(mktemp -d)
git archive HEAD paper | tar -xf - -C "$BUILD"
(cd "$BUILD/paper" && tectonic -X compile -C --keep-intermediates --keep-logs main.tex)
cp "$BUILD/paper/main.pdf" paper/main.pdf
git add paper/main.pdf
git commit -m "Refresh the compiled manuscript"
python paper/arxiv/prepare_submission.py --build-dir "$BUILD/paper"
```

脚本重新打包完整递归实验目录、生成提交字段、独立解压上传包并编译、核对 PDF 文本和页数，再执行附件校验。
[BUILD_VALIDATION.json](BUILD_VALIDATION.json) 记录本地 XeTeX 构建和附件验证，[CHECKSUMS.sha256](CHECKSUMS.sha256) 用于传输校验。作者在 arXiv 页面完成 TeX Live 预览校对。
