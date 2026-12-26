# EP01｜阶段 0 实测复盘：500M 编码智能体轨迹池、32K 定制词表与工程踩坑

> 数据回源（全部直接读取自仓库落盘报告，严禁估算占位）：
> - [`docs/stage0_reports/pool_manifest.json`](../stage0_reports/pool_manifest.json)
> - [`docs/stage0_reports/tokenizer_aux_manifest.json`](../stage0_reports/tokenizer_aux_manifest.json)
> - [`docs/stage0_reports/tokenizer_report.json`](../stage0_reports/tokenizer_report.json)
> - [`docs/stage0_reports/shards_manifest.json`](../stage0_reports/shards_manifest.json)
> - [`docs/stage0_reports/mask_audit_summary.json`](../stage0_reports/mask_audit_summary.json)
> - [`docs/stage0_mask_audit.md`](../stage0_mask_audit.md)
> - [`docs/stage0_reports/stage0_random_init_bpb_smoke.json`](../stage0_reports/stage0_random_init_bpb_smoke.json)

---

## 1. 本阶段核心实测结论与真实踩坑

### 实测结论 1：真实 SWE 轨迹里 56% 是环境日志，只有 13.6% 是工具 JSON 参数
- 在流式抽样、仓库级哈希零重叠切分（Train 865 / Val 74 / Held-out 86 仓库，交集全部为 `0`）并精确打包出的 **500,000,000** `train` tokens（覆盖 `Open-SWE-Traces` 5 种外壳 + `SWE-smith` `tool`/`xml` 共 7 路 Python 轨迹）中：
  - `system_and_env`（系统提示词、Issue 描述、`<tool_response>` 输出）：**279,814,508 tokens（55.96%）**
  - `<think>` 思考过程：**138,072,560 tokens（27.61%）**
  - `tool_args`（工具调用 JSON 参数本体）：**68,152,547 tokens（13.63%）**
  - `assistant_prose`：**7,429,915 tokens（1.49%）**；`tool_call_meta`：**6,530,470 tokens（1.31%）**
- 启用角色 Loss 权重（`0.05 / 0.50 / 0.50 / 1.00 / 1.00`）后，环境噪声占有效梯度的比例从 **55.96%** 骤降到 **8.67%**，而工具调用 JSON 参数的梯度占比从 **13.63%** 抬升至 **42.22%**（提升 **3.10×**）。这也是阶段 1 消融 `A0` vs `A1` 的核心对照假设。

### 实测结论 2：32,768 定制字节级 BPE 以 1/4 词表规模在未见仓库轨迹上压过 Llama-3 128K
- 使用 75% Python SWE 轨迹（750 MB，仅限 `train` 仓库）+ 25% 去污染代码讲解与对话（250 MB：`OpenCodeInstruct` + `smoltalk`）自训 **32,768** 字节级 BPE（含 10 个 Agent 特殊标记，保留 2/4/8 连续缩进空格与 JSON 符号合并）：
  - **100% 无损往返校验**：全量 1,000 条未见仓库完整验证轨迹（191.8 MB、48,606,766 tokens）**1,000 / 1,000** 精确无损；10,000 条未见验证样本 **10,000 / 10,000** 精确无损，且逐 token UTF-8 字节累加 100% 精确对齐。
  - **同题压缩率对比**（前 200 条未见仓库完整轨迹，共 40,154,321 UTF-8 字节）：
    - `MiniSWE 32K`（32,768 词表）：**3.9369 bytes/token**
    - `Llama-3 128K`（`unsloth/llama-3-8b`，128,256 词表）：**3.8714 bytes/token**
    - 词表小 **4 倍**，反超 **+1.69%** 压缩率；在 `d_model=1152` 的 340M 主线模型上直接省下 **110.0M** 绑定嵌入参数（37.7M vs 147.8M）。

### 真实工程踩坑 3 则（均在阶段 0 机械核验阶段当场拦下）
1. **13-gram 去污染实打实拦下了泄漏样本**：索引 `HumanEval` + `BigCodeBench`（209,257 条 13-gram）后，20,160 条扫描 SWE 轨迹中拦下 **220 条**命中样本（`BigCodeBench` 215 + `HumanEval` 5），250 MB `OpenCodeInstruct + smoltalk` 辅助语料里更是拦下 **1,574 条**污染样本。
2. **依赖与环境暗坑**：
   - `tokenizers 1.0.1`（2026-12-24 刚发布）移除了 `trainers.BpeTrainer` 与 `pre_tokenizers.ByteLevel`，在 `pyproject.toml` 锁定 `tokenizers>=0.21,<1.0`（实装 `0.23.3`）解决。
   - 原始 `.gitignore` 中 `*token*` 会静默忽略整个 `tokenizer/` 代码目录，已收窄为具体凭据模式。
   - `BpeTrainer` 训练迭代器若不预先切开特殊标记，会把 `<tool_call>` / `<|im_start|>` 内部片段浪费在普通 BPE merge 槽位里；加上正则预切后解决。
3. **模型与掩码边界核验**：
   - `A4`（Kimi 2026 Block AttnRes）第 0 层注意力子层只有 1 个输入源（词嵌入），单元测试当场抓出该层 `query` 无梯度（死参数），移除冗余 mixer 后 30 项单测全绿且 `A0–A7` 全部对齐至 **31.47M–31.66M** 非嵌入参数（±0.61%）。
   - 5 样本逐 token 人工核查（`docs/stage0_mask_audit.md`）发现工具参数末尾 `"}}\n` 被 BPE 合并为单个 token（同时覆盖参数 `"}` 与外层 `}\n`），整块 `<tool_call>` 123/123（100%）合法 JSON，且该 token 权重保持 `1.00`。

---

## 2. 可直接发布的精简 X Thread 草稿

**1/6（开篇钩子）**
从零训练一个 340M 本地 Coding Agent，先不急着上 GPU。
今天跑完 MiniSWE 阶段 0（数据抽样、13-gram 去污染、32K 定制 BPE、500M 分片与模型架构单测），刚把数据摊开就测出两个硬数字：
1）真实 SWE 轨迹里 **56.0%** 的 token 是环境日志，真正决定工具调用的 JSON 参数只有 **13.6%**；
2）自训 **32K** 词表在未见仓库轨迹上，以 1/4 的词表大小反超 **Llama-3 128K** 压缩率 **+1.69%**。

**2/6（数据真相与角色权重）**
流式拉取 `Open-SWE-Traces`（5 种 Agent 外壳）+ `SWE-smith`（`tool`/`xml`）按仓库名 blake2b 哈希严格隔离：
- Train：865 仓库，精确打包 **500,000,000 tokens**（5 × 100M `.bin.zst` + `.role.bin.zst`）
- Val：74 仓库，**48.61M tokens**
- Held-out：86 仓库，**41.00M tokens**（三集合仓库交集 = 0）

按 0.05 / 0.5 / 1.0 角色加权后，环境日志占有效梯度的比重从 **56.0%** 压到 **8.7%**，工具 JSON 参数从 **13.6%** 拉到 **42.2%**（3.1×）。配图 1 见下。

**3/6（13-gram 去污染真不是形式主义）**
用步长 7 的精确 7-gram 锚点索引把 `HumanEval` + `BigCodeBench` 的 **209,257** 条 13-gram 塞进流式过滤：
- 20,160 条 SWE 轨迹里直接拦下 **220 条**命中（其中 BigCodeBench 215、HumanEval 5），并去重 785 条重复轨迹；
- 250 MB `OpenCodeInstruct + smoltalk` 词表辅助语料里更是拦下 **1,574 条**污染样本。
不跑一遍机械去污染，后面的评测数字根本不敢信。

**4/6（32K 定制词表 vs Llama-3 128K）**
在 1 GB（75% Python SWE 轨迹 + 25% 代码讲解/对话）上训了 32,768 字节级 BPE，显式保留 2/4/8 连续缩进空格与 10 个 Agent 特殊标记：
- 全量 1,000 条完整未见仓库验证轨迹（191.8 MB）+ 10,000 条未见验证样本：**100.0% 精确无损往返**
- 同 200 条未见轨迹（40.15 MB）对比：**3.9369** vs Llama-3 128K 的 **3.8714 bytes/token**（+1.69%）
对 340M 小模型而言，词表从 128K 降到 32K 直接省掉 **110M** 嵌入参数，每一分容量都留给推理层。配图 2 左。

**5/6（340M 主线与 31.5M 消融底座全对齐）**
纯 PyTorch 写完 340M 主线（Gemma 风格 5:1 交替滑窗，精确 **339.80M 非嵌入 / 377.55M 总参数**）以及 8 组单变量消融（`A0–A7`：均匀 Loss、5:1 滑窗、4-tap 因果短卷积、Kimi 2026 Block AttnRes、Loop×2、MLA、Muon），全部严格等参对齐在 **31.47M–31.66M**（±0.61%）。
30 项 `pytest` 覆盖前向/反向有限梯度、未来 token 零泄漏因果性、多字节 UTF-8 `AgenticBPB` 不变量；单测当场抓出 Block AttnRes 第 0 层多余 mixer 无梯度的 bug。配图 2 右。

**6/6（结尾预告）**
阶段 0 全套源码已推 GitHub，32K 词表与 500M `.bin.zst` / `.role.bin.zst` 分片已落盘私有 HF 仓库，全程在 CPU 完成、尚未花 1 分 GPU 算力。
下一集 EP02 进入阶段 1：上 Colab GPU 实测 `A0` 双种子噪声带，把 5:1 滑窗、因果短卷积、Block AttnRes、Loop×2、MLA 和 Muon 放到同一套 500M 轨迹上真刀真枪比 `AgenticBPB`。

---

## 3. 配套图表脚本与图片资产

- **可复现图表脚本**：[`docs/x_threads/plot_stage0_charts.py`](./plot_stage0_charts.py)
  - 复现命令：`PYTHONPATH=. .venv/bin/python docs/x_threads/plot_stage0_charts.py`
  - 数据源：直接读取仓库内 `docs/stage0_reports/*.json` 与实时 `meta` 设备模型参数统计，无硬编码占位。
- **输出图片资产**：
  1. [`docs/x_threads/assets/ep01_role_token_composition.png`](./assets/ep01_role_token_composition.png) — 500M 轨迹池角色 Token 占比 vs 角色加权有效梯度占比、7 路外壳分布、零重叠仓库数与 13-gram 去污染统计。
  2. [`docs/x_threads/assets/ep01_tokenizer_compression_and_params.png`](./assets/ep01_tokenizer_compression_and_params.png) — MiniSWE 32K vs Llama-3 128K 字节压缩率与嵌入参数节省对比、`A0–A7` 等参对齐验证。
