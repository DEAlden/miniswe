# 路线 C 完整执行计划（v2 升级版）：100.7M 前沿架构消融 + 三档 Scaling Law + 340M 编码智能体主线

## 1. 项目定位、核心命题与成功判据

### 1.1 项目定位（代号：`MiniSWE`）
采用**三档阶梯验证 + 可部署稠密主线**结构，兼顾严格单变量前沿架构研究、尺度外推（Scaling Law）与真实代码仓库上的可用解题率：
- **前沿单变量架构研究线（阶段 1 升级）**：固定 **100.7M 非嵌入参数 / 125.9M 总参数** 与 **3.0B tokens（~29.8 non-emb TPP）** 轨迹池（`configs/ablation_100m.yaml`），系统对比 2025–2026 前沿建模组件（Gated Attention、NoPE、Canon-ABCD 短卷积、Gemma-4 3:1 SWA+p-RoPE+Shared KV、Qwen3.5 3:1 Gated DeltaNet、Multi-Head Block AttnRes、DeepSeek-V4 mHC、DeepSeek Engram、Gemma-4 PLE、MTP、Inkling 2 1-pass、Loop × 2、Muon 优化器），并用 `31.5M (1B) -> 100.7M (3B) -> 340M (10B)` 三档双轨 Scaling Law 验证收益是否随规模保持或放大。
- **可部署渐进主线（路线 C）**：纯 PyTorch 从零构建 **339.8M 非嵌入参数 / 377.6M 总参数** 的稠密模型（`configs/mainline_340m.yaml`，吸收阶段 1 优胜且可导出组件，兼容 `llama.cpp` / `GGUF` / `Ollama`）。通过 WSD 调度在 **20B tokens** 节点验收后无损续训至 **40B–60B tokens**（明确放弃 MoE，避免受限于 Colab 单卡单会话并发上限）。

### 1.2 核心流程总览

```mermaid
flowchart LR
    D["多源轨迹与代码数据<br/>(去污染 + .zst 3.0B 分片)"] --> T["32K 字节级 BPE 词表<br/>(100% 无损校验 + 权重绑定)"]
    T --> A["阶段 1：100.7M×3.0B 前沿架构消融<br/>(E0–E15 + 三档 Scaling Law)"]
    A --> P1["阶段 2A：340M 预训练 0→20B<br/>(4K→16K YaRN 验收节点)"]
    P1 --> P2["阶段 2B：340M 扩量 20B→40B/60B<br/>(WSD 无损续训 + 32K 扩窗)"]
    P2 --> S["阶段 3：统一协议精选 SFT<br/>(4 工具协议 + 15% 对话保底)"]
    S --> R["阶段 4：离线强化 RFT + DPO<br/>(纯 Python pytest 沙盒采样)"]
    R --> G["阶段 5：轻量多轮 GRPO<br/>(pass@8 达标后触发)"]
    G --> E["留出集终评 + GGUF 导出<br/>+ 开源仓库与技术报告发布"]
```

### 1.3 项目级成功判据（立项冻结，后续不放宽）
1. **留出集严格隔离**：所有调参、架构选择和错题诊断只在设计集与验证集上进行；留出测试集按代码仓库名与题目来源完全去重隔离，方法冻结前不逐题查看。
2. **主指标与并列指标（四项离线并列 + 端到端沙盒）**：
   - **离线主指标 1：`AgenticBPB`（`bpb_tool_args`）**：在留出未见仓库轨迹上，严格仅对工具调用 JSON 参数部分计算的每 UTF-8 字节比特数，具备词表无关性，越低越好：
     $$\text{AgenticBPB} = \frac{\sum_{t \in \mathcal{T}_{\text{tool\_args}}} -\log_2 P(x_t \mid x_{<t})}{\sum_{t \in \mathcal{T}_{\text{tool\_args}}} \text{bytes}_{\text{UTF-8}}(x_t)}$$
   - **离线并列指标 2：`AgenticBPB + 0.1*Think`**：防止角色权重压塌 `<think>` 推理链。
   - **离线并列指标 3：`Output-token BPB`（`bpb_output_tokens`）**：覆盖全部模型生成 token（`think + assistant_prose + tool_call_meta + tool_args`，含 `</tool_call>` 与 `<|im_end|>`），防止仅看 `tool_args` 遗漏闭合标签概率退化。
   - **离线并列指标 4：分位置桶 BPB（`0–1K / 1K–2K / 2K–4K / 4K–8K / 8K–16K`）**：显式暴露滑窗、NoPE 与 p-RoPE 的长程外推行为。
   - **格式与协议可靠性**：留出集工具调用 JSON 语法与参数 Schema 合法率达到 **95% 及以上**。
   - **端到端沙盒解决率（Pass@1 / Pass@4）**：在留出轻量 `pytest` 修错集上，经后训练与强化学习的最终模型必须通过同题配对 McNemar 检验显著优于纯预训练基线，且按题目固有类型分组报告时，不允许靠单一分组拉分而其他分组退步超过噪声带。
   - **消融显著性门槛**：固定 `seed=42` + 确定性数据顺序（`PackedShardCursor`）+ 在冻结 `val_000`（1,000 条未见仓库轨迹 / 48.6M tokens）上与 `E0` 做零算力配对 Bootstrap 显著性检验（95% CI 严格改善且无关键分项退化），不再重跑额外随机种子。

---

## 2. 多阶段数据规划、Hugging Face 公私分层存储与去污染策略

### 2.1 数据集清单（均已验证 `gated=False` 直连访问）

| 阶段 | 数据集（Hugging Face ID） | 开源许可 | 原始规模 | 本项目抽样与用途 |
| :--- | :--- | :--- | :--- | :--- |
| **预训练主力轨迹** | `nvidia/Open-SWE-Traces`（`v2.0`） | CC BY 4.0 | ~48.9 万条（5 种外壳，9 种语言） | 抽取 Python 轨迹为主、少量通用配置与脚本轨迹为辅，清洗并打包 **30B–45B tokens**（支持 20B 验收后扩量至 40B–60B） |
| **预训练补充轨迹** | `SWE-bench/SWE-smith-trajectories` | MIT | ~7.6 万条（`tool`/`xml`/`ticks`） | 抽取 Python 轨迹约 **2B–3B tokens**，增强单语言代码库定位与修改密度 |
| **自然语言与代码讲解锚点** | `nvidia/OpenCodeInstruct` | CC BY 4.0 | 500 万条 | 预训练混入约 **10%**，SFT 混入约 **10%**，保证模型理解人类需求并清楚解释改动 |
| **通用多轮对话保底** | `HuggingFaceTB/smoltalk` | 开源混合（见上游声明） | ~220 万条 | 预训练混入约 **3%–5%**，SFT 混入约 **5%**，防止日常交流过度机械化 |
| **沙盒 RFT/DPO/GRPO 训练集** | `google-research-datasets/mbpp`（训练切片）+ `bigcode/bigcodebench`（开发切片）+ `SWE-bench/SWE-smith`（纯标准库轻量切片） | CC BY 4.0 / Apache 2.0 / MIT | 合计筛选构造 **1,500–2,000 道**本地可运行题 | 通过程序变异构造「带初始失败测试的微型 Python 目录 + 只读 `pytest` 测例」，每题经机械验收「初始必失败 + 参考解必通过」 |
| **严格留出评估集** | ① 未见仓库轨迹 1,000 条（来自轨迹源按 repo 去重隔离）<br>② `openai/openai_humaneval`（164 题）+ `bigcode/bigcodebench` 独立留出切分 | MIT / Apache 2.0 | 1,000 条轨迹 + 200–300 道留出沙盒修错题 | 方法彻底冻结后读取评测，分别用于测 `AgenticBPB`、工具合法率与端到端 `Pass@1 / Pass@4` |

### 2.2 Hugging Face 公私分层存储策略（`DEAlden` 账号）
- **分层存储分工**：
  1. **阶段 0–1 消融分片与滚动训练断点 → HF 私有仓库**（`DEAlden/miniswe-dev`）：3.0B 消融分片约 2.5 GB，单份完整断点（含权重与优化器状态）滚动只保留最新 2–3 份并自动清理旧版，稳态仅占 **10–20 GB**。
  2. **阶段 2 扩量 40B–60B tokens 预处理分片 → HF 公开 Dataset 仓库**（`DEAlden/miniswe-traces-32k`）：源语料全部遵循 CC BY 4.0 与 MIT 许可，按 100M tokens 切分并 `.zst` 压缩后托管到公开仓库，方便 Colab 高速拉取与社区复现（对外发布前需用户明确确认）。
  3. **关键里程碑冷备份 → Google Drive**：20B、40B、60B 以及阶段性终评权重可额外保存只读归档。

### 2.3 统一极简工具协议与角色 Loss 权重
- **特殊标记**：`<think>`、`</think>`、`<tool_call>`、`</tool_call>`、`<tool_response>`、`</tool_response>`、`<|im_start|>`、`<|im_end|>`。
- **4 个固定工具（从 SFT 阶段起统一全部轨迹与本地外壳）**：
  1. `list_files(path, max_depth)`：查看目录结构。
  2. `read_file(path, start_line, end_line)`：按行范围读取文件，控制单次返回长度。
  3. `edit_file(path, old_str, new_str)`：精确搜索替换（比行号 patch 容错更高、比整文件重写更省 token）。
  4. `run_command(cmd, timeout_sec)`：在受限工作目录内执行测试或检查命令（如 `pytest -q`）。
- **预训练逐 token 角色权重**（与 `.bin` `uint16` token ID 同步生成 `.role.bin` `uint8` 掩码，分片 `.zst` 压缩后边拉边删本地缓存）：
  - 工具调用名与 JSON 参数：`1.0`
  - `<think>` 思考过程与助手自然语言答复：`0.5`
  - 系统提示词与 `<tool_response>` 工具返回日志：`0.05`
- **去污染与切分**：按代码仓库名做全局哈希分桶（Train / Val / Held-out 仓库零重叠），并对留出 `HumanEval` / `BigCodeBench` 题面做 13-gram 精确去重。

---

## 3. 定制 Tokenizer 规格

- **类型与大小**：字节级 BPE，词表大小 **32,768**（含上述 Agent 特殊标记）。
- **训练语料**：从预训练混合池抽样约 1 GB（约 75% Python 轨迹与 JSON 工具参数 + 25% 代码讲解与对话），保留连续缩进空格（2/4/8 空格）和常见 JSON/Python 符号合并规则。
- **权重绑定**：`tie_word_embeddings=True`，大幅减少嵌入层冗余参数并提升训练速度。
- **验收标准**：在 1 万条验证轨迹上完成 100% 无损编码解码往返校验，记录相对 Llama 3 128k 词表的字节压缩率。

---

## 4. 三档模型规格、100.7M 前沿单变量消融与 Scaling Law 验证

### 4.1 三档阶梯参数规格（严格区分非嵌入参数与总参数）

三档模型形成近似 `3.2×` 的等比阶梯（`31.5M -> 100.7M -> 339.8M` 非嵌入参数），层数均为 4 或 6 的倍数以适配 3:1 / 5:1 混合注意力与 Block AttnRes，且 `d_ff` 对齐至 Tensor Core 友好倍数：

| 配置项 | 阶梯 1（31.5M 非嵌入 / 48.3M 总参数） | 阶梯 2 主消融档（100.7M 非嵌入 / 125.9M 总参数） | 阶梯 3 路线 C 主线（339.8M 非嵌入 / 377.6M 总参数） |
| :--- | :--- | :--- | :--- |
| 配置文件 | `configs/ablation_31m.yaml` | `configs/ablation_100m.yaml` | `configs/mainline_340m.yaml` |
| 隐藏维度 `d_model` | 512 | **768** | 1,152 |
| 层数 `n_layers` | 12 | **16** | 24 |
| 注意力头 `n_heads` / KV 头 `n_kv_heads` | 8 / 2（GQA 4:1，`head_dim=64`） | **12 / 4（GQA 3:1，`head_dim=64`）** | 18 / 6（GQA 3:1，`head_dim=64`） |
| SwiGLU 中间层 `d_ff` | 1,280 | **2,048** | 3,072 |
| 词表与权重绑定 | 32,768（16.8M） | **32,768（25.2M）** | 32,768（37.7M） |
| 归一化与位置编码 | Pre-RMSNorm + QK-Norm + RoPE ($\theta=5\times10^5$) | Pre-RMSNorm + QK-Norm + RoPE ($\theta=5\times10^5$) | Pre-RMSNorm + QK-Norm + RoPE ($\theta=5\times10^5$) |
| 非嵌入参数量 / 总参数量 | **~31.5M / ~48.3M** | **~100.7M / ~125.9M** | **~339.8M / ~377.6M** |
| 阶梯 Scaling Law 预算 | 1.0B tokens（31.7 non-emb TPP） | **3.0B tokens（29.8 non-emb TPP）** | 10B 阶梯点 → 20B/40B/60B 主线 |

### 4.2 100.7M × 3.0B 前沿单变量消融矩阵（`E0`–`E15`）

所有单变量实验固定 **~100.7M 非嵌入参数对齐（±1.5% 内，按需微调 `d_ff`）**、**同一批 3.0B tokens（30 × 100M 分片）**、**4K 上下文**；统一记录四项离线并列指标（`AgenticBPB`、`AgenticBPB+0.1*Think`、`Output-token BPB`、分位置桶 BPB）、训练吞吐（`tok/s`）与峰值显存：

| 编号 | 实验组名称 | 相对 `E0` 的唯一改动（及参数对齐） | 验证假设与观察重点 |
| :--- | :--- | :--- | :--- |
| **`E0`** | **标准 Qwen3 基线（固定单种子）** | 无（全因果 GQA 12/4 + QK-Norm + RoPE + SwiGLU `d_ff=2048` + 角色 Loss + AdamW） | 固定 `seed=42` 跑满 3.0B（与 `E1–E15` 共享完全一致的确定性分片顺序，并在 `val_000` 上提供零算力配对检验基准） |
| **`E1`** | **Loss 权重对照** | 关闭角色加权，所有有效 token 等权 `1.0` | 检验角色加权是否真正改善 `AgenticBPB` 且不伤 `Output-token BPB` 与 `</tool_call>` |
| **`E2`** | **Muon + AdamW 优化器** | 2D 隐藏层权重切 `Muon`，嵌入/1D 保留 `AdamW`（先跑 200 步 LR 标定） | 验证 Muon 在 100M×3B 轨迹预训练上的收敛与终点增益 |
| **`E3`** | **Multi-Token Prediction (`MTP`)** | 增设 DeepSeek-V3/Qwen3.5 风格 $t+2$ 辅助预测头（`weight=0.3`，推理丢弃，零推理开销） | 检验多步规划监督是否提升工具 JSON 参数预测质量 |
| **`E4`** | **Gated Attention** | Qwen3-Next / Pavlichenko 风格 SDPA 输出逐头 Sigmoid 门控；`d_ff=1792`（精确 0 参数差） | 验证 2026 最强单组件在编码轨迹上的 `AgenticBPB` 与训练稳定性收益 |
| **`E5`** | **Pure NoPE** | 关闭全部层 RoPE（Kimi K3 / `SWE-PreTrain` 核心发现） | 检验纯因果掩码无位置编码在 4K 与 8K/16K 外推桶的表现 |
| **`E6`** | **Canon-ABCD 因果短卷积** | Allen-Zhu 4-tap 残差因果深度可分离卷积（A/B/C/D 四位零初始化，+0.3% 参数） | 检验局部卷积归纳偏置对代码缩进、括号与 JSON 键名的收益 |
| **`E7`** | **Gemma-4 混合注意力** | 3:1 交替滑窗（`window=1024`）+ 全局层 25% Partial RoPE + 顶 4 层 Shared KV；`d_ff=2080` | 检验 KV 共享 + 滑窗 + p-RoPE 的精度/吞吐/长程位置桶权衡 |
| **`E8`** | **Qwen3.5 3:1 Gated DeltaNet** | 每 4 层中 3 层改为纯 PyTorch 分块并行 Gated DeltaNet + 1 层全局 GQA；`d_ff=1600` | 在同参数预算下直接对比 2026 线性注意力混合架构与全注意力 |
| **`E9`** | **Multi-Head Block AttnRes** | Kimi 2026 深度注意力残差升级为 4 头（`block_size=4`） | 检验多头深度残差在 16 层 100M 尺度下缓解浅层稀释的增益 |
| **`E10`** | **DeepSeek-V4 mHC** | 4 流流形约束超连接（Sinkhorn-Knopp 双随机 Birkhoff 投影）；`d_ff=1984` | 对比 mHC 多流残差与 `E9` Block AttnRes 的收益与显存/速度开销 |
| **`E11`** | **DeepSeek Engram 条件记忆** | 在第 2/6 层接入多头哈希 2/3-gram 条件记忆表 + 门控卷积，同参数缩减 FFN `d_ff=1728` | 检验 O(1) N-gram 静态记忆对高频代码模板与工具 Schema 的价值 |
| **`E12`** | **Gemma-4 Per-Layer Embeddings** | 每层注入低秩逐词元嵌入 `d_ple=32` 门控残差，同总参数缩减 FFN `d_ff=1568`（~125.7M 总参） | 检验 PLE 在小模型容量受限下的参数分配效率 |
| **`E13`** | **`Inkling 2` 1-Pass 标杆** | 直接复现 `SWE-PreTrain` #1 架构（3:1 SWA + 4-tap K/V 卷积 + Gated Attn + Block AttnRes；`d_ff=1792`） | 验证外部论文第一名架构在独立数据管线与 100M 尺度上的可复现性 |
| **`E14`** | **权重共享循环 (`Loop × 2`)** | 8 个独立层循环前向 2 轮（16 等效层，`d_ff=4480`，~100.9M 非嵌入） | 量化「算力换容量」在编码推理上的收益与延迟代价 |
| **`E15`** | **优胜组合 + 16K 长程对决** | 合并 `E1–E14` 中通过 `val_000` 配对显著性检验且净增益明确、推理代价可控的组件，在 **16K 上下文** 正面对决 `E0` | 确认短窗优胜组件可组合且在 8K–16K 位置桶无退化 |

### 4.3 双轨 Scaling Law 验证与部署分支分离
- **双轨三档 Scaling Law**：在阶段 1 冻结优胜前沿架构后，在 `31.5M (1B)`、`100.7M (3B)` 与 `340M (10B 阶段节点)` 三档同时对比「标准稠密基线 `E0`」与「优胜前沿架构」，检验增益曲线是**随规模缩小、平行保持还是放大**。
- **主线正式档（可导出 GGUF/Ollama）**：吸收阶段 1 中**原生兼容 `llama.cpp`** 的优胜组件，保证社区零门槛本地部署。
- **研究优胜分支（纯 PyTorch 推理）**：若 `mHC`、`Block AttnRes`、`Engram`、`GDN` 或 `Loop` 等非 GGUF 原生组件显著胜出，作为独立权重与评测脚本保留，客观报告精度、速度、显存与部署代价。

---

## 5. 四阶段完整训练设定

### 5.1 阶段 2A 与 2B：340M 渐进式预训练（WSD 调度）
- **阶段 2A（0 → 20B tokens 验收节点）**：
  - 前 16B tokens：**4,096 上下文**，高速建立代码语法、常用库用法与局部读写修改能力。
  - 后 4B tokens：通过 **YaRN** 平滑扩展到 **16,384 上下文**，加入中长程排错轨迹。
  - 在 20B tokens 处从 WSD 稳态点拉出一条分支余弦衰减，跑一次轻量 SFT 与验证集评测，确认 `AgenticBPB` 与沙盒通过率曲线仍在稳步提升且接力脚本稳定后，才进入阶段 2B。
- **阶段 2B（20B → 40B tokens，可选续训至 60B tokens）**：
  - 直接从 20B WSD 稳态检查点无损恢复，继续喂入新分片至 40B（或 60B）。
  - 最后 20% token 通过 **YaRN** 扩窗至 **32,768 上下文**，对齐 `SWE-PreTrain 341M` 训练窗长与数据尺度。
- **核心超参与显存优化**：
  - 全局批量：约 **1M tokens/step**（按 96GB/80GB 显存动态配合梯度累积）；若 `A7` 证实 `Muon` 优胜，主线切换 `Muon + AdamW` 混合优化器。
  - 学习率调度：WSD（Warmup 2% + Stable + 15% Decay），峰值学习率约 `4e-4`（AdamW 口径，Muon 按矩阵/向量分组调整）。
  - 工程加速：`BF16`、`torch.compile`、`FlashAttention-2`、Gradient Checkpointing、分块交叉熵（Chunked Cross-Entropy）。

### 5.2 阶段 3：统一协议精选 SFT
- **数据规模**：**8 万–12 万条**筛选后的通过轨迹（统一改写为 4 工具协议）+ 15% 代码讲解与通用对话（`OpenCodeInstruct` 与 `smoltalk`）。
- **训练设定**：1–2 epoch，上下文 16K–32K，学习率 `3e-5` 余弦衰减至 `3e-6`，全局批量 128K tokens；系统提示与环境返回全部掩蔽（`-100`）。

### 5.3 阶段 4：离线强化（RFT + DPO）
- **沙盒采样（RFT）**：用 SFT 模型在 1,500–2,000 道轻量纯 Python 沙盒修错题上每题采 $K=6$ 条多轮轨迹（`temperature=0.7, top_p=0.95`，最多 8 轮工具调用），保留「全部单测通过、无格式报错、步数最短」的轨迹再微调 1 epoch。
- **偏好对比（DPO）**：从采样结果构造约 **8,000–12,000 对**同题偏好对（正样本为通过且简洁的轨迹，负样本优先选 JSON 语法错、重复命令死循环、改坏无关测试的失败轨迹），$\beta=0.1$，学习率 `5e-6`，训 1–2 epoch。

### 5.4 阶段 5：轻量多轮在线 GRPO（条件触发）
- **触发门禁**：阶段 4 后在开发集沙盒实测 `pass@8`，仅当 `pass@8` 落在 **20%–75%** 区间时启动在线 GRPO。
- **Docker-free 纯 Python 沙盒**：因 Colab 不支持原生 Docker，每道题复制到 `/tmp` 独立临时目录，用带 `timeout=5s` 与内存上限的 `subprocess` 并发跑 `pytest`，**每次评测前由外部评测器强制覆写只读测试文件**防止模型删测例作弊。
- **GRPO 设定与分层奖励**：组大小 $G=8$，最多 8 轮，无独立 Critic 网络，KL 惩罚系数 `0.02`；奖励含合法工具 JSON `+0.1`、完成编辑并跑测试 `+0.1`、单测通过比例 `+0.3 × pass_ratio`、全通过 `+1.0`（附短步数激励）、格式错误/死循环/超时 `-0.2`。

---

## 6. Colab 工程落盘、算力总账与实测基线

### 6.1 实测账号资源与 Colab Public API 状态（2026-12-26 实测）
- **订阅与余额**：`Google AI Ultra`，当前余额 **`4,634.12 CU`**，活跃会话 `0`、消耗速率 `0.00/hr`。
- **官方 Public API（已全面切换）**：在配额项目 `project-74466d44-394f-41de-8d2` 启用 `colaboratory.googleapis.com/v1beta/runtimes` 后彻底绕开旧版 `/tun/m/assign` 503 问题，由 `scripts/colab_public_api.py` 与 `scripts/run_colab.py`（默认 `--backend public-api`）统一调度。
- **硬件可用性与并发硬上限实测**（`docs/stage1_reports/colab_concurrency_probe.json`）：
  - **主力卡 `A100` (`SHAPE_STANDARD`)**：31.47s 分配成功，实测 **`NVIDIA A100-SXM4-40GB`（39.49 GB VRAM、BF16=true、torch 2.14.1+cu130、12 CPU、83.47 GB RAM、235.58 GB 盘）**，精确费率 **`9.59 CU/hr`**。
  - **备选卡 `L4` (`SHAPE_STANDARD`)**：3.59s 分配成功，实测 **`NVIDIA L4`（22.03 GB VRAM）**，精确费率 **`2.73 CU/hr`**；`A0` 100 步机械核查（`31.5M`, 26.2M tokens）实测 `53.5K–55.4K tok/s`、显存余量 `36.63%`、step-50 断点无损恢复 `abs_loss_diff=0.0`，消耗 `0.46 CU`。
  - **`G4` / `H100`**：多次单次探测均返回 `NO_RUNTIMES`，不纳入主力排期。
  - **并发硬上限**：同账号第 2 台并发 GPU 立即返回 `TOO_MANY_ACTIVE_RUNTIMES`——严格 **单卡单会话串行**。
- **防 600 秒沙盒断连**：超过 8 分钟的 Colab 训练必须使用分离式后台调度（`start-pretrain` / `status` / `collect-and-stop`），训练进程在 Colab VM 后台持久化运行、每 30 分钟异步上传滚动断点至 `DEAlden/miniswe-dev`。

### 6.2 升级版全项目算力与时间预算（按实测 `A100-40GB` `9.59 CU/hr` 估算，100M 实测吞吐后校正）

| 阶段 | 主要任务 | 预估耗时（A100-40GB） | 预估消耗（CU） | 占 4,634.12 CU 比例 |
| :--- | :--- | :--- | :--- | :--- |
| **阶段 0：底座与 3.0B 数据** | 数据去污染 + 32K 词表 + 3.0B 分片（本机 CPU，0 CU）+ 100M 机械核查 | < 0.2 小时 GPU | **~1–2** | < 0.1% |
| **阶段 1A：100.7M×3.0B 消融** | `E0`（固定 `seed=42`）+ `E1`–`E14` 单变量消融 + `E15` 16K 对决 | 70–105 小时 | **670–1,000** | 14%–22% |
| **阶段 1B：双轨 Scaling Law** | `31.5M (1B)` × 2 轨 + `100.7M (3B)` 复用 + `340M (10B)` 阶梯节点对比 | 60–90 小时 | **580–860** | 13%–19% |
| **阶段 2A：340M 0→20B** | 前 16B 用 4K + 后 4B 用 YaRN 16K（复用 10B 阶梯断点续训） | 120–160 小时 | **1,150–1,530** | 25%–33% |
| **阶段 2B：340M 20B→40B** | WSD 稳态续训扩量 + 末段 YaRN 扩至 32K | 120–160 小时 | **1,150–1,530** | 25%–33% |
| **阶段 3–5：SFT + RFT/DPO + GRPO** | 精选 4 工具 SFT + 纯 Python 沙盒离线强化 + 条件触发多轮 GRPO | 60–110 小时 | **575–1,050** | 12%–23% |
| **阶段 1 完整研究产出小计** | **100M 前沿消融榜单 + 双轨 Scaling Law 报告 + X 推文与图表** | **130–195 小时** | **1,250–1,860** | **27%–40%** |

### 6.3 跨会话自动接力与两轮止损红线
- **对抗 24 小时断连**：每 30 分钟保存完整断点（权重 + 优化器状态 + 数据分片与偏移量 + 随机种子）并异步上传 `DEAlden/miniswe-dev`（滚动保留 2–3 份），分离式调度器监控并在满 22.5 小时前安全收尾、拉起下一会话续训。
- **开跑前机械核查**：① 单次零重试确认 `A100`/`L4` 可用性与费率；② 100 步试跑验 loss 下降、显存余量 ≥15%、实测 `tok/s` 与 step-50 断点无损恢复。
- **两轮止损**：任一架构变体或 RL 配方修补两轮未通过配对显著性检验且无净增益即停修换向。

---

## 7. 开源仓库蓝图与里程碑节奏

```text
miniswe/
├── data/                  # 流式抽样、去污染、4工具协议转换、.zst 分片与 HF 上传脚本
├── tokenizer/             # 32K 字节级 BPE 训练与无损往返校验脚本
├── model/
│   ├── model_mainline.py  # 纯 PyTorch 340M 主线（Gemma 风格 5:1 交替滑窗，兼容 GGUF）
│   └── model_ablation.py  # 31.5M 可插拔消融组件（sconv / Block AttnRes / Loop / MLA）
├── train/
│   ├── 01_pretrain.py     # 支持角色加权、WSD、YaRN 扩窗、HF 滚动断点续训
│   ├── 02_sft.py          # 统一 4 工具协议精选 SFT
│   ├── 03_rft_dpo.py      # 沙盒拒绝采样 + 极简纯 PyTorch DPO
│   └── 04_grpo.py         # Docker-free 轻量 pytest 沙盒多轮 GRPO
├── agent/
│   └── mini_coder.py      # < 200 行本地 Coding Agent 外壳（4 工具 + 安全沙盒）
├── eval/
│   ├── eval_bpb.py        # 词表无关 AgenticBPB 与 JSON 合法率评测
│   └── eval_sandbox.py    # 留出集端到端 Pass@k 与按题型分组报告
├── export/
│   └── to_gguf.py         # 主线权重转 Hugging Face / GGUF / Ollama Modelfile
└── docs/
    └── ablation_report.md # 单变量消融曲线、成本账本与复现命令
```

- **第 1 周**：完成 Colab 服务条款同意与 `G4`/`H100` 实测 → 抽样去污染、32K 词表与 100 步机械核查。
- **第 2 周**：并行跑完 31.5M 消融矩阵（`A0` 单种子 + `A1`–`A8`），冻结主线与研究分支配置并产出消融报告。
- **第 3–4 周**：CLI 自动接力跑完 340M 阶段 2A（0→20B tokens），在 20B 节点做衰减验收与阶段性 SFT 评测。
- **第 5–6 周**：完成阶段 2B（20B→40B/60B + 32K 扩窗）。
- **第 7–8 周**：完成 SFT → RFT + DPO → 条件触发轻量 GRPO → 留出集终评、GGUF/Ollama 导出与开源发布。
