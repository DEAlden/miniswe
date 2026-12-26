# MiniSWE

纯 PyTorch 从零探索 2025–2026 前沿预训练架构：**100.7M 非嵌入参数 × 3.0B tokens 单变量架构消融（`E0–E15`）+ 三档 Scaling Law（`31.5M → 100.7M → 340M`）+ 340M 渐进式编码智能体主线**。

## 核心设计

- **前沿单变量架构研究线（100.7M × 3.0B）**：固定 ~100.7M 非嵌入参数（16 层、`d_model=768`、GQA 12/4、~29.8 non-emb TPP），在相同去污染多轮编码轨迹池上系统对比 `Qwen3` 基线、`Muon+AdamW`、`MTP`、`Gated Attention`、`Pure NoPE`、`Canon-ABCD`、`Gemma-4 3:1 SWA+p-RoPE+Shared KV`、`Qwen3.5 3:1 Gated DeltaNet`、`Multi-Head Block AttnRes`、`DeepSeek-V4 mHC`、`DeepSeek Engram`、`Gemma-4 PLE`、`Inkling 2 1-pass` 与 `Loop × 2`。
- **四项并列离线指标**：`AgenticBPB`（`bpb_tool_args`）、`AgenticBPB + 0.1*Think`、`Output-token BPB` 与分位置桶 BPB（`0–1K / 1K–2K / 2K–4K / 4K–8K / 8K–16K`）。
- **可部署稠密主线（340M）**：24 层、`d_model=1152`、GQA 18/6、32K 定制字节级 BPE 词表（权重绑定），兼容 `llama.cpp` / `GGUF` / `Ollama` 导出。

## 目录结构

```text
miniswe/
├── configs/     # 31.5M / 100.7M 消融与 340M 主线冻结配置
├── data/        # 流式抽样、仓库级去污染、4 工具协议转换与 .zst 分片脚本
├── tokenizer/   # 32K 字节级 BPE 训练与无损往返校验脚本
├── model/       # 纯 PyTorch 主线模型与可插拔前沿消融组件（E0–E15 / A0–A8）
├── train/       # Pretrain / SFT / RFT+DPO / GRPO 训练脚本
├── eval/        # AgenticBPB、Output-token BPB、分位置桶 BPB 与 JSON 合法率评测
├── scripts/     # Colab Public API 调度与分离式断点续训脚本
└── docs/        # 主计划、实验报告与 X 复盘素材
```

## 本地环境初始化

```bash
uv sync --extra train
```

## 在 Antigravity Remote Agents 中使用

1. 绑定 `DEAlden/miniswe` 仓库。
2. 在环境变量中配置 `HF_TOKEN`（用于访问与同步 `DEAlden/miniswe-dev` 及公开数据集）。
3. 完整方案见 `docs/master_plan.md`。
