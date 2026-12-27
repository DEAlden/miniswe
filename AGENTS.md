# MiniSWE 项目规范（路线 C）

本文件会在每次启动 Antigravity Remote Agents 云端会话或本地会话时自动加载。开始任何任务前，请先阅读 `docs/master_plan.md` 与 `configs/` 中的冻结配置。

## 1. 项目定位与核心规格

- **主线目标（路线 C）**：纯 PyTorch 从零训练 **~339.8M 非嵌入参数 / ~377.6M 总参数** 的稠密编码智能体模型（`configs/mainline_340m.yaml`：24 层、`d_model=1152`、GQA 18/6、5:1 交替滑窗 `window=1,024`、`tie_word_embeddings=True`，兼容 `llama.cpp` / `GGUF` / `Ollama` 导出；MoE 因 Colab 单卡单会话硬上限而明确放弃）。
- **单变量前沿架构研究线（升级版）**：固定 **~100.7M 非嵌入参数 / ~125.9M 总参数** 与 **3.0B tokens（~29.8 non-emb TPP）** 轨迹池（`configs/ablation_100m.yaml`），系统对比 2025–2026 前沿结构（`E0` Qwen3 基线、`E1` 等权 Loss、`E2` Muon+AdamW、`E3` MTP、`E4` Gated Attention、`E5` NoPE、`E6` Canon-ABCD 短卷积、`E7` Gemma-4 3:1 SWA + p-RoPE + Shared KV、`E8` Qwen3.5 3:1 Gated DeltaNet、`E9` Multi-Head Block AttnRes、`E10` DeepSeek-V4 mHC、`E11` DeepSeek Engram、`E12` Gemma-4 PLE、`E13` Inkling 2 1-pass、`E14` Loop × 2、`E15` 优胜组合 + 16K 长程对决），并在 `31.5M (1B) -> 100.7M (3B) -> 340M (10B)` 三档做双轨 Scaling Law 验证。保留 `configs/ablation_31m.yaml`（`A0–A8`）作为 31.5M 阶梯底座。
- **定制词表**：自训 **32,768** 字节级 BPE 词表，包含 `<think>`、`</think>`、`<tool_call>`、`</tool_call>`、`<tool_response>`、`</tool_response>`、`<|im_start|>`、`<|im_end|>`，已在 1 万条验证轨迹上通过 100% 无损往返校验。
- **统一 4 工具协议**：`list_files`、`read_file`、`edit_file`、`run_command`（SFT 及之后阶段统一全部轨迹与本地外壳）。
- **完整流水线**：`数据抽样与去污染 -> 32K 词表 -> 100M×3B 前沿架构消融 + 三档 Scaling Law 验证 -> 340M 渐进预训练（WSD 20B 验收 -> 40B/60B + 32K 扩窗）-> 精选 SFT -> 离线 RFT + DPO -> 条件触发轻量多轮 GRPO`。

## 2. 冻结判据与科研纪律

- **留出集严格隔离**：所有调参、架构选择和错题诊断只在设计集与验证集上进行。留出评估集按仓库名哈希分桶隔离，并对 `HumanEval` / `BigCodeBench` 题面做 13-gram 去重；方法彻底冻结前禁止逐题查看留出集。
- **核心评测指标（四项并列离线指标 + 端到端沙盒指标）**：
  - `AgenticBPB`（`bpb_tool_args`）：仅对工具调用 JSON 参数部分计算的每 UTF-8 字节比特数，越低越好。
  - `AgenticBPB + 0.1*Think`（`agentic_bpb_plus_01think`）：防止角色降权压塌思考链。
  - `Output-token BPB`（`bpb_output_tokens`）：覆盖全部模型生成 token（含 `</tool_call>` 与 `<|im_end|>`），防止仅看 `tool_args` 遗漏闭合标签概率退化。
  - **分位置桶 BPB**（`0–1K / 1K–2K / 2K–4K / 4K–8K / 8K–16K`）：显式暴露滑窗、NoPE 与 p-RoPE 的长程外推差异。
  - 工具调用 JSON 语法与参数 Schema 合法率目标不低于 **95%**。
  - 端到端沙盒修错率（`Pass@1 / Pass@4`）需通过同题配对 McNemar 检验显著优于纯预训练基线，且按题型分组报告时不得靠单一分组拉分而其他分组退步超过噪声带。
  - 消融判定门槛：统一固定 `seed=42` 与确定性数据顺序（`PackedShardCursor`），在冻结验证集 `val_000`（1,000 条未见仓库轨迹 / 48.6M tokens）上对候选架构与 `E0` 做零算力同轨迹/同窗口配对 Bootstrap 显著性检验（95% CI 严格小于 0 且四项并列指标无退化），不再重跑额外随机种子。
- **两轮止损**：任一架构变体或 RL 配方修补两轮仍未通过配对显著性检验且无净增益，立即停修并切换方向。
- **沙盒防作弊**：Docker-free 纯 Python `pytest` 沙盒每次评测前必须由外部评测器强制覆写只读测试文件。

## 3. Colab 安全与算力纪律

- **严禁高频重试循环**：无论旧版 Tunnel 接口还是 Public API，遇到 `HTTP 503` / `NO_RUNTIMES` 时均不得循环重试，探测固定单次请求（`COLAB_CLI_ASSIGN_RETRIES=0` 或最多 `1`），防止触发反滥用限制。
- **用完必释**：任何探针或训练任务结束（含异常退出）必须销毁运行时并核验 `Active assignments: 0` 与 `Usage rate: 0.00/hr`。
- **已知资源基线**（2026-12-26 Public API 实测）：账户订阅为 `Google AI Ultra`，当前余额 **`4,634.12 CU`**；官方 Public API (`colaboratory.googleapis.com/v1beta/runtimes`) 在配额项目 `project-74466d44-394f-41de-8d2` 下稳定可用；单账号硬并发上限为 **1 台活跃 GPU 运行时**（第二台返回 `TOO_MANY_ACTIVE_RUNTIMES`）；实测主力卡 **`NVIDIA A100-SXM4-40GB` (`9.59 CU/hr`, 39.49 GB VRAM, 83.5 GB RAM, 235.6 GB 盘)**、备选卡 **`NVIDIA L4` (`2.73 CU/hr`, 22.03 GB VRAM)**，`G4`/`H100` 多次探测为 `NO_RUNTIMES`。超过 8 分钟的训练任务必须走分离式后台启动（`start-pretrain` / `status` / `collect-and-stop`）以避免云端沙盒 600 秒本地命令超时。
- **严禁超时误杀已进入训练的实例**：启动校验一旦观察到 `step >= 1` 且 loss 有限、无内核报错，本地等待超时或 WebSocket 瞬断**绝对禁止**调用 `delete_runtime` 回收实例（应保留实例并落盘任务元数据）；仅在未到达 `step 1` 的明确启动失败或核验完最终汇总/断点后才允许精确释放该单实例。
- **Colab 保活、代理边界与本地 RTX A6000 双卡并行纪律**：Google Colab 无头脱离进程会让 Jupyter kernel 处于 `IDLE` 并在 ~23–25 分钟触发后端回收，且 Antigravity 云端定时轮次代理会拦截 `*.colab.dev` 写/WebSocket 请求。长训优先由本地常驻 RTX A6000（48 GB）主机运行 `scripts/colab_queue.py start-queue --keep-attached` 直连 Colab A100 跑满 23.15h 串行队列（15 分钟 HF 滚动断点），同时在本地 RTX A6000 上用 `scripts/local_queue.py` 并行跑**互不重叠**的实验列表，双方通过私有 HF 仓库 `DEAlden/miniswe-dev` 统一同步断点与结果。

## 4. 存储、凭据与无状态云端约束

- **禁止依赖沙盒本地盘保存大文件或断点**：Antigravity Remote Agents 每次新建对话都是全新环境，所有源码走 GitHub，分片数据与滚动断点必须实时同步到 Hugging Face（或 Google Drive 冷备份）。
- **凭据安全**：代码与配置中严禁硬编码任何密钥或 Token，统一从环境变量 `HF_TOKEN` 读取。
- **Hugging Face 分层存储**：
  - 阶段 0–1 消融分片与 340M 滚动断点（保留最新 2–3 份，约 12–18 GB）存放在私有仓库 **`DEAlden/miniswe-dev`**。
  - 阶段 2 扩量 40B–60B tokens 的开源 `.zst` 分片目标仓库为公开数据集 **`DEAlden/miniswe-traces-32k`**（创建或对外发布前必须先获得用户明确确认）。

## 5. 阶段性 X 推文素材与图表产出规范

每完成一个阶段（阶段 0 到阶段 5）且拿到实测数据后，必须在仓库 `docs/x_threads/` 目录下生成一份对应的 X 推文素材草稿（例如 `ep01_stage0_data_tokenizer.md`），并严格包含以下三项内容：

1. **核心实测结论与踩坑发现**：提炼本阶段 1–2 个最具信息量的实测结论或真实工程踩坑；所有数字必须直接回源到仓库或实验落盘的真实日志/报告文件，严禁估算占位或编造数据。
2. **可直接发布的精简 Thread 结构**：包含「开篇钩子 + 3–5 条短推 + 结尾预告」，去除 AI 套话与空洞营销腔，保持克制、硬核的技术复盘语气。
3. **配套图表脚本与图片资产**：提供可复现的图表生成脚本（直接读取真实落盘日志/JSON 生成），并将输出图片统一保存在 `docs/x_threads/assets/` 目录，在草稿中明确注明脚本路径与图片路径。

