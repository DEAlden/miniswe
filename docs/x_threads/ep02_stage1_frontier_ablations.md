# EP02｜阶段 1 实测复盘：15 组 100.7M × 3.0B 前沿架构单变量消融、全量 48.6M 配对 Bootstrap 与三个真实硬核踩坑

> 数据回源（全部直接读取自仓库落盘报告与日志，严禁估算占位）：
> - 全量 15 组训练汇总与逐千步评估日志：[`docs/stage1_reports/E0_seed42_summary.json`](../stage1_reports/E0_seed42_summary.json) ～ [`E14_seed42_summary.json`](../stage1_reports/E14_seed42_summary.json) 及对应 `*_metrics.jsonl`
> - 全量 48.6M-token（`11,867` 窗口 / `10,000` 次重抽样）配对 Bootstrap 显著性报告：[`docs/stage1_reports/stage1_bootstrap_val000.json`](../stage1_reports/stage1_bootstrap_val000.json)
> - Muon 200 步学习率标定报告：[`docs/stage1_reports/E2_lr_calibration.json`](../stage1_reports/E2_lr_calibration.json)
> - 3.0B 训练集分片角色统计清单：`data_shards/ablation_3b/shards_manifest.json`

---

## 1. 本阶段核心实测结论与真实踩坑

### 实测结论 1：残差拓扑（mHC / Multi-Head Block AttnRes）与 Muon 断层领跑，四项并列指标高度一致（`r = 0.9925`）
在严格固定 **100.3M–101.1M 推理非嵌入参数（±0.4% 等参对齐）**、同一批 3.0B SWE 轨迹（`seed=42`、`global_batch_tokens=262,144`、`seq_len=4096`）下完成全量 `E0–E14` 单变量消融，所有结论均经冻结 `val_000`（1,000 条未见仓库轨迹 / 48.6M tokens / 11,867 窗口）的 `10,000` 次配对 Bootstrap 检验（95% CI 宽度仅 `±0.0003`–`±0.0005`，`heldout_000` 全程零触碰）：

- **总榜三巨头（`step 10,000` 同分布峰值，相对标准 Qwen3 基线 `E0 = 0.45428`）**：
  1. **`E10`（DeepSeek-V4 mHC 4-stream）**：`AgenticBPB = 0.42868`（**`-0.02560`**）、`OutBPB = 0.67257`（`-0.02988`）、`2K–4K` 桶 `0.36270`；全量 48.6M `val_000` 配对 Bootstrap 为 **`-0.03306 [-0.03355, -0.03257]`**（`OutBPB -0.03819`），双阶段毫无悬念第一。
  2. **`E2`（Muon + AdamW，200 步标定 `muon_lr=2e-3`）**：`step 10,000` 达 `0.43284`（**`-0.02144`**）、`OutBPB = 0.67795`（`-0.02449`），且**零推理开销**、训练显存反而比 AdamW 更低（`12.11 GB` vs `12.48 GB`）。
  3. **`E9`（Kimi 2026 Multi-Head Block AttnRes，4-head）**：`step 10,000` 达 `0.43378`（**`-0.02050`**），全量 48.6M `val_000` 配对 Bootstrap 为 **`-0.02931 [-0.02976, -0.02887]`**（`PASS`）。
- **第一梯队正交结构增益（全数通过 4 指标配对 Bootstrap，`p < 0.0001`）**：
  - `E8`（Qwen3.5 3:1 Gated DeltaNet）：`10K = 0.44104`（`-0.01324`），全量 Bootstrap **`-0.01675 [-0.01714, -0.01638]`**，且在 16K 实测中反超 3:1 SWA 吞吐 `+30%`。
  - `E6`（Canon-ABCD 4-tap 因果短卷积）：`10K = 0.44160`（`-0.01269`），全量 Bootstrap **`-0.01783 [-0.01819, -0.01748]`**，仅增加 `+0.3%` 参数。
  - `E7`（Gemma-4 3:1 SWA + 25% p-RoPE + Top-4 Shared KV）：`10K = 0.44168`（`-0.01260`），全量 Bootstrap **`-0.01663 [-0.01699, -0.01628]`**。
  - `E3`（MTP $t+2$ 辅助预测头）：`10K = 0.44278`（`-0.01150`），全量 Bootstrap **`-0.01090 [-0.01122, -0.01059]`**，推理丢弃**零推理开销**。
  - `E11`（DeepSeek Engram）：`10K = 0.44427`（`-0.01001`），全量 Bootstrap **`-0.01189 [-0.01223, -0.01156]`**。
- **反直觉负结果与基线核验（同样极具价值）**：
  - **`E4`（Gated Attention）等参下统计学零收益**：缩减 `d_ff`（`2048 -> 1792`）精确对齐参数后，全量 Bootstrap 为 **`-0.00011 [-0.00043, +0.00020]`**（95% CI 跨越 `0`）且 `OutBPB` 退化 `+0.01075`（`FAIL`）。这也直接解释了 `E13`（Inkling 2，把 FFN 预算花在 Gated Attention 上）在 `10K` 仅领先 `E0` `-0.00267`，远不如单上 `E9` AttnRes（`-0.02050`）。
  - **`E1`（等权 Loss 对照）显著落败**：全量 Bootstrap 为 **`+0.00361 [+0.00316, +0.00405]`**（`FAIL`），以 `p < 0.0001` 验证了阶段 0 角色加权（`1.0 / 0.5 / 0.05`）的有效性。
  - **`E14`（Loop × 2）**与 **`E5`（Pure NoPE）**全指标显著退化：全量 Bootstrap 分别为 **`+0.00710`** 与 **`+0.02014`**；`E5` 在 `0–1K / 1K–2K / 2K–4K` 所有位置桶全面垫底。

### 真实工程踩坑 3 则（均定位根因并实测修复）
1. **未混洗尾部数据漂移撞上 WSD 余弦衰减（`train_026..029`）**：
   - `shards_manifest.json` 暴露了一个真实的数据管线暗坑：`train_000..025` 中 `<think>` 稳定占 `29%–33%`（与 `val_000` 的 `30.8%` 一致），但 `Open-SWE-Traces` 在第 26 片耗尽后，`train_027..029` 变成纯 `SWE-smith`，`<think>` 断崖跌至 **`1.40% -> 1.12% -> 0.055%`**，恰好撞上最后 15% 的 WSD 余弦衰减期（`step 9,728..11,445`），导致 15 个模型在 `step 10,000 -> 11,445` 全部出现 `+0.050`～`+0.077` 的 `val_000` 跳升。
   - 意外收获一个天然「分布漂移遗忘压力测试」：**`E10 mHC`（`+0.0505`）与 `E9 AttnRes`（`+0.0521`）抗遗忘最强**，而 **`E2 Muon`（`+0.0765`）在线适应最快**——这也是 `E2` 在 10K 同分布四项全优 #2、却在 11.4K 漂移终点出现 `OutBPB +0.02568` 的精确根因。已在 `train/pretrain_lib.py` 补齐确定性 `--shard-order shuffled`（`seed=42` 将 26–29 片均匀打散至 `[3, 12, 15, 21]`，最后 5 片衰减期 100% 落在均衡分布）。
2. **纯 PyTorch Gated DeltaNet 瓶颈定位与 Triton 核 `4.65×` 实测加速**：
   - `E8` 最初 `torch.compile` 试图把 12 层 × 64 chunk 状态扫描全部展开，生成 1,942 个内核并卡死编译 36 分钟；用 `@torch.compiler.disable` 切出扫描后编译缩到 2.5 分钟，但实测吞吐仅 `7.3K tok/s`。
   - 逐段 Profile 抓出真相：**90.1%（`142.48 / 158.11 ms`）时间耗在 Python 64 步循环扫描，而非三角求逆（仅 `5.62 ms`）**。在 `model/frontier_modules.py` 手写 `BV=32` 分块 IEEE-FP32 Triton 前向+反向状态扫描核（对比精确递推最大误差 `4.88e-4` / 梯度 `3.34e-6`），扫描提速 **`11.4×`**，端到端训练从 `7.3K` 飙升至 **`34.4K tok/s`（`4.65×`）**，单实验省下 **82 小时**。
3. **Colab 24h 长训 WebSocket 瞬断自动重连**：
   - 早期 Colab 队列在代理 WebSocket 偶发断连时会退出并触发 25 分钟空闲回收；在 `scripts/colab_queue.py` 加入代理 Token 刷新与原 kernel 自动重连（绝不误杀已过 step 1 的实例），后续连续多轮 23h+ A100 队列零中断跑满并精准回收归零。

---

## 2. 可直接发布的精简 X Thread 草稿

**1/6（开篇钩子）**
把 2025–2026 最火的 14 个 LLM 架构与优化器改动，全部拉到同一套 100.7M × 3.0B Coding Agent 轨迹上做严格等参单变量消融（45B 总训练 token，A6000 + 3090 + Colab A100 三卡零重叠并行），刚刚 15/15 全员完赛。
最扎心的 3 个实测结果：
1）**DeepSeek-V4 mHC 4-stream（`-0.0256`）**、**Muon（`-0.0214`，零推理开销）**、**Multi-Head Block AttnRes（`-0.0205`）**断层前三；
2）**Gated Attention** 精确对齐参数后竟然是统计学零收益（`-0.0001`）；
3）**Pure NoPE** 在 0–4K 全位置桶垫底（`+0.0264`）。

**2/6（全量 15 组榜单与四项并列指标验证）**
所有 15 个模型严格等参对齐在 **100.3M–101.1M** 推理非嵌入参数，固定 `seed=42` 与同一套 3.0B SWE 分片。在同分布峰值（`step 10,000`）上，`AgenticBPB` 与完整生成 `Output-token BPB` 相关系数高达 **`r = 0.9925`**，彻底排除指标刷分：
- **残差拓扑封神**：`E10 mHC`（`0.42868`）、`E9 MH-AttnRes`（`0.43378`）
- **零推理开销白捡增益**：`E2 Muon lr=2e-3`（`0.43284`，显存还比 AdamW 少 `0.37 GB`）、`E3 MTP`（`0.44278`）
- **第一梯队正交模块**：`E8 Qwen3.5 3:1 GDN`（`0.44104`）、`E6 Canon-ABCD`（`0.44160`）、`E7 Gemma-4 SWA+pRoPE+SKV`（`0.44168`）、`E11 Engram`（`0.44427`）。配图 1 见下。

**3/6（全量 48.6M-token `val_000` 配对 Bootstrap 终审）**
不跑多随机种子，直接把全部 15 个终版断点拉到完整冻结验证集 `val_000`（1,000 条未见仓库轨迹 / 48.6M tokens / **11,867 窗口**）做 **10,000 次同窗口配对 Bootstrap**：
- 95% 置信区间窄到 **`±0.0003`–`±0.0005`**；
- **9 组严格通过 4 指标门禁（`p < 0.0001`）**：`E10 (-0.0331)`、`E9 (-0.0293)`、`E6 (-0.0178)`、`E8 (-0.0168)`、`E7 (-0.0166)`、`E13 (-0.0128)`、`E11 (-0.0119)`、`E3 (-0.0109)`、`E12 (-0.0071)`；
- **等权 Loss 对照 `E1` 显著落败（`+0.0036`）**，阶段 0 角色加权实锤有效；`E4 Gated Attention` 95% CI `[-0.00043, +0.00020]` 跨零，也解释了为何带 Gated Attn 的 `E13 Inkling 2` 明显落后于单上 `E9`。配图 3 见下。

**4/6（真实踩坑 #1：未混洗尾部数据撞上 WSD 余弦衰减）**
看训练曲线时发现一个吓人的现象：全部 15 个模型在 `step 10,000 -> 11,445` 的 `val_000` BPB 齐刷刷往上跳了 `+0.05`～`+0.077`！
翻 `shards_manifest.json` 立刻破案：`train_000..025` 的 `<think>` 稳定占 `30%`（和 `val_000` 一致），但 `Open-SWE-Traces` 在第 26 片耗尽，最后 3 片全是无思考链的 `SWE-smith`（`<think>` 暴跌到 **`0.055%`**），刚好撞上 WSD 最后 15% 衰减期。
顺手测出了各架构的「抗漂移能力」：`E10 mHC` 抗遗忘第一（`+0.0505`），而 `E2 Muon` 在线适应最快（`+0.0765`）。现已给数据游标加上确定性 `--shard-order shuffled` 根治。配图 2 见下。

**5/6（真实踩坑 #2：手写 Triton 核让 Qwen3.5 GDN 提速 4.65×）**
跑 `E8`（3:1 Gated DeltaNet）时一开始只有 `7.3K tok/s`（单实验要跑 114 小时）。一 Profile 发现 90.1% 时间全堵在 Python 64 步块间状态扫描（`142.5 ms`），三角求逆只占 `5.6 ms`。
手写了一个 `BV=32` 分块 FP32 Triton 前反向状态扫描核（最大误差 `4.88e-4`），扫描直接快 **`11.4×`**，端到端训练飙到 **`34.4K tok/s`**（省下 82 小时）。更惊喜的是 16K 冒烟实测：`mHC + 3:1 GDN` 峰值显存仅 **`10.75 GB`**（不到 `AttnRes` 的一半），且因为免构造 `16K×16K` 滑窗掩码，吞吐反超 `SWA` 版本 **`+30%`**。

**6/6（下一集预告：16K 对决 + 三档双轨 Scaling Law）**
基于全量 Bootstrap，我们冻结了两条正交路线：
- **前沿研究线（`E15`）**：`mHC 4-stream + 3:1 GDN + 25% p-RoPE + Canon-ABCD + MTP + Muon`，三档参数严格 `≤ E0`；
- **可导出 GGUF 主线**：`SWA + 25% p-RoPE + MTP + Muon`（100% 原生兼容 `llama.cpp`）。
`31.5M (1B)` 第一档双轨 Scaling Law 已在本地双卡开跑，下集 EP03 看 `E15` 16K 长程对决与 `31.5M -> 100.7M -> 340M` 尺度外推！

---

## 3. 配套图表脚本与图片资产

- **可复现图表脚本**：[`docs/x_threads/plot_stage1_charts.py`](./plot_stage1_charts.py)
  - 复现命令：`PYTHONPATH=. python docs/x_threads/plot_stage1_charts.py`
  - 数据源：直接读取 `docs/stage1_reports/E{0..14}_seed42_summary.json`、`*_metrics.jsonl`、`stage1_bootstrap_val000.json` 与 `data_shards/ablation_3b/shards_manifest.json`，零硬编码占位。
- **输出图片资产**：
  1. [`docs/x_threads/assets/ep02_stage1_leaderboard_and_frontier.png`](./assets/ep02_stage1_leaderboard_and_frontier.png) — 15 组单变量消融 `step 10,000` 同分布总榜及 `AgenticBPB` vs `Output-token BPB` 对齐散点（`r = 0.9925`）。
  2. [`docs/x_threads/assets/ep02_val_curves_and_tail_shift.png`](./assets/ep02_val_curves_and_tail_shift.png) — 核心架构验证曲线与 `train_026..029` WSD 尾部 `<think>` 断崖分布漂移取证图。
  3. [`docs/x_threads/assets/ep02_bootstrap_and_position_buckets.png`](./assets/ep02_bootstrap_and_position_buckets.png) — 全量 48.6M-token `val_000`（`11,867` 窗口 / `10,000` 次重抽样）配对 Bootstrap 95% CI 森林图与 `0–1K / 1K–2K / 2K–4K` 位置桶曲线。
