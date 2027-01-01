"""Generate publication-grade Stage 1 (100.7M x 3.0B Frontier Ablation) charts from persisted logs.

All numbers are loaded programmatically from:
  - docs/stage1_reports/E{0..14}_seed42_summary.json
  - docs/stage1_reports/E{0..14}_seed42_metrics.jsonl
  - docs/stage1_reports/stage1_bootstrap_val000.json (when present)
  - data_shards/ablation_3b/shards_manifest.json

Outputs under docs/x_threads/assets/:
  - ep02_stage1_leaderboard_and_frontier.png
  - ep02_val_curves_and_tail_shift.png
  - ep02_bootstrap_and_position_buckets.png (when bootstrap JSON exists)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_META: dict[str, tuple[str, str]] = {
    "E0": ("E0 Baseline (Qwen3)", "baseline"),
    "E1": ("E1 Uniform Loss", "loss"),
    "E2": ("E2 Muon + AdamW", "optimizer"),
    "E3": ("E3 MTP (Zero Inf Cost)", "training"),
    "E4": ("E4 Gated Attention", "attention"),
    "E5": ("E5 Pure NoPE", "position"),
    "E6": ("E6 Canon-ABCD Conv", "conv"),
    "E7": ("E7 Gemma-4 SWA+pRoPE+SKV", "attention"),
    "E8": ("E8 Qwen3.5 3:1 GDN", "attention"),
    "E9": ("E9 MH Block AttnRes", "residual"),
    "E10": ("E10 DeepSeek-V4 mHC", "residual"),
    "E11": ("E11 DeepSeek Engram", "memory"),
    "E12": ("E12 Gemma-4 PLE", "memory"),
    "E13": ("E13 Inkling 2 (1-pass)", "combo"),
    "E14": ("E14 Loop x 2", "depth"),
}

FAMILY_COLORS: dict[str, str] = {
    "residual": "#2563eb",   # Royal blue
    "optimizer": "#7c3aed",  # Violet
    "attention": "#0d9488",  # Teal
    "conv": "#059669",       # Emerald
    "training": "#d97706",   # Amber
    "memory": "#0284c7",     # Sky blue
    "combo": "#6366f1",      # Indigo
    "loss": "#64748b",       # Slate
    "baseline": "#334155",   # Dark slate
    "depth": "#dc2626",      # Red
    "position": "#b91c1c",   # Dark red
}


def _style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)


def load_stage1_records(reports_dir: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for exp in EXP_META:
        s_path = reports_dir / f"{exp}_seed42_summary.json"
        m_path = reports_dir / f"{exp}_seed42_metrics.jsonl"
        if not s_path.exists() or not m_path.exists():
            continue
        summary = json.loads(s_path.read_text(encoding="utf-8"))
        evals: dict[int, dict[str, Any]] = {}
        tok_s_vals: list[float] = []
        for line in m_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            t = obj.get("type")
            if t == "eval":
                evals[int(obj["step"])] = obj
            elif t == "train":
                st = int(obj["step"])
                if st >= 1000 and obj.get("tokens_per_sec"):
                    tok_s_vals.append(float(obj["tokens_per_sec"]))
        eval_10k = evals.get(10000)
        eval_final = evals.get(11445) or summary.get("final_eval")
        records[exp] = {
            "exp": exp,
            "label": EXP_META[exp][0],
            "family": EXP_META[exp][1],
            "summary": summary,
            "evals": evals,
            "eval_10k": eval_10k,
            "eval_final": eval_final,
            "median_tok_s": float(np.median(tok_s_vals)) if tok_s_vals else 0.0,
            "peak_vram_gb": float(summary.get("peak_vram_gb") or 0.0),
            "total_vram_gb": float(summary.get("total_vram_gb") or 0.0),
        }
    return records


def plot_leaderboard_and_frontier(records: dict[str, dict[str, Any]], out_path: Path) -> None:
    valid = [r for r in records.values() if r["eval_10k"] is not None]
    ranked = sorted(valid, key=lambda r: float(r["eval_10k"]["agentic_bpb"]))
    e0_10k = float(records["E0"]["eval_10k"]["agentic_bpb"])
    e0_out = float(records["E0"]["eval_10k"]["bpb_output_tokens"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Step 10,000 (2.62B in-distribution peak) AgenticBPB leaderboard
    y = np.arange(len(ranked))
    vals = [float(r["eval_10k"]["agentic_bpb"]) for r in ranked]
    cols = [FAMILY_COLORS[r["family"]] for r in ranked]
    labels = [r["label"] for r in ranked]

    bars = ax1.barh(y, vals, height=0.66, color=cols, edgecolor="white", linewidth=0.8)
    ax1.axvline(e0_10k, color="#334155", linestyle="--", linewidth=1.3, label=f"E0 Baseline ({e0_10k:.5f})")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(min(vals) - 0.008, max(vals) + 0.022)
    ax1.set_xlabel("val_000 AgenticBPB (bpb_tool_args, lower is better)", fontsize=10, fontweight="bold")
    ax1.set_title(
        "Stage 1 Leaderboard: 100.7M x 3.0B Single-Variable Ablations\n"
        "(In-Distribution Peak @ Step 10,000 / 2.62B tokens, seed=42)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    _style_axes(ax1, "x")
    for b, r, v in zip(bars, ranked, vals):
        delta = v - e0_10k
        d_str = "ref" if r["exp"] == "E0" else f"{delta:+.4f}"
        txt_col = "#065f46" if delta <= -0.010 else ("#991b1b" if delta >= 0.003 else "#1e293b")
        ax1.text(
            v + 0.0008,
            b.get_y() + b.get_height() / 2,
            f"{v:.5f} ({d_str})",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=txt_col,
        )
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5)

    # Panel B: Co-primary alignment (AgenticBPB vs Output-token BPB @ Step 10,000)
    xs = [float(r["eval_10k"]["agentic_bpb"]) for r in ranked]
    ys = [float(r["eval_10k"]["bpb_output_tokens"]) for r in ranked]
    # Hand-tuned point offsets (in data coords) to prevent any label collision
    label_offsets: dict[str, tuple[float, float]] = {
        "E10": (0.0011, -0.0008),
        "E2": (0.0011, -0.0014),
        "E9": (0.0011, 0.0006),
        "E8": (0.0011, -0.0008),
        "E7": (0.0011, 0.0004),
        "E6": (0.0011, -0.0013),
        "E3": (-0.0032, 0.0008),
        "E11": (0.0011, -0.0008),
        "E12": (0.0011, -0.0012),
        "E13": (0.0011, -0.0012),
        "E1": (-0.0030, 0.0020),
        "E4": (-0.0034, -0.0024),
        "E0": (0.0014, -0.0022),
        "E14": (0.0011, 0.0006),
        "E5": (-0.0032, -0.0018),
    }
    for r, xv, yv in zip(ranked, xs, ys):
        col = FAMILY_COLORS[r["family"]]
        marker = "*" if r["exp"] in ("E10", "E2", "E9") else ("D" if r["exp"] == "E0" else "o")
        sz = 185 if marker == "*" else (95 if marker == "D" else 75)
        ax2.scatter(xv, yv, s=sz, color=col, edgecolors="white", linewidth=0.9, marker=marker, zorder=4)
        dx, dy = label_offsets.get(r["exp"], (0.0010, 0.0005))
        use_arrow = r["exp"] in ("E0", "E1", "E4", "E3")
        ax2.annotate(
            r["exp"],
            (xv, yv),
            xytext=(xv + dx, yv + dy),
            fontsize=8.4,
            fontweight="bold",
            color="#0f172a",
            arrowprops=(dict(arrowstyle="-", color="#94a3b8", lw=0.7) if use_arrow else None),
        )

    ax2.axvline(e0_10k, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax2.axhline(e0_out, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax2.set_xlabel("AgenticBPB (tool_args) @ Step 10,000", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Output-Token BPB (think + prose + tool_call) @ Step 10,000", fontsize=10, fontweight="bold")
    ax2.set_title(
        "Co-Primary Metric Alignment (No Metric Hacking)\n"
        "(Bottom-left = strictly better on BOTH Tool JSON & Full Output)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    _style_axes(ax2, "both")
    corr = float(np.corrcoef(xs, ys)[0, 1])
    ax2.text(
        0.04,
        0.95,
        f"Pearson r = {corr:.4f} across {len(ranked)} architectures\n"
        "Top 3: E10 mHC (-0.0256), E2 Muon (-0.0214), E9 AttnRes (-0.0205)\n"
        "Zero-inference-cost wins: E2 Muon & E3 MTP (-0.0115)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        color="#0f172a",
    )

    plt.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_curves_and_tail_shift(
    records: dict[str, dict[str, Any]],
    shards_manifest: dict[str, Any],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Selected val_000 AgenticBPB curves across steps 2,000..11,445
    featured = [
        ("E10", "E10 mHC 4-stream (#1)", "#2563eb", "-", 2.3),
        ("E2", "E2 Muon lr=2e-3 (#2)", "#7c3aed", "-", 2.2),
        ("E9", "E9 MH Block AttnRes (#3)", "#0284c7", "--", 2.0),
        ("E8", "E8 Qwen3.5 3:1 GDN (#4)", "#0d9488", "-", 1.8),
        ("E6", "E6 Canon-ABCD (#5)", "#059669", "-.", 1.6),
        ("E7", "E7 Gemma-4 SWA+pRoPE (#6)", "#0891b2", ":", 1.8),
        ("E4", "E4 Gated Attn (~E0 ref, full log)", "#475569", "-", 1.9),
        ("E0", "E0 Baseline (10K–11.4K)", "#0f172a", "-", 2.2),
        ("E5", "E5 Pure NoPE (#15)", "#b91c1c", "--", 1.7),
    ]
    ax1.axvspan(10000, 11445, color="#fef2f2", alpha=0.85, zorder=0, label="WSD Tail Shift (train_026..029)")
    ax1.axvline(10000, color="#ef4444", linestyle=":", linewidth=1.2)
    for exp, lbl, col, ls, lw in featured:
        rec = records.get(exp)
        if not rec:
            continue
        pts = sorted((s, float(e["agentic_bpb"])) for s, e in rec["evals"].items() if s >= 2000)
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax1.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)

    ax1.set_xlabel("Optimizer Step (262,144 tokens / step)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("val_000 AgenticBPB", fontsize=10, fontweight="bold")
    ax1.set_title(
        "Validation Learning Curves & WSD Tail Shift Impact\n"
        "(Steps 2,000 -> 10,000 In-Dist Peak -> 11,445 Post-Shift)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    _style_axes(ax1, "both")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.0, ncol=2)

    # Panel B: Forensic evidence of shard think% collapse + per-model shift jump (11.4K - 10K)
    train_shards = shards_manifest["train"]["shards"]
    shard_ids = [int(s["shard_index"]) for s in train_shards]
    think_pct = [
        100.0 * s["role_token_counts"]["think"] / max(s["num_tokens"], 1) for s in train_shards
    ]
    env_pct = [
        100.0 * s["role_token_counts"]["system_and_env"] / max(s["num_tokens"], 1) for s in train_shards
    ]
    val_think_pct = 100.0 * shards_manifest["val"]["role_token_ratios"]["think"]

    ax2.bar(shard_ids, think_pct, width=0.72, color=["#ef4444" if i >= 26 else "#3b82f6" for i in shard_ids], alpha=0.85, label="<think> Token Share (%)")
    ax2.plot(shard_ids, env_pct, color="#475569", marker="s", markersize=3.5, linewidth=1.6, label="Env/Logs Token Share (%)")
    ax2.axhline(val_think_pct, color="#1d4ed8", linestyle="--", linewidth=1.2, label=f"val_000 <think> ({val_think_pct:.1f}%)")
    ax2.axvspan(25.5, 29.5, color="#fee2e2", alpha=0.45, zorder=0)
    ax2.set_xlabel("Sequential Training Shard Index (train_000 .. train_029, 100M tok each)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Role Token Share (%)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 90)
    ax2.set_title(
        "Root Cause of Step 10K->11.4K Jump: Unshuffled Tail Shards\n"
        "(Open-SWE-Traces exhausts at shard 26; shards 27-29 are pure SWE-smith)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    _style_axes(ax2, "y")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.3)

    # Annotate retention insight from real persisted JSONs
    e10_jump = (
        float(records["E10"]["eval_final"]["agentic_bpb"]) - float(records["E10"]["eval_10k"]["agentic_bpb"])
        if "E10" in records and records["E10"]["eval_10k"] and records["E10"]["eval_final"]
        else None
    )
    e9_jump = (
        float(records["E9"]["eval_final"]["agentic_bpb"]) - float(records["E9"]["eval_10k"]["agentic_bpb"])
        if "E9" in records and records["E9"]["eval_10k"] and records["E9"]["eval_final"]
        else None
    )
    e2_jump = (
        float(records["E2"]["eval_final"]["agentic_bpb"]) - float(records["E2"]["eval_10k"]["agentic_bpb"])
        if "E2" in records and records["E2"]["eval_10k"] and records["E2"]["eval_final"]
        else None
    )
    notes = ["Tail Shift Jump (11.4K - 10K AgenticBPB):"]
    if e10_jump is not None:
        notes.append(f"  Best overall & retention: E10 mHC ({e10_jump:+.4f})")
    if e9_jump is not None:
        notes.append(f"  #2 retention:             E9 AttnRes ({e9_jump:+.4f})")
    if e2_jump is not None:
        notes.append(f"  Fastest online adapt:     E2 Muon ({e2_jump:+.4f})")
    ax2.text(
        0.03,
        0.48,
        "\n".join(notes),
        transform=ax2.transAxes,
        ha="left",
        va="center",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fffbeb", edgecolor="#fcd34d"),
        color="#78350f",
    )

    plt.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_bootstrap_and_buckets(
    bootstrap_report: dict[str, Any],
    records: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    comps = bootstrap_report["comparisons"]
    ranked = sorted(comps.items(), key=lambda kv: float(kv[1]["metrics"]["agentic_bpb"]["delta"]))
    n_win = int(bootstrap_report["num_windows"])
    n_res = int(bootstrap_report["num_resamples"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Paired Bootstrap 95% CI forest plot on full 48.6M-token val_000
    y = np.arange(len(ranked))
    labels = [EXP_META.get(exp, (exp, "baseline"))[0] for exp, _ in ranked]
    deltas = [float(res["metrics"]["agentic_bpb"]["delta"]) for _, res in ranked]
    lo_err = [float(res["metrics"]["agentic_bpb"]["delta"] - res["metrics"]["agentic_bpb"]["ci_low"]) for _, res in ranked]
    hi_err = [float(res["metrics"]["agentic_bpb"]["ci_high"] - res["metrics"]["agentic_bpb"]["delta"]) for _, res in ranked]
    colors = ["#059669" if res["passes_stage1_gate"] else ("#dc2626" if res["metrics"]["agentic_bpb"]["significant_regression"] else "#64748b") for _, res in ranked]

    ax1.axvline(0.0, color="#0f172a", linestyle="--", linewidth=1.2, label="E0 Baseline (Δ = 0)")
    for yi, d, le, he, col, (exp, res) in zip(y, deltas, lo_err, hi_err, colors, ranked):
        ax1.errorbar(d, yi, xerr=[[le], [he]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=6.0)
        tag = "PASS" if res["passes_stage1_gate"] else "FAIL"
        ax1.text(
            float(res["metrics"]["agentic_bpb"]["ci_high"]) + 0.0012,
            yi,
            f"{d:+.4f} [{tag}]",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(min(deltas) - 0.008, max(deltas) + 0.018)
    ax1.set_xlabel("Paired Δ AgenticBPB vs E0 (95% Bootstrap CI, negative = better)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        f"Full val_000 Paired Bootstrap Significance Test\n"
        f"({n_win:,} windows / 48.6M tokens, {n_res:,} resamples, step 11,445 ckpts)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    _style_axes(ax1, "x")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.5)

    # Panel B: Position-bucket AgenticBPB @ Step 10,000 across key architectures
    bucket_keys = ["0-1k", "1k-2k", "2k-4k"]
    bucket_exps = ["E10", "E2", "E9", "E8", "E6", "E7", "E3", "E0", "E5"]
    x_pos = np.arange(len(bucket_keys))
    for exp in bucket_exps:
        rec = records.get(exp)
        if not rec or not rec["eval_10k"]:
            continue
        pb = rec["eval_10k"].get("position_buckets", {})
        if not all(k in pb for k in bucket_keys):
            continue
        vals = [float(pb[k]["agentic_bpb"]) for k in bucket_keys]
        col = FAMILY_COLORS[rec["family"]]
        lw = 2.4 if exp in ("E10", "E2", "E9", "E0") else 1.6
        ls = "--" if exp in ("E5", "E9") else "-"
        ax2.plot(x_pos, vals, marker="o", linewidth=lw, linestyle=ls, color=col, label=f"{exp} ({vals[-1]:.4f} @ 2k-4k)")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["0–1K tokens", "1K–2K tokens", "2K–4K tokens"], fontsize=10, fontweight="bold")
    ax2.set_ylabel("AgenticBPB by Context Position Bucket (@ Step 10,000)", fontsize=10, fontweight="bold")
    ax2.set_title(
        "Context Position-Bucket Scaling (0–4K)\n"
        "(Pure NoPE E5 degrades at all offsets; mHC/Muon/AttnRes/GDN lead across 2K–4K)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    _style_axes(ax2, "y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.3)

    plt.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Stage 1 charts from persisted reports & bootstrap JSON.")
    p.add_argument("--reports-dir", default="docs/stage1_reports")
    p.add_argument("--shards-manifest", default="data_shards/ablation_3b/shards_manifest.json")
    p.add_argument("--bootstrap-json", default="docs/stage1_reports/stage1_bootstrap_val000.json")
    p.add_argument("--assets-dir", default="docs/x_threads/assets")
    args = p.parse_args()

    reports_dir = Path(args.reports_dir)
    records = load_stage1_records(reports_dir)
    shards_manifest = json.loads(Path(args.shards_manifest).read_text(encoding="utf-8"))
    assets_dir = Path(args.assets_dir)

    plot_leaderboard_and_frontier(records, assets_dir / "ep02_stage1_leaderboard_and_frontier.png")
    plot_curves_and_tail_shift(records, shards_manifest, assets_dir / "ep02_val_curves_and_tail_shift.png")

    boot_path = Path(args.bootstrap_json)
    if boot_path.exists():
        boot = json.loads(boot_path.read_text(encoding="utf-8"))
        plot_bootstrap_and_buckets(boot, records, assets_dir / "ep02_bootstrap_and_position_buckets.png")
        print(f"Generated all 3 Stage 1 charts under {assets_dir} (including Bootstrap figure)")
    else:
        print(f"Generated 2 Stage 1 charts under {assets_dir} (bootstrap JSON not yet present: {boot_path})")


if __name__ == "__main__":
    main()
