"""Per-window val_000 BPB extractor and paired Bootstrap significance tester for Stage 1.

Implements the frozen Stage 1 significance gate from AGENTS.md §2 & docs/master_plan.md §1.3:
  - Evaluates every candidate checkpoint and baseline E0 on the exact same deterministic
    windows of frozen `val_000` (48.6M tokens / 1,000 unseen-repo trajectories).
  - Computes paired ratio-of-sums Bootstrap 95% CIs (10,000 resamples) across all four
    co-primary metrics:
      1. AgenticBPB (`bpb_tool_args`)
      2. AgenticBPB + 0.1 * Think (`agentic_bpb_plus_01think`)
      3. Output-token BPB (`bpb_output_tokens`)
      4. Position-bucket BPB (`0-1k`, `1k-2k`, `2k-4k`, plus `4k-8k`/`8k-16k` for 16K runs)

Never evaluates `heldout` unless `--allow-heldout` is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from data.schema import (
    ROLE_IGNORE,
    ROLE_NAMES,
    ROLE_THINK,
    ROLE_TOOL_ARGS,
    ROLE_TOOL_CALL_META,
)
from eval.eval_bpb import (
    DEFAULT_POSITION_BUCKETS,
    LN2,
    OUTPUT_TOKEN_ROLES,
    _build_model_from_args,
)
from model.model_ablation import AblationConfig, MiniSWEAblationModel
from model.model_mainline import MainlineConfig, MiniSWEMainlineModel
from tokenizer.train_tokenizer import compute_token_byte_lengths, load_compressed_shard


def _active_buckets_for_seq_len(
    seq_len: int,
    position_buckets: tuple[tuple[int, int, str], ...] = DEFAULT_POSITION_BUCKETS,
) -> tuple[tuple[int, int, str], ...]:
    return tuple(b for b in position_buckets if b[0] < seq_len)


@torch.no_grad()
def extract_window_bpb_on_arrays(
    model: nn.Module,
    tokens: np.ndarray,
    roles: np.ndarray,
    token_byte_lengths: np.ndarray,
    *,
    seq_len: int = 4096,
    batch_size: int = 4,
    max_tokens: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    ce_chunk_size: int = 4096,
    position_buckets: tuple[tuple[int, int, str], ...] = DEFAULT_POSITION_BUCKETS,
) -> dict[str, Any]:
    """Compute exact per-window NLL bits, UTF-8 bytes, and token counts on packed `(tokens, roles)`.

    Window slicing matches `eval.eval_bpb.evaluate_model_bpb_on_arrays` identically so summing
    across windows reproduces `BPBAccumulator.summarize()` bit-for-bit.
    """
    model.eval()
    dev = torch.device(device)
    byte_lengths = np.asarray(token_byte_lengths, dtype=np.int64)
    active_buckets = _active_buckets_for_seq_len(seq_len, position_buckets)
    n_roles = len(ROLE_NAMES)
    n_buckets = len(active_buckets)

    n = len(tokens)
    if max_tokens is not None:
        n = min(n, max_tokens)

    chunks_x: list[np.ndarray] = []
    chunks_y: list[np.ndarray] = []
    chunks_r: list[np.ndarray] = []

    window = seq_len + 1
    pos = 0
    while pos + 2 <= n:
        end = min(pos + window, n)
        seg_t = tokens[pos:end]
        seg_r = roles[pos:end]
        if len(seg_t) < 2:
            break
        chunks_x.append(seg_t[:-1])
        chunks_y.append(seg_t[1:])
        chunks_r.append(seg_r[1:])
        pos += seq_len

    num_windows = len(chunks_x)
    role_bits = np.zeros((num_windows, n_roles), dtype=np.float64)
    role_bytes = np.zeros((num_windows, n_roles), dtype=np.int64)
    role_tokens = np.zeros((num_windows, n_roles), dtype=np.int64)

    bucket_tool_bits = np.zeros((num_windows, n_buckets), dtype=np.float64)
    bucket_tool_bytes = np.zeros((num_windows, n_buckets), dtype=np.int64)
    bucket_tool_tokens = np.zeros((num_windows, n_buckets), dtype=np.int64)
    bucket_out_bits = np.zeros((num_windows, n_buckets), dtype=np.float64)
    bucket_out_bytes = np.zeros((num_windows, n_buckets), dtype=np.int64)
    bucket_out_tokens = np.zeros((num_windows, n_buckets), dtype=np.int64)
    bucket_all_bits = np.zeros((num_windows, n_buckets), dtype=np.float64)
    bucket_all_bytes = np.zeros((num_windows, n_buckets), dtype=np.int64)
    bucket_all_tokens = np.zeros((num_windows, n_buckets), dtype=np.int64)

    idx = 0
    while idx < num_windows:
        cur_len = len(chunks_x[idx])
        batch_end = idx + 1
        while (
            batch_end < num_windows
            and (batch_end - idx) < batch_size
            and len(chunks_x[batch_end]) == cur_len
        ):
            batch_end += 1

        B = batch_end - idx
        x_np = np.stack(chunks_x[idx:batch_end]).astype(np.int64)
        y_np = np.stack(chunks_y[idx:batch_end]).astype(np.int64)
        r_np = np.stack(chunks_r[idx:batch_end]).astype(np.int64)

        x_t = torch.from_numpy(x_np).to(dev)
        y_t = torch.from_numpy(y_np).to(dev)

        if dtype is not None and dev.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                out = model(x_t, return_logits=True)
        else:
            out = model(x_t, return_logits=True)

        logits = out["logits"]  # (B, T, V)
        V = logits.shape[-1]
        flat_logits = logits.reshape(-1, V)
        flat_targets = y_t.reshape(-1)
        flat_roles = r_np.reshape(-1)
        valid_np = (y_np.reshape(-1) >= 0) & (flat_roles != ROLE_IGNORE)

        bits_flat = np.zeros(B * cur_len, dtype=np.float64)
        if valid_np.any():
            valid_idx_np = np.flatnonzero(valid_np)
            valid_idx_t = torch.from_numpy(valid_idx_np).to(dev)
            n_valid = len(valid_idx_np)
            bits_parts: list[np.ndarray] = []
            step = max(256, int(ce_chunk_size))
            for start in range(0, n_valid, step):
                end_c = min(start + step, n_valid)
                c_idx = valid_idx_t[start:end_c]
                nll_nats = F.cross_entropy(
                    flat_logits[c_idx].float(),
                    flat_targets[c_idx],
                    reduction="none",
                )
                bits_parts.append((nll_nats / LN2).double().cpu().numpy())
            valid_bits = np.concatenate(bits_parts) if len(bits_parts) > 1 else bits_parts[0]
            bits_flat[valid_idx_np] = valid_bits

        bits_2d = bits_flat.reshape(B, cur_len)
        bytes_2d = byte_lengths[np.clip(y_np, 0, len(byte_lengths) - 1)]
        valid_2d = (y_np >= 0) & (r_np != ROLE_IGNORE)
        positions = np.arange(cur_len, dtype=np.int64)

        for bi in range(B):
            w_idx = idx + bi
            vm = valid_2d[bi]
            if not vm.any():
                continue
            w_bits = bits_2d[bi]
            w_bytes = bytes_2d[bi]
            w_roles = r_np[bi]

            for r in range(1, n_roles):
                rm = vm & (w_roles == r)
                if rm.any():
                    role_bits[w_idx, r] = float(w_bits[rm].sum())
                    role_bytes[w_idx, r] = int(w_bytes[rm].sum())
                    role_tokens[w_idx, r] = int(rm.sum())

            is_out = vm & np.isin(w_roles, OUTPUT_TOKEN_ROLES)
            is_tool = vm & (w_roles == ROLE_TOOL_ARGS)
            for b_i, (lo, hi, _lbl) in enumerate(active_buckets):
                bm = vm & (positions >= lo) & (positions < hi)
                if not bm.any():
                    continue
                bucket_all_bits[w_idx, b_i] = float(w_bits[bm].sum())
                bucket_all_bytes[w_idx, b_i] = int(w_bytes[bm].sum())
                bucket_all_tokens[w_idx, b_i] = int(bm.sum())

                om = bm & is_out
                if om.any():
                    bucket_out_bits[w_idx, b_i] = float(w_bits[om].sum())
                    bucket_out_bytes[w_idx, b_i] = int(w_bytes[om].sum())
                    bucket_out_tokens[w_idx, b_i] = int(om.sum())

                tm = bm & is_tool
                if tm.any():
                    bucket_tool_bits[w_idx, b_i] = float(w_bits[tm].sum())
                    bucket_tool_bytes[w_idx, b_i] = int(w_bytes[tm].sum())
                    bucket_tool_tokens[w_idx, b_i] = int(tm.sum())

        idx = batch_end

    arrays = {
        "role_bits": role_bits,
        "role_bytes": role_bytes,
        "role_tokens": role_tokens,
        "bucket_tool_bits": bucket_tool_bits,
        "bucket_tool_bytes": bucket_tool_bytes,
        "bucket_tool_tokens": bucket_tool_tokens,
        "bucket_out_bits": bucket_out_bits,
        "bucket_out_bytes": bucket_out_bytes,
        "bucket_out_tokens": bucket_out_tokens,
        "bucket_all_bits": bucket_all_bits,
        "bucket_all_bytes": bucket_all_bytes,
        "bucket_all_tokens": bucket_all_tokens,
        "bucket_labels": np.array([b[2] for b in active_buckets], dtype="<U16"),
    }
    return {
        "arrays": arrays,
        "summary": summarize_window_arrays(arrays, active_buckets),
        "num_windows": num_windows,
        "seq_len": seq_len,
    }


def summarize_window_arrays(
    arrays: dict[str, np.ndarray],
    active_buckets: Sequence[tuple[int, int, str]] | None = None,
) -> dict[str, Any]:
    """Aggregate per-window arrays into the exact schema of `BPBAccumulator.summarize()`."""

    def _safe_bpb(bits: float, n_bytes: int) -> float | None:
        return round(bits / n_bytes, 6) if n_bytes > 0 else None

    r_bits = arrays["role_bits"].sum(axis=0)
    r_bytes = arrays["role_bytes"].sum(axis=0)
    r_toks = arrays["role_tokens"].sum(axis=0)

    total_bits = float(r_bits[1:].sum())
    total_bytes = int(r_bytes[1:].sum())
    total_tokens = int(r_toks[1:].sum())

    tool_full_bits = float(r_bits[ROLE_TOOL_CALL_META] + r_bits[ROLE_TOOL_ARGS])
    tool_full_bytes = int(r_bytes[ROLE_TOOL_CALL_META] + r_bytes[ROLE_TOOL_ARGS])

    out_bits = float(sum(r_bits[r] for r in OUTPUT_TOKEN_ROLES))
    out_bytes = int(sum(r_bytes[r] for r in OUTPUT_TOKEN_ROLES))

    per_role: dict[str, dict[str, Any]] = {}
    for r in range(1, len(ROLE_NAMES)):
        name = ROLE_NAMES[r]
        per_role[name] = {
            "bpb": _safe_bpb(float(r_bits[r]), int(r_bytes[r])),
            "bits": round(float(r_bits[r]), 4),
            "utf8_bytes": int(r_bytes[r]),
            "tokens": int(r_toks[r]),
        }

    agentic_bpb = _safe_bpb(float(r_bits[ROLE_TOOL_ARGS]), int(r_bytes[ROLE_TOOL_ARGS]))
    bpb_think = per_role["think"]["bpb"]
    agentic_plus_think = (
        round(agentic_bpb + 0.1 * bpb_think, 6)
        if (agentic_bpb is not None and bpb_think is not None)
        else None
    )

    labels = [str(x) for x in arrays["bucket_labels"]]
    bt_bits = arrays["bucket_tool_bits"].sum(axis=0)
    bt_bytes = arrays["bucket_tool_bytes"].sum(axis=0)
    bt_toks = arrays["bucket_tool_tokens"].sum(axis=0)
    bo_bits = arrays["bucket_out_bits"].sum(axis=0)
    bo_bytes = arrays["bucket_out_bytes"].sum(axis=0)
    bo_toks = arrays["bucket_out_tokens"].sum(axis=0)
    ba_bits = arrays["bucket_all_bits"].sum(axis=0)
    ba_bytes = arrays["bucket_all_bytes"].sum(axis=0)
    ba_toks = arrays["bucket_all_tokens"].sum(axis=0)

    pos_summary: dict[str, dict[str, Any]] = {}
    for b_i, lbl in enumerate(labels):
        if int(ba_toks[b_i]) == 0:
            continue
        rng = [active_buckets[b_i][0], active_buckets[b_i][1]] if active_buckets is not None else None
        entry: dict[str, Any] = {
            "agentic_bpb": _safe_bpb(float(bt_bits[b_i]), int(bt_bytes[b_i])),
            "bpb_output_tokens": _safe_bpb(float(bo_bits[b_i]), int(bo_bytes[b_i])),
            "bpb_all": _safe_bpb(float(ba_bits[b_i]), int(ba_bytes[b_i])),
            "tool_args_tokens": int(bt_toks[b_i]),
            "output_tokens": int(bo_toks[b_i]),
            "all_tokens": int(ba_toks[b_i]),
        }
        if rng is not None:
            entry["range"] = rng
        pos_summary[lbl] = entry

    return {
        "agentic_bpb": agentic_bpb,
        "bpb_tool_args": agentic_bpb,
        "agentic_bpb_plus_01think": agentic_plus_think,
        "bpb_output_tokens": _safe_bpb(out_bits, out_bytes),
        "bpb_tool_call_meta": per_role["tool_call_meta"]["bpb"],
        "bpb_tool_full": _safe_bpb(tool_full_bits, tool_full_bytes),
        "bpb_think": bpb_think,
        "bpb_assistant_prose": per_role["assistant_prose"]["bpb"],
        "bpb_system_and_env": per_role["system_and_env"]["bpb"],
        "bpb_all": _safe_bpb(total_bits, total_bytes),
        "total_evaluated_tokens": total_tokens,
        "total_evaluated_utf8_bytes": total_bytes,
        "per_role": per_role,
        "position_buckets": pos_summary,
    }


def _load_shards_concat(
    shards_dir: Path,
    prefix: str,
    max_tokens: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    tok_files = sorted(shards_dir.glob(f"{prefix}_*.bin.zst"))
    tok_files = [p for p in tok_files if not p.name.endswith(".role.bin.zst")]
    if not tok_files:
        raise FileNotFoundError(f"No {prefix}_*.bin.zst shards found under {shards_dir}")

    all_toks: list[np.ndarray] = []
    all_roles: list[np.ndarray] = []
    loaded = 0
    for tp in tok_files:
        rp = tp.with_name(tp.name.replace(".bin.zst", ".role.bin.zst"))
        t_arr, r_arr = load_compressed_shard(tp, rp)
        if max_tokens is not None and loaded + len(t_arr) > max_tokens:
            keep = max_tokens - loaded
            t_arr = t_arr[:keep]
            r_arr = r_arr[:keep]
        all_toks.append(t_arr)
        all_roles.append(r_arr)
        loaded += len(t_arr)
        if max_tokens is not None and loaded >= max_tokens:
            break
    return np.concatenate(all_toks), np.concatenate(all_roles)


def load_model_for_eval(
    *,
    arch: str,
    experiment_id: str,
    config_path: str | Path,
    checkpoint_path: str | Path,
    device: torch.device | str,
) -> tuple[nn.Module, int | None]:
    """Load an ablation or mainline model checkpoint onto `device` for inference-only eval."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    step = int(ckpt["step"]) if isinstance(ckpt, dict) and "step" in ckpt else None
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt

    if arch == "mainline":
        cfg = MainlineConfig.from_yaml(config_path)
        model: nn.Module = MiniSWEMainlineModel(cfg)
    else:
        exp = experiment_id.strip().upper()
        if isinstance(ckpt, dict) and isinstance(ckpt.get("train_config"), dict) and isinstance(
            ckpt["train_config"].get("model_config"), dict
        ):
            mc = dict(ckpt["train_config"]["model_config"])
            if "engram_layers" in mc and isinstance(mc["engram_layers"], list):
                mc["engram_layers"] = tuple(int(x) for x in mc["engram_layers"])
            valid_fields = {f.name for f in AblationConfig.__dataclass_fields__.values()}
            mc = {k: v for k, v in mc.items() if k in valid_fields}
            cfg = AblationConfig(**mc)
        else:
            cfg = AblationConfig.for_experiment(exp, yaml_path=config_path)
        model = MiniSWEAblationModel(cfg)

    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()
    return model, step


def save_window_stats(
    out_dir: Path,
    experiment_id: str,
    result: dict[str, Any],
    *,
    checkpoint_path: str = "",
    checkpoint_step: int | None = None,
    prefix: str = "val",
    elapsed_sec: float = 0.0,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = experiment_id.strip().upper()
    npz_path = out_dir / f"{exp}_{prefix}_windows.npz"
    meta_path = out_dir / f"{exp}_{prefix}_meta.json"

    np.savez_compressed(npz_path, **result["arrays"])
    meta = {
        "experiment_id": exp,
        "prefix": prefix,
        "seq_len": result["seq_len"],
        "num_windows": result["num_windows"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "elapsed_sec": round(elapsed_sec, 2),
        "summary": result["summary"],
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return npz_path, meta_path


def _summarize_delta_samples(
    baseline_val: float,
    candidate_val: float,
    delta_samples: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    delta_point = candidate_val - baseline_val
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(delta_samples, [lo_q, hi_q])
    n_res = len(delta_samples)
    p_ge0 = (int(np.sum(delta_samples >= 0.0)) + 1) / (n_res + 1)
    p_le0 = (int(np.sum(delta_samples <= 0.0)) + 1) / (n_res + 1)
    p_two_sided = min(1.0, 2.0 * min(p_ge0, p_le0))
    return {
        "baseline": round(float(baseline_val), 6),
        "candidate": round(float(candidate_val), 6),
        "delta": round(float(delta_point), 6),
        "ci_low": round(float(ci_low), 6),
        "ci_high": round(float(ci_high), 6),
        "p_value_two_sided": round(float(p_two_sided), 6),
        "significant_win": bool(ci_high < 0.0),
        "significant_regression": bool(ci_low > 0.0),
    }


def paired_bootstrap_compare(
    baseline_arrays: dict[str, np.ndarray],
    candidate_arrays: dict[str, np.ndarray],
    *,
    num_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """Run exact paired ratio-of-sums Bootstrap comparing `candidate` vs `baseline` across windows.

    Both inputs must be extracted from the exact same `val_000` window partition (verified by
    exact per-window UTF-8 byte equality across all roles and position buckets).
    """
    for key in ("role_bytes", "bucket_tool_bytes", "bucket_out_bytes", "bucket_all_bytes"):
        if not np.array_equal(baseline_arrays[key], candidate_arrays[key]):
            raise ValueError(f"Window alignment mismatch on {key}: baseline and candidate were not evaluated on identical windows")

    W = int(baseline_arrays["role_bits"].shape[0])
    if W <= 0:
        raise ValueError("Cannot run paired bootstrap on 0 windows")

    bucket_labels = [str(x) for x in baseline_arrays["bucket_labels"]]
    n_buckets = len(bucket_labels)

    # Pre-extract per-window numerators (bits) & shared denominators (UTF-8 bytes).
    out_roles = list(OUTPUT_TOKEN_ROLES)

    base_tool_bits = baseline_arrays["role_bits"][:, ROLE_TOOL_ARGS]
    cand_tool_bits = candidate_arrays["role_bits"][:, ROLE_TOOL_ARGS]
    tool_bytes = baseline_arrays["role_bytes"][:, ROLE_TOOL_ARGS].astype(np.float64)

    base_think_bits = baseline_arrays["role_bits"][:, ROLE_THINK]
    cand_think_bits = candidate_arrays["role_bits"][:, ROLE_THINK]
    think_bytes = baseline_arrays["role_bytes"][:, ROLE_THINK].astype(np.float64)

    base_out_bits = baseline_arrays["role_bits"][:, out_roles].sum(axis=1)
    cand_out_bits = candidate_arrays["role_bits"][:, out_roles].sum(axis=1)
    out_bytes = baseline_arrays["role_bytes"][:, out_roles].sum(axis=1).astype(np.float64)

    base_all_bits = baseline_arrays["role_bits"][:, 1:].sum(axis=1)
    cand_all_bits = candidate_arrays["role_bits"][:, 1:].sum(axis=1)
    all_bytes = baseline_arrays["role_bytes"][:, 1:].sum(axis=1).astype(np.float64)

    diff_tool_bits = cand_tool_bits - base_tool_bits
    diff_think_bits = cand_think_bits - base_think_bits
    diff_out_bits = cand_out_bits - base_out_bits
    diff_all_bits = cand_all_bits - base_all_bits

    diff_bt_bits = candidate_arrays["bucket_tool_bits"] - baseline_arrays["bucket_tool_bits"]
    bt_bytes = baseline_arrays["bucket_tool_bytes"].astype(np.float64)
    diff_bo_bits = candidate_arrays["bucket_out_bits"] - baseline_arrays["bucket_out_bits"]
    bo_bytes = baseline_arrays["bucket_out_bytes"].astype(np.float64)

    # Point estimates on full window set.
    def _ratio(num: float, den: float) -> float:
        return float(num / den) if den > 0 else float("nan")

    pt_base_tool = _ratio(base_tool_bits.sum(), tool_bytes.sum())
    pt_cand_tool = _ratio(cand_tool_bits.sum(), tool_bytes.sum())
    pt_base_think = _ratio(base_think_bits.sum(), think_bytes.sum())
    pt_cand_think = _ratio(cand_think_bits.sum(), think_bytes.sum())
    pt_base_plus = pt_base_tool + 0.1 * pt_base_think
    pt_cand_plus = pt_cand_tool + 0.1 * pt_cand_think
    pt_base_out = _ratio(base_out_bits.sum(), out_bytes.sum())
    pt_cand_out = _ratio(cand_out_bits.sum(), out_bytes.sum())
    pt_base_all = _ratio(base_all_bits.sum(), all_bytes.sum())
    pt_cand_all = _ratio(cand_all_bits.sum(), all_bytes.sum())

    # Pack all columns into one (W, K) matrix so multinomial count matmul runs in BLAS DGEMM.
    cols = [
        diff_tool_bits,
        tool_bytes,
        diff_think_bits,
        think_bytes,
        diff_out_bits,
        out_bytes,
        diff_all_bits,
        all_bytes,
    ]
    for b_i in range(n_buckets):
        cols.extend([diff_bt_bits[:, b_i], bt_bytes[:, b_i], diff_bo_bits[:, b_i], bo_bytes[:, b_i]])
    mat = np.column_stack(cols).astype(np.float64)

    d_tool = np.empty(num_resamples, dtype=np.float64)
    d_think = np.empty(num_resamples, dtype=np.float64)
    d_plus = np.empty(num_resamples, dtype=np.float64)
    d_out = np.empty(num_resamples, dtype=np.float64)
    d_all = np.empty(num_resamples, dtype=np.float64)
    d_bt = np.empty((num_resamples, n_buckets), dtype=np.float64)
    d_bo = np.empty((num_resamples, n_buckets), dtype=np.float64)

    rng = np.random.default_rng(seed)
    pvals = np.full(W, 1.0 / W, dtype=np.float64)
    pos = 0
    while pos < num_resamples:
        bs = min(chunk_size, num_resamples - pos)
        counts = rng.multinomial(W, pvals, size=bs).astype(np.float64)  # (bs, W)
        res = counts @ mat  # (bs, K)

        dt = res[:, 0] / np.maximum(res[:, 1], 1.0)
        dth = res[:, 2] / np.maximum(res[:, 3], 1.0)
        do = res[:, 4] / np.maximum(res[:, 5], 1.0)
        da = res[:, 6] / np.maximum(res[:, 7], 1.0)

        sl = slice(pos, pos + bs)
        d_tool[sl] = dt
        d_think[sl] = dth
        d_plus[sl] = dt + 0.1 * dth
        d_out[sl] = do
        d_all[sl] = da

        for b_i in range(n_buckets):
            c0 = 8 + 4 * b_i
            d_bt[sl, b_i] = res[:, c0] / np.maximum(res[:, c0 + 1], 1.0)
            d_bo[sl, b_i] = res[:, c0 + 2] / np.maximum(res[:, c0 + 3], 1.0)

        pos += bs

    metrics_out: dict[str, Any] = {
        "agentic_bpb": _summarize_delta_samples(pt_base_tool, pt_cand_tool, d_tool, alpha=alpha),
        "agentic_bpb_plus_01think": _summarize_delta_samples(pt_base_plus, pt_cand_plus, d_plus, alpha=alpha),
        "bpb_output_tokens": _summarize_delta_samples(pt_base_out, pt_cand_out, d_out, alpha=alpha),
        "bpb_think": _summarize_delta_samples(pt_base_think, pt_cand_think, d_think, alpha=alpha),
        "bpb_all": _summarize_delta_samples(pt_base_all, pt_cand_all, d_all, alpha=alpha),
        "position_buckets": {},
    }

    any_bucket_regression = False
    for b_i, lbl in enumerate(bucket_labels):
        if bt_bytes[:, b_i].sum() <= 0 and bo_bytes[:, b_i].sum() <= 0:
            continue
        b_tool_base = _ratio(baseline_arrays["bucket_tool_bits"][:, b_i].sum(), bt_bytes[:, b_i].sum())
        b_tool_cand = _ratio(candidate_arrays["bucket_tool_bits"][:, b_i].sum(), bt_bytes[:, b_i].sum())
        b_out_base = _ratio(baseline_arrays["bucket_out_bits"][:, b_i].sum(), bo_bytes[:, b_i].sum())
        b_out_cand = _ratio(candidate_arrays["bucket_out_bits"][:, b_i].sum(), bo_bytes[:, b_i].sum())

        tool_res = _summarize_delta_samples(b_tool_base, b_tool_cand, d_bt[:, b_i], alpha=alpha)
        out_res = _summarize_delta_samples(b_out_base, b_out_cand, d_bo[:, b_i], alpha=alpha)
        if tool_res["significant_regression"] or out_res["significant_regression"]:
            any_bucket_regression = True
        metrics_out["position_buckets"][lbl] = {
            "agentic_bpb": tool_res,
            "bpb_output_tokens": out_res,
        }

    passes_gate = bool(
        metrics_out["agentic_bpb"]["significant_win"]
        and not metrics_out["agentic_bpb_plus_01think"]["significant_regression"]
        and not metrics_out["bpb_output_tokens"]["significant_regression"]
        and not any_bucket_regression
    )

    return {
        "num_windows": W,
        "num_resamples": num_resamples,
        "seed": seed,
        "alpha": alpha,
        "passes_stage1_gate": passes_gate,
        "metrics": metrics_out,
    }


def _resolve_checkpoint_for_exp(
    exp: str,
    *,
    runs_dir: Path,
    hf_repo: str = "",
    hf_prefix_template: str = "stage1/{exp}_seed42",
    cache_dir: Path | None = None,
) -> tuple[Path, bool]:
    """Return `(checkpoint_path, is_temp_download)` for `exp`."""
    ckpt_dir = runs_dir / f"{exp}_seed42" / "checkpoints"
    latest_json = ckpt_dir / "latest.json"
    if latest_json.exists():
        meta = json.loads(latest_json.read_text(encoding="utf-8"))
        cand = ckpt_dir / meta["latest_checkpoint"]
        if cand.exists():
            return cand, False
    local_ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    if local_ckpts:
        return local_ckpts[-1], False

    if not hf_repo:
        raise FileNotFoundError(f"No local checkpoint found for {exp} under {ckpt_dir} and --hf-repo not specified")

    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN")
    remote_dir = f"{hf_prefix_template.format(exp=exp).strip('/')}/checkpoints"
    dl_latest = hf_hub_download(
        repo_id=hf_repo,
        repo_type="model",
        filename=f"{remote_dir}/latest.json",
        token=token,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    meta = json.loads(Path(dl_latest).read_text(encoding="utf-8"))
    ckpt_name = meta["latest_checkpoint"]
    dl_ckpt = hf_hub_download(
        repo_id=hf_repo,
        repo_type="model",
        filename=f"{remote_dir}/{ckpt_name}",
        token=token,
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    return Path(dl_ckpt), True


def cmd_extract(args: argparse.Namespace) -> None:
    if args.prefix.strip().lower().startswith("heldout") and not args.allow_heldout:
        raise SystemExit(
            "Refusing to evaluate heldout split before method freeze (pass --allow-heldout only after freeze)."
        )

    shards_dir = Path(args.shards_dir)
    out_dir = Path(args.out_dir)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    byte_lengths = compute_token_byte_lengths(tokenizer)
    tokens, roles = _load_shards_concat(
        shards_dir,
        args.prefix,
        max_tokens=args.max_tokens if args.max_tokens > 0 else None,
    )
    print(
        f"[bootstrap-extract] Loaded {args.prefix}: {len(tokens):,} tokens "
        f"(seq_len={args.seq_len}, batch_size={args.batch_size})",
        flush=True,
    )

    device = torch.device(args.device)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    runs_dir = Path(args.runs_dir)
    hf_api = None
    if args.upload_hf and args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi

        hf_api = HfApi(token=os.environ["HF_TOKEN"])

    for raw_exp in args.experiments:
        exp = raw_exp.strip().upper()
        npz_path = out_dir / f"{exp}_{args.prefix}_windows.npz"
        if npz_path.exists() and not args.overwrite:
            print(f"[bootstrap-extract] Skipping {exp}: already exists at {npz_path}", flush=True)
            continue

        ckpt_path, is_dl = _resolve_checkpoint_for_exp(
            exp,
            runs_dir=runs_dir,
            hf_repo=args.hf_repo if args.hf_pull_checkpoints else "",
        )
        t0 = time.time()
        print(f"[bootstrap-extract] Evaluating {exp} from {ckpt_path}...", flush=True)
        model, ckpt_step = load_model_for_eval(
            arch=args.arch,
            experiment_id=exp,
            config_path=args.config,
            checkpoint_path=ckpt_path,
            device=device,
        )
        res = extract_window_bpb_on_arrays(
            model,
            tokens,
            roles,
            byte_lengths,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            max_tokens=None,
            device=device,
            dtype=dtype,
            ce_chunk_size=args.ce_chunk_size,
        )
        dt = time.time() - t0
        saved_npz, saved_meta = save_window_stats(
            out_dir,
            exp,
            res,
            checkpoint_path=str(ckpt_path),
            checkpoint_step=ckpt_step,
            prefix=args.prefix,
            elapsed_sec=dt,
        )
        s = res["summary"]
        print(
            f"[bootstrap-extract] DONE {exp} (step={ckpt_step}, {res['num_windows']} windows, {dt:.1f}s, "
            f"{len(tokens)/max(dt,1e-6):,.0f} tok/s): AgenticBPB={s['agentic_bpb']} "
            f"+0.1T={s['agentic_bpb_plus_01think']} OutBPB={s['bpb_output_tokens']}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if hf_api is not None:
            remote_prefix = args.hf_out_prefix.strip("/")
            for fp in (saved_npz, saved_meta):
                hf_api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"{remote_prefix}/{fp.name}",
                    repo_id=args.hf_repo,
                    repo_type="model",
                    commit_message=f"bootstrap: upload {fp.name}",
                )
            print(f"[bootstrap-extract] Uploaded {exp} stats to {args.hf_repo}/{remote_prefix}/", flush=True)

        if is_dl and args.delete_downloaded_ckpt and ckpt_path.exists():
            try:
                real_p = ckpt_path.resolve()
                ckpt_path.unlink(missing_ok=True)
                if real_p != ckpt_path and real_p.exists():
                    real_p.unlink(missing_ok=True)
            except OSError:
                pass


def cmd_compare(args: argparse.Namespace) -> None:
    stats_dir = Path(args.stats_dir)
    base_exp = args.baseline.strip().upper()
    base_npz_path = stats_dir / f"{base_exp}_{args.prefix}_windows.npz"
    if not base_npz_path.exists():
        raise FileNotFoundError(f"Missing baseline window stats: {base_npz_path}")

    base_arrays = dict(np.load(base_npz_path, allow_pickle=False))
    base_summary = summarize_window_arrays(base_arrays)

    if args.candidates:
        cand_exps = [c.strip().upper() for c in args.candidates if c.strip().upper() != base_exp]
    else:
        suffix = f"_{args.prefix}_windows.npz"
        cand_exps = sorted(
            p.name[: -len(suffix)]
            for p in stats_dir.glob(f"*{suffix}")
            if p.name[: -len(suffix)] != base_exp
        )

    comparisons: dict[str, Any] = {}
    for exp in cand_exps:
        cand_npz_path = stats_dir / f"{exp}_{args.prefix}_windows.npz"
        if not cand_npz_path.exists():
            raise FileNotFoundError(f"Missing candidate window stats: {cand_npz_path}")
        cand_arrays = dict(np.load(cand_npz_path, allow_pickle=False))
        comparisons[exp] = paired_bootstrap_compare(
            base_arrays,
            cand_arrays,
            num_resamples=args.resamples,
            seed=args.seed,
            alpha=args.alpha,
        )

    ranked = sorted(
        comparisons.items(),
        key=lambda kv: kv[1]["metrics"]["agentic_bpb"]["delta"],
    )
    report = {
        "baseline": base_exp,
        "prefix": args.prefix,
        "num_windows": int(base_arrays["role_bits"].shape[0]),
        "num_resamples": args.resamples,
        "seed": args.seed,
        "alpha": args.alpha,
        "baseline_summary": base_summary,
        "ranking_by_agentic_bpb_delta": [k for k, _ in ranked],
        "comparisons": dict(ranked),
    }

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"| Exp | AgenticBPB | Δ vs {base_exp} (95% CI) | Δ +0.1T | Δ OutBPB | Gate |"
    )
    print("|---|---|---|---|---|---|")
    for exp, res in ranked:
        m = res["metrics"]
        ab = m["agentic_bpb"]
        pt = m["agentic_bpb_plus_01think"]
        ob = m["bpb_output_tokens"]
        gate = "PASS" if res["passes_stage1_gate"] else "FAIL"
        print(
            f"| {exp} | {ab['candidate']:.5f} | {ab['delta']:+.5f} [{ab['ci_low']:+.5f}, {ab['ci_high']:+.5f}] "
            f"| {pt['delta']:+.5f} | {ob['delta']:+.5f} | {gate} |"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 per-window val_000 extraction & paired Bootstrap significance testing")
    sub = p.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("extract", help="Extract per-window val_000 BPB stats (.npz + .json) for checkpoints")
    pe.add_argument("--experiments", nargs="+", required=True)
    pe.add_argument("--arch", choices=("ablation", "mainline"), default="ablation")
    pe.add_argument("--config", type=str, default="configs/ablation_100m.yaml")
    pe.add_argument("--runs-dir", type=str, default="runs")
    pe.add_argument("--shards-dir", type=str, default="data_shards/ablation_3b")
    pe.add_argument("--tokenizer", type=str, default="data_shards/tokenizer_32k/tokenizer.json")
    pe.add_argument("--prefix", type=str, default="val")
    pe.add_argument("--allow-heldout", action="store_true")
    pe.add_argument("--seq-len", type=int, default=4096)
    pe.add_argument("--batch-size", type=int, default=4)
    pe.add_argument("--max-tokens", type=int, default=0, help="0 = full val_000 (48.6M tokens)")
    pe.add_argument("--ce-chunk-size", type=int, default=4096)
    pe.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    pe.add_argument("--out-dir", type=str, default="runs/bootstrap_val000")
    pe.add_argument("--overwrite", action="store_true")
    pe.add_argument("--hf-repo", type=str, default="DEAlden/miniswe-dev")
    pe.add_argument("--hf-pull-checkpoints", action="store_true")
    pe.add_argument("--delete-downloaded-ckpt", action="store_true")
    pe.add_argument("--upload-hf", action="store_true")
    pe.add_argument("--hf-out-prefix", type=str, default="stage1/bootstrap_val000")

    pc = sub.add_parser("compare", help="Run paired Bootstrap comparison across extracted .npz files")
    pc.add_argument("--stats-dir", type=str, default="runs/bootstrap_val000")
    pc.add_argument("--baseline", type=str, default="E0")
    pc.add_argument("--candidates", nargs="*", default=None)
    pc.add_argument("--prefix", type=str, default="val")
    pc.add_argument("--resamples", type=int, default=10000)
    pc.add_argument("--seed", type=int, default=42)
    pc.add_argument("--alpha", type=float, default=0.05)
    pc.add_argument("--output-json", type=str, default="docs/stage1_reports/stage1_bootstrap_val000.json")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    if args.command == "extract":
        cmd_extract(args)
    else:
        cmd_compare(args)
