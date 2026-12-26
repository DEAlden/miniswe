"""Vocabulary-agnostic AgenticBPB (bpb_tool_args) and Tool-Call JSON validity evaluator.

Implements the frozen Stage 0–5 offline metrics defined in docs/master_plan.md & AGENTS.md:
  AgenticBPB = sum_{t in T_tool_args} (-log2 P(x_t | x_{<t}))
               / sum_{t in T_tool_args} bytes_UTF8(x_t)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from data.schema import (
    ROLE_ASSISTANT_PROSE,
    ROLE_IGNORE,
    ROLE_NAMES,
    ROLE_SYSTEM_AND_ENV,
    ROLE_THINK,
    ROLE_TOOL_ARGS,
    ROLE_TOOL_CALL_META,
    extract_tool_call_blocks,
)
from model.model_ablation import AblationConfig, MiniSWEAblationModel
from model.model_mainline import MainlineConfig, MiniSWEMainlineModel
from tokenizer.train_tokenizer import compute_token_byte_lengths, load_compressed_shard

LN2 = math.log(2.0)

# Unified 4-tool parameter schema used from Stage 3 (SFT) onward.
FOUR_TOOL_SCHEMAS: dict[str, dict[str, tuple[type, ...]]] = {
    "list_files": {"path": (str,), "max_depth": (int,)},
    "read_file": {"path": (str,), "start_line": (int,), "end_line": (int,)},
    "edit_file": {"path": (str,), "old_str": (str,), "new_str": (str,)},
    "run_command": {"cmd": (str,), "timeout_sec": (int, float)},
}

FOUR_TOOL_REQUIRED: dict[str, tuple[str, ...]] = {
    "list_files": ("path",),
    "read_file": ("path", "start_line", "end_line"),
    "edit_file": ("path", "old_str", "new_str"),
    "run_command": ("cmd",),
}


DEFAULT_POSITION_BUCKETS: tuple[tuple[int, int, str], ...] = (
    (0, 1024, "0-1k"),
    (1024, 2048, "1k-2k"),
    (2048, 4096, "2k-4k"),
    (4096, 8192, "4k-8k"),
    (8192, 16384, "8k-16k"),
    (16384, 32768, "16k-32k"),
)

OUTPUT_TOKEN_ROLES: tuple[int, ...] = (
    ROLE_THINK,
    ROLE_ASSISTANT_PROSE,
    ROLE_TOOL_CALL_META,
    ROLE_TOOL_ARGS,
)


class BPBAccumulator:
    """Streaming accumulator for exact bits-per-UTF-8-byte across role and position buckets."""

    def __init__(
        self,
        token_byte_lengths: np.ndarray | torch.Tensor,
        *,
        position_buckets: tuple[tuple[int, int, str], ...] = DEFAULT_POSITION_BUCKETS,
        ce_chunk_size: int = 4096,
    ) -> None:
        if isinstance(token_byte_lengths, np.ndarray):
            self.byte_lengths = torch.from_numpy(token_byte_lengths.astype(np.int64))
        else:
            self.byte_lengths = token_byte_lengths.to(dtype=torch.int64).cpu()

        self.n_roles = len(ROLE_NAMES)
        self.bits_by_role = np.zeros(self.n_roles, dtype=np.float64)
        self.bytes_by_role = np.zeros(self.n_roles, dtype=np.int64)
        self.tokens_by_role = np.zeros(self.n_roles, dtype=np.int64)

        self.position_buckets = tuple(position_buckets)
        n_b = len(self.position_buckets)
        self.bucket_all_bits = np.zeros(n_b, dtype=np.float64)
        self.bucket_all_bytes = np.zeros(n_b, dtype=np.int64)
        self.bucket_all_tokens = np.zeros(n_b, dtype=np.int64)
        self.bucket_out_bits = np.zeros(n_b, dtype=np.float64)
        self.bucket_out_bytes = np.zeros(n_b, dtype=np.int64)
        self.bucket_out_tokens = np.zeros(n_b, dtype=np.int64)
        self.bucket_tool_bits = np.zeros(n_b, dtype=np.float64)
        self.bucket_tool_bytes = np.zeros(n_b, dtype=np.int64)
        self.bucket_tool_tokens = np.zeros(n_b, dtype=np.int64)
        self.ce_chunk_size = max(256, int(ce_chunk_size))

    @torch.no_grad()
    def update_from_logits(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        target_roles: torch.Tensor,
    ) -> None:
        """Accumulate NLL bits and UTF-8 bytes from aligned `(logits, targets, target_roles)`.

        Args:
            logits: `(B, T, V)` float/bf16 logits predicting `targets`.
            targets: `(B, T)` integer token IDs (`-100` for ignored positions).
            target_roles: `(B, T)` uint8 role IDs aligned with `targets`.
        """
        if logits.ndim == 3:
            B, T, V = logits.shape
            positions_full = np.broadcast_to(np.arange(T, dtype=np.int64)[None, :], (B, T)).reshape(-1)
        else:
            V = logits.shape[-1]
            positions_full = np.arange(targets.numel(), dtype=np.int64)

        flat_logits = logits.reshape(-1, V)
        flat_targets = targets.reshape(-1).long()
        flat_roles = target_roles.reshape(-1).long()

        valid = (flat_targets >= 0) & (flat_roles != ROLE_IGNORE)
        if not valid.any():
            return

        valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        valid_targets = flat_targets[valid_idx]
        valid_roles = flat_roles[valid_idx].cpu().numpy()
        valid_positions = positions_full[valid_idx.cpu().numpy()]

        # Compute exact fp32 cross-entropy in token chunks to keep 16K/32K eval peak VRAM tiny.
        n_valid = int(valid_idx.numel())
        bits_chunks: list[np.ndarray] = []
        for start in range(0, n_valid, self.ce_chunk_size):
            end = min(start + self.ce_chunk_size, n_valid)
            idx_c = valid_idx[start:end]
            nll_nats = F.cross_entropy(
                flat_logits[idx_c].float(),
                flat_targets[idx_c],
                reduction="none",
            )
            bits_chunks.append((nll_nats / LN2).double().cpu().numpy())
        bits = np.concatenate(bits_chunks) if len(bits_chunks) > 1 else bits_chunks[0]
        tok_bytes = self.byte_lengths[valid_targets.cpu()].numpy()

        for r in range(1, self.n_roles):
            mask = valid_roles == r
            if mask.any():
                self.bits_by_role[r] += float(bits[mask].sum())
                self.bytes_by_role[r] += int(tok_bytes[mask].sum())
                self.tokens_by_role[r] += int(mask.sum())

        is_output = np.isin(valid_roles, OUTPUT_TOKEN_ROLES)
        is_tool = valid_roles == ROLE_TOOL_ARGS
        for b_idx, (lo, hi, _label) in enumerate(self.position_buckets):
            in_bucket = (valid_positions >= lo) & (valid_positions < hi)
            if not in_bucket.any():
                continue
            self.bucket_all_bits[b_idx] += float(bits[in_bucket].sum())
            self.bucket_all_bytes[b_idx] += int(tok_bytes[in_bucket].sum())
            self.bucket_all_tokens[b_idx] += int(in_bucket.sum())

            out_m = in_bucket & is_output
            if out_m.any():
                self.bucket_out_bits[b_idx] += float(bits[out_m].sum())
                self.bucket_out_bytes[b_idx] += int(tok_bytes[out_m].sum())
                self.bucket_out_tokens[b_idx] += int(out_m.sum())

            tool_m = in_bucket & is_tool
            if tool_m.any():
                self.bucket_tool_bits[b_idx] += float(bits[tool_m].sum())
                self.bucket_tool_bytes[b_idx] += int(tok_bytes[tool_m].sum())
                self.bucket_tool_tokens[b_idx] += int(tool_m.sum())

    def summarize(self) -> dict[str, Any]:
        def _safe_bpb(bits: float, n_bytes: int) -> float | None:
            return round(bits / n_bytes, 6) if n_bytes > 0 else None

        total_bits = float(self.bits_by_role[1:].sum())
        total_bytes = int(self.bytes_by_role[1:].sum())
        total_tokens = int(self.tokens_by_role[1:].sum())

        tool_full_bits = float(self.bits_by_role[ROLE_TOOL_CALL_META] + self.bits_by_role[ROLE_TOOL_ARGS])
        tool_full_bytes = int(self.bytes_by_role[ROLE_TOOL_CALL_META] + self.bytes_by_role[ROLE_TOOL_ARGS])

        output_bits = float(sum(self.bits_by_role[r] for r in OUTPUT_TOKEN_ROLES))
        output_bytes = int(sum(self.bytes_by_role[r] for r in OUTPUT_TOKEN_ROLES))

        per_role: dict[str, dict[str, Any]] = {}
        for r in range(1, self.n_roles):
            name = ROLE_NAMES[r]
            per_role[name] = {
                "bpb": _safe_bpb(float(self.bits_by_role[r]), int(self.bytes_by_role[r])),
                "bits": round(float(self.bits_by_role[r]), 4),
                "utf8_bytes": int(self.bytes_by_role[r]),
                "tokens": int(self.tokens_by_role[r]),
            }

        agentic_bpb = _safe_bpb(
            float(self.bits_by_role[ROLE_TOOL_ARGS]),
            int(self.bytes_by_role[ROLE_TOOL_ARGS]),
        )
        bpb_think = per_role["think"]["bpb"]
        agentic_plus_think = (
            round(agentic_bpb + 0.1 * bpb_think, 6)
            if (agentic_bpb is not None and bpb_think is not None)
            else None
        )

        pos_summary: dict[str, dict[str, Any]] = {}
        for b_idx, (lo, hi, label) in enumerate(self.position_buckets):
            if self.bucket_all_tokens[b_idx] == 0:
                continue
            pos_summary[label] = {
                "range": [lo, hi],
                "agentic_bpb": _safe_bpb(
                    float(self.bucket_tool_bits[b_idx]), int(self.bucket_tool_bytes[b_idx])
                ),
                "bpb_output_tokens": _safe_bpb(
                    float(self.bucket_out_bits[b_idx]), int(self.bucket_out_bytes[b_idx])
                ),
                "bpb_all": _safe_bpb(
                    float(self.bucket_all_bits[b_idx]), int(self.bucket_all_bytes[b_idx])
                ),
                "tool_args_tokens": int(self.bucket_tool_tokens[b_idx]),
                "output_tokens": int(self.bucket_out_tokens[b_idx]),
                "all_tokens": int(self.bucket_all_tokens[b_idx]),
            }

        return {
            "agentic_bpb": agentic_bpb,
            "bpb_tool_args": agentic_bpb,
            "agentic_bpb_plus_01think": agentic_plus_think,
            "bpb_output_tokens": _safe_bpb(output_bits, output_bytes),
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


@torch.no_grad()
def evaluate_model_bpb_on_arrays(
    model: nn.Module,
    tokens: np.ndarray,
    roles: np.ndarray,
    token_byte_lengths: np.ndarray,
    *,
    seq_len: int = 4096,
    batch_size: int = 2,
    max_tokens: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate `AgenticBPB` and per-role BPB over packed 1D `(tokens, roles)` arrays."""
    model.eval()
    dev = torch.device(device)
    acc = BPBAccumulator(token_byte_lengths)

    n = len(tokens)
    if max_tokens is not None:
        n = min(n, max_tokens)
    if n < 2:
        return acc.summarize()

    # Slice into contiguous windows of length `seq_len + 1` (input `[:seq_len]` -> target `[1:]`).
    window = seq_len + 1
    chunks_x: list[np.ndarray] = []
    chunks_y: list[np.ndarray] = []
    chunks_r: list[np.ndarray] = []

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

    # Group equal-length chunks into batches (only the final tail chunk may be shorter).
    idx = 0
    while idx < len(chunks_x):
        cur_len = len(chunks_x[idx])
        batch_end = idx + 1
        while batch_end < len(chunks_x) and (batch_end - idx) < batch_size and len(chunks_x[batch_end]) == cur_len:
            batch_end += 1

        x_t = torch.from_numpy(np.stack(chunks_x[idx:batch_end]).astype(np.int64)).to(dev)
        y_t = torch.from_numpy(np.stack(chunks_y[idx:batch_end]).astype(np.int64)).to(dev)
        r_t = torch.from_numpy(np.stack(chunks_r[idx:batch_end]).astype(np.int64)).to(dev)

        if dtype is not None and dev.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                out = model(x_t, return_logits=True)
        else:
            out = model(x_t, return_logits=True)

        acc.update_from_logits(out["logits"], y_t, r_t)
        idx = batch_end

    return acc.summarize()


def evaluate_model_bpb_on_shards(
    model: nn.Module,
    shards_dir: Path,
    tokenizer: Tokenizer,
    *,
    prefix: str = "val",
    seq_len: int = 4096,
    batch_size: int = 2,
    max_tokens: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Load all `<prefix>_*.bin.zst` + `<prefix>_*.role.bin.zst` shards and compute `AgenticBPB`."""
    tok_files = sorted(shards_dir.glob(f"{prefix}_*.bin.zst"))
    tok_files = [p for p in tok_files if not p.name.endswith(".role.bin.zst")]
    if not tok_files:
        raise FileNotFoundError(f"No {prefix}_*.bin.zst shards found under {shards_dir}")

    byte_lengths = compute_token_byte_lengths(tokenizer)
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

    tokens = np.concatenate(all_toks)
    roles = np.concatenate(all_roles)
    return evaluate_model_bpb_on_arrays(
        model,
        tokens,
        roles,
        byte_lengths,
        seq_len=seq_len,
        batch_size=batch_size,
        max_tokens=max_tokens,
        device=device,
        dtype=dtype,
    )


def evaluate_tool_call_json_validity(
    texts: Iterable[str],
    *,
    strict_four_tools: bool = False,
) -> dict[str, Any]:
    """Check JSON syntax validity and parameter schema compliance across `<tool_call>` blocks."""
    total_blocks = 0
    json_valid = 0
    structure_valid = 0
    schema_valid = 0
    errors: dict[str, int] = {
        "json_decode_error": 0,
        "invalid_envelope": 0,
        "unknown_tool_name": 0,
        "missing_required_arg": 0,
        "wrong_arg_type": 0,
    }

    for text in texts:
        for block in extract_tool_call_blocks(text):
            total_blocks += 1
            try:
                obj = json.loads(block)
            except (json.JSONDecodeError, TypeError):
                errors["json_decode_error"] += 1
                continue
            json_valid += 1

            if not isinstance(obj, dict):
                errors["invalid_envelope"] += 1
                continue
            name = obj.get("name")
            args = obj.get("arguments")
            if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
                errors["invalid_envelope"] += 1
                continue
            structure_valid += 1

            if not strict_four_tools:
                schema_valid += 1
                continue

            if name not in FOUR_TOOL_SCHEMAS:
                errors["unknown_tool_name"] += 1
                continue

            req_keys = FOUR_TOOL_REQUIRED[name]
            if any(k not in args for k in req_keys):
                errors["missing_required_arg"] += 1
                continue

            allowed_types = FOUR_TOOL_SCHEMAS[name]
            type_ok = True
            for k, v in args.items():
                if k in allowed_types:
                    # Reject bool where int is expected (since isinstance(True, int) is True in Python).
                    if isinstance(v, bool) and int in allowed_types[k] and bool not in allowed_types[k]:
                        type_ok = False
                        break
                    if not isinstance(v, allowed_types[k]):
                        type_ok = False
                        break
            if not type_ok:
                errors["wrong_arg_type"] += 1
                continue
            schema_valid += 1

    denom = max(total_blocks, 1)
    return {
        "total_tool_calls": total_blocks,
        "json_syntax_valid": json_valid,
        "structure_valid": structure_valid,
        "schema_valid": schema_valid,
        "json_syntax_valid_rate": round(json_valid / denom, 6) if total_blocks > 0 else 0.0,
        "schema_valid_rate": round(schema_valid / denom, 6) if total_blocks > 0 else 0.0,
        "strict_four_tools": strict_four_tools,
        "error_breakdown": errors,
    }


def _build_model_from_args(args: argparse.Namespace) -> nn.Module:
    if args.arch == "mainline":
        cfg = MainlineConfig.from_yaml(args.config)
        model: nn.Module = MiniSWEMainlineModel(cfg)
    else:
        cfg = AblationConfig.for_experiment(args.experiment_id, yaml_path=args.config)
        model = MiniSWEAblationModel(cfg)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=True)
    return model


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate AgenticBPB (bpb_tool_args) on packed MiniSWE shards.")
    p.add_argument("--arch", choices=("ablation", "mainline"), default="ablation")
    p.add_argument("--experiment-id", type=str, default="A0")
    p.add_argument("--config", type=str, default="configs/ablation_31m.yaml")
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--tokenizer", type=str, default="data_shards/tokenizer_32k/tokenizer.json")
    p.add_argument("--shards-dir", type=str, default="data_shards/ablation_500m")
    p.add_argument("--prefix", type=str, default="val")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-json", type=str, default="")
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    t0 = time.time()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    model = _build_model_from_args(args).to(args.device)
    dtype = torch.bfloat16 if str(args.device).startswith("cuda") else None
    metrics = evaluate_model_bpb_on_shards(
        model,
        Path(args.shards_dir),
        tokenizer,
        prefix=args.prefix,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        device=args.device,
        dtype=dtype,
    )
    metrics["elapsed_sec"] = round(time.time() - t0, 2)
    metrics["arch"] = args.arch
    metrics["experiment_id"] = args.experiment_id if args.arch == "ablation" else "mainline_340m"
    metrics["prefix"] = args.prefix
    metrics["seq_len"] = args.seq_len

    out_str = json.dumps(metrics, indent=2, ensure_ascii=False)
    print(out_str)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(out_str + "\n", encoding="utf-8")
