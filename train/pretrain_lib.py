"""Core pretraining engine for MiniSWE Stage 1 (31.5M ablations) and Stage 2 (340M mainline).

Features:
  - Role-weighted cross-entropy loss (with A1 uniform-loss toggle)
  - Warmup-Stable-Decay (WSD) learning rate schedule with branchable steady-state resume
  - Pure PyTorch AdamW and Hybrid Muon + AdamW (Newton-Schulz orthogonalized 2D hidden matrices)
  - BF16 autocast, PyTorch Flash/MemEfficient SDPA, torch.compile, gradient checkpointing, chunked CE
  - Deterministic streaming cursor over `.bin.zst` + `.role.bin.zst` shards with auto HF download
  - Atomic local checkpointing + asynchronous HF upload to DEAlden/miniswe-dev keeping latest 3 ckpts
  - Exact RNG + data-cursor + optimizer lossless resume and built-in AgenticBPB validation
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import queue
import random
import signal
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml
from tokenizers import Tokenizer

from data.schema import DEFAULT_ROLE_WEIGHTS, role_weights_from_config
from eval.eval_bpb import evaluate_model_bpb_on_shards
from model.model_ablation import AblationConfig, MiniSWEAblationModel
from model.model_mainline import MainlineConfig, MiniSWEMainlineModel
from tokenizer.train_tokenizer import load_compressed_shard


# ---------------------------------------------------------------------------
# Pure PyTorch Newton-Schulz Muon + AdamW Hybrid Optimizer
# ---------------------------------------------------------------------------


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize a 2D gradient/momentum matrix via quintic Newton-Schulz iteration."""
    if g.ndim != 2:
        raise ValueError(f"Expected 2D tensor for Newton-Schulz, got shape {tuple(g.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if (g.is_cuda and torch.cuda.is_bf16_supported()) else torch.float32
    x = g.to(dtype=compute_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


class Muon(torch.optim.Optimizer):
    """Pure PyTorch Muon optimizer (Momentum Orthogonalized by Newton-Schulz) for 2D hidden matrices.

    Uses Moonlight RMS scaling `0.2 * sqrt(max(m, n))` so learning rates match AdamW magnitude.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 6e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.1,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.ndim != 2:
                    raise RuntimeError(f"Muon only accepts 2D parameters, got shape {tuple(p.shape)}")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(grad, alpha=1.0 - beta)
                update_in = grad.lerp(buf, beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(update_in, steps=ns_steps)
                # Moonlight RMS scaling aligns effective update RMS with AdamW.
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * rms_scale)
        return loss


class HybridOptimizer:
    """Unified wrapper over one or more PyTorch optimizers (e.g. Muon + AdamW)."""

    def __init__(self, optimizers: list[tuple[str, torch.optim.Optimizer]]) -> None:
        self.optimizers = optimizers
        self.base_lrs: list[list[float]] = [
            [float(g["lr"]) for g in opt.param_groups] for _, opt in optimizers
        ]

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for _, opt in self.optimizers:
            groups.extend(opt.param_groups)
        return groups

    def set_lr_scale(self, scale: float) -> None:
        for (_, opt), lrs in zip(self.optimizers, self.base_lrs):
            for g, base_lr in zip(opt.param_groups, lrs):
                g["lr"] = base_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for _, opt in self.optimizers:
            opt.step()

    def state_dict(self) -> dict[str, Any]:
        return {name: opt.state_dict() for name, opt in self.optimizers}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name, opt in self.optimizers:
            opt.load_state_dict(state[name])


def build_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "adamw",
    peak_lr: float = 6e-4,
    weight_decay: float = 0.1,
    muon_lr: float | None = None,
    muon_momentum: float = 0.95,
    use_fused_adamw: bool = True,
) -> HybridOptimizer:
    """Build either pure AdamW or Hybrid Muon (2D hidden matrices) + AdamW (embed/1D/conv)."""
    opt_key = optimizer_name.strip().lower()
    raw = getattr(model, "_orig_mod", model)

    embed_ids: set[int] = set()
    if hasattr(raw, "embed_tokens") and raw.embed_tokens is not None:
        embed_ids.add(id(raw.embed_tokens.weight))
    if hasattr(raw, "lm_head") and raw.lm_head is not None:
        embed_ids.add(id(raw.lm_head.weight))

    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []

    seen: set[int] = set()
    for name, p in raw.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_embed = (
            id(p) in embed_ids
            or "embed" in name
            or "lm_head" in name
            or ("engram_modules" in name and ".tables." in name)
        )
        if opt_key in ("muon", "muon+adamw") and p.ndim == 2 and not is_embed:
            muon_params.append(p)
        elif p.ndim >= 2 and not is_embed:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)

    device_is_cuda = any(p.is_cuda for p in raw.parameters())
    adamw_kwargs: dict[str, Any] = {
        "lr": peak_lr,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
    }
    if use_fused_adamw and device_is_cuda:
        adamw_kwargs["fused"] = True

    adam_groups: list[dict[str, Any]] = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
    if adam_no_decay:
        adam_groups.append({"params": adam_no_decay, "weight_decay": 0.0})

    opts: list[tuple[str, torch.optim.Optimizer]] = []
    if adam_groups:
        opts.append(("adamw", torch.optim.AdamW(adam_groups, **adamw_kwargs)))
    if muon_params:
        m_lr = float(muon_lr) if muon_lr is not None else float(peak_lr)
        opts.append(
            (
                "muon",
                Muon(
                    muon_params,
                    lr=m_lr,
                    momentum=muon_momentum,
                    nesterov=True,
                    ns_steps=5,
                    weight_decay=weight_decay,
                ),
            )
        )
    if not opts:
        raise RuntimeError("No trainable parameters found in model.")
    return HybridOptimizer(opts)


# ---------------------------------------------------------------------------
# WSD Learning Rate Schedule
# ---------------------------------------------------------------------------


def get_wsd_lr_multiplier(
    step: int,
    *,
    total_steps: int,
    warmup_ratio: float = 0.02,
    decay_ratio: float = 0.15,
    min_lr_ratio: float = 0.0,
    stable_only: bool = False,
) -> float:
    """Warmup-Stable-Decay (WSD) LR multiplier in `[min_lr_ratio, 1.0]`.

    `step` is 0-indexed optimizer step. When `stable_only=True`, holds at `1.0` after warmup
    so a steady-state checkpoint can later be branched into decay or resumed seamlessly.
    """
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)

    if stable_only or decay_ratio <= 0.0:
        return 1.0

    decay_steps = max(1, int(round(total_steps * decay_ratio)))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return 1.0

    progress = min(1.0, float(step - decay_start) / float(max(total_steps - decay_start, 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


# ---------------------------------------------------------------------------
# Deterministic Streaming Packed Shard Cursor + Auto HF Pull
# ---------------------------------------------------------------------------


def ensure_stage0_assets_local(
    *,
    shards_dir: Path,
    tokenizer_path: Path,
    hf_repo: str | None,
    hf_repo_type: str = "model",
    hf_shards_prefix: str = "stage0/ablation_500m_shards",
    hf_tokenizer_prefix: str = "stage0/tokenizer_32k",
    train_prefix: str = "train",
    val_prefix: str = "val",
    max_train_shards: int = 0,
) -> None:
    """Download tokenizer and train/val `.bin.zst` + `.role.bin.zst` shards from HF if missing."""
    existing_train = [
        p for p in sorted(shards_dir.glob(f"{train_prefix}_*.bin.zst")) if not p.name.endswith(".role.bin.zst")
    ]
    existing_val = [
        p for p in sorted(shards_dir.glob(f"{val_prefix}_*.bin.zst")) if not p.name.endswith(".role.bin.zst")
    ]
    if tokenizer_path.exists() and existing_train and existing_val:
        return
    if not hf_repo:
        raise FileNotFoundError(
            f"Missing local tokenizer ({tokenizer_path}) or shards under {shards_dir}, and --hf-repo is empty."
        )

    from huggingface_hub import HfApi, hf_hub_download

    hf_token = os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_token)
    shards_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)

    if not tokenizer_path.exists():
        print(f"[hf-pull] Downloading tokenizer from {hf_repo}/{hf_tokenizer_prefix}/tokenizer.json...", flush=True)
        dl = hf_hub_download(
            repo_id=hf_repo,
            repo_type=hf_repo_type,
            filename=f"{hf_tokenizer_prefix}/tokenizer.json",
            token=hf_token,
        )
        tokenizer_path.write_bytes(Path(dl).read_bytes())

    if not existing_train or not existing_val:
        remote_files = api.list_repo_files(repo_id=hf_repo, repo_type=hf_repo_type)
        train_prefix_full = f"{hf_shards_prefix}/{train_prefix}_"
        val_prefix_full = f"{hf_shards_prefix}/{val_prefix}_"

        train_tok_files = [
            f
            for f in sorted(remote_files)
            if f.startswith(train_prefix_full) and f.endswith(".bin.zst") and not f.endswith(".role.bin.zst")
        ]
        if max_train_shards > 0:
            train_tok_files = train_tok_files[:max_train_shards]
        train_targets: list[str] = []
        for tf in train_tok_files:
            train_targets.append(tf)
            rf = tf.replace(".bin.zst", ".role.bin.zst")
            if rf in remote_files:
                train_targets.append(rf)

        val_targets = [
            f for f in sorted(remote_files) if f.startswith(val_prefix_full) and f.endswith(".bin.zst")
        ]
        targets = train_targets + val_targets
        if not targets:
            raise FileNotFoundError(f"No matching shards found under {hf_repo}/{hf_shards_prefix}")
        for rf in targets:
            local_target = shards_dir / Path(rf).name
            if local_target.exists():
                continue
            print(f"[hf-pull] Downloading {rf}...", flush=True)
            dl = hf_hub_download(repo_id=hf_repo, repo_type=hf_repo_type, filename=rf, token=hf_token)
            local_target.write_bytes(Path(dl).read_bytes())


class PackedShardCursor:
    """Memory-efficient deterministic reader over paired `.bin.zst` + `.role.bin.zst` shards."""

    def __init__(
        self,
        shards_dir: Path,
        *,
        prefix: str = "train",
        seq_len: int = 4096,
        shard_order: str = "sequential",
        shard_shuffle_seed: int = 42,
    ) -> None:
        self.shards_dir = Path(shards_dir)
        self.prefix = prefix
        self.seq_len = int(seq_len)
        self.shard_order = str(shard_order).strip().lower()
        self.shard_shuffle_seed = int(shard_shuffle_seed)
        if self.shard_order not in ("sequential", "shuffled"):
            raise ValueError(f"shard_order must be 'sequential' or 'shuffled', got {shard_order!r}")
        self.tok_files = [
            p for p in sorted(self.shards_dir.glob(f"{prefix}_*.bin.zst")) if not p.name.endswith(".role.bin.zst")
        ]
        if not self.tok_files:
            raise FileNotFoundError(f"No {prefix}_*.bin.zst shards found under {shards_dir}")
        self.role_files = [
            p.with_name(p.name.replace(".bin.zst", ".role.bin.zst")) for p in self.tok_files
        ]
        for rp in self.role_files:
            if not rp.exists():
                raise FileNotFoundError(f"Missing paired role shard: {rp}")
        if self.shard_order == "shuffled" and len(self.tok_files) > 1:
            pairs = list(zip(self.tok_files, self.role_files))
            random.Random(self.shard_shuffle_seed).shuffle(pairs)
            self.tok_files = [p[0] for p in pairs]
            self.role_files = [p[1] for p in pairs]

        self.epoch = 0
        self.shard_idx = 0
        self.token_offset = 0
        self._loaded_shard_idx: int | None = None
        self._tokens: np.ndarray | None = None
        self._roles: np.ndarray | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded_shard_idx != self.shard_idx or self._tokens is None or self._roles is None:
            self._tokens, self._roles = load_compressed_shard(
                self.tok_files[self.shard_idx],
                self.role_files[self.shard_idx],
            )
            self._loaded_shard_idx = self.shard_idx

    def _advance_shard(self) -> None:
        self.shard_idx += 1
        self.token_offset = 0
        if self.shard_idx >= len(self.tok_files):
            self.shard_idx = 0
            self.epoch += 1
        self._loaded_shard_idx = None

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(input_ids, targets, target_roles)` of shape `(batch_size, seq_len)`."""
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        rs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        needed = self.seq_len + 1

        for b in range(batch_size):
            self._ensure_loaded()
            assert self._tokens is not None and self._roles is not None
            if self.token_offset + needed > len(self._tokens):
                self._advance_shard()
                self._ensure_loaded()
                assert self._tokens is not None and self._roles is not None
                if len(self._tokens) < needed:
                    raise ValueError(
                        f"Shard {self.tok_files[self.shard_idx].name} has {len(self._tokens)} tokens < seq_len+1 ({needed})"
                    )
            s = self.token_offset
            e = s + needed
            xs[b] = self._tokens[s : e - 1]
            ys[b] = self._tokens[s + 1 : e]
            rs[b] = self._roles[s + 1 : e]
            self.token_offset += self.seq_len

        return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(rs)

    def state_dict(self) -> dict[str, int]:
        return {
            "epoch": self.epoch,
            "shard_idx": self.shard_idx,
            "token_offset": self.token_offset,
            "num_shards": len(self.tok_files),
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch = int(state["epoch"])
        self.shard_idx = int(state["shard_idx"]) % len(self.tok_files)
        self.token_offset = int(state["token_offset"])
        self._loaded_shard_idx = None


# ---------------------------------------------------------------------------
# RNG State Helpers
# ---------------------------------------------------------------------------


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = state["torch_cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in cuda_states])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Rolling Local + Async Hugging Face Checkpoint Manager (keep latest 3)
# ---------------------------------------------------------------------------


class AsyncHFCheckpointManager:
    """Atomic local checkpointing + background HF upload keeping only the latest `keep_latest` copies."""

    def __init__(
        self,
        local_dir: Path,
        *,
        hf_repo: str | None = None,
        hf_repo_type: str = "model",
        hf_run_prefix: str = "",
        keep_latest: int = 3,
        hf_api: Any | None = None,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.hf_repo = hf_repo
        self.hf_repo_type = hf_repo_type
        self.hf_run_prefix = hf_run_prefix.strip("/")
        self.keep_latest = max(1, int(keep_latest))
        self._hf_api = hf_api
        self.upload_errors: list[str] = []

        self._queue: queue.Queue[tuple[Path, Path, int] | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        if self._can_upload():
            self._worker = threading.Thread(target=self._upload_loop, name="hf-ckpt-uploader", daemon=True)
            self._worker.start()

    def _can_upload(self) -> bool:
        if self._hf_api is not None and self.hf_repo and self.hf_run_prefix:
            return True
        return bool(self.hf_repo and self.hf_run_prefix and os.environ.get("HF_TOKEN"))

    def _get_api(self) -> Any:
        if self._hf_api is not None:
            return self._hf_api
        from huggingface_hub import HfApi

        self._hf_api = HfApi(token=os.environ["HF_TOKEN"])
        return self._hf_api

    def save_checkpoint(
        self,
        *,
        step: int,
        tokens_seen: int,
        elapsed_train_sec: float,
        best_agentic_bpb: float | None,
        model: nn.Module,
        optimizer: HybridOptimizer,
        cursor: PackedShardCursor,
        train_config: dict[str, Any],
        sync_upload: bool = False,
    ) -> Path:
        raw_model = getattr(model, "_orig_mod", model)
        ckpt_name = f"step_{step:07d}.pt"
        ckpt_path = self.local_dir / ckpt_name
        tmp_path = self.local_dir / f".{ckpt_name}.tmp"

        payload = {
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "elapsed_train_sec": float(elapsed_train_sec),
            "best_agentic_bpb": best_agentic_bpb,
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "data_cursor": cursor.state_dict(),
            "rng": capture_rng_state(),
            "train_config": train_config,
        }
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)

        latest_meta = {
            "latest_checkpoint": ckpt_name,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "elapsed_train_sec": round(float(elapsed_train_sec), 2),
            "best_agentic_bpb": best_agentic_bpb,
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        latest_path = self.local_dir / "latest.json"
        latest_tmp = self.local_dir / ".latest.json.tmp"
        latest_tmp.write_text(json.dumps(latest_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(latest_tmp, latest_path)

        self._prune_local()

        if self._can_upload():
            if sync_upload:
                self._upload_one(ckpt_path, latest_path, step)
            else:
                self._queue.put((ckpt_path, latest_path, step))
        return ckpt_path

    def _prune_local(self) -> list[str]:
        ckpts = sorted(self.local_dir.glob("step_*.pt"))
        removed: list[str] = []
        if len(ckpts) > self.keep_latest:
            for old in ckpts[: len(ckpts) - self.keep_latest]:
                try:
                    old.unlink()
                    removed.append(old.name)
                except OSError:
                    pass
        return removed

    def _upload_one(self, ckpt_path: Path, latest_path: Path, step: int) -> None:
        if not ckpt_path.exists():
            return
        api = self._get_api()
        remote_dir = f"{self.hf_run_prefix}/checkpoints"
        remote_ckpt = f"{remote_dir}/{ckpt_path.name}"
        remote_latest = f"{remote_dir}/latest.json"
        try:
            api.upload_file(
                path_or_fileobj=str(ckpt_path),
                path_in_repo=remote_ckpt,
                repo_id=self.hf_repo,
                repo_type=self.hf_repo_type,
                commit_message=f"ckpt: {self.hf_run_prefix} step {step}",
            )
            api.upload_file(
                path_or_fileobj=str(latest_path),
                path_in_repo=remote_latest,
                repo_id=self.hf_repo,
                repo_type=self.hf_repo_type,
                commit_message=f"ckpt: update latest pointer to step {step}",
            )
            self._prune_remote(api, remote_dir)
        except Exception as exc:
            msg = f"HF upload failed for step {step}: {type(exc).__name__}: {exc}"
            self.upload_errors.append(msg)
            print(f"[ckpt-warn] {msg}", flush=True)

    def _prune_remote(self, api: Any, remote_dir: str) -> list[str]:
        removed: list[str] = []
        try:
            files = api.list_repo_files(repo_id=self.hf_repo, repo_type=self.hf_repo_type)
            prefix = f"{remote_dir}/step_"
            remote_ckpts = sorted(f for f in files if f.startswith(prefix) and f.endswith(".pt"))
            if len(remote_ckpts) > self.keep_latest:
                for old in remote_ckpts[: len(remote_ckpts) - self.keep_latest]:
                    api.delete_file(
                        path_in_repo=old,
                        repo_id=self.hf_repo,
                        repo_type=self.hf_repo_type,
                        commit_message=f"ckpt: prune rolling checkpoint {Path(old).name}",
                    )
                    removed.append(old)
        except Exception as exc:
            msg = f"HF rolling prune failed: {type(exc).__name__}: {exc}"
            self.upload_errors.append(msg)
            print(f"[ckpt-warn] {msg}", flush=True)
        return removed

    def _upload_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            ckpt_path, latest_path, step = item
            try:
                self._upload_one(ckpt_path, latest_path, step)
            finally:
                self._queue.task_done()

    def upload_auxiliary_file(self, local_file: Path, remote_rel_path: str, commit_message: str) -> None:
        if not self._can_upload() or not local_file.exists():
            return
        try:
            api = self._get_api()
            api.upload_file(
                path_or_fileobj=str(local_file),
                path_in_repo=f"{self.hf_run_prefix}/{remote_rel_path.lstrip('/')}",
                repo_id=self.hf_repo,
                repo_type=self.hf_repo_type,
                commit_message=commit_message,
            )
        except Exception as exc:
            msg = f"HF aux upload failed for {local_file.name}: {type(exc).__name__}: {exc}"
            self.upload_errors.append(msg)
            print(f"[ckpt-warn] {msg}", flush=True)

    def resolve_latest_checkpoint(self) -> Path | None:
        """Locate the newest local checkpoint or pull the latest pointer from HF if absent."""
        latest_json = self.local_dir / "latest.json"
        if latest_json.exists():
            meta = json.loads(latest_json.read_text(encoding="utf-8"))
            cand = self.local_dir / meta["latest_checkpoint"]
            if cand.exists():
                return cand
        local_ckpts = sorted(self.local_dir.glob("step_*.pt"))
        if local_ckpts:
            return local_ckpts[-1]

        if not self._can_upload():
            return None

        from huggingface_hub import hf_hub_download

        token = os.environ.get("HF_TOKEN")
        remote_dir = f"{self.hf_run_prefix}/checkpoints"
        try:
            dl_latest = hf_hub_download(
                repo_id=self.hf_repo,
                repo_type=self.hf_repo_type,
                filename=f"{remote_dir}/latest.json",
                token=token,
            )
            meta = json.loads(Path(dl_latest).read_text(encoding="utf-8"))
            ckpt_name = meta["latest_checkpoint"]
            dl_ckpt = hf_hub_download(
                repo_id=self.hf_repo,
                repo_type=self.hf_repo_type,
                filename=f"{remote_dir}/{ckpt_name}",
                token=token,
            )
            target = self.local_dir / ckpt_name
            target.write_bytes(Path(dl_ckpt).read_bytes())
            latest_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            return target
        except Exception:
            return None

    def flush(self) -> None:
        if self._worker is not None:
            self._queue.join()

    def close(self) -> None:
        if self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=600)
            self._worker = None


# ---------------------------------------------------------------------------
# Model Factory & Core Training Loop
# ---------------------------------------------------------------------------


def build_model_from_args(args: argparse.Namespace) -> tuple[nn.Module, dict[str, Any], list[float]]:
    raw_yaml = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    role_weights = role_weights_from_config(raw_yaml.get("loss_weights"))

    if args.arch == "mainline":
        cfg = MainlineConfig.from_yaml(args.config)
        cfg.yarn_scale = float(args.yarn_scale)
        cfg.gradient_checkpointing = bool(args.grad_checkpoint)
        model: nn.Module = MiniSWEMainlineModel(cfg)
        model_cfg_dict = dataclasses.asdict(cfg)
    else:
        exp = args.experiment_id.upper()
        if exp in ("A8", "E15"):
            cfg = AblationConfig.from_yaml(args.config)
            cfg.experiment_id = exp
            if args.sliding_window is not None:
                cfg.sliding_window = args.sliding_window
                cfg.global_layer_interval = args.global_layer_interval or (4 if exp == "E15" else 6)
            if getattr(args, "disable_rope", False):
                cfg.use_rope = False
            if getattr(args, "global_rope_fraction", None) is not None:
                cfg.global_rope_fraction = float(args.global_rope_fraction)
            cfg.use_gated_attention = bool(getattr(args, "use_gated_attention", False))
            cfg.use_short_conv = bool(args.use_short_conv)
            if getattr(args, "short_conv_mode", None):
                cfg.short_conv_mode = str(args.short_conv_mode)
            cfg.use_canon_layers = bool(getattr(args, "use_canon_layers", False))
            cfg.use_shared_kv = bool(getattr(args, "use_shared_kv", False))
            cfg.use_gdn = bool(getattr(args, "use_gdn", False))
            cfg.use_block_attnres = bool(args.use_block_attnres)
            if getattr(args, "attnres_num_heads", 0) > 0:
                cfg.attnres_num_heads = int(args.attnres_num_heads)
            cfg.use_mhc = bool(getattr(args, "use_mhc", False))
            cfg.use_engram = bool(getattr(args, "use_engram", False))
            cfg.use_ple = bool(getattr(args, "use_ple", False))
            cfg.use_mtp = bool(getattr(args, "use_mtp", False))
            if args.loop_num_passes > 1:
                cfg.n_layers = max(1, cfg.n_layers // args.loop_num_passes)
                cfg.loop_num_passes = args.loop_num_passes
                if not args.override_d_ff:
                    cfg.d_ff = 4800 if exp == "E15" else 3008
            cfg.use_mla = bool(args.use_mla)
        else:
            cfg = AblationConfig.for_experiment(exp, yaml_path=args.config)

        cfg.yarn_scale = float(args.yarn_scale)
        cfg.gradient_checkpointing = bool(args.grad_checkpoint)
        if args.override_d_model:
            cfg.d_model = args.override_d_model
        if args.override_n_layers:
            cfg.n_layers = args.override_n_layers
        if args.override_n_heads:
            cfg.n_heads = args.override_n_heads
        if args.override_n_kv_heads:
            cfg.n_kv_heads = args.override_n_kv_heads
        if args.override_head_dim:
            cfg.head_dim = args.override_head_dim
        if args.override_d_ff:
            cfg.d_ff = args.override_d_ff
        if args.override_vocab_size:
            cfg.vocab_size = args.override_vocab_size
        model = MiniSWEAblationModel(cfg)
        model_cfg_dict = dataclasses.asdict(cfg)

    return model, model_cfg_dict, role_weights


def run_pretrain(args: argparse.Namespace) -> dict[str, Any]:
    wall_start = time.time()
    seed_everything(args.seed)

    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Prefer FlashAttention / Memory-Efficient SDPA kernels on Hopper/Ampere/Ada/Blackwell.
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    use_bf16 = bool(args.dtype == "bfloat16" and (use_cuda and torch.cuda.is_bf16_supported()))
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float32

    shards_dir = Path(args.shards_dir)
    tokenizer_path = Path(args.tokenizer)
    run_dir = Path(args.run_dir) if args.run_dir else (Path("runs") / args.run_name)
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    if not args.no_hf_pull:
        ensure_stage0_assets_local(
            shards_dir=shards_dir,
            tokenizer_path=tokenizer_path,
            hf_repo=args.hf_repo,
            hf_repo_type=args.hf_repo_type,
            hf_shards_prefix=getattr(args, "hf_shards_prefix", "stage0/ablation_500m_shards"),
            max_train_shards=getattr(args, "max_train_shards", 0),
        )

    tokenizer = Tokenizer.from_file(str(tokenizer_path)) if tokenizer_path.exists() else None
    model, model_cfg_dict, role_weights = build_model_from_args(args)
    param_counts = model.count_parameters()
    model = model.to(device)

    raw_yaml = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_yaml = raw_yaml.get("training", raw_yaml.get("pretrain", {}))

    seq_len = int(args.seq_len or train_yaml.get("context_length", 4096))
    micro_bs = int(args.micro_batch_size)
    global_batch_tokens = int(args.global_batch_tokens or train_yaml.get("global_batch_tokens", 262144))
    tokens_per_micro = micro_bs * seq_len
    grad_accum = max(1, int(round(global_batch_tokens / tokens_per_micro)))
    actual_global_batch_tokens = grad_accum * tokens_per_micro

    target_tokens = int(args.total_tokens or train_yaml.get("total_tokens", 500_000_000))
    total_steps = int(args.max_steps) if args.max_steps > 0 else max(1, math.ceil(target_tokens / actual_global_batch_tokens))

    opt_name = args.optimizer
    if not opt_name:
        opt_name = model_cfg_dict.get("optimizer", train_yaml.get("optimizer", "adamw"))
    peak_lr = float(args.peak_lr if args.peak_lr is not None else train_yaml.get("peak_lr", 6e-4))
    min_lr = float(args.min_lr if args.min_lr is not None else train_yaml.get("min_lr", 0.0))
    min_lr_ratio = (min_lr / peak_lr) if peak_lr > 0 else 0.0
    weight_decay = float(args.weight_decay if args.weight_decay is not None else train_yaml.get("weight_decay", 0.1))
    warmup_ratio = float(args.warmup_ratio if args.warmup_ratio is not None else train_yaml.get("warmup_ratio", 0.02))
    decay_ratio = float(args.decay_ratio if args.decay_ratio is not None else train_yaml.get("decay_ratio", 0.15))

    optimizer = build_optimizer(
        model,
        optimizer_name=opt_name,
        peak_lr=peak_lr,
        weight_decay=weight_decay,
        muon_lr=args.muon_lr,
    )
    cursor = PackedShardCursor(
        shards_dir,
        prefix=args.train_prefix,
        seq_len=seq_len,
        shard_order=getattr(args, "shard_order", "sequential"),
        shard_shuffle_seed=args.seed,
    )

    hf_run_prefix = args.hf_run_prefix or f"stage1/{args.run_name}"
    ckpt_mgr = AsyncHFCheckpointManager(
        ckpt_dir,
        hf_repo=args.hf_repo if args.upload_hf else None,
        hf_repo_type=args.hf_repo_type,
        hf_run_prefix=hf_run_prefix,
        keep_latest=args.keep_latest_checkpoints,
    )

    start_step = 0
    tokens_seen = 0
    elapsed_prev = 0.0
    best_agentic_bpb: float | None = None

    # Optional lossless resume from local or HF latest checkpoint.
    resume_path: Path | None = None
    if args.resume == "auto":
        resume_path = ckpt_mgr.resolve_latest_checkpoint()
    elif args.resume:
        resume_path = Path(args.resume)

    if resume_path is not None and resume_path.exists():
        print(f"[resume] Loading checkpoint from {resume_path}...", flush=True)
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        cursor.load_state_dict(ckpt["data_cursor"])
        restore_rng_state(ckpt["rng"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        elapsed_prev = float(ckpt.get("elapsed_train_sec", 0.0))
        best_agentic_bpb = ckpt.get("best_agentic_bpb")
        print(
            f"[resume] Restored step={start_step}, tokens_seen={tokens_seen:,}, "
            f"cursor={cursor.state_dict()}",
            flush=True,
        )

    compiled_model: nn.Module = model
    if args.compile and use_cuda:
        print("[train] Compiling model with torch.compile...", flush=True)
        compiled_model = torch.compile(model)

    stop_requested = {"flag": False}

    def _handle_sig(signum: int, _frame: Any) -> None:
        print(f"[signal] Received signal {signum}; will checkpoint and stop cleanly after current step.", flush=True)
        stop_requested["flag"] = True

    old_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
    old_sigint = signal.signal(signal.SIGINT, _handle_sig)

    train_config_snapshot = {
        "run_name": args.run_name,
        "arch": args.arch,
        "experiment_id": args.experiment_id,
        "seed": args.seed,
        "shard_order": getattr(args, "shard_order", "sequential"),
        "optimizer": opt_name,
        "peak_lr": peak_lr,
        "min_lr": min_lr,
        "weight_decay": weight_decay,
        "seq_len": seq_len,
        "micro_batch_size": micro_bs,
        "grad_accum_steps": grad_accum,
        "global_batch_tokens": actual_global_batch_tokens,
        "total_steps": total_steps,
        "dtype": str(autocast_dtype),
        "param_counts": param_counts,
        "model_config": model_cfg_dict,
    }
    print(f"[train] Starting {args.run_name}: {json.dumps(train_config_snapshot, indent=2)}", flush=True)

    last_ckpt_time = time.time()
    loss_history: list[tuple[int, float]] = []
    eval_history: list[dict[str, Any]] = []
    resume_verify_report: dict[str, Any] | None = None
    max_wall_sec = float(args.max_wall_minutes) * 60.0 if args.max_wall_minutes > 0 else float("inf")
    ckpt_interval_sec = float(args.checkpoint_interval_minutes) * 60.0

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    step = start_step
    try:
        while step < total_steps:
            t_step0 = time.time()
            lr_scale = get_wsd_lr_multiplier(
                step,
                total_steps=total_steps,
                warmup_ratio=warmup_ratio,
                decay_ratio=decay_ratio,
                min_lr_ratio=min_lr_ratio,
                stable_only=args.wsd_stable_only,
            )
            optimizer.set_lr_scale(lr_scale)
            optimizer.zero_grad(set_to_none=True)
            compiled_model.train()

            step_loss_val = 0.0
            for _micro in range(grad_accum):
                x, y, r = cursor.next_batch(micro_bs)
                x = x.to(device, non_blocking=use_cuda)
                y = y.to(device, non_blocking=use_cuda)
                r = r.to(device, non_blocking=use_cuda)

                if use_cuda and use_bf16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out = compiled_model(
                            x,
                            targets=y,
                            role_ids=r,
                            role_weights=role_weights,
                            chunk_size=args.ce_chunk_size if args.ce_chunk_size > 0 else None,
                            return_logits=False,
                        )
                        loss = out["loss"] / grad_accum
                else:
                    out = compiled_model(
                        x,
                        targets=y,
                        role_ids=r,
                        role_weights=role_weights,
                        chunk_size=args.ce_chunk_size if args.ce_chunk_size > 0 else None,
                        return_logits=False,
                    )
                    loss = out["loss"] / grad_accum

                loss.backward()
                step_loss_val += float(loss.detach().item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            optimizer.step()

            step += 1
            tokens_seen += actual_global_batch_tokens
            dt_step = max(time.time() - t_step0, 1e-6)
            toks_per_sec = actual_global_batch_tokens / dt_step
            loss_history.append((step, step_loss_val))

            peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if use_cuda else 0.0
            total_vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if use_cuda else 0.0
            vram_headroom_pct = ((1.0 - peak_vram_gb / total_vram_gb) * 100.0) if total_vram_gb > 0 else 100.0

            if step == 1 or step % args.log_every == 0 or step == total_steps:
                rec = {
                    "type": "train",
                    "step": step,
                    "total_steps": total_steps,
                    "tokens_seen": tokens_seen,
                    "loss": round(step_loss_val, 6),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(peak_lr * lr_scale, 8),
                    "tokens_per_sec": round(toks_per_sec, 1),
                    "step_sec": round(dt_step, 3),
                    "peak_vram_gb": round(peak_vram_gb, 3),
                    "total_vram_gb": round(total_vram_gb, 3),
                    "vram_headroom_pct": round(vram_headroom_pct, 2),
                }
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                print(
                    f"[step {step:>6d}/{total_steps}] loss={step_loss_val:.4f} grad={grad_norm:.2f} "
                    f"lr={peak_lr*lr_scale:.2e} tok/s={toks_per_sec:,.0f} "
                    f"vram={peak_vram_gb:.2f}/{total_vram_gb:.1f}GB (headroom={vram_headroom_pct:.1f}%)",
                    flush=True,
                )

            # Optional mid-run lossless resume verification (for Stage 0/1 100-step mechanical check).
            if args.verify_resume_at_step > 0 and step == args.verify_resume_at_step:
                print(f"[verify-resume] Saving checkpoint at step {step} and testing lossless reload...", flush=True)
                elapsed_now = elapsed_prev + (time.time() - wall_start)
                ckpt_file = ckpt_mgr.save_checkpoint(
                    step=step,
                    tokens_seen=tokens_seen,
                    elapsed_train_sec=elapsed_now,
                    best_agentic_bpb=best_agentic_bpb,
                    model=model,
                    optimizer=optimizer,
                    cursor=cursor,
                    train_config=train_config_snapshot,
                    sync_upload=bool(args.upload_hf),
                )
                last_ckpt_time = time.time()

                # Compute reference loss on a deterministic peek batch before reload, then reload & compare.
                saved_cursor = cursor.state_dict()
                saved_rng = capture_rng_state()
                vx, vy, vr = cursor.next_batch(micro_bs)
                vx, vy, vr = vx.to(device), vy.to(device), vr.to(device)
                eval_chunk = args.ce_chunk_size if args.ce_chunk_size > 0 else None
                model.eval()
                with torch.no_grad():
                    if use_cuda and use_bf16:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            ref_loss = float(
                                model(
                                    vx,
                                    targets=vy,
                                    role_ids=vr,
                                    role_weights=role_weights,
                                    chunk_size=eval_chunk,
                                    return_logits=False,
                                )["loss"].item()
                            )
                    else:
                        ref_loss = float(
                            model(
                                vx,
                                targets=vy,
                                role_ids=vr,
                                role_weights=role_weights,
                                chunk_size=eval_chunk,
                                return_logits=False,
                            )["loss"].item()
                        )

                # Reload from disk into model + optimizer + cursor + RNG and assert exact match!
                reloaded = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                model.load_state_dict(reloaded["model"], strict=True)
                optimizer.load_state_dict(reloaded["optimizer"])
                cursor.load_state_dict(reloaded["data_cursor"])
                restore_rng_state(reloaded["rng"])
                assert cursor.state_dict() == saved_cursor
                vx2, vy2, vr2 = cursor.next_batch(micro_bs)
                assert torch.equal(vx.cpu(), vx2) and torch.equal(vy.cpu(), vy2) and torch.equal(vr.cpu(), vr2)
                with torch.no_grad():
                    if use_cuda and use_bf16:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            post_loss = float(
                                model(
                                    vx2.to(device),
                                    targets=vy2.to(device),
                                    role_ids=vr2.to(device),
                                    role_weights=role_weights,
                                    chunk_size=eval_chunk,
                                    return_logits=False,
                                )["loss"].item()
                            )
                    else:
                        post_loss = float(
                            model(
                                vx2.to(device),
                                targets=vy2.to(device),
                                role_ids=vr2.to(device),
                                role_weights=role_weights,
                                chunk_size=eval_chunk,
                                return_logits=False,
                            )["loss"].item()
                        )
                # Restore cursor & RNG back to exact step-50 state so step 51 continues seamlessly.
                cursor.load_state_dict(saved_cursor)
                restore_rng_state(saved_rng)
                diff = abs(ref_loss - post_loss)
                resume_verify_report = {
                    "verified_at_step": step,
                    "checkpoint_file": ckpt_file.name,
                    "pre_reload_loss": round(ref_loss, 6),
                    "post_reload_loss": round(post_loss, 6),
                    "abs_loss_diff": diff,
                    "exact_cursor_match": True,
                    "passed": diff < 1e-5,
                }
                print(f"[verify-resume] Result: {json.dumps(resume_verify_report)}", flush=True)
                if not resume_verify_report["passed"]:
                    raise RuntimeError(f"Lossless resume check failed: {resume_verify_report}")

            # Periodic validation AgenticBPB evaluation.
            if (
                tokenizer is not None
                and args.eval_every > 0
                and (step % args.eval_every == 0 or step == total_steps)
            ):
                eval_res = evaluate_model_bpb_on_shards(
                    model,
                    shards_dir,
                    tokenizer,
                    prefix=args.val_prefix,
                    seq_len=seq_len,
                    batch_size=min(4, max(1, micro_bs)),
                    max_tokens=args.eval_max_tokens if args.eval_max_tokens > 0 else None,
                    device=device,
                    dtype=torch.bfloat16 if use_bf16 else None,
                )
                eval_entry = {"type": "eval", "step": step, "tokens_seen": tokens_seen, **eval_res}
                eval_history.append(eval_entry)
                if eval_res["agentic_bpb"] is not None:
                    if best_agentic_bpb is None or eval_res["agentic_bpb"] < best_agentic_bpb:
                        best_agentic_bpb = eval_res["agentic_bpb"]
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(eval_entry) + "\n")
                print(
                    f"[eval step {step}] AgenticBPB={eval_res['agentic_bpb']} "
                    f"Agentic+0.1T={eval_res.get('agentic_bpb_plus_01think')} "
                    f"OutBPB={eval_res.get('bpb_output_tokens')} "
                    f"bpb_all={eval_res['bpb_all']} bpb_think={eval_res['bpb_think']}",
                    flush=True,
                )

            # Time-based (30-min) or step-based rolling checkpoint + async HF upload.
            now = time.time()
            time_for_ckpt = (ckpt_interval_sec > 0 and (now - last_ckpt_time) >= ckpt_interval_sec)
            step_for_ckpt = (args.checkpoint_every_steps > 0 and step % args.checkpoint_every_steps == 0)
            hit_wall = (now - wall_start) >= max_wall_sec

            if time_for_ckpt or step_for_ckpt or stop_requested["flag"] or hit_wall:
                elapsed_now = elapsed_prev + (now - wall_start)
                ckpt_mgr.save_checkpoint(
                    step=step,
                    tokens_seen=tokens_seen,
                    elapsed_train_sec=elapsed_now,
                    best_agentic_bpb=best_agentic_bpb,
                    model=model,
                    optimizer=optimizer,
                    cursor=cursor,
                    train_config=train_config_snapshot,
                    sync_upload=(stop_requested["flag"] or hit_wall),
                )
                last_ckpt_time = now
                if stop_requested["flag"] or hit_wall:
                    print(
                        f"[stop] Clean stop at step={step}/{total_steps} "
                        f"(signal={stop_requested['flag']}, wall_limit={hit_wall}).",
                        flush=True,
                    )
                    break

        # Final checkpoint at completion.
        elapsed_total = elapsed_prev + (time.time() - wall_start)
        ckpt_mgr.save_checkpoint(
            step=step,
            tokens_seen=tokens_seen,
            elapsed_train_sec=elapsed_total,
            best_agentic_bpb=best_agentic_bpb,
            model=model,
            optimizer=optimizer,
            cursor=cursor,
            train_config=train_config_snapshot,
            sync_upload=True,
        )
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        signal.signal(signal.SIGINT, old_sigint)
        ckpt_mgr.flush()

    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if use_cuda else 0.0
    total_vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024**3)) if use_cuda else 0.0
    vram_headroom_pct = ((1.0 - peak_vram_gb / total_vram_gb) * 100.0) if total_vram_gb > 0 else 100.0

    summary = {
        "run_name": args.run_name,
        "completed": step >= total_steps,
        "final_step": step,
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        "elapsed_train_sec": round(elapsed_prev + (time.time() - wall_start), 2),
        "first_step_loss": round(loss_history[0][1], 6) if loss_history else None,
        "final_step_loss": round(loss_history[-1][1], 6) if loss_history else None,
        "loss_decreased": bool(len(loss_history) >= 2 and loss_history[-1][1] < loss_history[0][1]),
        "best_agentic_bpb": best_agentic_bpb,
        "final_eval": eval_history[-1] if eval_history else None,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "total_vram_gb": round(total_vram_gb, 3),
        "vram_headroom_pct": round(vram_headroom_pct, 2),
        "resume_verify_report": resume_verify_report,
        "hf_upload_errors": ckpt_mgr.upload_errors,
        "config": train_config_snapshot,
    }
    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ckpt_mgr.upload_auxiliary_file(metrics_path, "metrics.jsonl", f"logs: upload metrics for {args.run_name}")
    ckpt_mgr.upload_auxiliary_file(summary_path, "run_summary.json", f"logs: upload summary for {args.run_name}")
    ckpt_mgr.close()
    print(f"[done] Summary saved to {summary_path}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MiniSWE Stage 1/2 Pretraining (Role-Weighted Loss, WSD, Muon, Rolling HF Checkpoints)")
    p.add_argument("--run-name", type=str, default="A0_seed42")
    p.add_argument("--arch", choices=("ablation", "mainline"), default="ablation")
    p.add_argument("--experiment-id", type=str, default="A0")
    p.add_argument("--config", type=str, default="configs/ablation_31m.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")

    # Data & tokenizer
    p.add_argument("--shards-dir", type=str, default="data_shards/ablation_500m")
    p.add_argument("--tokenizer", type=str, default="data_shards/tokenizer_32k/tokenizer.json")
    p.add_argument("--train-prefix", type=str, default="train")
    p.add_argument("--val-prefix", type=str, default="val")
    p.add_argument(
        "--shard-order",
        choices=("sequential", "shuffled"),
        default="sequential",
        help="Deterministic shard traversal order (use 'shuffled' to keep WSD decay in-distribution)",
    )
    p.add_argument("--max-train-shards", type=int, default=0, help="Limit HF train shard downloads (0 = all)")
    p.add_argument("--hf-shards-prefix", type=str, default="stage0/ablation_500m_shards")
    p.add_argument("--no-hf-pull", action="store_true")

    # Optimization & WSD
    p.add_argument("--optimizer", type=str, default="", help="adamw or muon+adamw (defaults to config/experiment)")
    p.add_argument("--peak-lr", type=float, default=None)
    p.add_argument("--muon-lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--warmup-ratio", type=float, default=None)
    p.add_argument("--decay-ratio", type=float, default=None)
    p.add_argument("--wsd-stable-only", action="store_true")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seq-len", type=int, default=0)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--global-batch-tokens", type=int, default=0)
    p.add_argument("--total-tokens", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0, help="Override total optimizer steps (e.g. 100 for mechanical check)")
    p.add_argument("--yarn-scale", type=float, default=1.0)

    # VRAM / performance
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=4096)

    # A8 / E15 combinable overrides & tiny unit-test overrides
    p.add_argument("--sliding-window", type=int, default=None)
    p.add_argument("--global-layer-interval", type=int, default=None)
    p.add_argument("--disable-rope", action="store_true")
    p.add_argument("--global-rope-fraction", type=float, default=None)
    p.add_argument("--use-gated-attention", action="store_true")
    p.add_argument("--use-short-conv", action="store_true")
    p.add_argument("--short-conv-mode", choices=("qkv", "kv"), default=None)
    p.add_argument("--use-canon-layers", action="store_true")
    p.add_argument("--use-shared-kv", action="store_true")
    p.add_argument("--use-gdn", action="store_true")
    p.add_argument("--use-block-attnres", action="store_true")
    p.add_argument("--attnres-num-heads", type=int, default=0)
    p.add_argument("--use-mhc", action="store_true")
    p.add_argument("--use-engram", action="store_true")
    p.add_argument("--use-ple", action="store_true")
    p.add_argument("--use-mtp", action="store_true")
    p.add_argument("--loop-num-passes", type=int, default=1)
    p.add_argument("--use-mla", action="store_true")
    p.add_argument("--override-d-model", type=int, default=0)
    p.add_argument("--override-n-layers", type=int, default=0)
    p.add_argument("--override-n-heads", type=int, default=0)
    p.add_argument("--override-n-kv-heads", type=int, default=0)
    p.add_argument("--override-head-dim", type=int, default=0)
    p.add_argument("--override-d-ff", type=int, default=0)
    p.add_argument("--override-vocab-size", type=int, default=0)

    # Checkpointing, HF sync & evaluation
    p.add_argument("--run-dir", type=str, default="", help="Defaults to runs/<run-name> when empty")
    p.add_argument("--resume", type=str, default="", help="'auto' or explicit checkpoint path")
    p.add_argument("--checkpoint-interval-minutes", type=float, default=30.0)
    p.add_argument("--checkpoint-every-steps", type=int, default=0)
    p.add_argument("--keep-latest-checkpoints", type=int, default=3)
    p.add_argument("--verify-resume-at-step", type=int, default=0)
    p.add_argument("--max-wall-minutes", type=float, default=1350.0, help="Safe stop before 24h Colab limit (default 22.5h)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-max-tokens", type=int, default=2_000_000)
    p.add_argument("--upload-hf", action="store_true")
    p.add_argument("--hf-repo", type=str, default="DEAlden/miniswe-dev")
    p.add_argument("--hf-repo-type", type=str, default="model")
    p.add_argument("--hf-run-prefix", type=str, default="")
    return p
