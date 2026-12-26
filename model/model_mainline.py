"""Pure PyTorch MiniSWE Mainline Model (~339.8M non-embedding / ~377.6M total).

Architecture (Route C, Gemma 2/3 & Qwen3 style, natively exportable to GGUF / llama.cpp):
  - Pre-RMSNorm + per-head QK-RMSNorm
  - Grouped Query Attention (18 Q heads / 6 KV heads, head_dim=64)
  - 5:1 alternating sliding-window attention (layers 6, 12, 18, 24 global; others window=1,024)
  - RoPE (theta=500,000) with YaRN scaling support for 4K -> 16K -> 32K context extension
  - SwiGLU MLP (d_ff=3,072)
  - Tied input/output embeddings (vocab_size=32,768)
  - Role-weighted and chunked cross-entropy loss
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.checkpoint import checkpoint


@dataclass
class MainlineConfig:
    d_model: int = 1152
    n_layers: int = 24
    n_heads: int = 18
    n_kv_heads: int = 6
    head_dim: int = 64
    d_ff: int = 3072
    vocab_size: int = 32768
    tie_word_embeddings: bool = True
    qk_norm: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 500000.0
    max_position_embeddings: int = 32768
    original_max_position_embeddings: int = 4096
    yarn_scale: float = 1.0
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    sliding_window: int | None = 1024
    global_layer_interval: int | None = 6
    initializer_range: float = 0.02
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

    def is_global_layer(self, layer_idx: int) -> bool:
        """Return True if 0-indexed `layer_idx` uses full causal global attention."""
        if self.sliding_window is None or self.sliding_window <= 0:
            return True
        if self.global_layer_interval is None or self.global_layer_interval <= 0:
            return False
        # 1-indexed layers 6, 12, 18, 24 are global when global_layer_interval == 6.
        return ((layer_idx + 1) % self.global_layer_interval) == 0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MainlineConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        m = raw.get("model", raw)
        return cls(
            d_model=int(m["d_model"]),
            n_layers=int(m["n_layers"]),
            n_heads=int(m["n_heads"]),
            n_kv_heads=int(m["n_kv_heads"]),
            head_dim=int(m["head_dim"]),
            d_ff=int(m["d_ff"]),
            vocab_size=int(m["vocab_size"]),
            tie_word_embeddings=bool(m.get("tie_word_embeddings", True)),
            qk_norm=bool(m.get("qk_norm", True)),
            rms_norm_eps=float(m.get("rms_norm_eps", 1e-6)),
            rope_theta=float(m.get("rope_theta", 500000.0)),
            sliding_window=m.get("sliding_window", 1024),
            global_layer_interval=m.get("global_layer_interval", 6),
        )


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (fp32 variance for bf16 stability)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding with optional YaRN frequency interpolation."""

    def __init__(
        self,
        dim: int,
        base: float = 500000.0,
        yarn_scale: float = 1.0,
        original_max_position_embeddings: int = 4096,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        self.yarn_scale = float(yarn_scale)
        self.original_max_position_embeddings = original_max_position_embeddings
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow

        inv_freq, attn_factor = self._compute_inv_freq()
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_factor = attn_factor
        self._cached_seq_len = 0
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None

    def _compute_inv_freq(self) -> tuple[torch.Tensor, float]:
        pos_freqs = self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim)
        inv_freq_extrap = 1.0 / pos_freqs
        if self.yarn_scale <= 1.0:
            return inv_freq_extrap, 1.0

        # Standard YaRN ramp between high-frequency (extrapolate) and low-frequency (interpolate).
        inv_freq_interp = 1.0 / (self.yarn_scale * pos_freqs)
        wavelengths = 2.0 * math.pi * pos_freqs
        low = self.original_max_position_embeddings / self.beta_fast
        high = self.original_max_position_embeddings / self.beta_slow
        ramp = (wavelengths - low) / max(high - low, 1e-6)
        ramp = ramp.clamp(0.0, 1.0)
        inv_freq = inv_freq_extrap * (1.0 - ramp) + inv_freq_interp * ramp
        attn_factor = 0.1 * math.log(self.yarn_scale) + 1.0
        return inv_freq, attn_factor

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cos_cached is None
            or self._sin_cached is None
            or seq_len > self._cached_seq_len
            or self._cos_cached.device != device
        ):
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)
            self._cos_cached = emb.cos() * self.attention_factor
            self._sin_cached = emb.sin() * self.attention_factor
            self._cached_seq_len = seq_len
        return (
            self._cos_cached[:seq_len].to(dtype=dtype),
            self._sin_cached[:seq_len].to(dtype=dtype),
        )


def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to `x` of shape `(B, H, T, D)` using `cos, sin` of shape `(T, D)`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    return (x * cos_b) + (rotated * sin_b)


def build_sliding_window_mask(
    seq_len: int,
    window: int,
    device: torch.device,
) -> torch.Tensor:
    """Build boolean causal sliding-window mask of shape `(1, 1, T, T)`.

    `True` indicates an allowed attention position: `0 <= (q - k) < window`.
    """
    pos = torch.arange(seq_len, device=device)
    diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # (T, T): q - k
    mask = (diff >= 0) & (diff < window)
    return mask.unsqueeze(0).unsqueeze(0)


def scaled_dot_product_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sliding_window: int | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute causal (or causal sliding-window) GQA attention via PyTorch SDPA."""
    B, H_q, T, _ = q.shape
    H_kv = k.shape[1]
    if H_q != H_kv:
        repeats = H_q // H_kv
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)

    if sliding_window is None or sliding_window >= T:
        if attn_mask is None:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

    mask = attn_mask if attn_mask is not None else build_sliding_window_mask(T, sliding_window, q.device)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GQAAttention(nn.Module):
    """Grouped Query Attention with per-head QK-RMSNorm, RoPE, and optional sliding window."""

    def __init__(self, config: MainlineConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.sliding_window = None if config.is_global_layer(layer_idx) else config.sliding_window

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        swa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        mask = None if self.sliding_window is None else swa_mask
        out = scaled_dot_product_gqa(q, k, v, sliding_window=self.sliding_window, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """Standard Pre-RMSNorm decoder block (GQA + SwiGLU)."""

    def __init__(self, config: MainlineConfig, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.self_attn = GQAAttention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config.d_model, config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        swa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, swa_mask=swa_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


def compute_weighted_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    role_ids: torch.Tensor | None = None,
    role_weights: Sequence[float] | None = None,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Compute (optionally role-weighted and chunked) cross-entropy loss.

    When `chunk_size` is set, projects hidden states in token chunks to avoid materializing
    a giant `(B * T, vocab_size)` logit tensor during 16K/32K training.
    """
    flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_t = targets.reshape(-1).long()
    flat_r = role_ids.reshape(-1).long() if role_ids is not None else None
    n_tokens = flat_h.shape[0]

    w_table: torch.Tensor | None = None
    if flat_r is not None and role_weights is not None:
        w_table = torch.tensor(list(role_weights), device=hidden_states.device, dtype=torch.float32)

    step = n_tokens if (chunk_size is None or chunk_size <= 0 or chunk_size >= n_tokens) else chunk_size
    total_loss = hidden_states.new_zeros((), dtype=torch.float32)
    total_weight = hidden_states.new_zeros((), dtype=torch.float32)

    for start in range(0, n_tokens, step):
        end = min(start + step, n_tokens)
        logits_chunk = F.linear(flat_h[start:end], lm_head_weight).float()
        t_chunk = flat_t[start:end]
        valid = t_chunk != -100
        if not valid.any():
            continue
        per_tok = F.cross_entropy(logits_chunk, t_chunk, reduction="none", ignore_index=-100)
        if w_table is not None and flat_r is not None:
            weights = w_table[flat_r[start:end]] * valid.float()
        else:
            weights = valid.float()
        total_loss = total_loss + (per_tok * weights).sum()
        total_weight = total_weight + weights.sum()

    return total_loss / total_weight.clamp_min(1e-8)


class MiniSWEMainlineModel(nn.Module):
    """MiniSWE 340M mainline decoder-only language model."""

    def __init__(self, config: MainlineConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TransformerBlock(config, idx) for idx in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            dim=config.head_dim,
            base=config.rope_theta,
            yarn_scale=config.yarn_scale,
            original_max_position_embeddings=config.original_max_position_embeddings,
            beta_fast=config.yarn_beta_fast,
            beta_slow=config.yarn_beta_slow,
        )
        if config.tie_word_embeddings:
            self.lm_head: nn.Linear | None = None
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2*n_layers) for deep pre-norm stability.
        residual_std = config.initializer_range / math.sqrt(2.0 * config.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    @property
    def output_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def count_parameters(self) -> dict[str, int]:
        """Return exact embedding, non-embedding, and total parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed_tokens.weight.numel()
        if self.lm_head is not None:
            emb += self.lm_head.weight.numel()
        non_emb = total - emb
        return {
            "non_embedding": non_emb,
            "embedding": emb,
            "total": total,
        }

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(T, device=x.device, dtype=x.dtype)

        swa_mask: torch.Tensor | None = None
        if self.config.sliding_window is not None and self.config.sliding_window < T:
            swa_mask = build_sliding_window_mask(T, self.config.sliding_window, x.device)

        for layer in self.layers:
            if self.config.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, cos, sin, swa_mask, use_reentrant=False)
            else:
                x = layer(x, cos, sin, swa_mask=swa_mask)
        return self.norm(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        role_ids: torch.Tensor | None = None,
        role_weights: Sequence[float] | None = None,
        chunk_size: int | None = None,
        return_logits: bool | None = None,
    ) -> dict[str, Any]:
        hidden = self.forward_hidden(input_ids)
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None

        if return_logits is None:
            return_logits = (targets is None) or (chunk_size is None)

        if targets is not None and chunk_size is not None and not return_logits:
            loss = compute_weighted_lm_loss(
                hidden,
                self.output_weight,
                targets,
                role_ids=role_ids,
                role_weights=role_weights,
                chunk_size=chunk_size,
            )
        else:
            if return_logits:
                logits = F.linear(hidden, self.output_weight)
            if targets is not None:
                loss = compute_weighted_lm_loss(
                    hidden,
                    self.output_weight,
                    targets,
                    role_ids=role_ids,
                    role_weights=role_weights,
                    chunk_size=chunk_size,
                )

        return {"logits": logits, "loss": loss}
