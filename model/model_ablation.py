"""Pure PyTorch MiniSWE Architecture Ablation Suite (31.5M A0–A8 & 100.7M Frontier E0–E15).

Backwards-compatible with Stage 0/1 31.5M experiments (`configs/ablation_31m.yaml`, A0–A8)
and upgraded with 2025–2026 frontier single-variable ablations (`configs/ablation_100m.yaml`, E0–E15):
  - E0:  Standard Qwen3-style Dense baseline (100.69M non-emb / 125.86M total)
  - E1:  Uniform loss control (all active tokens weight 1.0)
  - E2:  Muon + AdamW hybrid optimizer
  - E3:  Multi-Token Prediction (MTP, DeepSeek-V3 / Qwen3.5 t+2 training head, zero inference cost)
  - E4:  Gated Attention (Qwen3-Next / Pavlichenko per-head sigmoid output gate, d_ff=1792 exact iso-param)
  - E5:  Pure NoPE (disable RoPE across all layers, Kimi K3 / SWE-PreTrain finding)
  - E6:  Canon-ABCD 4-tap residual causal depthwise short convolutions (Allen-Zhu)
  - E7:  Gemma-4 hybrid attention (3:1 SWA window=1024 + global 25% p-RoPE + top-4 Shared KV, d_ff=2080)
  - E8:  Qwen3.5 hybrid linear attention (3:1 chunkwise WY Gated DeltaNet + global GQA, d_ff=1600)
  - E9:  Multi-Head Block Attention Residuals (Kimi 2026 Block AttnRes, 4 depth heads, block_size=4)
  - E10: DeepSeek-V4 mHC (4-stream Manifold-Constrained Hyper-Connections via Sinkhorn-Knopp, d_ff=1984)
  - E11: DeepSeek Engram conditional 2/3-gram hashed memory (layers 2 & 6, d_ff=1728)
  - E12: Gemma-4 Per-Layer Embeddings (PLE d_ple=32 gated residual, d_ff=1568 exact iso-total-param)
  - E13: Inkling 2 1-pass benchmark (3:1 SWA + 4-tap K/V conv + Gated Attn + Block AttnRes, d_ff=1792)
  - E14: Weight-shared recurrent Loop x 2 (8 unique layers x 2 passes = 16 eff layers, d_ff=4800)
  - E15: Combinable winning architecture for 16K long-context showdown
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.checkpoint import checkpoint

from model.frontier_modules import (
    CausalResidualShortConv1d,
    EngramModule,
    GatedDeltaNetAttention,
    MHCResidualWrapper,
    PLELayerGate,
    apply_partial_rotary_pos_emb,
)
from model.model_mainline import (
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    apply_rotary_pos_emb,
    build_sliding_window_mask,
    compute_weighted_lm_loss,
    scaled_dot_product_gqa,
)


@dataclass
class AblationConfig:
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    d_ff: int = 1280
    vocab_size: int = 32768
    tie_word_embeddings: bool = True
    qk_norm: bool = True
    rms_norm_eps: float = 1e-6
    use_rope: bool = True
    rope_theta: float = 500000.0
    global_rope_fraction: float = 1.0
    max_position_embeddings: int = 16384
    original_max_position_embeddings: int = 4096
    yarn_scale: float = 1.0
    initializer_range: float = 0.02
    gradient_checkpointing: bool = False

    # Sliding-window attention (A2 / E7 / E13)
    sliding_window: int | None = None
    global_layer_interval: int | None = None

    # Gated Attention (E4 / E13)
    use_gated_attention: bool = False

    # Causal short conv inside attention (A3: qkv, E13 Inkling 2: kv)
    use_short_conv: bool = False
    short_conv_kernel: int = 4
    short_conv_mode: str = "qkv"

    # Allen-Zhu Canon-ABCD residual causal depthwise short convs (E6)
    use_canon_layers: bool = False
    canon_kernel: int = 4

    # Gemma-4 top-layer Shared KV cache (E7)
    use_shared_kv: bool = False
    shared_kv_top_layers: int = 4

    # Qwen3.5 3:1 Hybrid Gated DeltaNet (E8)
    use_gdn: bool = False
    gdn_layer_interval: int = 4
    gdn_chunk_size: int = 64

    # Kimi 2026 Block Attention Residuals (A4 single-head / E9 multi-head)
    use_block_attnres: bool = False
    attnres_block_size: int = 3
    attnres_num_heads: int = 1

    # DeepSeek-V4 Manifold-Constrained Hyper-Connections (E10)
    use_mhc: bool = False
    mhc_streams: int = 4
    mhc_sinkhorn_iters: int = 20

    # DeepSeek Engram conditional N-gram memory (E11)
    use_engram: bool = False
    engram_layers: tuple[int, ...] = (2, 6)
    engram_num_heads: int = 4
    engram_head_dim: int = 64
    engram_table_size: int = 21377

    # Gemma-4 Per-Layer Embeddings (E12)
    use_ple: bool = False
    ple_dim: int = 32

    # Multi-Token Prediction training head (E3)
    use_mtp: bool = False
    mtp_loss_weight: float = 0.3

    # Weight-shared recurrent loop (A5 / E14)
    loop_num_passes: int = 1

    # Multi-head Latent Attention (A6)
    use_mla: bool = False
    mla_kv_lora_rank: int = 128
    mla_q_lora_rank: int = 256
    mla_qk_nope_head_dim: int = 48
    mla_qk_rope_head_dim: int = 16
    mla_v_head_dim: int = 64

    # Experiment metadata (used by training loop for A1/A7/E1/E2)
    experiment_id: str = "A0"
    uniform_loss: bool = False
    optimizer: str = "adamw"

    def __post_init__(self) -> None:
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.loop_num_passes < 1:
            raise ValueError("loop_num_passes must be >= 1")
        if self.use_block_attnres and self.use_mhc:
            raise ValueError("use_block_attnres and use_mhc both replace residual topology and cannot be enabled together")
        if self.use_block_attnres:
            if self.attnres_block_size < 1:
                raise ValueError("attnres_block_size must be >= 1")
            if self.d_model % self.attnres_num_heads != 0:
                raise ValueError(f"d_model ({self.d_model}) must be divisible by attnres_num_heads ({self.attnres_num_heads})")
        if self.use_mla and self.mla_qk_rope_head_dim % 2 != 0:
            raise ValueError("mla_qk_rope_head_dim must be even for RoPE")
        if self.short_conv_mode not in ("qkv", "kv"):
            raise ValueError(f"short_conv_mode must be 'qkv' or 'kv', got {self.short_conv_mode!r}")
        if not (0.0 <= self.global_rope_fraction <= 1.0):
            raise ValueError(f"global_rope_fraction must be in [0, 1], got {self.global_rope_fraction}")
        if self.use_shared_kv and (self.use_mla or self.use_gdn or self.loop_num_passes > 1):
            raise ValueError("use_shared_kv requires standard GQA without MLA, GDN, or recurrent looping")
        if isinstance(self.engram_layers, list):
            self.engram_layers = tuple(int(x) for x in self.engram_layers)

    @property
    def effective_n_layers(self) -> int:
        return self.n_layers * self.loop_num_passes

    @property
    def global_rope_dim(self) -> int:
        if not self.use_rope:
            return 0
        raw_dim = int(round(self.head_dim * self.global_rope_fraction))
        return max(0, min(self.head_dim, (raw_dim // 2) * 2))

    def is_global_layer(self, effective_layer_idx: int) -> bool:
        if self.use_gdn:
            return ((effective_layer_idx + 1) % max(self.gdn_layer_interval, 1)) == 0
        if self.sliding_window is None or self.sliding_window <= 0:
            return True
        if self.global_layer_interval is None or self.global_layer_interval <= 0:
            return False
        return ((effective_layer_idx + 1) % self.global_layer_interval) == 0

    def is_gdn_layer(self, layer_idx: int) -> bool:
        if not self.use_gdn:
            return False
        return ((layer_idx + 1) % max(self.gdn_layer_interval, 1)) != 0

    def is_kv_consumer_layer(self, layer_idx: int) -> bool:
        if not self.use_shared_kv or self.shared_kv_top_layers <= 0:
            return False
        return layer_idx >= max(1, self.n_layers - self.shared_kv_top_layers)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AblationConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        m = raw.get("model", raw)
        t = raw.get("training", {})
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
            use_rope=bool(m.get("use_rope", True)),
            rope_theta=float(m.get("rope_theta", 500000.0)),
            global_rope_fraction=float(m.get("global_rope_fraction", 1.0)),
            sliding_window=m.get("sliding_window", None),
            global_layer_interval=m.get("global_layer_interval", None),
            use_gated_attention=bool(m.get("use_gated_attention", False)),
            use_short_conv=bool(m.get("use_short_conv", False)),
            short_conv_kernel=int(m.get("short_conv_kernel", 4)),
            short_conv_mode=str(m.get("short_conv_mode", "qkv")),
            use_canon_layers=bool(m.get("use_canon_layers", False)),
            canon_kernel=int(m.get("canon_kernel", 4)),
            use_shared_kv=bool(m.get("use_shared_kv", False)),
            shared_kv_top_layers=int(m.get("shared_kv_top_layers", 4)),
            use_gdn=bool(m.get("use_gdn", False)),
            gdn_layer_interval=int(m.get("gdn_layer_interval", 4)),
            gdn_chunk_size=int(m.get("gdn_chunk_size", 64)),
            use_block_attnres=bool(m.get("use_block_attnres", False)),
            attnres_block_size=int(m.get("attnres_block_size", 3)),
            attnres_num_heads=int(m.get("attnres_num_heads", 1)),
            use_mhc=bool(m.get("use_mhc", False)),
            mhc_streams=int(m.get("mhc_streams", 4)),
            mhc_sinkhorn_iters=int(m.get("mhc_sinkhorn_iters", 20)),
            use_engram=bool(m.get("use_engram", False)),
            engram_layers=tuple(int(x) for x in m.get("engram_layers", (2, 6))),
            engram_num_heads=int(m.get("engram_num_heads", 4)),
            engram_head_dim=int(m.get("engram_head_dim", 64)),
            engram_table_size=int(m.get("engram_table_size", 21377)),
            use_ple=bool(m.get("use_ple", False)),
            ple_dim=int(m.get("ple_dim", 32)),
            use_mtp=bool(m.get("use_mtp", False)),
            mtp_loss_weight=float(m.get("mtp_loss_weight", 0.3)),
            loop_num_passes=int(m.get("loop_num_passes", 1)),
            use_mla=bool(m.get("use_mla", False)),
            optimizer=str(t.get("optimizer", "adamw")),
        )

    @classmethod
    def for_experiment(
        cls,
        exp_id: str,
        yaml_path: str | Path | None = None,
    ) -> "AblationConfig":
        """Build an iso-parameter config for 31.5M (A0..A7) or 100.7M frontier (E0..E14) experiments."""
        exp = exp_id.strip().upper()
        if yaml_path is None:
            yaml_path = "configs/ablation_100m.yaml" if exp.startswith("E") else "configs/ablation_31m.yaml"
        cfg = cls.from_yaml(yaml_path)
        cfg.experiment_id = exp

        # --- Legacy 31.5M Stage 0/1 Suite (A0..A7) ---
        if exp == "A0":
            pass
        elif exp == "A1":
            cfg.uniform_loss = True
        elif exp == "A2":
            cfg.sliding_window = 1024
            cfg.global_layer_interval = 6
        elif exp == "A3":
            cfg.use_short_conv = True
            cfg.short_conv_kernel = 4
            cfg.short_conv_mode = "qkv"
        elif exp == "A4":
            cfg.use_block_attnres = True
            cfg.attnres_block_size = 3
            cfg.attnres_num_heads = 1
        elif exp == "A5":
            cfg.n_layers = 6
            cfg.loop_num_passes = 2
            cfg.d_ff = 3008  # 31.66M non-embedding (+0.6% vs A0's 31.47M)
        elif exp == "A6":
            cfg.use_mla = True
            cfg.d_ff = 1248  # +0.3% vs A0
        elif exp == "A7":
            cfg.optimizer = "muon+adamw"

        # --- Upgraded 100.7M Frontier Architecture Suite (E0..E14) ---
        elif exp == "E0":
            pass
        elif exp == "E1":
            cfg.uniform_loss = True
        elif exp == "E2":
            cfg.optimizer = "muon+adamw"
        elif exp == "E3":
            cfg.use_mtp = True
            cfg.mtp_loss_weight = 0.3
        elif exp == "E4":
            # Per-head sigmoid output gate adds d_model*q_dim per layer; d_ff 2048 -> 1792 = exact 0 param diff.
            cfg.use_gated_attention = True
            cfg.d_ff = 1792
        elif exp == "E5":
            cfg.use_rope = False
        elif exp == "E6":
            cfg.use_canon_layers = True
            cfg.canon_kernel = 4
        elif exp == "E7":
            # Gemma-4 style: 3:1 SWA (window=1024) + global 25% p-RoPE + top-4 Shared KV Cache.
            cfg.sliding_window = 1024
            cfg.global_layer_interval = 4
            cfg.global_rope_fraction = 0.25
            cfg.use_shared_kv = True
            cfg.shared_kv_top_layers = 4
            cfg.d_ff = 2080  # ~100.30M non-emb (-0.39% vs E0)
        elif exp == "E8":
            # Qwen3.5 style: 3:1 chunkwise WY Gated DeltaNet + global GQA; d_ff=1600 -> ~101.02M (+0.33%).
            cfg.use_gdn = True
            cfg.gdn_layer_interval = 4
            cfg.gdn_chunk_size = 64
            cfg.d_ff = 1600
        elif exp == "E9":
            # Kimi 2026 Multi-Head Block AttnRes (4 depth heads, block_size=4).
            cfg.use_block_attnres = True
            cfg.attnres_block_size = 4
            cfg.attnres_num_heads = 4
        elif exp == "E10":
            # DeepSeek-V4 mHC 4-stream Sinkhorn-Knopp Birkhoff residual; d_ff=1984 -> ~100.79M (+0.10%).
            cfg.use_mhc = True
            cfg.mhc_streams = 4
            cfg.mhc_sinkhorn_iters = 20
            cfg.d_ff = 1984
        elif exp == "E11":
            # DeepSeek Engram at layers 2 & 6 (4 heads x 21377 x 64); d_ff=1728 -> ~100.64M (-0.05%).
            cfg.use_engram = True
            cfg.engram_layers = (2, 6)
            cfg.engram_num_heads = 4
            cfg.engram_head_dim = 64
            cfg.engram_table_size = 21377
            cfg.d_ff = 1728
        elif exp == "E12":
            # Gemma-4 Per-Layer Embeddings (d_ple=32); d_ff=1568 -> ~100.57M non-main-emb / 125.74M total (-0.09%).
            cfg.use_ple = True
            cfg.ple_dim = 32
            cfg.d_ff = 1568
        elif exp == "E13":
            # Inkling 2 1-pass benchmark (SWE-PreTrain #1): 3:1 SWA + 4-tap K/V conv + Gated Attn + Block AttnRes.
            cfg.sliding_window = 1024
            cfg.global_layer_interval = 4
            cfg.use_short_conv = True
            cfg.short_conv_kernel = 4
            cfg.short_conv_mode = "kv"
            cfg.use_gated_attention = True
            cfg.use_block_attnres = True
            cfg.attnres_block_size = 4
            cfg.attnres_num_heads = 1
            cfg.d_ff = 1792  # ~100.78M non-emb (+0.09%)
        elif exp == "E14":
            # Weight-shared recurrent loop: 8 unique layers x 2 passes = 16 eff layers; d_ff=4800 -> ~101.07M (+0.38%).
            cfg.n_layers = 8
            cfg.loop_num_passes = 2
            cfg.d_ff = 4800
        else:
            raise ValueError(
                f"Unknown ablation experiment ID: {exp_id!r} (expected A0..A7 or E0..E14; use A8/E15 for custom combos)"
            )
        return cfg


class CausalShortConv1d(nn.Module):
    """Strictly causal depthwise 1D short convolution (left-padded by `kernel_size - 1`)."""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=False,
        )
        self.reset_identity_init()

    def reset_identity_init(self) -> None:
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        if self.kernel_size > 1:
            x_t = F.pad(x_t, (self.kernel_size - 1, 0))
        out = self.conv(x_t).transpose(1, 2)
        return F.silu(out)


class AblationGQAAttention(nn.Module):
    """GQA supporting sliding window, short conv, Canon-B, Gated Attention, NoPE/p-RoPE, and Shared KV."""

    def __init__(self, config: AblationConfig, layer_idx: int, *, shares_kv: bool = False) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.use_rope = config.use_rope
        self.use_short_conv = config.use_short_conv
        self.short_conv_mode = config.short_conv_mode
        self.use_canon_layers = config.use_canon_layers
        self.use_gated_attention = config.use_gated_attention
        self.shares_kv = shares_kv

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, q_dim, bias=False)
        if not shares_kv:
            self.k_proj: nn.Linear | None = nn.Linear(config.d_model, kv_dim, bias=False)
            self.v_proj: nn.Linear | None = nn.Linear(config.d_model, kv_dim, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None
        self.o_proj = nn.Linear(q_dim, config.d_model, bias=False)

        if self.use_gated_attention:
            self.g_proj: nn.Linear | None = nn.Linear(config.d_model, q_dim, bias=False)
        else:
            self.g_proj = None

        if self.use_short_conv:
            k = config.short_conv_kernel
            self.q_conv: CausalShortConv1d | None = (
                CausalShortConv1d(q_dim, kernel_size=k) if self.short_conv_mode == "qkv" else None
            )
            self.k_conv: CausalShortConv1d | None = (
                CausalShortConv1d(kv_dim, kernel_size=k) if not shares_kv else None
            )
            self.v_conv: CausalShortConv1d | None = (
                CausalShortConv1d(kv_dim, kernel_size=k) if not shares_kv else None
            )
        else:
            self.q_conv = None
            self.k_conv = None
            self.v_conv = None

        if self.use_canon_layers:
            ck = config.canon_kernel
            self.canon_q: CausalResidualShortConv1d | None = CausalResidualShortConv1d(q_dim, kernel_size=ck)
            self.canon_k: CausalResidualShortConv1d | None = (
                CausalResidualShortConv1d(kv_dim, kernel_size=ck) if not shares_kv else None
            )
            self.canon_v: CausalResidualShortConv1d | None = (
                CausalResidualShortConv1d(kv_dim, kernel_size=ck) if not shares_kv else None
            )
        else:
            self.canon_q = None
            self.canon_k = None
            self.canon_v = None

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if (config.qk_norm and not shares_kv) else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        *,
        sliding_window: int | None = None,
        swa_mask: torch.Tensor | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_proj(x)
        if self.q_conv is not None:
            q = self.q_conv(q)
        if self.canon_q is not None:
            q = self.canon_q(q)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.use_rope and cos is not None and sin is not None:
            q = apply_partial_rotary_pos_emb(q, cos, sin)

        if self.shares_kv:
            if shared_kv is None:
                raise RuntimeError(f"Layer {self.layer_idx} configured with shares_kv=True did not receive shared_kv.")
            k, v = shared_kv
        else:
            assert self.k_proj is not None and self.v_proj is not None
            k = self.k_proj(x)
            v = self.v_proj(x)
            if self.k_conv is not None and self.v_conv is not None:
                k = self.k_conv(k)
                v = self.v_conv(v)
            if self.canon_k is not None and self.canon_v is not None:
                k = self.canon_k(k)
                v = self.canon_v(v)
            k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.k_norm is not None:
                k = self.k_norm(k)
            if self.use_rope and cos is not None and sin is not None:
                k = apply_partial_rotary_pos_emb(k, cos, sin)

        mask = None if sliding_window is None else swa_mask
        out = scaled_dot_product_gqa(q, k, v, sliding_window=sliding_window, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        if self.g_proj is not None:
            out = out * torch.sigmoid(self.g_proj(x))
        proj_out = self.o_proj(out)
        if return_kv:
            return proj_out, (k, v)
        return proj_out


class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V2/V3 style Multi-head Latent Attention (MLA) with decoupled RoPE (A6)."""

    def __init__(self, config: AblationConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.kv_lora_rank = config.mla_kv_lora_rank
        self.q_lora_rank = config.mla_q_lora_rank
        self.qk_nope_head_dim = config.mla_qk_nope_head_dim
        self.qk_rope_head_dim = config.mla_qk_rope_head_dim
        self.v_head_dim = config.mla_v_head_dim
        self.use_rope = config.use_rope

        self.q_a_proj = nn.Linear(config.d_model, self.q_lora_rank, bias=False)
        self.q_a_norm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            self.q_lora_rank,
            self.n_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim),
            bias=False,
        )

        self.kv_a_proj_with_mqa = nn.Linear(
            config.d_model,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
        )
        self.kv_a_norm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.n_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(self.n_heads * self.v_head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        *,
        sliding_window: int | None = None,
        swa_mask: torch.Tensor | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor:
        del shared_kv, return_kv
        B, T, _ = x.shape
        q_latent = self.q_a_norm(self.q_a_proj(x))
        q_full = self.q_b_proj(q_latent).view(
            B, T, self.n_heads, self.qk_nope_head_dim + self.qk_rope_head_dim
        ).transpose(1, 2)
        q_nope, q_rope = torch.split(q_full, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        c_kv, k_rope = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        c_kv = self.kv_a_norm(c_kv)

        kv_up = self.kv_b_proj(c_kv).view(
            B, T, self.n_heads, self.qk_nope_head_dim + self.v_head_dim
        ).transpose(1, 2)
        k_nope, v = torch.split(kv_up, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_rope = k_rope.view(B, 1, T, self.qk_rope_head_dim)
        if self.use_rope and cos is not None and sin is not None:
            q_rope = apply_rotary_pos_emb(q_rope, cos, sin)
            k_rope = apply_rotary_pos_emb(k_rope, cos, sin)
        k_rope = k_rope.expand(B, self.n_heads, T, self.qk_rope_head_dim)

        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope], dim=-1)

        mask = None if sliding_window is None else swa_mask
        out = scaled_dot_product_gqa(q, k, v, sliding_window=sliding_window, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.v_head_dim)
        return self.o_proj(out)


class BlockAttnResMixer(nn.Module):
    """Depth-wise attention over completed block representations and current partial block (Kimi 2026).

    Supports single-head (`num_heads=1`, A4) and multi-head (`num_heads>1`, E9 MHAR).
    """

    def __init__(self, d_model: int, eps: float = 1e-6, num_heads: int = 1) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        if num_heads == 1:
            self.key_norm = RMSNorm(d_model, eps=eps)
            self.query = nn.Parameter(torch.zeros(d_model))
        else:
            self.key_norm = RMSNorm(self.head_dim, eps=eps)
            self.query = nn.Parameter(torch.zeros(num_heads, self.head_dim))

    def forward(self, blocks: list[torch.Tensor], partial: torch.Tensor | None) -> torch.Tensor:
        sources = blocks if partial is None else [*blocks, partial]
        if len(sources) == 1:
            return sources[0]
        v = torch.stack(sources, dim=0)  # (S, B, T, D)
        if self.num_heads == 1:
            k = self.key_norm(v)
            logits = torch.einsum("d,sbtd->sbt", self.query.to(k.dtype), k).float()
            weights = F.softmax(logits, dim=0).to(v.dtype)
            return torch.einsum("sbt,sbtd->btd", weights, v)

        S, B, T, D = v.shape
        v_h = v.view(S, B, T, self.num_heads, self.head_dim)
        k_h = self.key_norm(v_h)
        logits = torch.einsum("hd,sbthd->sbth", self.query.to(k_h.dtype), k_h).float()
        weights = F.softmax(logits, dim=0).to(v_h.dtype)
        out = torch.einsum("sbth,sbthd->bthd", weights, v_h)
        return out.reshape(B, T, D)


class CanonSwiGLU(nn.Module):
    """SwiGLU with Allen-Zhu Canon-D residual causal short conv on the gated activation."""

    def __init__(self, d_model: int, d_ff: int, canon_kernel: int = 4) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.canon_d = CausalResidualShortConv1d(d_ff, kernel_size=canon_kernel)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(self.canon_d(h))


class AblationTransformerBlock(nn.Module):
    """Unified decoder block supporting GQA / GDN / MLA, Canon-ABCD, Shared KV, PLE, and AttnRes/mHC."""

    def __init__(self, config: AblationConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_gdn = config.is_gdn_layer(layer_idx)
        self.shares_kv = config.is_kv_consumer_layer(layer_idx)
        self.input_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.canon_a = (
            CausalResidualShortConv1d(config.d_model, kernel_size=config.canon_kernel)
            if config.use_canon_layers
            else None
        )

        if self.is_gdn:
            self.self_attn: nn.Module = GatedDeltaNetAttention(
                config.d_model,
                config.n_heads,
                config.head_dim,
                conv_kernel=config.short_conv_kernel,
                chunk_size=config.gdn_chunk_size,
                rms_norm_eps=config.rms_norm_eps,
            )
        elif config.use_mla:
            self.self_attn = MultiHeadLatentAttention(config, layer_idx)
        else:
            self.self_attn = AblationGQAAttention(config, layer_idx, shares_kv=self.shares_kv)

        self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.canon_c = (
            CausalResidualShortConv1d(config.d_model, kernel_size=config.canon_kernel)
            if config.use_canon_layers
            else None
        )
        if config.use_canon_layers:
            self.mlp: nn.Module = CanonSwiGLU(config.d_model, config.d_ff, canon_kernel=config.canon_kernel)
        else:
            self.mlp = SwiGLU(config.d_model, config.d_ff)

        self.ple_gate = (
            PLELayerGate(config.d_model, ple_dim=config.ple_dim, rms_norm_eps=config.rms_norm_eps)
            if config.use_ple
            else None
        )

    def attn_sublayer(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        *,
        sliding_window: int | None = None,
        swa_mask: torch.Tensor | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h = self.input_layernorm(x)
        if self.canon_a is not None:
            h = self.canon_a(h)
        if self.is_gdn:
            return self.self_attn(h)
        return self.self_attn(
            h,
            cos,
            sin,
            sliding_window=sliding_window,
            swa_mask=swa_mask,
            shared_kv=shared_kv,
            return_kv=return_kv,
        )

    def mlp_sublayer(self, x: torch.Tensor) -> torch.Tensor:
        h = self.post_attention_layernorm(x)
        if self.canon_c is not None:
            h = self.canon_c(h)
        return self.mlp(h)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        *,
        sliding_window: int | None = None,
        swa_mask: torch.Tensor | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        ple_vec: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_res = self.attn_sublayer(
            x,
            cos,
            sin,
            sliding_window=sliding_window,
            swa_mask=swa_mask,
            shared_kv=shared_kv,
            return_kv=return_kv,
        )
        produced_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        if return_kv and isinstance(attn_res, tuple):
            attn_out, produced_kv = attn_res
        else:
            attn_out = attn_res  # type: ignore[assignment]
        x = x + attn_out
        x = x + self.mlp_sublayer(x)
        if self.ple_gate is not None and ple_vec is not None:
            x = self.ple_gate(x, ple_vec)
        if return_kv and produced_kv is not None:
            return x, produced_kv
        return x


class MTPHead(nn.Module):
    """DeepSeek-V3 / Qwen3.5 style 1-step Multi-Token Prediction (t+2) auxiliary training head (E3)."""

    def __init__(self, config: AblationConfig) -> None:
        super().__init__()
        self.h_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.e_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        # Single clean standard Transformer block for predicting t+2 hidden state.
        mtp_block_cfg = dataclasses.replace(
            config,
            n_layers=1,
            sliding_window=None,
            global_layer_interval=None,
            use_gdn=False,
            use_shared_kv=False,
            use_block_attnres=False,
            use_mhc=False,
            use_engram=False,
            use_ple=False,
            use_mtp=False,
            loop_num_passes=1,
        )
        self.block = AblationTransformerBlock(mtp_block_cfg, layer_idx=0)
        self.out_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

    def forward(
        self,
        prev_hidden: torch.Tensor,
        next_token_embed: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        fused = torch.cat((self.h_norm(prev_hidden), self.e_norm(next_token_embed)), dim=-1)
        x = self.proj(fused)
        x = self.block(x, cos, sin, sliding_window=None, swa_mask=None)
        return self.out_norm(x)


class MiniSWEAblationModel(nn.Module):
    """Pluggable MiniSWE architecture ablation model covering 31.5M (A0–A8) and 100.7M (E0–E15)."""

    def __init__(self, config: AblationConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([AblationTransformerBlock(config, idx) for idx in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)

        # Rotary embeddings (supporting full RoPE, partial global RoPE, and NoPE).
        rope_dim = config.mla_qk_rope_head_dim if config.use_mla else config.head_dim
        self.rotary_emb: RotaryEmbedding | None = (
            RotaryEmbedding(
                dim=rope_dim,
                base=config.rope_theta,
                yarn_scale=config.yarn_scale,
                original_max_position_embeddings=config.original_max_position_embeddings,
            )
            if config.use_rope
            else None
        )
        g_rope_dim = config.global_rope_dim
        if config.use_rope and not config.use_mla and 0 < g_rope_dim < config.head_dim:
            self.global_rotary_emb: RotaryEmbedding | None = RotaryEmbedding(
                dim=g_rope_dim,
                base=config.rope_theta,
                yarn_scale=config.yarn_scale,
                original_max_position_embeddings=config.original_max_position_embeddings,
            )
        else:
            self.global_rotary_emb = None

        # Optional per-pass step embedding for weight-shared recurrent looping (A5 / E14).
        if config.loop_num_passes > 1:
            self.loop_pass_embed: nn.Parameter | None = nn.Parameter(torch.zeros(config.loop_num_passes, config.d_model))
        else:
            self.loop_pass_embed = None

        # Optional Block Attention Residuals mixers (A4 single-head / E9 multi-head).
        if config.use_block_attnres:
            n_eff = config.effective_n_layers
            self.attn_res_mixers: nn.ModuleList | None = nn.ModuleList(
                [
                    BlockAttnResMixer(config.d_model, eps=config.rms_norm_eps, num_heads=config.attnres_num_heads)
                    for _ in range(max(n_eff - 1, 0))
                ]
            )
            self.mlp_res_mixers: nn.ModuleList | None = nn.ModuleList(
                [
                    BlockAttnResMixer(config.d_model, eps=config.rms_norm_eps, num_heads=config.attnres_num_heads)
                    for _ in range(n_eff)
                ]
            )
            self.final_res_mixer: BlockAttnResMixer | None = BlockAttnResMixer(
                config.d_model, eps=config.rms_norm_eps, num_heads=config.attnres_num_heads
            )
        else:
            self.attn_res_mixers = None
            self.mlp_res_mixers = None
            self.final_res_mixer = None

        # Optional DeepSeek-V4 mHC 4-stream wrappers (E10).
        if config.use_mhc:
            n_eff = config.effective_n_layers
            self.mhc_attn_wrappers: nn.ModuleList | None = nn.ModuleList(
                [
                    MHCResidualWrapper(
                        config.d_model,
                        n_streams=config.mhc_streams,
                        sinkhorn_iters=config.mhc_sinkhorn_iters,
                        rms_norm_eps=config.rms_norm_eps,
                    )
                    for _ in range(n_eff)
                ]
            )
            self.mhc_mlp_wrappers: nn.ModuleList | None = nn.ModuleList(
                [
                    MHCResidualWrapper(
                        config.d_model,
                        n_streams=config.mhc_streams,
                        sinkhorn_iters=config.mhc_sinkhorn_iters,
                        rms_norm_eps=config.rms_norm_eps,
                    )
                    for _ in range(n_eff)
                ]
            )
        else:
            self.mhc_attn_wrappers = None
            self.mhc_mlp_wrappers = None

        # Optional DeepSeek Engram conditional N-gram memory (E11).
        if config.use_engram:
            valid_eng = sorted({idx for idx in config.engram_layers if 0 <= idx < config.effective_n_layers})
            self.engram_modules: nn.ModuleDict | None = nn.ModuleDict(
                {
                    str(idx): EngramModule(
                        config.d_model,
                        num_heads=config.engram_num_heads,
                        head_dim=config.engram_head_dim,
                        table_size=config.engram_table_size,
                        rms_norm_eps=config.rms_norm_eps,
                    )
                    for idx in valid_eng
                }
            )
        else:
            self.engram_modules = None

        # Optional Gemma-4 Per-Layer Embeddings table (E12).
        if config.use_ple:
            self.ple_embed: nn.Embedding | None = nn.Embedding(
                config.vocab_size, config.effective_n_layers * config.ple_dim
            )
        else:
            self.ple_embed = None

        # Optional Multi-Token Prediction training head (E3, discarded at inference).
        self.mtp_head: MTPHead | None = MTPHead(config) if config.use_mtp else None

        if config.tie_word_embeddings:
            self.lm_head: nn.Linear | None = None
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        self._apply_special_inits()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _apply_special_inits(self) -> None:
        """Re-apply careful initializations after generic `self.apply(_init_weights)`."""
        residual_std = self.config.initializer_range / math.sqrt(2.0 * self.config.effective_n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)
            if isinstance(layer.self_attn, AblationGQAAttention):
                for conv_mod in (layer.self_attn.q_conv, layer.self_attn.k_conv, layer.self_attn.v_conv):
                    if conv_mod is not None:
                        conv_mod.reset_identity_init()
                for c_mod in (layer.self_attn.canon_q, layer.self_attn.canon_k, layer.self_attn.canon_v):
                    if c_mod is not None:
                        c_mod.reset_identity_init()
            elif isinstance(layer.self_attn, GatedDeltaNetAttention):
                layer.self_attn.reset_decay_parameters()
            if layer.canon_a is not None:
                layer.canon_a.reset_identity_init()
            if layer.canon_c is not None:
                layer.canon_c.reset_identity_init()
            if isinstance(layer.mlp, CanonSwiGLU):
                layer.mlp.canon_d.reset_identity_init()
            if layer.ple_gate is not None:
                layer.ple_gate.reset_ple_parameters()

        if self.attn_res_mixers is not None and self.mlp_res_mixers is not None and self.final_res_mixer is not None:
            for mixer in (*self.attn_res_mixers, *self.mlp_res_mixers, self.final_res_mixer):
                nn.init.zeros_(mixer.query)
        if self.mhc_attn_wrappers is not None and self.mhc_mlp_wrappers is not None:
            for w in (*self.mhc_attn_wrappers, *self.mhc_mlp_wrappers):
                w.reset_mhc_parameters()
        if self.engram_modules is not None:
            for eng in self.engram_modules.values():
                eng.reset_engram_parameters()
        if self.mtp_head is not None:
            nn.init.normal_(self.mtp_head.block.self_attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(self.mtp_head.block.mlp.down_proj.weight, mean=0.0, std=residual_std)

    @property
    def output_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed_tokens.weight.numel()
        if self.lm_head is not None:
            emb += self.lm_head.weight.numel()
        mtp_params = sum(p.numel() for p in self.mtp_head.parameters()) if self.mtp_head is not None else 0
        ple_emb_params = self.ple_embed.weight.numel() if self.ple_embed is not None else 0
        non_emb = total - emb
        return {
            "non_embedding": non_emb,
            "inference_non_embedding": non_emb - mtp_params,
            "embedding": emb,
            "ple_embedding": ple_emb_params,
            "mtp_head": mtp_params,
            "total": total,
        }

    def _get_layer_rope(
        self,
        eff_idx: int,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        g_cos: torch.Tensor | None,
        g_sin: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.config.use_rope:
            return None, None
        if self.config.is_global_layer(eff_idx) and g_cos is not None and g_sin is not None:
            return g_cos, g_sin
        return cos, sin

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)

        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        g_cos: torch.Tensor | None = None
        g_sin: torch.Tensor | None = None
        if self.rotary_emb is not None:
            cos, sin = self.rotary_emb(T, device=x.device, dtype=x.dtype)
        if self.global_rotary_emb is not None:
            g_cos, g_sin = self.global_rotary_emb(T, device=x.device, dtype=x.dtype)

        swa_mask: torch.Tensor | None = None
        if self.config.sliding_window is not None and self.config.sliding_window < T:
            swa_mask = build_sliding_window_mask(T, self.config.sliding_window, x.device)

        ple_all: torch.Tensor | None = None
        if self.ple_embed is not None:
            ple_all = self.ple_embed(input_ids).view(B, T, self.config.effective_n_layers, self.config.ple_dim)

        # --- Path A: Standard Residual (with optional SWA / Gated Attn / NoPE / Canon / Shared KV / GDN / Engram / PLE / Loop) ---
        if not self.config.use_block_attnres and not self.config.use_mhc:
            eff_idx = 0
            last_swa_kv: tuple[torch.Tensor, torch.Tensor] | None = None
            last_global_kv: tuple[torch.Tensor, torch.Tensor] | None = None

            for p_idx in range(self.config.loop_num_passes):
                if self.loop_pass_embed is not None:
                    x = x + self.loop_pass_embed[p_idx].to(x.dtype)
                for layer in self.layers:
                    if self.engram_modules is not None and str(eff_idx) in self.engram_modules:
                        x = self.engram_modules[str(eff_idx)](x, input_ids)

                    is_glob = self.config.is_global_layer(eff_idx)
                    win = None if is_glob else self.config.sliding_window
                    l_cos, l_sin = self._get_layer_rope(eff_idx, cos, sin, g_cos, g_sin)
                    ple_vec = ple_all[:, :, eff_idx, :] if ple_all is not None else None

                    need_kv_out = self.config.use_shared_kv and not layer.shares_kv
                    kv_in = (last_global_kv if is_glob else last_swa_kv) if layer.shares_kv else None

                    if self.config.gradient_checkpointing and self.training and not need_kv_out:
                        if kv_in is not None:
                            x = checkpoint(
                                lambda h, k_in, v_in, lyr=layer, w=win, lc=l_cos, ls=l_sin, pv=ple_vec: lyr(
                                    h, lc, ls, sliding_window=w, swa_mask=swa_mask, shared_kv=(k_in, v_in), ple_vec=pv
                                ),
                                x,
                                kv_in[0],
                                kv_in[1],
                                use_reentrant=False,
                            )
                        else:
                            x = checkpoint(
                                lambda h, lyr=layer, w=win, lc=l_cos, ls=l_sin, pv=ple_vec: lyr(
                                    h, lc, ls, sliding_window=w, swa_mask=swa_mask, ple_vec=pv
                                ),
                                x,
                                use_reentrant=False,
                            )
                    else:
                        out = layer(
                            x,
                            l_cos,
                            l_sin,
                            sliding_window=win,
                            swa_mask=swa_mask,
                            shared_kv=kv_in,
                            return_kv=need_kv_out,
                            ple_vec=ple_vec,
                        )
                        if need_kv_out:
                            x, produced_kv = out  # type: ignore[misc]
                            if is_glob:
                                last_global_kv = produced_kv
                            else:
                                last_swa_kv = produced_kv
                        else:
                            x = out  # type: ignore[assignment]
                    eff_idx += 1
            return self.norm(x)

        # --- Path B: DeepSeek-V4 mHC 4-Stream Manifold-Constrained Hyper-Connections (E10) ---
        if self.config.use_mhc:
            assert self.mhc_attn_wrappers is not None and self.mhc_mlp_wrappers is not None
            h_streams = x.unsqueeze(-2).expand(B, T, self.config.mhc_streams, self.config.d_model).contiguous()
            eff_idx = 0
            for p_idx in range(self.config.loop_num_passes):
                if self.loop_pass_embed is not None:
                    h_streams = h_streams + self.loop_pass_embed[p_idx].to(x.dtype).view(1, 1, 1, -1)
                for layer in self.layers:
                    is_glob = self.config.is_global_layer(eff_idx)
                    win = None if is_glob else self.config.sliding_window
                    l_cos, l_sin = self._get_layer_rope(eff_idx, cos, sin, g_cos, g_sin)

                    w_attn = self.mhc_attn_wrappers[eff_idx]
                    w_mlp = self.mhc_mlp_wrappers[eff_idx]

                    def _mhc_layer_step(
                        hs: torch.Tensor,
                        lyr: AblationTransformerBlock = layer,
                        wa: MHCResidualWrapper = w_attn,
                        wm: MHCResidualWrapper = w_mlp,
                        w: int | None = win,
                        lc: torch.Tensor | None = l_cos,
                        ls: torch.Tensor | None = l_sin,
                    ) -> torch.Tensor:
                        hp_a, hpo_a, hr_a = wa.compute_gates(hs)
                        u_a = wa.pre_read(hs, hp_a)
                        y_a = lyr.attn_sublayer(u_a, lc, ls, sliding_window=w, swa_mask=swa_mask)
                        hs = wa.post_mix(hs, y_a, hpo_a, hr_a)

                        hp_m, hpo_m, hr_m = wm.compute_gates(hs)
                        u_m = wm.pre_read(hs, hp_m)
                        y_m = lyr.mlp_sublayer(u_m)
                        return wm.post_mix(hs, y_m, hpo_m, hr_m)

                    if self.config.gradient_checkpointing and self.training:
                        h_streams = checkpoint(_mhc_layer_step, h_streams, use_reentrant=False)
                    else:
                        h_streams = _mhc_layer_step(h_streams)
                    eff_idx += 1

            return self.norm(h_streams.mean(dim=-2))

        # --- Path C: Kimi 2026 (Multi-Head) Block Attention Residuals (A4 / E9 / E13) ---
        assert self.attn_res_mixers is not None
        assert self.mlp_res_mixers is not None
        assert self.final_res_mixer is not None

        blocks: list[torch.Tensor] = [x]
        partial: torch.Tensor | None = None
        block_size = self.config.attnres_block_size
        eff_idx = 0

        for p_idx in range(self.config.loop_num_passes):
            if self.loop_pass_embed is not None:
                step_bias = self.loop_pass_embed[p_idx].to(x.dtype)
                if partial is None:
                    blocks[-1] = blocks[-1] + step_bias
                else:
                    partial = partial + step_bias

            for layer in self.layers:
                is_glob = self.config.is_global_layer(eff_idx)
                win = None if is_glob else self.config.sliding_window
                l_cos, l_sin = self._get_layer_rope(eff_idx, cos, sin, g_cos, g_sin)

                if eff_idx == 0:
                    u_attn = blocks[0]
                else:
                    u_attn = self.attn_res_mixers[eff_idx - 1](blocks, partial)

                if self.engram_modules is not None and str(eff_idx) in self.engram_modules:
                    u_attn = self.engram_modules[str(eff_idx)](u_attn, input_ids)

                if self.config.gradient_checkpointing and self.training:
                    delta_attn = checkpoint(
                        lambda h, lyr=layer, w=win, lc=l_cos, ls=l_sin: lyr.attn_sublayer(
                            h, lc, ls, sliding_window=w, swa_mask=swa_mask
                        ),
                        u_attn,
                        use_reentrant=False,
                    )
                else:
                    delta_attn = layer.attn_sublayer(u_attn, l_cos, l_sin, sliding_window=win, swa_mask=swa_mask)
                partial = delta_attn if partial is None else (partial + delta_attn)

                u_mlp = self.mlp_res_mixers[eff_idx](blocks, partial)
                if self.config.gradient_checkpointing and self.training:
                    delta_mlp = checkpoint(lambda h, lyr=layer: lyr.mlp_sublayer(h), u_mlp, use_reentrant=False)
                else:
                    delta_mlp = layer.mlp_sublayer(u_mlp)
                partial = partial + delta_mlp

                eff_idx += 1
                if (eff_idx % block_size) == 0:
                    blocks.append(partial)
                    partial = None

        h_out = self.final_res_mixer(blocks, partial)
        return self.norm(h_out)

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
        loss_main: torch.Tensor | None = None
        loss_mtp: torch.Tensor | None = None
        logits: torch.Tensor | None = None

        if return_logits is None:
            return_logits = (targets is None) or (chunk_size is None)

        effective_weights = role_weights
        if self.config.uniform_loss and role_ids is not None:
            effective_weights = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]

        if targets is not None and chunk_size is not None and not return_logits:
            loss_main = compute_weighted_lm_loss(
                hidden,
                self.output_weight,
                targets,
                role_ids=role_ids,
                role_weights=effective_weights,
                chunk_size=chunk_size,
            )
        else:
            if return_logits:
                logits = F.linear(hidden, self.output_weight)
            if targets is not None:
                loss_main = compute_weighted_lm_loss(
                    hidden,
                    self.output_weight,
                    targets,
                    role_ids=role_ids,
                    role_weights=effective_weights,
                    chunk_size=chunk_size,
                )

        loss = loss_main
        # Auxiliary t+2 Multi-Token Prediction loss (E3); skipped automatically at inference when targets is None.
        if targets is not None and self.mtp_head is not None and input_ids.shape[1] >= 2:
            B, T = input_ids.shape
            prev_hidden = hidden[:, :-1, :]
            t_cur = targets[:, :-1]
            mtp_targets = targets[:, 1:].clone()
            mtp_targets = mtp_targets.masked_fill(t_cur == -100, -100)
            mtp_roles = role_ids[:, 1:] if role_ids is not None else None
            next_embed = self.embed_tokens(t_cur.clamp_min(0))

            mtp_cos: torch.Tensor | None = None
            mtp_sin: torch.Tensor | None = None
            if self.rotary_emb is not None:
                mtp_cos, mtp_sin = self.rotary_emb(T - 1, device=hidden.device, dtype=hidden.dtype)
            mtp_hidden = self.mtp_head(prev_hidden, next_embed, mtp_cos, mtp_sin)
            loss_mtp = compute_weighted_lm_loss(
                mtp_hidden,
                self.output_weight,
                mtp_targets,
                role_ids=mtp_roles,
                role_weights=effective_weights,
                chunk_size=chunk_size,
            )
            assert loss_main is not None
            loss = loss_main + self.config.mtp_loss_weight * loss_mtp

        out: dict[str, Any] = {"logits": logits, "loss": loss}
        if loss_mtp is not None:
            out["loss_main"] = loss_main
            out["loss_mtp"] = loss_mtp
        return out
