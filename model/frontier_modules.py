"""Pure PyTorch 2025–2026 frontier architecture modules for MiniSWE 100M ablations (E3–E14).

All modules are written in clean, torch.compile-friendly pure PyTorch with strict causality,
BF16 stability, and zero custom CUDA extension dependencies:
  - CausalResidualShortConv1d: Allen-Zhu Canon-ABCD zero-initialized residual causal depthwise conv
  - GatedDeltaNetAttention: Qwen3.5 / Yang et al. (ICLR 2025) chunkwise parallel WY Gated DeltaNet
  - MHCResidualWrapper: DeepSeek-V4 4-stream Manifold-Constrained Hyper-Connections (Sinkhorn-Knopp)
  - EngramModule: DeepSeek conditional N-gram hashed memory with context-aware gating
  - PLELayerGate: Gemma-4 Per-Layer Embedding gated residual injection
  - apply_partial_rotary_pos_emb: Gemma-4 / Qwen3.5 Partial RoPE (p-RoPE) helper
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.model_mainline import RMSNorm, apply_rotary_pos_emb


def apply_partial_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to the leading `rot_dim = cos.shape[-1]` channels of `x`, leaving the rest NoPE."""
    rot_dim = cos.shape[-1]
    if rot_dim == x.shape[-1]:
        return apply_rotary_pos_emb(x, cos, sin)
    if rot_dim <= 0:
        return x
    x_rot = apply_rotary_pos_emb(x[..., :rot_dim], cos, sin)
    return torch.cat((x_rot, x[..., rot_dim:]), dim=-1)


class CausalResidualShortConv1d(nn.Module):
    """Allen-Zhu Canon-style strictly causal depthwise 1D residual short conv: `x + conv(x)`.

    Weights are zero-initialized so at step 0 the layer is an exact identity map.
    """

    def __init__(self, channels: int, kernel_size: int = 4, *, apply_silu: bool = False) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.apply_silu = apply_silu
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        if self.kernel_size > 1:
            x_t = F.pad(x_t, (self.kernel_size - 1, 0))
        delta = self.conv(x_t).transpose(1, 2)
        if self.apply_silu:
            delta = F.silu(delta)
        return x + delta


# ---------------------------------------------------------------------------
# E8: Chunkwise Parallel WY Gated DeltaNet (Qwen3.5 / Yang et al. 2025)
# ---------------------------------------------------------------------------


def gated_deltanet_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Reference exact step-by-step Gated DeltaNet recurrence (used for unit-test equivalence).

    Shapes:
      q, k: (B, H, T, D_k) (typically L2-normalized)
      v:    (B, H, T, D_v)
      g:    (B, H, T) log-decay <= 0 (alpha_t = exp(g_t) in (0, 1])
      beta: (B, H, T) write rate in (0, 1)
    """
    orig_dtype = v.dtype
    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    g_f = g.float()
    b_f = beta.float()

    B, H, T, D_k = q_f.shape
    D_v = v_f.shape[-1]
    state = torch.zeros((B, H, D_k, D_v), device=q.device, dtype=torch.float32)
    outs: list[torch.Tensor] = []

    for t in range(T):
        alpha_t = torch.exp(g_f[:, :, t]).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
        beta_t = b_f[:, :, t].unsqueeze(-1)  # (B, H, 1)
        k_t = k_f[:, :, t, :]  # (B, H, D_k)
        v_t = v_f[:, :, t, :]  # (B, H, D_v)
        q_t = q_f[:, :, t, :]  # (B, H, D_k)

        decayed_state = state * alpha_t
        pred_v = torch.einsum("bhkd,bhk->bhd", decayed_state, k_t)
        u_t = beta_t * (v_t - pred_v)
        state = decayed_state + torch.einsum("bhk,bhd->bhkd", k_t, u_t)
        o_t = torch.einsum("bhkd,bhk->bhd", state, q_t)
        outs.append(o_t)

    return torch.stack(outs, dim=2).to(orig_dtype)


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _gdn_state_fwd_kernel(
        W_ptr,
        U_ptr,
        K_ptr,
        D_ptr,
        H_ptr,
        N: tl.constexpr,
        C: tl.constexpr,
        DK: tl.constexpr,
        BV: tl.constexpr,
        stride_wb,
        stride_wn,
        stride_wc,
        stride_wk,
        stride_ub,
        stride_un,
        stride_uc,
        stride_uv,
        stride_kb,
        stride_kn,
        stride_kc,
        stride_kk,
        stride_db,
        stride_dn,
        stride_hb,
        stride_hn,
        stride_hk,
        stride_hv,
    ):
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, DK)
        offs_v = pid_v * BV + tl.arange(0, BV)

        h = tl.zeros((DK, BV), dtype=tl.float32)
        for c in range(N):
            h_ptrs = (
                H_ptr
                + pid_bh * stride_hb
                + c * stride_hn
                + offs_k[:, None] * stride_hk
                + offs_v[None, :] * stride_hv
            )
            tl.store(h_ptrs, h)

            w_ptrs = (
                W_ptr
                + pid_bh * stride_wb
                + c * stride_wn
                + offs_c[:, None] * stride_wc
                + offs_k[None, :] * stride_wk
            )
            u_ptrs = (
                U_ptr
                + pid_bh * stride_ub
                + c * stride_un
                + offs_c[:, None] * stride_uc
                + offs_v[None, :] * stride_uv
            )
            k_ptrs = (
                K_ptr
                + pid_bh * stride_kb
                + c * stride_kn
                + offs_c[:, None] * stride_kc
                + offs_k[None, :] * stride_kk
            )
            d_val = tl.load(D_ptr + pid_bh * stride_db + c * stride_dn)

            w = tl.load(w_ptrs)
            u_tilde = tl.load(u_ptrs)
            k = tl.load(k_ptrs)

            u = u_tilde - tl.dot(w, h, input_precision="ieee")
            h = d_val * h + tl.dot(tl.trans(k), u, input_precision="ieee")

    @triton.jit
    def _gdn_state_bwd_kernel(
        W_ptr,
        K_ptr,
        D_ptr,
        DH_in_ptr,
        DH_next_out_ptr,
        N: tl.constexpr,
        C: tl.constexpr,
        DK: tl.constexpr,
        BV: tl.constexpr,
        stride_wb,
        stride_wn,
        stride_wc,
        stride_wk,
        stride_kb,
        stride_kn,
        stride_kc,
        stride_kk,
        stride_db,
        stride_dn,
        stride_hb,
        stride_hn,
        stride_hk,
        stride_hv,
    ):
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, DK)
        offs_v = pid_v * BV + tl.arange(0, BV)

        dh = tl.zeros((DK, BV), dtype=tl.float32)
        for c_rev in range(N):
            c = N - 1 - c_rev
            out_ptrs = (
                DH_next_out_ptr
                + pid_bh * stride_hb
                + c * stride_hn
                + offs_k[:, None] * stride_hk
                + offs_v[None, :] * stride_hv
            )
            tl.store(out_ptrs, dh)

            w_ptrs = (
                W_ptr
                + pid_bh * stride_wb
                + c * stride_wn
                + offs_c[:, None] * stride_wc
                + offs_k[None, :] * stride_wk
            )
            k_ptrs = (
                K_ptr
                + pid_bh * stride_kb
                + c * stride_kn
                + offs_c[:, None] * stride_kc
                + offs_k[None, :] * stride_kk
            )
            d_val = tl.load(D_ptr + pid_bh * stride_db + c * stride_dn)
            dh_in = tl.load(
                DH_in_ptr
                + pid_bh * stride_hb
                + c * stride_hn
                + offs_k[:, None] * stride_hk
                + offs_v[None, :] * stride_hv
            )

            w = tl.load(w_ptrs)
            k = tl.load(k_ptrs)

            du = tl.dot(k, dh, input_precision="ieee")
            dh = dh_in + d_val * dh - tl.dot(tl.trans(w), du, input_precision="ieee")


class _TritonGDNStateScan(torch.autograd.Function):
    """Fused FP32 Triton forward/backward recurrence for GDN inter-chunk state `h_c`."""

    @staticmethod
    def forward(
        ctx: Any,
        W: torch.Tensor,
        U: torch.Tensor,
        K: torch.Tensor,
        D: torch.Tensor,
    ) -> torch.Tensor:
        B, H, N, C, DK = W.shape
        DV = U.shape[-1]
        BH = B * H
        BV = 32 if (DV >= 32 and DV % 32 == 0) else DV
        W_c = W.reshape(BH, N, C, DK).contiguous()
        U_c = U.reshape(BH, N, C, DV).contiguous()
        K_c = K.reshape(BH, N, C, DK).contiguous()
        D_c = D.reshape(BH, N).contiguous()
        H_out = torch.empty((BH, N, DK, DV), device=W.device, dtype=torch.float32)
        _gdn_state_fwd_kernel[(BH, DV // BV)](
            W_c,
            U_c,
            K_c,
            D_c,
            H_out,
            N=N,
            C=C,
            DK=DK,
            BV=BV,
            stride_wb=W_c.stride(0),
            stride_wn=W_c.stride(1),
            stride_wc=W_c.stride(2),
            stride_wk=W_c.stride(3),
            stride_ub=U_c.stride(0),
            stride_un=U_c.stride(1),
            stride_uc=U_c.stride(2),
            stride_uv=U_c.stride(3),
            stride_kb=K_c.stride(0),
            stride_kn=K_c.stride(1),
            stride_kc=K_c.stride(2),
            stride_kk=K_c.stride(3),
            stride_db=D_c.stride(0),
            stride_dn=D_c.stride(1),
            stride_hb=H_out.stride(0),
            stride_hn=H_out.stride(1),
            stride_hk=H_out.stride(2),
            stride_hv=H_out.stride(3),
            num_warps=4,
            num_stages=2,
        )
        ctx.save_for_backward(W_c, U_c, K_c, D_c, H_out)
        ctx.orig_shape = (B, H, N, C, DK, DV, BV)
        return H_out.view(B, H, N, DK, DV)

    @staticmethod
    def backward(ctx: Any, grad_H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        W_c, U_c, K_c, D_c, H_out = ctx.saved_tensors
        B, H, N, C, DK, DV, BV = ctx.orig_shape
        BH = B * H
        gH = grad_H.reshape(BH, N, DK, DV).contiguous()
        DH_next = torch.empty_like(H_out)
        _gdn_state_bwd_kernel[(BH, DV // BV)](
            W_c,
            K_c,
            D_c,
            gH,
            DH_next,
            N=N,
            C=C,
            DK=DK,
            BV=BV,
            stride_wb=W_c.stride(0),
            stride_wn=W_c.stride(1),
            stride_wc=W_c.stride(2),
            stride_wk=W_c.stride(3),
            stride_kb=K_c.stride(0),
            stride_kn=K_c.stride(1),
            stride_kc=K_c.stride(2),
            stride_kk=K_c.stride(3),
            stride_db=D_c.stride(0),
            stride_dn=D_c.stride(1),
            stride_hb=DH_next.stride(0),
            stride_hn=DH_next.stride(1),
            stride_hk=DH_next.stride(2),
            stride_hv=DH_next.stride(3),
            num_warps=4,
            num_stages=2,
        )
        u_all = U_c - torch.matmul(W_c, H_out)
        du_all = torch.matmul(K_c, DH_next)
        dW = -torch.matmul(du_all, H_out.transpose(-1, -2)).view(B, H, N, C, DK)
        dU = du_all.view(B, H, N, C, DV)
        dK = torch.matmul(u_all, DH_next.transpose(-1, -2)).view(B, H, N, C, DK)
        dD = (DH_next * H_out).sum(dim=(-1, -2)).view(B, H, N, 1, 1)
        return dW, dU, dK, dD


@torch.compiler.disable
def _gdn_inter_chunk_scan(
    W_all: torch.Tensor,
    U_tilde_all: torch.Tensor,
    q_scaled_all: torch.Tensor,
    M_causal: torch.Tensor,
    k_state_scale: torch.Tensor,
    chunk_decay: torch.Tensor,
) -> torch.Tensor:
    """Sequential inter-chunk state scan kept outside TorchInductor to prevent N-chunk graph unrolling."""
    B, H, N, C, D_k = q_scaled_all.shape
    D_v = U_tilde_all.shape[-1]
    if (
        _HAS_TRITON
        and W_all.is_cuda
        and C in (16, 32, 64, 128)
        and D_k in (16, 32, 64, 128)
        and D_v in (16, 32, 64, 128)
    ):
        H_all = _TritonGDNStateScan.apply(W_all, U_tilde_all, k_state_scale, chunk_decay)
        u_all = U_tilde_all - torch.matmul(W_all, H_all)
        out = torch.matmul(q_scaled_all, H_all) + torch.matmul(M_causal, u_all)
        return out.reshape(B, H, N * C, D_v)

    state = torch.zeros((B, H, D_k, D_v), device=q_scaled_all.device, dtype=torch.float32)
    out_chunks: list[torch.Tensor] = []

    for c in range(N):
        u_c = U_tilde_all[:, :, c] - torch.matmul(W_all[:, :, c], state)  # (B, H, C, D_v)
        o_c = torch.matmul(q_scaled_all[:, :, c], state) + torch.matmul(M_causal[:, :, c], u_c)
        out_chunks.append(o_c)
        state = chunk_decay[:, :, c] * state + torch.matmul(k_state_scale[:, :, c].transpose(-1, -2), u_c)

    return torch.cat(out_chunks, dim=2)  # (B, H, T_pad, D_v)


def gated_deltanet_chunkwise(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact chunkwise parallel WY formulation of Gated DeltaNet in pure PyTorch.

    Mathematically identical to `gated_deltanet_recurrent` up to floating-point rounding,
    while running intra-chunk solves in parallel across all chunks and limiting the
    sequential scan to `ceil(T / chunk_size)` matrix-matrix steps.
    """
    orig_dtype = v.dtype
    B, H, T, D_k = q.shape
    D_v = v.shape[-1]
    C = min(int(chunk_size), max(T, 1))

    pad_len = (C - (T % C)) % C
    if pad_len > 0:
        q = F.pad(q, (0, 0, 0, pad_len))
        k = F.pad(k, (0, 0, 0, pad_len))
        v = F.pad(v, (0, 0, 0, pad_len))
        g = F.pad(g, (0, pad_len), value=0.0)
        beta = F.pad(beta, (0, pad_len), value=0.0)

    T_pad = q.shape[2]
    N = T_pad // C

    # Perform chunkwise WY factorization in fp32 for rock-solid numerical stability under BF16 autocast.
    q_c = q.float().view(B, H, N, C, D_k)
    k_c = k.float().view(B, H, N, C, D_k)
    v_c = v.float().view(B, H, N, C, D_v)
    g_c = g.float().view(B, H, N, C)
    b_c = beta.float().view(B, H, N, C)

    # Cumulative log-decay inside each chunk: gamma[i] = sum_{m=0..i} g[m] <= 0.
    gamma = torch.cumsum(g_c, dim=-1)  # (B, H, N, C)
    exp_gamma = torch.exp(gamma)  # (B, H, N, C) in (0, 1]

    # Pairwise decay matrix exp(gamma_i - gamma_j) masked BEFORE exp so upper triangle never overflows.
    tri_strict_lower = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=-1)
    tri_lower = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool), diagonal=0)

    gamma_diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)  # (B, H, N, C, C)
    decay_lower = torch.exp(gamma_diff.masked_fill(~tri_lower, 0.0)) * tri_lower
    decay_strict = decay_lower * tri_strict_lower

    # Strictly lower-triangular WY matrix L_{i,j} = beta_i * exp(gamma_i - gamma_j) * (k_i . k_j) for i > j.
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # (B, H, N, C, C)
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    A_mat = eye + (b_c.unsqueeze(-1) * decay_strict * kk)  # unit lower-triangular

    # Solve (I + L) [W, U_tilde] = [diag(beta * exp(gamma)) K, diag(beta) V] in one batched call.
    rhs_k = (b_c * exp_gamma).unsqueeze(-1) * k_c  # (B, H, N, C, D_k)
    rhs_v = b_c.unsqueeze(-1) * v_c  # (B, H, N, C, D_v)
    rhs = torch.cat((rhs_k, rhs_v), dim=-1)  # (B, H, N, C, D_k + D_v)
    sol = torch.linalg.solve_triangular(A_mat, rhs, upper=False, unitriangular=True)
    W_all, U_tilde_all = torch.split(sol, [D_k, D_v], dim=-1)

    # Precompute intra-chunk causal attention weights M_{i,j} = exp(gamma_i - gamma_j) * (q_i . k_j) for i >= j.
    M_causal = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_lower  # (B, H, N, C, C)
    q_scaled_all = exp_gamma.unsqueeze(-1) * q_c  # (B, H, N, C, D_k)

    # Precompute end-of-chunk decay scaling for state update: exp(gamma_{C-1} - gamma_j) * k_j.
    gamma_end = gamma[..., -1:]  # (B, H, N, 1)
    k_state_scale = torch.exp(gamma_end - gamma).unsqueeze(-1) * k_c  # (B, H, N, C, D_k)
    chunk_decay = torch.exp(gamma_end).unsqueeze(-1)  # (B, H, N, 1, 1)

    out = _gdn_inter_chunk_scan(W_all, U_tilde_all, q_scaled_all, M_causal, k_state_scale, chunk_decay)
    if pad_len > 0:
        out = out[:, :, :T, :]
    return out.to(orig_dtype)


class _GDNCausalConv1d(nn.Module):
    """4-tap causal depthwise conv + SiLU used inside Gated DeltaNet."""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)
        self.reset_identity_init()

    def reset_identity_init(self) -> None:
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        if self.kernel_size > 1:
            x_t = F.pad(x_t, (self.kernel_size - 1, 0))
        return F.silu(self.conv(x_t).transpose(1, 2))


class GatedDeltaNetAttention(nn.Module):
    """Qwen3.5-style Gated DeltaNet linear attention layer with chunkwise WY recurrence (E8)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.inner_dim = n_heads * head_dim
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.g_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model, bias=False)

        self.a_proj = nn.Linear(d_model, n_heads, bias=False)
        self.b_proj = nn.Linear(d_model, n_heads, bias=False)

        self.q_conv = _GDNCausalConv1d(self.inner_dim, kernel_size=conv_kernel)
        self.k_conv = _GDNCausalConv1d(self.inner_dim, kernel_size=conv_kernel)
        self.v_conv = _GDNCausalConv1d(self.inner_dim, kernel_size=conv_kernel)

        # Mamba/GDN log-decay parameterization: g = -exp(A_log) * softplus(a + dt_bias) <= 0.
        self.A_log = nn.Parameter(torch.empty(n_heads))
        self.dt_bias = nn.Parameter(torch.empty(n_heads))
        self.out_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.reset_decay_parameters()

    def reset_decay_parameters(self) -> None:
        with torch.no_grad():
            # Initialize decay rates smoothly across heads (alpha ~ 0.90 .. 0.995 at init).
            a_vals = torch.linspace(0.5, 4.0, self.n_heads)
            self.A_log.copy_(torch.log(a_vals))
            self.dt_bias.fill_(-3.5)
            self.q_conv.reset_identity_init()
            self.k_conv.reset_identity_init()
            self.v_conv.reset_identity_init()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_conv(self.q_proj(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_conv(self.k_proj(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_conv(self.v_proj(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # L2-normalize q and k per head (critical for delta rule stability: ||k_t||_2 = 1).
        q = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6).to(x.dtype)
        k = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6).to(x.dtype)

        # Decay log-gate g <= 0 and write rate beta in (0, 1).
        a = self.a_proj(x).float()  # (B, T, H)
        g = -torch.exp(self.A_log.float()).view(1, 1, -1) * F.softplus(a + self.dt_bias.float().view(1, 1, -1))
        g = g.transpose(1, 2)  # (B, H, T)
        beta = torch.sigmoid(self.b_proj(x).float()).transpose(1, 2)  # (B, H, T)

        out = gated_deltanet_chunkwise(q, k, v, g, beta, chunk_size=self.chunk_size)
        out = self.out_norm(out).transpose(1, 2).contiguous().view(B, T, self.inner_dim)
        gate = F.silu(self.g_proj(x))
        return self.o_proj(out * gate)


# ---------------------------------------------------------------------------
# E10: DeepSeek-V4 mHC (Manifold-Constrained Hyper-Connections)
# ---------------------------------------------------------------------------


def sinkhorn_knopp_birkhoff(logits: torch.Tensor, num_iters: int = 20, eps: float = 1e-8) -> torch.Tensor:
    """Project `(*, n, n)` logits onto the Birkhoff polytope of doubly stochastic matrices in log-space."""
    del eps
    log_m = logits.float()
    for _ in range(num_iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m)


class MHCResidualWrapper(nn.Module):
    """Single-sublayer DeepSeek-V4 mHC router over `n_streams` parallel residual streams."""

    def __init__(
        self,
        d_model: int,
        *,
        n_streams: int = 4,
        sinkhorn_iters: int = 20,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.sinkhorn_iters = sinkhorn_iters

        self.stream_norm = RMSNorm(n_streams * d_model, eps=rms_norm_eps)
        # Joint dynamic projection producing [dyn_pre (n), dyn_post (n), dyn_res (n*n)].
        self.dyn_proj = nn.Linear(n_streams * d_model, 2 * n_streams + n_streams * n_streams, bias=False)

        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_res = nn.Parameter(torch.tensor(0.01))

        self.b_pre = nn.Parameter(torch.zeros(n_streams))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        self.b_res = nn.Parameter(torch.zeros(n_streams, n_streams))
        self.reset_mhc_parameters()

    def reset_mhc_parameters(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.dyn_proj.weight, mean=0.0, std=1e-3)
            self.alpha_pre.fill_(0.01)
            self.alpha_post.fill_(0.01)
            self.alpha_res.fill_(0.01)
            # sigmoid(b_pre) = 1/n so initial pre-readout averages streams with unit sum.
            init_pre = -math.log(max(self.n_streams - 1, 1)) if self.n_streams > 1 else 4.0
            self.b_pre.fill_(init_pre)
            # 2 * sigmoid(0) = 1.0 so initial post-write distributes unit scale to streams.
            self.b_post.zero_()
            # Strongly diagonally dominant -> Sinkhorn-Knopp starts very close to I_n.
            self.b_res.zero_()
            self.b_res.fill_diagonal_(4.0)

    def compute_gates(self, h_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, D = h_streams.shape
        flat = self.stream_norm(h_streams.reshape(B, T, N * D))
        dyn = self.dyn_proj(flat).float()
        d_pre, d_post, d_res = torch.split(dyn, [N, N, N * N], dim=-1)

        h_pre = torch.sigmoid(self.alpha_pre.float() * d_pre + self.b_pre.float())  # (B, T, N)
        h_post = 2.0 * torch.sigmoid(self.alpha_post.float() * d_post + self.b_post.float())  # (B, T, N)
        res_logits = self.alpha_res.float() * d_res.view(B, T, N, N) + self.b_res.float()
        h_res = sinkhorn_knopp_birkhoff(res_logits, num_iters=self.sinkhorn_iters)  # (B, T, N, N)
        return h_pre.to(h_streams.dtype), h_post.to(h_streams.dtype), h_res.to(h_streams.dtype)

    def pre_read(self, h_streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        return torch.einsum("btn,btnd->btd", h_pre, h_streams)

    def post_mix(
        self,
        h_streams: torch.Tensor,
        sublayer_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        mixed = torch.einsum("btnm,btmd->btnd", h_res, h_streams)
        return mixed + h_post.unsqueeze(-1) * sublayer_out.unsqueeze(-2)


# ---------------------------------------------------------------------------
# E11: DeepSeek Engram (Conditional N-gram Hashed Memory)
# ---------------------------------------------------------------------------


class EngramModule(nn.Module):
    """DeepSeek Engram conditional 2-gram / 3-gram hashed memory with context-aware gating."""

    # Distinct large odd prime multipliers per hash head (strictly deterministic & causal).
    _HEAD_PRIMES: tuple[tuple[int, int, int, int], ...] = (
        (1000003, 1000033, 0, 17),        # 2-gram head 0
        (1000037, 1000039, 0, 31),        # 2-gram head 1
        (1000081, 1000099, 1000117, 53),  # 3-gram head 2
        (1000121, 1000133, 1000151, 97),  # 3-gram head 3
        (1000159, 1000171, 0, 131),       # 2-gram head 4
        (1000183, 1000187, 1000193, 193), # 3-gram head 5
    )

    def __init__(
        self,
        d_model: int,
        *,
        num_heads: int = 4,
        head_dim: int = 64,
        table_size: int = 21377,
        conv_kernel: int = 4,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.table_size = table_size
        self.mem_dim = num_heads * head_dim

        self.tables = nn.ModuleList([nn.Embedding(table_size, head_dim) for _ in range(num_heads)])
        self.key_proj = nn.Linear(self.mem_dim, d_model, bias=False)
        self.val_proj = nn.Linear(self.mem_dim, d_model, bias=False)
        self.ctx_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.key_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.post_conv = CausalResidualShortConv1d(d_model, kernel_size=conv_kernel, apply_silu=True)
        self.scale = 1.0 / math.sqrt(d_model)
        self.reset_engram_parameters()

    def reset_engram_parameters(self) -> None:
        with torch.no_grad():
            for tbl in self.tables:
                nn.init.normal_(tbl.weight, mean=0.0, std=0.02)
            # Small value projection init keeps early training stable as a mild residual.
            nn.init.normal_(self.val_proj.weight, mean=0.0, std=0.005)
            self.post_conv.reset_identity_init()

    def _compute_ngram_hashes(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        # Strictly causal: position t uses only (x_t, x_{t-1}, x_{t-2}), left-padded with 0.
        ids = input_ids.long()
        prev1 = F.pad(ids[:, :-1], (1, 0), value=0)
        prev2 = F.pad(ids[:, :-2], (2, 0), value=0) if ids.shape[1] >= 2 else torch.zeros_like(ids)

        hashes: list[torch.Tensor] = []
        mod = self.table_size
        for h_idx in range(self.num_heads):
            p0, p1, p2, salt = self._HEAD_PRIMES[h_idx % len(self._HEAD_PRIMES)]
            h = (ids * p0 + prev1 * p1 + salt) % mod
            if p2 != 0:
                h = (h + prev2 * p2) % mod
            hashes.append(h)
        return hashes

    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        hashes = self._compute_ngram_hashes(input_ids)
        embeds = [tbl(h) for tbl, h in zip(self.tables, hashes)]
        e = torch.cat(embeds, dim=-1).to(hidden.dtype)  # (B, T, mem_dim)

        q = self.ctx_norm(hidden)
        k = self.key_norm(self.key_proj(e))
        gate = torch.sigmoid((q.float() * k.float()).sum(dim=-1, keepdim=True) * self.scale).to(hidden.dtype)
        v = gate * self.val_proj(e)
        return hidden + self.post_conv(v)


# ---------------------------------------------------------------------------
# E12: Gemma-4 Per-Layer Embeddings (PLE)
# ---------------------------------------------------------------------------


class PLELayerGate(nn.Module):
    """Gemma-4 per-layer gated residual projection injected from token-level PLE vectors."""

    def __init__(self, d_model: int, ple_dim: int = 32, *, rms_norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_model, ple_dim, bias=False)
        self.out_proj = nn.Linear(ple_dim, d_model, bias=False)
        self.post_norm = RMSNorm(d_model, eps=rms_norm_eps)
        self.reset_ple_parameters()

    def reset_ple_parameters(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.in_proj.weight, mean=0.0, std=0.02)
            # Small init avoids RMSNorm(0) 1/sqrt(eps) gradient spikes while keeping step-0 residual tiny.
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.005)

    def forward(self, hidden: torch.Tensor, ple_vec: torch.Tensor) -> torch.Tensor:
        gated = F.gelu(self.in_proj(hidden)) * ple_vec.to(hidden.dtype)
        return hidden + self.post_norm(self.out_proj(gated))
