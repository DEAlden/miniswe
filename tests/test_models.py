"""Unit tests for MiniSWEMainlineModel (340M) and MiniSWEAblationModel (31.5M A0–A8)."""

from __future__ import annotations

import pytest
import torch

from data.schema import DEFAULT_ROLE_WEIGHTS
from model.model_ablation import AblationConfig, MiniSWEAblationModel
from model.model_mainline import MainlineConfig, MiniSWEMainlineModel


def test_mainline_340m_parameter_alignment_and_5to1_schedule() -> None:
    cfg = MainlineConfig.from_yaml("configs/mainline_340m.yaml")
    # Instantiate on meta device for instant zero-memory parameter verification.
    with torch.device("meta"):
        model = MiniSWEMainlineModel(cfg)

    counts = model.count_parameters()
    assert counts["non_embedding"] == 339_798_144  # 339.80M
    assert counts["embedding"] == 32768 * 1152     # 37.75M (tied)
    assert counts["total"] == 377_546_880          # 377.55M
    assert model.lm_head is None

    # Verify exact 5:1 alternating schedule: layers 6, 12, 18, 24 (1-indexed) are global.
    global_1based = [i + 1 for i in range(cfg.n_layers) if cfg.is_global_layer(i)]
    assert global_1based == [6, 12, 18, 24]
    local_windows = [
        layer.self_attn.sliding_window
        for i, layer in enumerate(model.layers)
        if not cfg.is_global_layer(i)
    ]
    assert len(local_windows) == 20
    assert all(w == 1024 for w in local_windows)


@pytest.mark.parametrize("exp_id", ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7"])
def test_ablation_31m_iso_parameter_alignment(exp_id: str) -> None:
    cfg = AblationConfig.for_experiment(exp_id, yaml_path="configs/ablation_31m.yaml")
    with torch.device("meta"):
        model = MiniSWEAblationModel(cfg)
    counts = model.count_parameters()

    # All single-variable ablations must align tightly to ~31.5M non-embedding (within +/- 1%).
    assert 31_150_000 <= counts["non_embedding"] <= 31_850_000, (
        f"{exp_id} non_embedding={counts['non_embedding']:,} drifted from 31.5M target"
    )
    assert counts["embedding"] == 32768 * 512
    assert 47_900_000 <= counts["total"] <= 48_700_000

    if exp_id == "A2":
        global_1based = [i + 1 for i in range(cfg.effective_n_layers) if cfg.is_global_layer(i)]
        assert global_1based == [6, 12]
    if exp_id == "A5":
        assert cfg.n_layers == 6 and cfg.loop_num_passes == 2 and cfg.effective_n_layers == 12


def test_mainline_forward_backward_chunked_loss_and_yarn() -> None:
    torch.manual_seed(42)
    cfg = MainlineConfig(
        d_model=64,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        vocab_size=256,
        sliding_window=8,
        global_layer_interval=3,
        yarn_scale=4.0,
        original_max_position_embeddings=16,
        gradient_checkpointing=True,
    )
    model = MiniSWEMainlineModel(cfg)
    model.train()

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    roles = torch.randint(1, 6, (2, 16))

    out_full = model(x, targets=y, role_ids=roles, role_weights=DEFAULT_ROLE_WEIGHTS, return_logits=True)
    out_chunked = model(
        x,
        targets=y,
        role_ids=roles,
        role_weights=DEFAULT_ROLE_WEIGHTS,
        chunk_size=7,
        return_logits=False,
    )
    assert out_full["logits"].shape == (2, 16, 256)
    assert out_chunked["logits"] is None
    assert torch.allclose(out_full["loss"], out_chunked["loss"], atol=1e-5)

    out_chunked["loss"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"


@pytest.mark.parametrize("exp_id", ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A8_COMBO"])
def test_ablation_variants_forward_backward_and_strict_causality(exp_id: str) -> None:
    torch.manual_seed(137)
    base_kwargs = dict(
        d_model=64,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        vocab_size=256,
        mla_kv_lora_rank=16,
        mla_q_lora_rank=32,
        mla_qk_nope_head_dim=8,
        mla_qk_rope_head_dim=8,
        mla_v_head_dim=16,
    )
    if exp_id == "A0":
        cfg = AblationConfig(**base_kwargs)
    elif exp_id == "A1":
        cfg = AblationConfig(**base_kwargs, uniform_loss=True)
    elif exp_id == "A2":
        cfg = AblationConfig(**base_kwargs, sliding_window=6, global_layer_interval=3)
    elif exp_id == "A3":
        cfg = AblationConfig(**base_kwargs, use_short_conv=True, short_conv_kernel=4)
    elif exp_id == "A4":
        cfg = AblationConfig(**base_kwargs, use_block_attnres=True, attnres_block_size=3)
    elif exp_id == "A5":
        cfg = AblationConfig(**{**base_kwargs, "n_layers": 3}, loop_num_passes=2)
    elif exp_id == "A6":
        cfg = AblationConfig(**base_kwargs, use_mla=True)
    else:
        # Combined A8 check: sliding window + causal short conv + Block AttnRes together.
        cfg = AblationConfig(
            **base_kwargs,
            sliding_window=6,
            global_layer_interval=3,
            use_short_conv=True,
            short_conv_kernel=4,
            use_block_attnres=True,
            attnres_block_size=3,
        )

    model = MiniSWEAblationModel(cfg)
    x = torch.randint(0, 256, (2, 14))
    y = torch.randint(0, 256, (2, 14))
    roles = torch.randint(1, 6, (2, 14))

    # 1. Forward + backward finite gradient check on every parameter.
    out = model(x, targets=y, role_ids=roles, role_weights=DEFAULT_ROLE_WEIGHTS)
    assert out["logits"].shape == (2, 14, 256)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"[{exp_id}] Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"[{exp_id}] Non-finite grad for {name}"

    # 2. Strict autoregressive causality check: mutating token t=9 must NOT change logits[:, :9].
    model.eval()
    x_mut = x.clone()
    x_mut[:, 9] = (x_mut[:, 9] + 17) % 256
    with torch.no_grad():
        logits_orig = model(x)["logits"]
        logits_mut = model(x_mut)["logits"]
    max_leak = (logits_orig[:, :9] - logits_mut[:, :9]).abs().max().item()
    assert max_leak < 1e-5, f"[{exp_id}] Future token leaked into earlier positions! max_diff={max_leak}"


def test_sliding_window_receptive_field_cutoff() -> None:
    """A 1-layer local sliding-window block (window=4) must not attend to distance >= 4."""
    torch.manual_seed(0)
    cfg = MainlineConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=16,
        d_ff=64,
        vocab_size=128,
        sliding_window=4,
        global_layer_interval=None,  # Layer 0 is local window=4
    )
    model = MiniSWEMainlineModel(cfg).eval()
    x1 = torch.randint(0, 128, (1, 10))
    x2 = x1.clone()
    x2[0, 0] = (x2[0, 0] + 1) % 128

    with torch.no_grad():
        l1 = model(x1)["logits"]
        l2 = model(x2)["logits"]

    # Positions 0..3 can see token 0; positions 4..9 are outside window=4 and must be identical.
    assert (l1[0, 4:] - l2[0, 4:]).abs().max().item() < 1e-6
    assert (l1[0, 3] - l2[0, 3]).abs().max().item() > 1e-5


def test_a1_uniform_loss_differs_from_a0_role_weighted_loss() -> None:
    torch.manual_seed(7)
    base = dict(d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=16, d_ff=64, vocab_size=64)
    m_a0 = MiniSWEAblationModel(AblationConfig(**base, uniform_loss=False))
    m_a1 = MiniSWEAblationModel(AblationConfig(**base, uniform_loss=True))
    m_a1.load_state_dict(m_a0.state_dict())

    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    roles = torch.tensor([[1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 2, 3]] * 2)

    l_a0 = m_a0(x, targets=y, role_ids=roles, role_weights=DEFAULT_ROLE_WEIGHTS)["loss"]
    l_a1 = m_a1(x, targets=y, role_ids=roles, role_weights=DEFAULT_ROLE_WEIGHTS)["loss"]
    assert abs(l_a0.item() - l_a1.item()) > 1e-4


@pytest.mark.parametrize(
    "exp_id",
    ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14"],
)
def test_ablation_100m_frontier_iso_parameter_alignment(exp_id: str) -> None:
    cfg = AblationConfig.for_experiment(exp_id, yaml_path="configs/ablation_100m.yaml")
    with torch.device("meta"):
        model = MiniSWEAblationModel(cfg)
    counts = model.count_parameters()

    # All 100M frontier arms must align inference_non_embedding tightly to ~100.7M (within +/- 1%).
    assert 99_700_000 <= counts["inference_non_embedding"] <= 101_700_000, (
        f"{exp_id} inference_non_embedding={counts['inference_non_embedding']:,} drifted from 100.7M target"
    )
    assert counts["embedding"] == 32768 * 768
    if exp_id != "E3":
        assert 124_800_000 <= counts["total"] <= 126_900_000, (
            f"{exp_id} total={counts['total']:,} drifted from 125.9M target"
        )
    else:
        assert counts["mtp_head"] > 0
        assert counts["inference_non_embedding"] == 100_690_688


def test_gdn_chunkwise_matches_exact_recurrent() -> None:
    from model.frontier_modules import gated_deltanet_chunkwise, gated_deltanet_recurrent

    torch.manual_seed(42)
    B, H, T, D = 2, 3, 29, 16  # non-multiple of chunk_size to test right-padding path too
    q = torch.nn.functional.normalize(torch.randn(B, H, T, D), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, D), dim=-1)
    v = torch.randn(B, H, T, D)
    g = -torch.nn.functional.softplus(torch.randn(B, H, T) - 2.0)  # <= 0
    beta = torch.sigmoid(torch.randn(B, H, T))

    o_rec = gated_deltanet_recurrent(q, k, v, g, beta)
    o_chk = gated_deltanet_chunkwise(q, k, v, g, beta, chunk_size=8)
    max_diff = (o_rec - o_chk).abs().max().item()
    assert max_diff < 1e-4, f"Chunkwise GDN diverged from exact recurrence: max_diff={max_diff}"


def test_mhc_sinkhorn_birkhoff_doubly_stochastic() -> None:
    from model.frontier_modules import sinkhorn_knopp_birkhoff

    torch.manual_seed(11)
    logits = torch.randn(2, 10, 4, 4)
    m = sinkhorn_knopp_birkhoff(logits, num_iters=20)
    assert (m > 0).all()
    assert torch.allclose(m.sum(dim=-1), torch.ones(2, 10, 4), atol=1e-4)
    assert torch.allclose(m.sum(dim=-2), torch.ones(2, 10, 4), atol=1e-4)


@pytest.mark.parametrize(
    "exp_id",
    ["E0", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15_COMBO"],
)
def test_frontier_variants_forward_backward_causality_and_grad_ckpt(exp_id: str) -> None:
    torch.manual_seed(2026)
    base = dict(
        d_model=64,
        n_layers=8,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        vocab_size=256,
        gradient_checkpointing=(exp_id in ("E7", "E8", "E10", "E13")),
    )
    if exp_id == "E0":
        cfg = AblationConfig(**base)
    elif exp_id == "E3":
        cfg = AblationConfig(**base, use_mtp=True, mtp_loss_weight=0.3)
    elif exp_id == "E4":
        cfg = AblationConfig(**base, use_gated_attention=True)
    elif exp_id == "E5":
        cfg = AblationConfig(**base, use_rope=False)
    elif exp_id == "E6":
        cfg = AblationConfig(**base, use_canon_layers=True, canon_kernel=4)
    elif exp_id == "E7":
        cfg = AblationConfig(
            **base,
            sliding_window=6,
            global_layer_interval=4,
            global_rope_fraction=0.25,
            use_shared_kv=True,
            shared_kv_top_layers=2,
        )
    elif exp_id == "E8":
        cfg = AblationConfig(**base, use_gdn=True, gdn_layer_interval=4, gdn_chunk_size=8)
    elif exp_id == "E9":
        cfg = AblationConfig(**base, use_block_attnres=True, attnres_block_size=4, attnres_num_heads=4)
    elif exp_id == "E10":
        cfg = AblationConfig(**base, use_mhc=True, mhc_streams=4, mhc_sinkhorn_iters=15)
    elif exp_id == "E11":
        cfg = AblationConfig(
            **base,
            use_engram=True,
            engram_layers=(1, 4),
            engram_num_heads=4,
            engram_head_dim=8,
            engram_table_size=127,
        )
    elif exp_id == "E12":
        cfg = AblationConfig(**base, use_ple=True, ple_dim=8)
    elif exp_id == "E13":
        cfg = AblationConfig(
            **base,
            sliding_window=6,
            global_layer_interval=4,
            use_short_conv=True,
            short_conv_mode="kv",
            use_gated_attention=True,
            use_block_attnres=True,
            attnres_block_size=4,
        )
    elif exp_id == "E14":
        cfg = AblationConfig(**{**base, "n_layers": 4}, loop_num_passes=2)
    else:
        # E15 combinable test: Gated Attn + NoPE + Canon-ABCD + Multi-Head Block AttnRes + MTP
        cfg = AblationConfig(
            **base,
            use_gated_attention=True,
            use_rope=False,
            use_canon_layers=True,
            use_block_attnres=True,
            attnres_block_size=4,
            attnres_num_heads=4,
            use_mtp=True,
        )

    model = MiniSWEAblationModel(cfg)
    model.train()
    x = torch.randint(0, 256, (2, 18))
    y = torch.randint(0, 256, (2, 18))
    roles = torch.randint(1, 6, (2, 18))

    out = model(x, targets=y, role_ids=roles, role_weights=DEFAULT_ROLE_WEIGHTS)
    assert out["logits"].shape == (2, 18, 256)
    assert torch.isfinite(out["loss"])
    if cfg.use_mtp:
        assert "loss_mtp" in out and torch.isfinite(out["loss_mtp"])
    out["loss"].backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"[{exp_id}] Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"[{exp_id}] Non-finite grad on {name}"

    # Strict autoregressive causality check: mutating token t=11 must NOT alter logits[:, :11].
    model.eval()
    x_mut = x.clone()
    x_mut[:, 11] = (x_mut[:, 11] + 29) % 256
    with torch.no_grad():
        l1 = model(x)["logits"]
        l2 = model(x_mut)["logits"]
    max_leak = (l1[:, :11] - l2[:, :11]).abs().max().item()
    assert max_leak < 1e-5, f"[{exp_id}] Future token leaked into earlier positions! max_diff={max_leak}"

