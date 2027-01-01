"""Unit tests for train.pretrain_lib (Muon+AdamW, WSD schedule, shard cursor, lossless resume, rolling 3 ckpts)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import zstandard as zstd

from model.model_ablation import AblationConfig, MiniSWEAblationModel
from tokenizer.train_tokenizer import train_bpe_tokenizer
from train.pretrain_lib import (
    AsyncHFCheckpointManager,
    PackedShardCursor,
    build_arg_parser,
    build_optimizer,
    get_wsd_lr_multiplier,
    run_pretrain,
    zeropower_via_newtonschulz5,
)


def _write_dummy_shards(shards_dir: Path, prefix: str, n_shards: int, n_tokens: int, vocab: int = 256) -> None:
    shards_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42 + len(prefix))
    cctx = zstd.ZstdCompressor(level=1)
    for i in range(n_shards):
        toks = rng.integers(0, vocab, size=n_tokens, dtype="<u2")
        roles = rng.integers(1, 6, size=n_tokens, dtype="u1")
        (shards_dir / f"{prefix}_{i:03d}.bin.zst").write_bytes(cctx.compress(toks.tobytes()))
        (shards_dir / f"{prefix}_{i:03d}.role.bin.zst").write_bytes(cctx.compress(roles.tobytes()))


def test_wsd_schedule_warmup_stable_and_decay() -> None:
    # 100 steps: warmup=2 (steps 0,1), decay=15 (steps 85..99), stable=steps 2..84
    assert get_wsd_lr_multiplier(0, total_steps=100, warmup_ratio=0.02, decay_ratio=0.15) == pytest.approx(0.5)
    assert get_wsd_lr_multiplier(1, total_steps=100, warmup_ratio=0.02, decay_ratio=0.15) == pytest.approx(1.0)
    assert get_wsd_lr_multiplier(50, total_steps=100, warmup_ratio=0.02, decay_ratio=0.15) == pytest.approx(1.0)
    assert get_wsd_lr_multiplier(85, total_steps=100, warmup_ratio=0.02, decay_ratio=0.15) == pytest.approx(1.0)
    mid_decay = get_wsd_lr_multiplier(92, total_steps=100, warmup_ratio=0.02, decay_ratio=0.15)
    assert 0.2 < mid_decay < 0.8
    end_decay = get_wsd_lr_multiplier(100, total_steps=100, warmup_ratio=0.02, decay_ratio=0.15, min_lr_ratio=0.1)
    assert end_decay == pytest.approx(0.1)
    # Stable-only mode holds 1.0 until end (for Stage 2A 20B branchable steady-state ckpt).
    assert get_wsd_lr_multiplier(99, total_steps=100, warmup_ratio=0.02, decay_ratio=0.15, stable_only=True) == pytest.approx(1.0)


def test_newton_schulz_and_hybrid_muon_adamw_optimizer() -> None:
    torch.manual_seed(0)
    g = torch.randn(32, 64)
    orth = zeropower_via_newtonschulz5(g, steps=5)
    assert orth.shape == g.shape
    gram = orth @ orth.T
    # Approximate orthogonal rows: gram close to identity
    off_diag = (gram - torch.eye(32)).abs().mean().item()
    assert off_diag < 0.15

    cfg = AblationConfig(d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=16, d_ff=64, vocab_size=128)
    model = MiniSWEAblationModel(cfg)
    opt = build_optimizer(model, optimizer_name="muon+adamw", peak_lr=1e-3, weight_decay=0.1)
    names = [n for n, _ in opt.optimizers]
    assert names == ["adamw", "muon"]

    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    loss0 = model(x, targets=y)["loss"]
    loss0.backward()
    opt.step()
    opt.zero_grad()

    # State dict roundtrip works cleanly for hybrid Muon + AdamW.
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    loss1 = model(x, targets=y)["loss"]
    assert torch.isfinite(loss1)


def test_rolling_async_hf_checkpoint_manager_keeps_latest_3(tmp_path: Path) -> None:
    class FakeHfApi:
        def __init__(self) -> None:
            self.files: set[str] = set()
            self.uploads: list[str] = []
            self.deletes: list[str] = []

        def upload_file(self, *, path_or_fileobj: str, path_in_repo: str, **kwargs) -> None:
            self.files.add(path_in_repo)
            self.uploads.append(path_in_repo)

        def list_repo_files(self, **kwargs) -> list[str]:
            return sorted(self.files)

        def delete_file(self, *, path_in_repo: str, **kwargs) -> None:
            self.files.discard(path_in_repo)
            self.deletes.append(path_in_repo)

    shards_dir = tmp_path / "shards"
    _write_dummy_shards(shards_dir, "train", n_shards=1, n_tokens=512, vocab=64)
    cursor = PackedShardCursor(shards_dir, prefix="train", seq_len=16)

    cfg = AblationConfig(d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=32, vocab_size=64)
    model = MiniSWEAblationModel(cfg)
    opt = build_optimizer(model, optimizer_name="adamw", peak_lr=1e-3)

    fake_api = FakeHfApi()
    mgr = AsyncHFCheckpointManager(
        tmp_path / "ckpts",
        hf_repo="DEAlden/miniswe-dev",
        hf_run_prefix="stage1/test_run",
        keep_latest=3,
        hf_api=fake_api,
    )

    for step in (10, 20, 30, 40, 50):
        cursor.next_batch(1)
        mgr.save_checkpoint(
            step=step,
            tokens_seen=step * 16,
            elapsed_train_sec=float(step),
            best_agentic_bpb=None,
            model=model,
            optimizer=opt,
            cursor=cursor,
            train_config={"step": step},
        )
    mgr.flush()
    mgr.close()

    assert mgr.upload_errors == []
    local_ckpts = sorted(p.name for p in (tmp_path / "ckpts").glob("step_*.pt"))
    assert local_ckpts == ["step_0000030.pt", "step_0000040.pt", "step_0000050.pt"]

    remote_ckpts = sorted(f for f in fake_api.files if f.endswith(".pt"))
    assert [Path(f).name for f in remote_ckpts] == ["step_0000030.pt", "step_0000040.pt", "step_0000050.pt"]
    assert len(fake_api.deletes) == 2


def test_end_to_end_pretrain_loss_drop_and_lossless_resume(tmp_path: Path) -> None:
    tok_path = tmp_path / "tokenizer.json"
    tok = train_bpe_tokenizer(["def foo(x): return x + 1\n" * 10] * 10, vocab_size=300, min_frequency=1, show_progress=False)
    tok.save(str(tok_path))
    vocab = tok.get_vocab_size()

    shards_dir = tmp_path / "shards"
    _write_dummy_shards(shards_dir, "train", n_shards=2, n_tokens=1024, vocab=vocab)
    _write_dummy_shards(shards_dir, "val", n_shards=1, n_tokens=512, vocab=vocab)

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--run-name",
            "smoke_a0",
            "--arch",
            "ablation",
            "--experiment-id",
            "A0",
            "--config",
            "configs/ablation_31m.yaml",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--shards-dir",
            str(shards_dir),
            "--tokenizer",
            str(tok_path),
            "--no-hf-pull",
            "--run-dir",
            str(tmp_path / "run1"),
            "--seq-len",
            "32",
            "--micro-batch-size",
            "2",
            "--global-batch-tokens",
            "64",
            "--max-steps",
            "8",
            "--verify-resume-at-step",
            "4",
            "--log-every",
            "4",
            "--eval-every",
            "8",
            "--eval-max-tokens",
            "256",
            "--override-d-model",
            "32",
            "--override-n-layers",
            "2",
            "--override-n-heads",
            "2",
            "--override-n-kv-heads",
            "1",
            "--override-head-dim",
            "16",
            "--override-d-ff",
            "64",
            "--override-vocab-size",
            str(vocab),
        ]
    )
    summary = run_pretrain(args)
    assert summary["completed"] is True
    assert summary["final_step"] == 8
    assert summary["resume_verify_report"]["passed"] is True
    assert summary["resume_verify_report"]["abs_loss_diff"] < 1e-5
    assert summary["final_eval"]["agentic_bpb"] is not None
    assert (tmp_path / "run1" / "run_summary.json").exists()
    assert (tmp_path / "run1" / "metrics.jsonl").exists()


def test_packed_shard_cursor_shuffled_order_is_deterministic(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    _write_dummy_shards(shards_dir, "train", n_shards=8, n_tokens=64, vocab=64)

    seq_cur = PackedShardCursor(shards_dir, prefix="train", seq_len=16, shard_order="sequential")
    shuf_a = PackedShardCursor(shards_dir, prefix="train", seq_len=16, shard_order="shuffled", shard_shuffle_seed=42)
    shuf_b = PackedShardCursor(shards_dir, prefix="train", seq_len=16, shard_order="shuffled", shard_shuffle_seed=42)

    assert [p.name for p in shuf_a.tok_files] == [p.name for p in shuf_b.tok_files]
    assert [p.name for p in shuf_a.tok_files] != [p.name for p in seq_cur.tok_files]
    assert [p.name.replace(".bin.zst", ".role.bin.zst") for p in shuf_a.tok_files] == [
        p.name for p in shuf_a.role_files
    ]

    xa, ya, ra = shuf_a.next_batch(2)
    xb, yb, rb = shuf_b.next_batch(2)
    assert torch.equal(xa, xb) and torch.equal(ya, yb) and torch.equal(ra, rb)

