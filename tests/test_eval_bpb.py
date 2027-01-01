"""Unit tests for eval.eval_bpb (AgenticBPB math invariants and JSON tool validity)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data.prepare_ablation_pool import ZstdJsonlWriter
from data.schema import (
    ROLE_ASSISTANT_PROSE,
    ROLE_SYSTEM_AND_ENV,
    ROLE_THINK,
    ROLE_TOOL_ARGS,
    render_trajectory_spans,
    spans_to_text,
)
from eval.eval_bpb import (
    BPBAccumulator,
    evaluate_model_bpb_on_shards,
    evaluate_tool_call_json_validity,
)
from tokenizer.train_tokenizer import (
    compute_token_byte_lengths,
    encode_spans_with_roles,
    pack_split_to_shards,
    train_bpe_tokenizer,
)


class _ZeroLogitModel(nn.Module):
    """Dummy model emitting uniform logits (every token probability = 1/V)."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, input_ids: torch.Tensor, return_logits: bool = True) -> dict:
        B, T = input_ids.shape
        return {"logits": torch.zeros((B, T, self.vocab_size), dtype=torch.float32, device=input_ids.device)}


def test_agentic_bpb_exact_uniform_and_role_isolation_invariants() -> None:
    vocab_size = 256
    # Assign distinct byte lengths per token ID to test byte-weighted denominator carefully.
    byte_lengths = np.ones(vocab_size, dtype=np.int32)
    byte_lengths[100:150] = 3  # e.g. 3-byte tokens

    targets = torch.tensor([[10, 20, 105, 110, 30, 120]])
    roles = torch.tensor([[ROLE_SYSTEM_AND_ENV, ROLE_THINK, ROLE_TOOL_ARGS, ROLE_TOOL_ARGS, ROLE_ASSISTANT_PROSE, ROLE_TOOL_ARGS]])

    # 1. Uniform logits -> every token costs exactly log2(256) = 8.0 bits.
    logits = torch.zeros((1, 6, vocab_size), dtype=torch.float32)
    acc = BPBAccumulator(byte_lengths)
    acc.update_from_logits(logits, targets, roles)
    res = acc.summarize()

    # TOOL_ARGS targets are [105, 110, 120] -> 3 tokens * 8.0 bits = 24.0 bits, 3 * 3 bytes = 9 bytes -> 24/9 BPB.
    expected_agentic_bpb = (3 * math.log2(vocab_size)) / 9.0
    assert abs(res["agentic_bpb"] - expected_agentic_bpb) < 1e-5
    assert res["agentic_bpb"] == res["bpb_tool_args"]

    # 2. Mutating logits ONLY on non-TOOL_ARGS positions must NOT change AgenticBPB at all!
    logits_mod = logits.clone()
    logits_mod[0, 0, 10] = 20.0  # ROLE_SYSTEM_AND_ENV -> near 0 bits
    logits_mod[0, 1, 20] = 20.0  # ROLE_THINK -> near 0 bits
    logits_mod[0, 4, 30] = 20.0  # ROLE_ASSISTANT_PROSE -> near 0 bits
    acc2 = BPBAccumulator(byte_lengths)
    acc2.update_from_logits(logits_mod, targets, roles)
    res2 = acc2.summarize()

    assert abs(res2["agentic_bpb"] - expected_agentic_bpb) < 1e-5
    assert res2["bpb_all"] < res["bpb_all"]

    # 3. Making TOOL_ARGS predictions confident drives AgenticBPB -> ~0.
    logits_conf = logits.clone()
    for pos, tid in [(2, 105), (3, 110), (5, 120)]:
        logits_conf[0, pos, tid] = 30.0
    acc3 = BPBAccumulator(byte_lengths)
    acc3.update_from_logits(logits_conf, targets, roles)
    assert acc3.summarize()["agentic_bpb"] < 1e-4


def test_end_to_end_shard_bpb_with_multibyte_utf8_in_tool_args(tmp_path: Path) -> None:
    spans = render_trajectory_spans(
        [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Edit file"},
            {
                "role": "assistant",
                "reasoning_content": "Let's fix unicode handling.",
                "tool_calls": [
                    {
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps(
                                {"path": "app.py", "old_str": "旧值 🚀", "new_str": "新值 ✅"},
                                ensure_ascii=False,
                            ),
                        }
                    }
                ],
            },
            {"role": "tool", "content": "OK"},
        ]
    )
    texts = [spans_to_text(spans)] * 20
    tok = train_bpe_tokenizer(texts, vocab_size=320, min_frequency=2, show_progress=False)

    pool_file = tmp_path / "val.jsonl.zst"
    with ZstdJsonlWriter(pool_file) as w:
        for i in range(5):
            w.write(
                {
                    "id": f"s-{i}",
                    "source": "open_swe",
                    "split_name": "claudecode",
                    "repo": "org/repo",
                    "language": "python",
                    "spans": [[s, r] for s, r in spans],
                    "n_bytes": len(texts[0].encode("utf-8")),
                    "n_tool_calls": 1,
                }
            )

    shards_dir = tmp_path / "shards"
    pack_split_to_shards(tok, pool_file, shards_dir, prefix="val", shard_tokens=10000)

    model = _ZeroLogitModel(tok.get_vocab_size())
    metrics = evaluate_model_bpb_on_shards(
        model,
        shards_dir,
        tok,
        prefix="val",
        seq_len=128,
        batch_size=2,
        device="cpu",
    )

    # Verify exact analytical uniform BPB on real tokenized tool_args including split UTF-8 bytes.
    byte_lengths = compute_token_byte_lengths(tok)
    ids, roles = encode_spans_with_roles(tok, spans)
    # Verify byte accounting for the single trajectory's tool_args tokens matches their decoded UTF-8 byte count.
    tool_arg_ids = [tid for tid, r in zip(ids, roles) if r == ROLE_TOOL_ARGS]
    assert int(byte_lengths[tool_arg_ids].sum()) == len(
        tok.decode(tool_arg_ids, skip_special_tokens=False).encode("utf-8")
    )
    assert metrics["agentic_bpb"] is not None and metrics["agentic_bpb"] > 0.0
    assert metrics["per_role"]["tool_args"]["tokens"] > 0


def test_tool_call_json_and_four_tool_schema_validity() -> None:
    good_text = (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py", "start_line": 1, "end_line": 50}}\n</tool_call>\n'
        '<tool_call>\n{"name": "run_command", "arguments": {"cmd": "pytest -q", "timeout_sec": 5}}\n</tool_call>'
    )
    bad_text = (
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py", "start_line": true, "end_line": 50}}\n</tool_call>\n'
        '<tool_call>\n{"name": "read_file", "arguments": {bad json}\n</tool_call>\n'
        '<tool_call>\n{"name": "unknown_tool", "arguments": {}}\n</tool_call>'
    )
    res_general = evaluate_tool_call_json_validity([good_text, bad_text], strict_four_tools=False)
    assert res_general["total_tool_calls"] == 5
    assert res_general["json_syntax_valid"] == 4
    assert res_general["schema_valid"] == 4

    res_strict = evaluate_tool_call_json_validity([good_text, bad_text], strict_four_tools=True)
    assert res_strict["total_tool_calls"] == 5
    assert res_strict["json_syntax_valid"] == 4
    assert res_strict["schema_valid"] == 2
    assert res_strict["error_breakdown"]["wrong_arg_type"] == 1
    assert res_strict["error_breakdown"]["unknown_tool_name"] == 1
    assert res_strict["error_breakdown"]["json_decode_error"] == 1


def test_output_token_bpb_plus_think_and_position_buckets() -> None:
    from data.schema import ROLE_TOOL_CALL_META

    vocab_size = 128
    byte_lengths = np.ones(vocab_size, dtype=np.int32)
    T = 2050  # spans 0-1k, 1k-2k, and 2k-4k buckets
    targets = torch.full((1, T), 5, dtype=torch.long)
    roles = torch.full((1, T), ROLE_SYSTEM_AND_ENV, dtype=torch.long)
    # Place think, tool_call_meta, and tool_args tokens across buckets.
    roles[0, 100:200] = ROLE_THINK
    roles[0, 1100:1150] = ROLE_TOOL_CALL_META
    roles[0, 1200:1300] = ROLE_TOOL_ARGS
    roles[0, 2048:2050] = ROLE_TOOL_ARGS

    logits = torch.zeros((1, T, vocab_size), dtype=torch.float32)
    # Make 0-1k confident (low BPB) and 1k-2k / 2k-4k uniform (log2(128)=7.0 BPB).
    logits[0, :1024, 5] = 25.0

    acc = BPBAccumulator(byte_lengths, ce_chunk_size=512)
    acc.update_from_logits(logits, targets, roles)
    res = acc.summarize()

    assert res["agentic_bpb"] is not None and abs(res["agentic_bpb"] - 7.0) < 1e-4
    assert res["bpb_think"] is not None and res["bpb_think"] < 1e-4
    assert res["agentic_bpb_plus_01think"] is not None
    assert abs(res["agentic_bpb_plus_01think"] - (res["agentic_bpb"] + 0.1 * res["bpb_think"])) < 1e-5
    # Output tokens = 100 think (~0 bits) + 50 meta (7 bits) + 102 tool_args (7 bits) -> (152*7)/252
    expected_out_bpb = (152 * 7.0) / 252.0
    assert res["bpb_output_tokens"] is not None
    assert abs(res["bpb_output_tokens"] - expected_out_bpb) < 1e-4
    assert res["bpb_tool_call_meta"] is not None and abs(res["bpb_tool_call_meta"] - 7.0) < 1e-4

    pb = res["position_buckets"]
    assert set(pb.keys()) == {"0-1k", "1k-2k", "2k-4k"}
    assert pb["0-1k"]["bpb_all"] < 1e-4
    assert abs(pb["1k-2k"]["agentic_bpb"] - 7.0) < 1e-4
    assert abs(pb["2k-4k"]["agentic_bpb"] - 7.0) < 1e-4
    assert pb["2k-4k"]["tool_args_tokens"] == 2


def test_window_extractor_matches_bpb_accumulator_and_paired_bootstrap() -> None:
    from data.schema import ROLE_TOOL_CALL_META
    from eval.bootstrap_stage1 import (
        extract_window_bpb_on_arrays,
        paired_bootstrap_compare,
    )
    from eval.eval_bpb import evaluate_model_bpb_on_arrays

    class _BiasedLogitModel(nn.Module):
        def __init__(self, vocab_size: int, boost: float) -> None:
            super().__init__()
            self.vocab_size = vocab_size
            self.boost = boost

        def forward(self, input_ids: torch.Tensor, return_logits: bool = True) -> dict:
            B, T = input_ids.shape
            logits = torch.zeros((B, T, self.vocab_size), dtype=torch.float32, device=input_ids.device)
            # Predict token 5 slightly better when boost > 0
            logits[:, :, 5] = self.boost
            return {"logits": logits}

    vocab_size = 64
    byte_lengths = np.ones(vocab_size, dtype=np.int32)
    byte_lengths[5] = 2

    rng = np.random.default_rng(7)
    n_tok = 40 * 32 + 1
    tokens = rng.integers(1, vocab_size, size=n_tok, dtype=np.int64)
    tokens[::2] = 5  # half the targets are token 5
    roles = np.full(n_tok, ROLE_SYSTEM_AND_ENV, dtype=np.int64)
    roles[1::4] = ROLE_THINK
    roles[2::4] = ROLE_TOOL_ARGS
    roles[3::8] = ROLE_TOOL_CALL_META

    base_model = _BiasedLogitModel(vocab_size, boost=0.0)
    better_model = _BiasedLogitModel(vocab_size, boost=2.5)
    worse_model = _BiasedLogitModel(vocab_size, boost=-1.5)

    ref = evaluate_model_bpb_on_arrays(base_model, tokens, roles, byte_lengths, seq_len=32, batch_size=4)
    ext_base = extract_window_bpb_on_arrays(base_model, tokens, roles, byte_lengths, seq_len=32, batch_size=4)
    ext_better = extract_window_bpb_on_arrays(better_model, tokens, roles, byte_lengths, seq_len=32, batch_size=4)
    ext_worse = extract_window_bpb_on_arrays(worse_model, tokens, roles, byte_lengths, seq_len=32, batch_size=4)

    # Exact bit-for-bit agreement with BPBAccumulator
    for k in ("agentic_bpb", "agentic_bpb_plus_01think", "bpb_output_tokens", "bpb_think", "bpb_all"):
        assert abs(ext_base["summary"][k] - ref[k]) < 1e-6

    win_cmp = paired_bootstrap_compare(ext_base["arrays"], ext_better["arrays"], num_resamples=2000, seed=42)
    assert win_cmp["passes_stage1_gate"] is True
    assert win_cmp["metrics"]["agentic_bpb"]["significant_win"] is True
    assert win_cmp["metrics"]["agentic_bpb"]["ci_high"] < 0.0

    lose_cmp = paired_bootstrap_compare(ext_base["arrays"], ext_worse["arrays"], num_resamples=2000, seed=42)
    assert lose_cmp["passes_stage1_gate"] is False
    assert lose_cmp["metrics"]["agentic_bpb"]["significant_regression"] is True
    assert lose_cmp["metrics"]["agentic_bpb"]["ci_low"] > 0.0


