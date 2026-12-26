"""Unit tests for tokenizer.train_tokenizer (BPE training, lossless roundtrip, role masks, shard packing)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data.prepare_ablation_pool import ZstdJsonlWriter
from data.schema import (
    ROLE_ASSISTANT_PROSE,
    ROLE_SYSTEM_AND_ENV,
    ROLE_THINK,
    ROLE_TOOL_ARGS,
    ROLE_TOOL_CALL_META,
    SPECIAL_TOKENS,
    render_trajectory_spans,
    spans_to_text,
)
from tokenizer.train_tokenizer import (
    compute_token_byte_lengths,
    encode_spans_with_roles,
    generate_mask_audit_report,
    load_compressed_shard,
    pack_split_to_shards,
    train_bpe_tokenizer,
    verify_lossless_roundtrip,
)


def _make_sample_corpus() -> list[list[tuple[str, int]]]:
    trajs = []
    for i in range(40):
        msgs = [
            {"role": "system", "content": "You are MiniSWE, a Python coding agent."},
            {"role": "user", "content": f"Fix off-by-one bug in module_{i}.py\r\n    def f(x):\n        return x + {i}\n"},
            {
                "role": "assistant",
                "reasoning_content": f"Let me inspect module_{i}.py carefully. 中文注释 & emoji 🚀.",
                "content": f"I will read module_{i}.py now.",
                "tool_calls": [
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps(
                                {"path": f"src/module_{i}.py", "start_line": 1, "end_line": 50, "note": "检查边界 🚀"},
                                ensure_ascii=False,
                            ),
                        }
                    }
                ],
            },
            {"role": "tool", "content": f"1\tdef f(x):\n2\t    return x + {i}\n"},
        ]
        trajs.append(render_trajectory_spans(msgs))
    return trajs


def test_bpe_special_tokens_lossless_roundtrip_and_byte_lengths() -> None:
    spans_list = _make_sample_corpus()
    texts = [spans_to_text(s) for s in spans_list]
    tok = train_bpe_tokenizer(texts, vocab_size=400, min_frequency=2, show_progress=False)

    assert tok.get_vocab_size() == 400
    for idx, st in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(st) == idx
        assert tok.encode(st, add_special_tokens=False).ids == [idx]

    # Include tricky edge cases: adjacent special tokens, CRLF, 4/8 spaces, tabs, CJK, emoji, NUL byte.
    edge_texts = texts + [
        "<think></think><tool_call></tool_call><tool_response></tool_response>",
        "    def indent_4():\n        return 'indent_8'\t\tend\r\n",
        "Unicode split check: 你好世界 🚀🔥\x00\xff_end",
    ]
    report = verify_lossless_roundtrip(tok, edge_texts, max_samples=None)
    assert report["samples_checked"] == len(edge_texts)
    assert report["exact_matches"] == len(edge_texts)
    assert report["byte_accounting_exact_matches"] == len(edge_texts)

    # Explicitly verify additive byte length on split multi-byte UTF-8 characters.
    byte_lengths = compute_token_byte_lengths(tok)
    hard_utf8 = "中文测试🧪🚀<tool_call>{\"k\": \"值\"}</tool_call>"
    ids = tok.encode(hard_utf8, add_special_tokens=False).ids
    assert int(byte_lengths[ids].sum()) == len(hard_utf8.encode("utf-8"))


def test_encode_spans_roles_and_shard_packing_and_audit(tmp_path: Path) -> None:
    spans_list = _make_sample_corpus()
    texts = [spans_to_text(s) for s in spans_list]
    tok = train_bpe_tokenizer(texts, vocab_size=400, min_frequency=2, show_progress=False)

    # Check exact role presence, full-text tokenization parity, and vectorized turn-split parity.
    from tokenizer.train_tokenizer import _encode_spans_turn_split, encode_spans_with_roles_numpy

    ids, roles = encode_spans_with_roles(tok, spans_list[0])
    ids_np, roles_np = encode_spans_with_roles_numpy(tok, spans_list[0])
    ids_ts, roles_ts = _encode_spans_turn_split(tok, spans_list[0])
    assert ids == tok.encode(texts[0], add_special_tokens=False).ids
    assert np.array_equal(np.asarray(ids, dtype="<u2"), ids_np)
    assert np.array_equal(np.asarray(roles, dtype="u1"), roles_np)
    assert np.array_equal(ids_np, ids_ts)
    assert np.array_equal(roles_np, roles_ts)
    assert len(ids) == len(roles)
    assert {ROLE_SYSTEM_AND_ENV, ROLE_THINK, ROLE_ASSISTANT_PROSE, ROLE_TOOL_CALL_META, ROLE_TOOL_ARGS} <= set(roles)

    # Verify ROLE_TOOL_ARGS tokens decode inside the JSON arguments payload.
    arg_ids = [tid for tid, r in zip(ids, roles) if r == ROLE_TOOL_ARGS]
    arg_text = tok.decode(arg_ids, skip_special_tokens=False)
    assert '"path": "src/module_0.py"' in arg_text
    assert '"end_line": 50' in arg_text

    # Write synthetic .jsonl.zst and pack with tiny shard_tokens to test multi-shard rollover.
    pool_path = tmp_path / "val.jsonl.zst"
    with ZstdJsonlWriter(pool_path) as w:
        for idx, sp in enumerate(spans_list[:10]):
            txt = spans_to_text(sp)
            w.write(
                {
                    "id": f"id-{idx}",
                    "source": "open_swe" if idx % 2 == 0 else "swe_smith",
                    "split_name": "claudecode" if idx % 2 == 0 else "tool",
                    "repo": f"org/repo_{idx}",
                    "language": "python",
                    "spans": [[s, r] for s, r in sp],
                    "n_bytes": len(txt.encode("utf-8")),
                    "n_tool_calls": 1,
                }
            )

    shards_dir = tmp_path / "shards"
    pack_meta = pack_split_to_shards(
        tok,
        pool_path,
        shards_dir,
        prefix="val",
        shard_tokens=500,
        max_total_tokens=None,
    )
    assert pack_meta["num_shards"] >= 2
    reconstructed_tokens = 0
    for sm in pack_meta["shards"]:
        t_arr, r_arr = load_compressed_shard(
            shards_dir / sm["tokens_file"],
            shards_dir / sm["roles_file"],
        )
        assert t_arr.dtype == np.dtype("<u2")
        assert r_arr.dtype == np.dtype("u1")
        assert len(t_arr) == len(r_arr) == sm["num_tokens"]
        reconstructed_tokens += len(t_arr)
    assert reconstructed_tokens == pack_meta["total_tokens"]

    # Check 5-sample role mask audit generator.
    audit_path = tmp_path / "audit.md"
    audit = generate_mask_audit_report(tok, pool_path, audit_path, num_samples=5)
    assert audit["samples_audited"] == 5
    assert audit_path.exists()
    assert "ROLE_TOOL_ARGS" in audit_path.read_text(encoding="utf-8")
