"""MiniSWE custom 32,768 byte-level BPE tokenizer and binary shard packer."""

from tokenizer.train_tokenizer import (
    PRETOKENIZE_REGEX,
    build_byte_level_bpe_tokenizer,
    compute_token_byte_lengths,
    encode_spans_with_roles,
    verify_lossless_roundtrip,
)

__all__ = [
    "PRETOKENIZE_REGEX",
    "build_byte_level_bpe_tokenizer",
    "compute_token_byte_lengths",
    "encode_spans_with_roles",
    "verify_lossless_roundtrip",
]
