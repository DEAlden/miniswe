"""Train the MiniSWE 32,768 byte-level BPE tokenizer, validate lossless roundtrip,
pack uint16/uint8 (.bin + .role.bin) .zst shards, audit 5 role-masked samples, and sync to HF.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import multiprocessing as mp
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import zstandard as zstd
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from data.prepare_ablation_pool import iter_zstd_jsonl
from data.schema import (
    DEFAULT_ROLE_WEIGHTS,
    IM_START_TOKEN,
    ROLE_ASSISTANT_PROSE,
    ROLE_IGNORE,
    ROLE_NAMES,
    ROLE_SYSTEM_AND_ENV,
    ROLE_THINK,
    ROLE_TOOL_ARGS,
    ROLE_TOOL_CALL_META,
    SPECIAL_TOKENS,
    spans_to_text,
)

# Code- and JSON-aware pre-tokenization pattern:
# - Preserves 2..8 consecutive spaces (Python 2/4/8-space indentation) and tab runs
# - Keeps common JSON/Python symbol clusters and snake_case prefixes compact
# - Splits numbers into 1..3 digit chunks for better arithmetic/line-number generalization
PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[ ]{2,8}"
    r"|\t+"
    r"|[^\r\n\p{L}\p{N} ]?\p{L}+"
    r"| \p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+"
)

_TURN_SPLIT_RE = re.compile(r"(?=" + re.escape(IM_START_TOKEN) + r")")
_SPECIAL_SPLIT_RE = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS))


def build_byte_level_bpe_tokenizer() -> Tokenizer:
    """Construct an untrained lossless byte-level BPE tokenizer with code/JSON regex pre-tokenizer."""
    tok = Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
    # Strictly no normalizer so Unicode, whitespace, and control bytes roundtrip 100% losslessly.
    tok.normalizer = None
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def _iter_without_special_tokens(text_iterator: Iterable[str]) -> Iterator[str]:
    """Split text around special tokens during BPE training so merges are not wasted on them."""
    for text in text_iterator:
        if not text:
            continue
        for part in _SPECIAL_SPLIT_RE.split(text):
            if part:
                yield part


def train_bpe_tokenizer(
    text_iterator: Iterable[str],
    *,
    vocab_size: int = 32768,
    min_frequency: int = 2,
    show_progress: bool = True,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer of exact size `vocab_size` including `SPECIAL_TOKENS`."""
    tok = build_byte_level_bpe_tokenizer()
    special_added = [
        AddedToken(t, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
        for t in SPECIAL_TOKENS
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_added,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    tok.train_from_iterator(_iter_without_special_tokens(text_iterator), trainer=trainer)

    # Verify all special tokens are registered at deterministic IDs 0..len(SPECIAL_TOKENS)-1.
    for idx, st in enumerate(SPECIAL_TOKENS):
        tid = tok.token_to_id(st)
        if tid != idx:
            raise RuntimeError(f"Expected special token {st!r} at ID {idx}, got {tid}")
    return tok


def compute_token_byte_lengths(tokenizer: Tokenizer) -> np.ndarray:
    """Return exact raw UTF-8 byte length for every token ID in `[0, vocab_size)`.

    In GPT-2 ByteLevel BPE, every non-special token piece consists of 1 Unicode character per
    encoded raw byte, while special tokens decode verbatim to their UTF-8 string bytes.
    Therefore `sum(lengths[tid] for tid in ids) == len(text.encode('utf-8'))` holds identically,
    even when multi-byte UTF-8 characters (e.g. CJK or emoji) are split across multiple tokens.
    """
    vocab_size = tokenizer.get_vocab_size()
    special_set = set(SPECIAL_TOKENS)
    lengths = np.zeros(vocab_size, dtype=np.int32)
    for tid in range(vocab_size):
        piece = tokenizer.id_to_token(tid)
        if piece is None:
            lengths[tid] = 0
        elif piece in special_set:
            lengths[tid] = len(piece.encode("utf-8"))
        else:
            lengths[tid] = len(piece)
    return lengths


def encode_spans_with_roles(
    tokenizer: Tokenizer,
    spans: list[tuple[str, int]] | list[list[Any]],
) -> tuple[list[int], list[int]]:
    """Tokenize full concatenated trajectory text once and align every token to its role ID.

    Tokenizing the full text guarantees 100% train/inference tokenization parity.
    For any token spanning a character boundary between two adjacent spans, assigns the role
    covering the largest number of characters (breaking ties in favor of the higher role ID so
    tool arguments take precedence over surrounding delimiters).
    """
    if not spans:
        return [], []

    span_ends: list[int] = []
    span_roles: list[int] = []
    parts: list[str] = []
    cursor = 0
    for seg, role_id in spans:
        if not seg:
            continue
        parts.append(seg)
        cursor += len(seg)
        span_ends.append(cursor)
        span_roles.append(int(role_id))

    full_text = "".join(parts)
    if not full_text:
        return [], []

    enc = tokenizer.encode(full_text, add_special_tokens=False)
    ids = enc.ids
    offsets = enc.offsets
    roles: list[int] = []
    n_spans = len(span_ends)

    for c_start, c_end in offsets:
        if c_start >= c_end:
            # Defensive fallback for zero-width offset (rare/unused in ByteLevel BPE).
            idx = min(bisect.bisect_right(span_ends, c_start), n_spans - 1)
            roles.append(span_roles[idx])
            continue

        idx = bisect.bisect_right(span_ends, c_start)
        if idx >= n_spans:
            roles.append(span_roles[-1])
            continue

        # Fast path: entire token lies inside a single span (true for >99.5% of tokens).
        if c_end <= span_ends[idx]:
            roles.append(span_roles[idx])
            continue

        # Boundary token spanning >= 2 spans: pick max char overlap, tie-break by higher role ID.
        best_role = span_roles[idx]
        best_overlap = span_ends[idx] - c_start
        cur = span_ends[idx]
        j = idx + 1
        while j < n_spans and cur < c_end:
            seg_end = min(c_end, span_ends[j])
            overlap = seg_end - cur
            r = span_roles[j]
            if overlap > best_overlap or (overlap == best_overlap and r > best_role):
                best_overlap = overlap
                best_role = r
            cur = seg_end
            j += 1
        roles.append(best_role)

    return ids, roles


def verify_lossless_roundtrip(
    tokenizer: Tokenizer,
    texts: Iterable[str],
    *,
    max_samples: int | None = 10000,
) -> dict[str, Any]:
    """Verify 100% exact encode->decode roundtrip and additive UTF-8 byte-length accounting."""
    byte_lengths = compute_token_byte_lengths(tokenizer)
    total = 0
    exact_matches = 0
    byte_exact_matches = 0
    total_utf8_bytes = 0
    total_tokens = 0
    failures: list[dict[str, Any]] = []

    t0 = time.time()
    for text in texts:
        if max_samples is not None and total >= max_samples:
            break
        enc = tokenizer.encode(text, add_special_tokens=False)
        ids = enc.ids
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        n_bytes = len(text.encode("utf-8"))
        n_toks = len(ids)
        counted_bytes = int(byte_lengths[ids].sum()) if ids else 0

        total += 1
        total_utf8_bytes += n_bytes
        total_tokens += n_toks

        if decoded == text:
            exact_matches += 1
        elif len(failures) < 5:
            failures.append(
                {
                    "sample_index": total - 1,
                    "orig_len": len(text),
                    "decoded_len": len(decoded),
                    "orig_preview": repr(text[:120]),
                    "decoded_preview": repr(decoded[:120]),
                }
            )

        if counted_bytes == n_bytes:
            byte_exact_matches += 1

    dt = time.time() - t0
    bpt = (total_utf8_bytes / total_tokens) if total_tokens > 0 else 0.0
    return {
        "samples_checked": total,
        "exact_matches": exact_matches,
        "exact_match_rate": (exact_matches / total) if total > 0 else 0.0,
        "byte_accounting_exact_matches": byte_exact_matches,
        "total_utf8_bytes": total_utf8_bytes,
        "total_tokens": total_tokens,
        "utf8_bytes_per_token": round(bpt, 4),
        "elapsed_sec": round(dt, 2),
        "throughput_mb_per_sec": round((total_utf8_bytes / 1e6) / max(dt, 1e-6), 2),
        "failure_examples": failures,
    }


def _write_compressed_shard(
    out_dir: Path,
    prefix: str,
    shard_idx: int,
    tokens: np.ndarray,
    roles: np.ndarray,
    zstd_level: int = 3,
) -> dict[str, Any]:
    assert len(tokens) == len(roles)
    tok_arr = np.asarray(tokens, dtype="<u2")
    role_arr = np.asarray(roles, dtype="u1")

    tok_name = f"{prefix}_{shard_idx:03d}.bin.zst"
    role_name = f"{prefix}_{shard_idx:03d}.role.bin.zst"
    tok_path = out_dir / tok_name
    role_path = out_dir / role_name

    cctx = zstd.ZstdCompressor(level=zstd_level)
    tok_bytes = cctx.compress(tok_arr.tobytes())
    role_bytes = cctx.compress(role_arr.tobytes())
    tok_path.write_bytes(tok_bytes)
    role_path.write_bytes(role_bytes)

    role_counts = {
        ROLE_NAMES[r]: int(np.count_nonzero(role_arr == r))
        for r in range(len(ROLE_NAMES))
    }
    return {
        "shard_index": shard_idx,
        "tokens_file": tok_name,
        "roles_file": role_name,
        "num_tokens": int(len(tok_arr)),
        "tokens_zst_bytes": len(tok_bytes),
        "roles_zst_bytes": len(role_bytes),
        "tokens_sha256": hashlib.sha256(tok_bytes).hexdigest(),
        "roles_sha256": hashlib.sha256(role_bytes).hexdigest(),
        "role_token_counts": role_counts,
    }


def load_compressed_shard(
    tok_path: Path,
    role_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompress a paired `.bin.zst` (uint16) and `.role.bin.zst` (uint8) shard."""
    dctx = zstd.ZstdDecompressor()
    tok_raw = dctx.decompress(tok_path.read_bytes())
    role_raw = dctx.decompress(role_path.read_bytes())
    tokens = np.frombuffer(tok_raw, dtype="<u2").copy()
    roles = np.frombuffer(role_raw, dtype="u1").copy()
    if len(tokens) != len(roles):
        raise ValueError(f"Shard length mismatch: {len(tokens)} tokens vs {len(roles)} roles")
    return tokens, roles


_WORKER_TOKENIZER: Tokenizer | None = None


def _init_pack_worker(tokenizer_path: str) -> None:
    global _WORKER_TOKENIZER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_TOKENIZER = Tokenizer.from_file(tokenizer_path)


def encode_spans_with_roles_numpy(
    tokenizer: Tokenizer,
    spans: list[tuple[str, int]] | list[list[Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy role alignment, bit-for-bit identical to `encode_spans_with_roles`."""
    if not spans:
        return np.empty(0, dtype="<u2"), np.empty(0, dtype="u1")

    span_ends: list[int] = []
    span_roles: list[int] = []
    parts: list[str] = []
    cursor = 0
    for seg, role_id in spans:
        if not seg:
            continue
        parts.append(seg)
        cursor += len(seg)
        span_ends.append(cursor)
        span_roles.append(int(role_id))

    if not parts:
        return np.empty(0, dtype="<u2"), np.empty(0, dtype="u1")

    full_text = "".join(parts)
    enc = tokenizer.encode(full_text, add_special_tokens=False)
    ids = np.asarray(enc.ids, dtype="<u2")
    if len(ids) == 0:
        return ids, np.empty(0, dtype="u1")

    off = np.asarray(enc.offsets, dtype=np.int64)
    c_starts = off[:, 0]
    c_ends = off[:, 1]
    se = np.asarray(span_ends, dtype=np.int64)
    sr = np.asarray(span_roles, dtype="u1")
    n_spans = len(se)

    idx = np.minimum(np.searchsorted(se, c_starts, side="right"), n_spans - 1)
    roles = sr[idx].copy()

    boundary = np.flatnonzero((c_ends > c_starts) & (c_ends > se[idx]))
    for bi in boundary:
        cs = int(c_starts[bi])
        ce = int(c_ends[bi])
        k = int(idx[bi])
        best_role = int(sr[k])
        best_overlap = int(se[k]) - cs
        cur = int(se[k])
        j = k + 1
        while j < n_spans and cur < ce:
            seg_end = min(ce, int(se[j]))
            overlap = seg_end - cur
            r = int(sr[j])
            if overlap > best_overlap or (overlap == best_overlap and r > best_role):
                best_overlap = overlap
                best_role = r
            cur = seg_end
            j += 1
        roles[bi] = best_role
    return ids, roles


def _encode_spans_turn_split(
    tokenizer: Tokenizer,
    spans: list[tuple[str, int]] | list[list[Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Split spans at `<|im_start|>` special-token boundaries before vector-encoding each turn.

    Because `<|im_start|>` is a special token, BPE never merges across it, guaranteeing 100%
    bit-for-bit identical token IDs and role IDs while reducing regex memory overhead on 200KB+ traces.
    """
    groups: list[list[Any]] = []
    cur: list[Any] = []
    for item in spans:
        seg = item[0]
        if seg.startswith(IM_START_TOKEN) and cur:
            groups.append(cur)
            cur = [item]
        else:
            cur.append(item)
    if cur:
        groups.append(cur)
    if len(groups) <= 1:
        return encode_spans_with_roles_numpy(tokenizer, spans)

    all_ids: list[np.ndarray] = []
    all_roles: list[np.ndarray] = []
    for g in groups:
        gi, gr = encode_spans_with_roles_numpy(tokenizer, g)
        if len(gi) > 0:
            all_ids.append(gi)
            all_roles.append(gr)
    if not all_ids:
        return np.empty(0, dtype="<u2"), np.empty(0, dtype="u1")
    return np.concatenate(all_ids), np.concatenate(all_roles)


def _pack_worker_fn(task: tuple[list[Any], int]) -> tuple[np.ndarray, np.ndarray, int]:
    assert _WORKER_TOKENIZER is not None
    spans, n_bytes = task
    ids, roles = _encode_spans_turn_split(_WORKER_TOKENIZER, spans)
    return ids, roles, n_bytes


def _iter_pack_tasks(
    jsonl_zst_path: Path,
    skip_trajectories: int = 0,
) -> Iterator[tuple[list[Any], int]]:
    for idx, rec in enumerate(iter_zstd_jsonl(jsonl_zst_path)):
        if idx < skip_trajectories:
            continue
        yield rec["spans"], int(rec.get("n_bytes", 0))


def pack_split_to_shards(
    tokenizer: Tokenizer,
    jsonl_zst_path: Path,
    output_dir: Path,
    *,
    prefix: str,
    shard_tokens: int = 100_000_000,
    max_total_tokens: int | None = None,
    zstd_level: int = 3,
    num_workers: int = 1,
    tokenizer_path: Path | None = None,
    skip_trajectories: int = 0,
    start_shard_idx: int = 0,
) -> dict[str, Any]:
    """Tokenize canonical span JSONL.zst trajectories and pack into `.bin.zst` + `.role.bin.zst`."""
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 65535:
        raise ValueError(f"uint16 shards require vocab_size <= 65535, got {vocab_size}")

    tok_buf = np.empty(shard_tokens, dtype="<u2")
    role_buf = np.empty(shard_tokens, dtype="u1")
    buf_pos = 0
    shard_idx = start_shard_idx
    total_tokens = 0
    total_bytes = 0
    total_trajs = 0
    shards_meta: list[dict[str, Any]] = []
    agg_role_counts: Counter[str] = Counter()

    def _consume(arr_ids: np.ndarray, arr_roles: np.ndarray, n_bytes: int) -> bool:
        nonlocal buf_pos, shard_idx, total_tokens, total_bytes, total_trajs
        if max_total_tokens is not None and total_tokens >= max_total_tokens:
            return False
        if len(arr_ids) == 0:
            return True

        if max_total_tokens is not None and total_tokens + len(arr_ids) > max_total_tokens:
            keep = max_total_tokens - total_tokens
            arr_ids = arr_ids[:keep]
            arr_roles = arr_roles[:keep]

        total_trajs += 1
        total_bytes += n_bytes

        offset = 0
        n = len(arr_ids)
        while offset < n:
            space = shard_tokens - buf_pos
            take = min(space, n - offset)
            tok_buf[buf_pos : buf_pos + take] = arr_ids[offset : offset + take]
            role_buf[buf_pos : buf_pos + take] = arr_roles[offset : offset + take]
            buf_pos += take
            offset += take
            total_tokens += take

            if buf_pos == shard_tokens:
                meta = _write_compressed_shard(
                    output_dir, prefix, shard_idx, tok_buf, role_buf, zstd_level=zstd_level
                )
                shards_meta.append(meta)
                for k, v in meta["role_token_counts"].items():
                    agg_role_counts[k] += v
                print(
                    f"[packer:{prefix}] wrote {meta['tokens_file']} ({meta['num_tokens']:,} toks, "
                    f"{meta['tokens_zst_bytes']/1e6:.1f} MB zst) @ {time.time()-t0:.1f}s",
                    flush=True,
                )
                shard_idx += 1
                buf_pos = 0
        return max_total_tokens is None or total_tokens < max_total_tokens

    use_mp = num_workers > 1 and tokenizer_path is not None and tokenizer_path.exists()
    if use_mp:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=num_workers,
            initializer=_init_pack_worker,
            initargs=(str(tokenizer_path),),
        ) as pool:
            for arr_ids, arr_roles, n_bytes in pool.imap(
                _pack_worker_fn,
                _iter_pack_tasks(jsonl_zst_path, skip_trajectories=skip_trajectories),
                chunksize=8,
            ):
                if not _consume(arr_ids, arr_roles, n_bytes):
                    pool.terminate()
                    break
    else:
        for spans, n_bytes in _iter_pack_tasks(jsonl_zst_path, skip_trajectories=skip_trajectories):
            arr_ids, arr_roles = _encode_spans_turn_split(tokenizer, spans)
            if not _consume(arr_ids, arr_roles, n_bytes):
                break

    if buf_pos > 0:
        meta = _write_compressed_shard(
            output_dir,
            prefix,
            shard_idx,
            tok_buf[:buf_pos],
            role_buf[:buf_pos],
            zstd_level=zstd_level,
        )
        shards_meta.append(meta)
        for k, v in meta["role_token_counts"].items():
            agg_role_counts[k] += v
        print(
            f"[packer:{prefix}] wrote {meta['tokens_file']} ({meta['num_tokens']:,} toks, "
            f"{meta['tokens_zst_bytes']/1e6:.1f} MB zst) @ {time.time()-t0:.1f}s",
            flush=True,
        )

    dt = time.time() - t0
    role_ratios = {
        k: round(v / max(total_tokens, 1), 6) for k, v in agg_role_counts.items()
    }
    return {
        "prefix": prefix,
        "source_file": str(jsonl_zst_path.name),
        "skip_trajectories": skip_trajectories,
        "next_trajectory_index": skip_trajectories + total_trajs,
        "trajectories_packed": total_trajs,
        "total_tokens": total_tokens,
        "source_utf8_bytes": total_bytes,
        "utf8_bytes_per_token": round(total_bytes / max(total_tokens, 1), 4),
        "num_shards": len(shards_meta),
        "shard_tokens_target": shard_tokens,
        "role_token_counts": dict(agg_role_counts),
        "role_token_ratios": role_ratios,
        "elapsed_sec": round(dt, 2),
        "shards": shards_meta,
    }


def generate_mask_audit_report(
    tokenizer: Tokenizer,
    jsonl_zst_path: Path,
    output_path: Path,
    *,
    num_samples: int = 5,
    max_preview_tokens: int = 80,
) -> dict[str, Any]:
    """Sample `num_samples` non-heldout trajectories and produce a human-verifiable role-mask audit."""
    samples: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    fallback: list[dict[str, Any]] = []

    for rec in iter_zstd_jsonl(jsonl_zst_path):
        src_key = f"{rec.get('source')}:{rec.get('split_name')}"
        if src_key not in seen_sources and len(samples) < num_samples:
            seen_sources.add(src_key)
            samples.append(rec)
        elif len(fallback) < num_samples:
            fallback.append(rec)
        if len(samples) >= num_samples:
            break
    while len(samples) < num_samples and fallback:
        samples.append(fallback.pop(0))

    lines: list[str] = [
        "# Stage 0 Role Mask Audit (5 Sampled Validation Trajectories)",
        "",
        "Role legend: `0=ignore(0.00)`, `1=system_and_env(0.05)`, `2=think(0.50)`, "
        "`3=assistant_prose(0.50)`, `4=tool_call_meta(1.00)`, `5=tool_args(1.00)`.",
        "",
    ]
    audit_records: list[dict[str, Any]] = []

    for idx, rec in enumerate(samples, start=1):
        ids, roles = encode_spans_with_roles(tokenizer, rec["spans"])
        full_text = spans_to_text(rec["spans"])
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        roundtrip_ok = decoded == full_text

        role_counts = Counter(ROLE_NAMES[r] for r in roles)
        # Find the first TOOL_CALL_META -> TOOL_ARGS transition window for explicit inspection.
        first_tool_pos = next((i for i, r in enumerate(roles) if r == ROLE_TOOL_ARGS), None)
        excerpt_tokens: list[str] = []
        if first_tool_pos is not None:
            lo = max(0, first_tool_pos - 18)
            hi = min(len(ids), first_tool_pos + max_preview_tokens - 18)
            for pos in range(lo, hi):
                piece = tokenizer.decode([ids[pos]], skip_special_tokens=False)
                rname = ROLE_NAMES[roles[pos]]
                w = DEFAULT_ROLE_WEIGHTS[roles[pos]]
                excerpt_tokens.append(f"[{pos}:{rname}({w:.2f})]{piece!r}")

        # Also extract decoded tool_args segments to verify JSON validity directly from role==5 tokens.
        tool_arg_spans_decoded: list[str] = []
        i = 0
        while i < len(ids):
            if roles[i] == ROLE_TOOL_ARGS:
                j = i
                while j < len(ids) and roles[j] == ROLE_TOOL_ARGS:
                    j += 1
                tool_arg_spans_decoded.append(tokenizer.decode(ids[i:j], skip_special_tokens=False))
                i = j
            else:
                i += 1

        from data.schema import extract_tool_call_blocks

        tc_blocks = extract_tool_call_blocks(decoded)
        valid_full_tc_json = 0
        for blk in tc_blocks:
            try:
                obj = json.loads(blk)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
                    valid_full_tc_json += 1
            except Exception:
                pass

        entry = {
            "sample_index": idx,
            "id": rec["id"],
            "source": f"{rec['source']}:{rec['split_name']}",
            "repo": rec["repo"],
            "num_tokens": len(ids),
            "roundtrip_ok": roundtrip_ok,
            "role_counts": dict(role_counts),
            "tool_call_blocks_found": len(tc_blocks),
            "tool_call_blocks_valid_json": valid_full_tc_json,
            "tool_args_spans_found": len(tool_arg_spans_decoded),
            "first_tool_args_decoded": tool_arg_spans_decoded[0][:240] if tool_arg_spans_decoded else "",
        }
        audit_records.append(entry)

        lines.append(f"## Sample {idx}: `{entry['source']}` | repo=`{entry['repo']}` | id=`{entry['id']}`")
        lines.append(
            f"- Tokens: `{entry['num_tokens']:,}` | Roundtrip 100% exact: `{roundtrip_ok}` | "
            f"`<tool_call>` valid JSON: `{valid_full_tc_json}/{len(tc_blocks)}` | "
            f"`ROLE_TOOL_ARGS` spans: `{entry['tool_args_spans_found']}`"
        )
        lines.append(f"- Role counts: `{json.dumps(entry['role_counts'], ensure_ascii=False)}`")
        if entry["first_tool_args_decoded"]:
            lines.append(f"- First `ROLE_TOOL_ARGS` decoded slice: `{entry['first_tool_args_decoded']}`")
        if excerpt_tokens:
            lines.append("- Token-by-token transition around first `ROLE_TOOL_ARGS`:")
            lines.append("```text")
            lines.append(" ".join(excerpt_tokens))
            lines.append("```")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return {"samples_audited": len(audit_records), "audit_file": str(output_path), "samples": audit_records}


def _iter_tokenizer_training_texts(
    train_pool_path: Path,
    aux_path: Path | None,
    *,
    train_bytes_budget: int = 750_000_000,
    aux_bytes_budget: int = 250_000_000,
) -> Iterator[str]:
    """Stream ~1 GB mixed corpus (75% SWE trajectories from train split + 25% aux code/chat)."""
    used_train = 0
    for rec in iter_zstd_jsonl(train_pool_path):
        if used_train >= train_bytes_budget:
            break
        text = spans_to_text(rec["spans"])
        used_train += len(text.encode("utf-8"))
        # Yield individual turns to keep BPE trainer memory low while preserving exact sequences.
        for chunk in _TURN_SPLIT_RE.split(text):
            if chunk:
                yield chunk

    if aux_path is not None and aux_path.exists() and aux_bytes_budget > 0:
        used_aux = 0
        for rec in iter_zstd_jsonl(aux_path):
            if used_aux >= aux_bytes_budget:
                break
            text = rec.get("text", "")
            if not text:
                continue
            used_aux += len(text.encode("utf-8"))
            yield text


def _iter_val_turn_samples(val_pool_path: Path) -> Iterator[str]:
    """Yield individual multi-turn segments strictly from unseen validation repositories."""
    for rec in iter_zstd_jsonl(val_pool_path):
        text = spans_to_text(rec["spans"])
        for chunk in _TURN_SPLIT_RE.split(text):
            if chunk:
                yield chunk


def _try_measure_llama3_bpt(texts: list[str], hf_token: str | None) -> dict[str, Any] | None:
    """Optionally compare bytes/token against an ungated Llama-3 128K tokenizer reference."""
    from huggingface_hub import hf_hub_download

    for repo_id in ("unsloth/llama-3-8b", "NousResearch/Meta-Llama-3-8B"):
        try:
            tok_file = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", token=hf_token)
            ref_tok = Tokenizer.from_file(tok_file)
            total_b = 0
            total_t = 0
            for txt in texts:
                total_b += len(txt.encode("utf-8"))
                total_t += len(ref_tok.encode(txt, add_special_tokens=False).ids)
            return {
                "reference_repo": repo_id,
                "reference_vocab_size": ref_tok.get_vocab_size(),
                "samples_compared": len(texts),
                "total_utf8_bytes": total_b,
                "total_tokens": total_t,
                "utf8_bytes_per_token": round(total_b / max(total_t, 1), 4),
            }
        except Exception:
            continue
    return None


def upload_to_hf(
    *,
    repo_id: str,
    repo_type: str,
    local_dir: Path,
    path_in_repo: str,
    commit_message: str,
) -> None:
    """Upload a local directory of Stage 0 artifacts to Hugging Face using HF_TOKEN."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required for Hugging Face upload.")
    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=commit_message,
    )


def run_cli(args: argparse.Namespace) -> None:
    pool_dir = Path(args.pool_dir)
    tok_dir = Path(args.tokenizer_dir)
    shards_dir = Path(args.shards_dir)
    tok_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    train_pool = pool_dir / "train_trajectories.jsonl.zst"
    val_pool = pool_dir / "val_trajectories.jsonl.zst"
    heldout_pool = pool_dir / "heldout_trajectories.jsonl.zst"
    aux_pool = pool_dir / "tokenizer_aux.jsonl.zst"

    if args.upload_only:
        _do_hf_upload(args, tok_dir=tok_dir, shards_dir=shards_dir, heldout_pool=heldout_pool)
        return

    tok_file = tok_dir / "tokenizer.json"
    if args.reuse_tokenizer and tok_file.exists():
        print(f"[tokenizer] Reusing existing tokenizer at {tok_file}", flush=True)
        tokenizer = Tokenizer.from_file(str(tok_file))
    else:
        print(
            f"[tokenizer] Training {args.vocab_size:,} byte-level BPE tokenizer "
            f"(train_budget={args.train_bytes_budget/1e6:.0f} MB, aux_budget={args.aux_bytes_budget/1e6:.0f} MB)...",
            flush=True,
        )
        t0 = time.time()
        tokenizer = train_bpe_tokenizer(
            _iter_tokenizer_training_texts(
                train_pool,
                aux_pool if aux_pool.exists() else None,
                train_bytes_budget=args.train_bytes_budget,
                aux_bytes_budget=args.aux_bytes_budget,
            ),
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            show_progress=True,
        )
        tokenizer.save(str(tok_file))
        print(f"[tokenizer] Saved {tok_file} (vocab={tokenizer.get_vocab_size():,}) in {time.time()-t0:.1f}s", flush=True)

    special_meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "pretokenize_regex": PRETOKENIZE_REGEX,
        "special_tokens": {st: tokenizer.token_to_id(st) for st in SPECIAL_TOKENS},
    }
    (tok_dir / "special_tokens.json").write_text(
        json.dumps(special_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if not args.skip_roundtrip:
        print("[tokenizer] Running 100% lossless roundtrip check on ALL full validation trajectories...", flush=True)
        full_val_report = verify_lossless_roundtrip(
            tokenizer,
            (spans_to_text(r["spans"]) for r in iter_zstd_jsonl(val_pool)),
            max_samples=None,
        )
        print(f"[tokenizer] Full val trajectories roundtrip: {json.dumps(full_val_report)}", flush=True)
        if full_val_report["exact_matches"] != full_val_report["samples_checked"]:
            raise RuntimeError(f"Lossless roundtrip FAILED on full val trajectories: {full_val_report}")

        print(
            f"[tokenizer] Running 100% lossless roundtrip check on {args.roundtrip_samples:,} unseen validation samples...",
            flush=True,
        )
        turn_val_report = verify_lossless_roundtrip(
            tokenizer,
            _iter_val_turn_samples(val_pool),
            max_samples=args.roundtrip_samples,
        )
        print(f"[tokenizer] 10k val samples roundtrip: {json.dumps(turn_val_report)}", flush=True)
        if turn_val_report["exact_matches"] != turn_val_report["samples_checked"]:
            raise RuntimeError(f"Lossless roundtrip FAILED on 10k val samples: {turn_val_report}")

        llama3_ref = None
        if args.compare_llama3:
            sample_texts: list[str] = []
            for idx, r in enumerate(iter_zstd_jsonl(val_pool)):
                if idx >= 200:
                    break
                sample_texts.append(spans_to_text(r["spans"]))
            llama3_ref = _try_measure_llama3_bpt(sample_texts, os.environ.get("HF_TOKEN"))
            if llama3_ref:
                ours_on_200 = verify_lossless_roundtrip(tokenizer, sample_texts, max_samples=200)
                llama3_ref["miniswe_32k_bpt_on_same_200"] = ours_on_200["utf8_bytes_per_token"]
                llama3_ref["relative_compression_vs_llama3"] = round(
                    ours_on_200["utf8_bytes_per_token"] / max(llama3_ref["utf8_bytes_per_token"], 1e-6),
                    4,
                )
                print(f"[tokenizer] Llama-3 128K comparison: {json.dumps(llama3_ref)}", flush=True)

        tok_report = {
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "vocab_size": tokenizer.get_vocab_size(),
            "special_tokens": special_meta["special_tokens"],
            "full_val_trajectories_roundtrip": full_val_report,
            "val_10k_samples_roundtrip": turn_val_report,
            "llama3_comparison": llama3_ref,
        }
        (tok_dir / "tokenizer_report.json").write_text(
            json.dumps(tok_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # Load existing shards_manifest.json so split-by-split runs merge cleanly.
    manifest_path = shards_dir / "shards_manifest.json"
    if manifest_path.exists():
        shards_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        shards_manifest = {}
    shards_manifest["created_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    shards_manifest["vocab_size"] = tokenizer.get_vocab_size()

    split_specs = {
        "train": (train_pool, args.max_train_tokens),
        "val": (val_pool, None),
        "heldout": (heldout_pool, None),
    }
    for sp in args.splits:
        src_path, max_toks = split_specs[sp]
        skip_t = args.skip_trajectories if sp == "train" else 0
        start_s = args.start_shard_idx if sp == "train" else 0
        print(
            f"[packer] Packing {sp} shards (cap={max_toks}, shard={args.shard_tokens:,}, "
            f"workers={args.num_workers}, skip_trajs={skip_t}, start_shard={start_s})...",
            flush=True,
        )
        new_meta = pack_split_to_shards(
            tokenizer,
            src_path,
            shards_dir,
            prefix=sp,
            shard_tokens=args.shard_tokens,
            max_total_tokens=max_toks,
            num_workers=args.num_workers,
            tokenizer_path=tok_file,
            skip_trajectories=skip_t,
            start_shard_idx=start_s,
        )
        if args.append_split and sp in shards_manifest and start_s > 0:
            prev = shards_manifest[sp]
            merged_shards = list(prev["shards"]) + list(new_meta["shards"])
            merged_role_counts = Counter(prev["role_token_counts"])
            merged_role_counts.update(new_meta["role_token_counts"])
            tot_toks = prev["total_tokens"] + new_meta["total_tokens"]
            tot_bytes = prev["source_utf8_bytes"] + new_meta["source_utf8_bytes"]
            shards_manifest[sp] = {
                "prefix": sp,
                "source_file": new_meta["source_file"],
                "skip_trajectories": 0,
                "next_trajectory_index": new_meta["next_trajectory_index"],
                "trajectories_packed": prev["trajectories_packed"] + new_meta["trajectories_packed"],
                "total_tokens": tot_toks,
                "source_utf8_bytes": tot_bytes,
                "utf8_bytes_per_token": round(tot_bytes / max(tot_toks, 1), 4),
                "num_shards": len(merged_shards),
                "shard_tokens_target": args.shard_tokens,
                "role_token_counts": dict(merged_role_counts),
                "role_token_ratios": {k: round(v / max(tot_toks, 1), 6) for k, v in merged_role_counts.items()},
                "elapsed_sec": round(prev["elapsed_sec"] + new_meta["elapsed_sec"], 2),
                "shards": merged_shards,
            }
        else:
            shards_manifest[sp] = new_meta
        manifest_path.write_text(
            json.dumps(shards_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[packer] Completed {sp}: {shards_manifest[sp]['total_tokens']:,} tokens "
            f"(next_traj={shards_manifest[sp]['next_trajectory_index']:,}) in {new_meta['elapsed_sec']}s",
            flush=True,
        )

    if args.run_mask_audit and val_pool.exists():
        audit_path = Path(args.mask_audit_path)
        audit_summary = generate_mask_audit_report(tokenizer, val_pool, audit_path, num_samples=5)
        (shards_dir / "mask_audit_summary.json").write_text(
            json.dumps(audit_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[audit] Wrote 5-sample role mask audit to {audit_path}", flush=True)

    pool_manifest = pool_dir / "pool_manifest.json"
    if pool_manifest.exists():
        (shards_dir / "pool_manifest.json").write_text(pool_manifest.read_text(encoding="utf-8"), encoding="utf-8")

    if args.upload_hf:
        _do_hf_upload(args, tok_dir=tok_dir, shards_dir=shards_dir, heldout_pool=heldout_pool)


def _do_hf_upload(
    args: argparse.Namespace,
    *,
    tok_dir: Path,
    shards_dir: Path,
    heldout_pool: Path,
) -> None:
    shards_prefix = args.hf_shards_prefix.strip("/")
    if not args.skip_tokenizer_upload:
        print(f"[hf] Uploading tokenizer artifacts to {args.hf_repo} (repo_type={args.hf_repo_type})...", flush=True)
        upload_to_hf(
            repo_id=args.hf_repo,
            repo_type=args.hf_repo_type,
            local_dir=tok_dir,
            path_in_repo="stage0/tokenizer_32k",
            commit_message="stage0: upload 32,768 BPE tokenizer and 10k lossless roundtrip report",
        )
    print(f"[hf] Uploading packed shards & manifests to {args.hf_repo}/{shards_prefix}...", flush=True)
    upload_to_hf(
        repo_id=args.hf_repo,
        repo_type=args.hf_repo_type,
        local_dir=shards_dir,
        path_in_repo=shards_prefix,
        commit_message=f"stage0: upload packed shards and manifests to {shards_prefix}",
    )
    if heldout_pool.exists() and not args.skip_tokenizer_upload:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(
            path_or_fileobj=str(heldout_pool),
            path_in_repo=f"{shards_prefix}/heldout_trajectories.jsonl.zst",
            repo_id=args.hf_repo,
            repo_type=args.hf_repo_type,
            commit_message="stage0: upload 1,000 held-out unseen-repo trajectories",
        )
    print(f"[hf] Upload to {args.hf_repo} complete!", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train 32K BPE tokenizer, verify roundtrip, pack shards, and upload.")
    p.add_argument("--pool-dir", type=str, default="data_raw/ablation_pool")
    p.add_argument("--tokenizer-dir", type=str, default="data_shards/tokenizer_32k")
    p.add_argument("--shards-dir", type=str, default="data_shards/ablation_500m")
    p.add_argument("--mask-audit-path", type=str, default="docs/stage0_mask_audit.md")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--train-bytes-budget", type=int, default=750_000_000)
    p.add_argument("--aux-bytes-budget", type=int, default=250_000_000)
    p.add_argument("--roundtrip-samples", type=int, default=10000)
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    p.add_argument("--max-train-tokens", type=int, default=500_000_000)
    p.add_argument("--splits", nargs="*", choices=("train", "val", "heldout"), default=["train", "val", "heldout"])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--skip-trajectories", type=int, default=0)
    p.add_argument("--start-shard-idx", type=int, default=0)
    p.add_argument("--append-split", action="store_true")
    p.add_argument("--reuse-tokenizer", action="store_true")
    p.add_argument("--skip-roundtrip", action="store_true")
    p.add_argument("--run-mask-audit", action="store_true", default=True)
    p.add_argument("--no-mask-audit", action="store_false", dest="run_mask_audit")
    p.add_argument("--compare-llama3", action="store_true")
    p.add_argument("--upload-hf", action="store_true")
    p.add_argument("--upload-only", action="store_true")
    p.add_argument("--skip-tokenizer-upload", action="store_true")
    p.add_argument("--hf-shards-prefix", type=str, default="stage0/ablation_500m_shards")
    p.add_argument("--hf-repo", type=str, default="DEAlden/miniswe-dev")
    p.add_argument("--hf-repo-type", type=str, default="model")
    return p


if __name__ == "__main__":
    run_cli(build_arg_parser().parse_args())
