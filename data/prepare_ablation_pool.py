"""Stream, decontaminate, and repo-hash-split the Stage 0 500M ablation pool.

Sources:
  - nvidia/Open-SWE-Traces (v2.0, Python-focused across all 5 agent harnesses)
  - SWE-bench/SWE-smith-trajectories (tool & xml splits, Python)
  - Optional auxiliary tokenizer corpus (nvidia/OpenCodeInstruct + HuggingFaceTB/smoltalk)
    to match the 75% trajectory / 25% code-explanation & chat tokenizer mix in docs/master_plan.md.

Guarantees:
  1. Zero repository overlap across Train / Val / Held-out via deterministic blake2b repo hashing.
  2. Exact 13-gram decontamination against openai/openai_humaneval and bigcode/bigcodebench.
  3. Canonical `(text, role_id)` span output with verified valid JSON tool arguments.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import zstandard as zstd

from data.schema import (
    EOT_TOKEN,
    IM_END_TOKEN,
    IM_START_TOKEN,
    ROLE_ASSISTANT_PROSE,
    ROLE_NAMES,
    ROLE_SYSTEM_AND_ENV,
    ROLE_TOOL_ARGS,
    assign_repo_split,
    canonical_repo_name,
    count_tool_args_spans,
    render_trajectory_spans,
    spans_to_text,
)

_WORD_RE = re.compile(r"[a-z0-9_]+")

OPEN_SWE_SPLITS = ("claudecode", "opencode", "openhands", "sweagent", "minisweagent")
SWE_SMITH_SPLITS = ("tool", "xml")


def normalize_words(text: str) -> list[str]:
    """Normalize text to lowercase alphanumeric word tokens for 13-gram matching."""
    return _WORD_RE.findall(text.lower())


class NgramDecontaminator:
    """Exact 13-gram decontaminator accelerated with a mathematically exact stride-7 anchor index.

    Proof of exactness:
      Any contiguous 13-gram `[i, i+13)` contains at least one aligned 7-gram starting at a
      multiple of 7 (`m = ceil(i/7)*7 <= i+6`, so `m+7 <= i+13`). Checking 7-grams at stride 7
      and verifying local 13-grams on anchor hits produces zero false negatives and zero false
      positives while running ~7x faster than naive per-token hashing.
    """

    def __init__(self, n: int = 13, anchor_len: int = 7) -> None:
        if anchor_len * 2 - 1 > n:
            raise ValueError(f"anchor_len={anchor_len} must satisfy 2*anchor_len - 1 <= n ({n})")
        self.n = n
        self.anchor_len = anchor_len
        self.anchors: set[tuple[str, ...]] = set()
        self.ngrams: dict[tuple[str, ...], str] = {}
        self.num_docs: int = 0

    def add_document(self, text: str, source_tag: str) -> int:
        words = normalize_words(text)
        self.num_docs += 1
        if len(words) < self.n:
            return 0
        added = 0
        n = self.n
        a = self.anchor_len
        for i in range(len(words) - n + 1):
            ng = tuple(words[i : i + n])
            if ng not in self.ngrams:
                self.ngrams[ng] = source_tag
                added += 1
            for j in range(i, i + n - a + 1):
                self.anchors.add(tuple(words[j : j + a]))
        return added

    def check(self, text: str) -> str | None:
        """Return matching benchmark source tag if any exact 13-gram matches, else None."""
        if not self.ngrams:
            return None
        words = normalize_words(text)
        L = len(words)
        n = self.n
        a = self.anchor_len
        if L < n:
            return None
        anchors = self.anchors
        ngrams = self.ngrams
        max_anchor_start = L - a + 1
        max_ng_start = L - n + 1
        for pos in range(0, max_anchor_start, a):
            if tuple(words[pos : pos + a]) in anchors:
                lo = max(0, pos - (n - a))
                hi = min(max_ng_start, pos + 1)
                for start in range(lo, hi):
                    hit = ngrams.get(tuple(words[start : start + n]))
                    if hit is not None:
                        return hit
        return None

    @classmethod
    def from_hf_benchmarks(cls, hf_token: str | None = None) -> "NgramDecontaminator":
        """Load HumanEval and BigCodeBench prompts from Hugging Face for 13-gram decontamination."""
        from datasets import load_dataset

        decontam = cls(n=13, anchor_len=7)
        he = load_dataset("openai/openai_humaneval", split="test", token=hf_token)
        for ex in he:
            for key in ("prompt", "canonical_solution"):
                val = ex.get(key)
                if isinstance(val, str) and val.strip():
                    decontam.add_document(val, "humaneval")

        bcb = load_dataset("bigcode/bigcodebench", split="v0.1.4", token=hf_token)
        for ex in bcb:
            for key in ("complete_prompt", "instruct_prompt", "code_prompt"):
                val = ex.get(key)
                if isinstance(val, str) and val.strip():
                    decontam.add_document(val, "bigcodebench")
        return decontam


class ZstdJsonlWriter:
    """Buffered streaming `.jsonl.zst` writer with deterministic flushing."""

    def __init__(self, path: Path, level: int = 3) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._raw = open(path, "wb")
        self._cctx = zstd.ZstdCompressor(level=level)
        self._stream = self._cctx.stream_writer(self._raw, closefd=False)
        self._text = io.TextIOWrapper(self._stream, encoding="utf-8", newline="\n")
        self.count = 0

    def write(self, obj: dict[str, Any]) -> None:
        self._text.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.count += 1

    def close(self) -> None:
        if not self._text.closed:
            self._text.flush()
            self._text.close()
        if not self._raw.closed:
            self._raw.flush()
            self._raw.close()

    def __enter__(self) -> "ZstdJsonlWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def iter_zstd_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line from a `.jsonl.zst` (or plain `.jsonl`) file."""
    if path.suffix == ".zst":
        dctx = zstd.ZstdDecompressor()
        with open(path, "rb") as fh:
            with dctx.stream_reader(fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                for line in text_stream:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
    else:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)


@dataclass
class SplitStats:
    trajectories: int = 0
    total_bytes: int = 0
    tool_calls: int = 0
    repos: set[str] = field(default_factory=set)
    role_bytes: Counter[str] = field(default_factory=Counter)
    source_counts: Counter[str] = field(default_factory=Counter)
    language_counts: Counter[str] = field(default_factory=Counter)

    def record(
        self,
        repo: str,
        source_tag: str,
        language: str,
        spans: list[tuple[str, int]],
        n_bytes: int,
        n_tool_calls: int,
    ) -> None:
        self.trajectories += 1
        self.total_bytes += n_bytes
        self.tool_calls += n_tool_calls
        self.repos.add(repo)
        self.source_counts[source_tag] += 1
        self.language_counts[language] += 1
        for seg, role_id in spans:
            self.role_bytes[ROLE_NAMES.get(role_id, str(role_id))] += len(seg.encode("utf-8"))

    def to_summary(self) -> dict[str, Any]:
        return {
            "trajectories": self.trajectories,
            "unique_repos": len(self.repos),
            "total_bytes": self.total_bytes,
            "total_tool_calls": self.tool_calls,
            "role_bytes": dict(self.role_bytes),
            "source_counts": dict(self.source_counts),
            "language_counts": dict(self.language_counts),
        }


def parse_raw_record(
    record: dict[str, Any],
    *,
    source: str,
    split_name: str,
) -> dict[str, Any] | None:
    """Convert a raw upstream HF row into a normalized trajectory dict with canonical spans."""
    raw_messages = record.get("messages")
    if isinstance(raw_messages, str):
        try:
            messages = json.loads(raw_messages)
        except json.JSONDecodeError:
            return None
    elif isinstance(raw_messages, list):
        messages = raw_messages
    else:
        return None

    if not isinstance(messages, list) or len(messages) < 2:
        return None

    language = str(record.get("language") or "python").strip().lower()
    repo = canonical_repo_name(record, source=source)
    spans = render_trajectory_spans(messages)
    if not spans:
        return None

    n_tool_calls = count_tool_args_spans(spans)
    if n_tool_calls == 0:
        return None

    full_text = spans_to_text(spans)
    n_bytes = len(full_text.encode("utf-8"))
    if n_bytes < 200:
        return None

    rec_id = str(
        record.get("trajectory_id")
        or record.get("traj_id")
        or record.get("instance_id")
        or hashlib.blake2b(full_text[:4096].encode("utf-8"), digest_size=8).hexdigest()
    )
    text_hash = hashlib.blake2b(full_text.encode("utf-8"), digest_size=12).hexdigest()

    return {
        "id": rec_id,
        "source": source,
        "split_name": split_name,
        "repo": repo,
        "language": language,
        "spans": [[seg, role] for seg, role in spans],
        "n_bytes": n_bytes,
        "n_tool_calls": n_tool_calls,
        "text_hash": text_hash,
        "_full_text": full_text,
    }


def _round_robin_iters(
    named_iters: list[tuple[str, str, Iterator[dict[str, Any]]]],
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield items round-robin across multiple named streaming iterators until exhausted."""
    active = list(named_iters)
    while active:
        next_active: list[tuple[str, str, Iterator[dict[str, Any]]]] = []
        for source, split_name, it in active:
            try:
                item = next(it)
            except StopIteration:
                continue
            yield source, split_name, item
            next_active.append((source, split_name, it))
        active = next_active


def build_ablation_pool_from_iterators(
    open_swe_iter: Iterator[tuple[str, str, dict[str, Any]]],
    swe_smith_iter: Iterator[tuple[str, str, dict[str, Any]]],
    *,
    output_dir: Path,
    decontam: NgramDecontaminator,
    target_train_bytes: int,
    open_swe_train_ratio: float = 0.80,
    target_val_trajectories: int = 1000,
    target_heldout_trajectories: int = 1000,
    max_non_python_ratio: float = 0.05,
    heldout_permille: int = 80,
    val_permille: int = 80,
    split_salt: str = "miniswe-v1-repo-split",
    max_scan_rows: int | None = None,
    log_every: int = 1000,
) -> dict[str, Any]:
    """Core streaming extraction, repo-hash partitioning, deduplication, and decontamination loop.

    Decoupled from Hugging Face `load_dataset` so unit tests can exercise the exact production
    pipeline offline with synthetic iterators.
    """
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train_trajectories.jsonl.zst"
    val_path = output_dir / "val_trajectories.jsonl.zst"
    heldout_path = output_dir / "heldout_trajectories.jsonl.zst"

    stats: dict[str, SplitStats] = {
        "train": SplitStats(),
        "val": SplitStats(),
        "heldout": SplitStats(),
    }
    seen_hashes: set[str] = set()
    decontam_hits: Counter[str] = Counter()
    skipped_reasons: Counter[str] = Counter()

    open_swe_budget = int(target_train_bytes * open_swe_train_ratio)
    swe_smith_budget = max(0, target_train_bytes - open_swe_budget)
    train_bytes_by_source: Counter[str] = Counter()
    train_non_py_bytes = 0
    max_non_py_bytes = int(target_train_bytes * max_non_python_ratio)

    scanned = 0
    open_swe_done = False
    swe_smith_done = False

    def need_more_train(src: str) -> bool:
        if stats["train"].total_bytes >= target_train_bytes:
            return False
        if src == "open_swe":
            if train_bytes_by_source["open_swe"] < open_swe_budget:
                return True
            return swe_smith_done
        if src == "swe_smith":
            if train_bytes_by_source["swe_smith"] < swe_smith_budget:
                return True
            return open_swe_done
        return True

    def all_targets_met() -> bool:
        return (
            stats["train"].total_bytes >= target_train_bytes
            and stats["val"].trajectories >= target_val_trajectories
            and stats["heldout"].trajectories >= target_heldout_trajectories
        )

    with (
        ZstdJsonlWriter(train_path) as w_train,
        ZstdJsonlWriter(val_path) as w_val,
        ZstdJsonlWriter(heldout_path) as w_heldout,
    ):
        writers = {"train": w_train, "val": w_val, "heldout": w_heldout}

        # Interleave ~4 Open-SWE rows per 1 SWE-smith row to track the 80/20 target cleanly.
        schedule = ["open_swe", "open_swe", "open_swe", "open_swe", "swe_smith"]
        step = 0

        while not all_targets_met():
            if open_swe_done and swe_smith_done:
                break
            if max_scan_rows is not None and scanned >= max_scan_rows:
                break

            pick = schedule[step % len(schedule)]
            step += 1

            # Skip a source if its train budget is full AND we only still need train from the other source.
            train_still_needed = stats["train"].total_bytes < target_train_bytes
            val_or_heldout_needed = (
                stats["val"].trajectories < target_val_trajectories
                or stats["heldout"].trajectories < target_heldout_trajectories
            )
            if pick == "open_swe":
                if open_swe_done or (not need_more_train("open_swe") and not val_or_heldout_needed and train_still_needed):
                    pick = "swe_smith"
            elif pick == "swe_smith":
                if swe_smith_done or (not need_more_train("swe_smith") and not val_or_heldout_needed and train_still_needed):
                    pick = "open_swe"

            if pick == "open_swe":
                if open_swe_done:
                    continue
                try:
                    source, split_name, raw = next(open_swe_iter)
                except StopIteration:
                    open_swe_done = True
                    continue
            else:
                if swe_smith_done:
                    continue
                try:
                    source, split_name, raw = next(swe_smith_iter)
                except StopIteration:
                    swe_smith_done = True
                    continue

            scanned += 1
            parsed = parse_raw_record(raw, source=source, split_name=split_name)
            if parsed is None:
                skipped_reasons["malformed_or_no_tools"] += 1
                continue

            repo = parsed["repo"]
            bucket = assign_repo_split(
                repo,
                salt=split_salt,
                heldout_permille=heldout_permille,
                val_permille=val_permille,
            )

            # Fast path: skip rows whose target bucket is already full BEFORE running 13-gram scan.
            if bucket == "train" and not need_more_train(source):
                skipped_reasons["train_budget_full"] += 1
                continue
            if bucket == "val" and stats["val"].trajectories >= target_val_trajectories:
                skipped_reasons["val_budget_full"] += 1
                continue
            if bucket == "heldout" and stats["heldout"].trajectories >= target_heldout_trajectories:
                skipped_reasons["heldout_budget_full"] += 1
                continue

            # Python-focused filter (allow up to max_non_python_ratio non-Python in train).
            lang = parsed["language"]
            if lang != "python":
                if bucket != "train" or train_non_py_bytes + parsed["n_bytes"] > max_non_py_bytes:
                    skipped_reasons["non_python_filtered"] += 1
                    continue

            text_hash = parsed["text_hash"]
            if text_hash in seen_hashes:
                skipped_reasons["duplicate"] += 1
                continue

            full_text = parsed.pop("_full_text")
            hit = decontam.check(full_text)
            if hit is not None:
                decontam_hits[f"{bucket}:{hit}"] += 1
                skipped_reasons["decontam_hit"] += 1
                continue

            seen_hashes.add(text_hash)
            writers[bucket].write(parsed)
            stats[bucket].record(
                repo=repo,
                source_tag=f"{source}:{split_name}",
                language=lang,
                spans=[(s, r) for s, r in parsed["spans"]],
                n_bytes=parsed["n_bytes"],
                n_tool_calls=parsed["n_tool_calls"],
            )
            if bucket == "train":
                train_bytes_by_source[source] += parsed["n_bytes"]
                if lang != "python":
                    train_non_py_bytes += parsed["n_bytes"]

            if log_every > 0 and scanned % log_every == 0:
                dt = time.time() - t0
                print(
                    f"[prepare_pool] scanned={scanned:,} dt={dt:.1f}s | "
                    f"train={stats['train'].trajectories:,} ({stats['train'].total_bytes/1e6:.1f} MB) | "
                    f"val={stats['val'].trajectories:,} ({stats['val'].total_bytes/1e6:.1f} MB) | "
                    f"heldout={stats['heldout'].trajectories:,} ({stats['heldout'].total_bytes/1e6:.1f} MB) | "
                    f"decontam_hits={sum(decontam_hits.values())}",
                    flush=True,
                )

    # Hard verification of zero repo overlap across all three splits.
    overlap_tv = stats["train"].repos & stats["val"].repos
    overlap_th = stats["train"].repos & stats["heldout"].repos
    overlap_vh = stats["val"].repos & stats["heldout"].repos
    if overlap_tv or overlap_th or overlap_vh:
        raise RuntimeError(
            f"Repo split leakage detected! tv={len(overlap_tv)} th={len(overlap_th)} vh={len(overlap_vh)}"
        )

    manifest = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "config": {
            "target_train_bytes": target_train_bytes,
            "open_swe_train_ratio": open_swe_train_ratio,
            "target_val_trajectories": target_val_trajectories,
            "target_heldout_trajectories": target_heldout_trajectories,
            "max_non_python_ratio": max_non_python_ratio,
            "heldout_permille": heldout_permille,
            "val_permille": val_permille,
            "split_salt": split_salt,
        },
        "scanned_rows": scanned,
        "unique_accepted_trajectories": len(seen_hashes),
        "decontam_benchmark_13grams": len(decontam.ngrams),
        "decontam_hits": dict(decontam_hits),
        "skipped_reasons": dict(skipped_reasons),
        "repo_overlap_check": {
            "train_val": len(overlap_tv),
            "train_heldout": len(overlap_th),
            "val_heldout": len(overlap_vh),
            "zero_leakage_verified": True,
        },
        "splits": {name: st.to_summary() for name, st in stats.items()},
        "files": {
            "train": str(train_path.name),
            "val": str(val_path.name),
            "heldout": str(heldout_path.name),
        },
    }

    manifest_path = output_dir / "pool_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def extract_aux_tokenizer_corpus(
    *,
    output_dir: Path,
    decontam: NgramDecontaminator,
    target_bytes: int = 250_000_000,
    opencode_ratio: float = 0.70,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Stream decontaminated code-explanation and chat text for the 75/25 tokenizer mix."""
    from datasets import load_dataset

    t0 = time.time()
    out_path = output_dir / "tokenizer_aux.jsonl.zst"
    oc_target = int(target_bytes * opencode_ratio)
    smol_target = max(0, target_bytes - oc_target)

    oc_bytes = 0
    smol_bytes = 0
    oc_count = 0
    smol_count = 0
    decontam_hits = 0

    with ZstdJsonlWriter(out_path) as writer:
        if oc_target > 0:
            ds_oc = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True, token=hf_token)
            it_oc = iter(ds_oc)
            for ex in it_oc:
                if oc_bytes >= oc_target:
                    break
                inp = str(ex.get("input") or "").strip()
                out = str(ex.get("output") or "").strip()
                if not inp or not out:
                    continue
                text = (
                    f"{IM_START_TOKEN}user\n{inp}{IM_END_TOKEN}\n"
                    f"{IM_START_TOKEN}assistant\n{out}{IM_END_TOKEN}\n{EOT_TOKEN}"
                )
                if decontam.check(text) is not None:
                    decontam_hits += 1
                    continue
                nb = len(text.encode("utf-8"))
                writer.write({"source": "opencode_instruct", "text": text, "n_bytes": nb})
                oc_bytes += nb
                oc_count += 1
            del it_oc, ds_oc

        if smol_target > 0:
            ds_smol = load_dataset("HuggingFaceTB/smoltalk", name="all", split="train", streaming=True, token=hf_token)
            it_smol = iter(ds_smol)
            for ex in it_smol:
                if smol_bytes >= smol_target:
                    break
                msgs = ex.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                parts: list[str] = []
                for m in msgs:
                    r = str(m.get("role") or "user").strip().lower()
                    c = str(m.get("content") or "").strip()
                    if c:
                        parts.append(f"{IM_START_TOKEN}{r}\n{c}{IM_END_TOKEN}\n")
                if not parts:
                    continue
                text = "".join(parts) + EOT_TOKEN
                if decontam.check(text) is not None:
                    decontam_hits += 1
                    continue
                nb = len(text.encode("utf-8"))
                writer.write({"source": "smoltalk", "text": text, "n_bytes": nb})
                smol_bytes += nb
                smol_count += 1
            del it_smol, ds_smol

    summary = {
        "file": out_path.name,
        "elapsed_sec": round(time.time() - t0, 2),
        "opencode_instruct_samples": oc_count,
        "opencode_instruct_bytes": oc_bytes,
        "smoltalk_samples": smol_count,
        "smoltalk_bytes": smol_bytes,
        "total_bytes": oc_bytes + smol_bytes,
        "decontam_hits": decontam_hits,
    }
    (output_dir / "tokenizer_aux_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def run_cli(args: argparse.Namespace) -> None:
    from datasets import load_dataset

    hf_token = os.environ.get("HF_TOKEN")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[prepare_pool] Loading HumanEval + BigCodeBench 13-gram decontamination index...", flush=True)
    decontam = NgramDecontaminator.from_hf_benchmarks(hf_token=hf_token)
    print(
        f"[prepare_pool] Decontamination index ready: {len(decontam.ngrams):,} 13-grams "
        f"({len(decontam.anchors):,} 7-gram anchors) from {decontam.num_docs:,} benchmark docs.",
        flush=True,
    )

    open_swe_named = []
    for sp in args.open_swe_splits:
        ds = load_dataset(
            "nvidia/Open-SWE-Traces",
            name="v2.0",
            split=sp,
            streaming=True,
            token=hf_token,
        )
        open_swe_named.append(("open_swe", sp, iter(ds)))

    swe_smith_named = []
    for sp in args.swe_smith_splits:
        ds = load_dataset(
            "SWE-bench/SWE-smith-trajectories",
            split=sp,
            streaming=True,
            token=hf_token,
        )
        swe_smith_named.append(("swe_smith", sp, iter(ds)))

    target_train_bytes = int(args.target_train_tokens * args.est_bytes_per_token)
    print(
        f"[prepare_pool] Target train={args.target_train_tokens:,} tokens "
        f"(~{target_train_bytes/1e9:.2f} GB @ {args.est_bytes_per_token:.2f} B/tok), "
        f"val={args.target_val_trajectories:,} trajs, heldout={args.target_heldout_trajectories:,} trajs",
        flush=True,
    )

    manifest = build_ablation_pool_from_iterators(
        open_swe_iter=_round_robin_iters(open_swe_named),
        swe_smith_iter=_round_robin_iters(swe_smith_named),
        output_dir=out_dir,
        decontam=decontam,
        target_train_bytes=target_train_bytes,
        open_swe_train_ratio=args.open_swe_ratio,
        target_val_trajectories=args.target_val_trajectories,
        target_heldout_trajectories=args.target_heldout_trajectories,
        max_non_python_ratio=args.max_non_python_ratio,
        heldout_permille=args.heldout_permille,
        val_permille=args.val_permille,
        split_salt=args.split_salt,
        log_every=args.log_every,
    )
    print("[prepare_pool] Core SWE ablation pool complete:", json.dumps(manifest["splits"], indent=2), flush=True)

    # Release streaming iterators promptly before auxiliary extraction.
    open_swe_named.clear()
    swe_smith_named.clear()
    gc.collect()

    if args.aux_tok_bytes > 0:
        print(f"[prepare_pool] Extracting {args.aux_tok_bytes/1e6:.1f} MB auxiliary tokenizer mix...", flush=True)
        aux_summary = extract_aux_tokenizer_corpus(
            output_dir=out_dir,
            decontam=decontam,
            target_bytes=args.aux_tok_bytes,
            hf_token=hf_token,
        )
        print("[prepare_pool] Auxiliary tokenizer corpus complete:", json.dumps(aux_summary, indent=2), flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare Stage 0 500M ablation pool and 1,000 held-out trajectories.")
    p.add_argument("--output-dir", type=str, default="data_raw/ablation_pool")
    p.add_argument("--target-train-tokens", type=int, default=500_000_000)
    p.add_argument(
        "--est-bytes-per-token",
        type=float,
        default=4.1,
        help="Conservative UTF-8 bytes/token multiplier so packed train shards comfortably exceed 500M tokens.",
    )
    p.add_argument("--open-swe-ratio", type=float, default=0.80)
    p.add_argument("--target-val-trajectories", type=int, default=1000)
    p.add_argument("--target-heldout-trajectories", type=int, default=1000)
    p.add_argument("--max-non-python-ratio", type=float, default=0.05)
    p.add_argument("--heldout-permille", type=int, default=80)
    p.add_argument("--val-permille", type=int, default=80)
    p.add_argument("--split-salt", type=str, default="miniswe-v1-repo-split")
    p.add_argument("--open-swe-splits", nargs="+", default=list(OPEN_SWE_SPLITS))
    p.add_argument("--swe-smith-splits", nargs="+", default=list(SWE_SMITH_SPLITS))
    p.add_argument(
        "--aux-tok-bytes",
        type=int,
        default=250_000_000,
        help="Bytes of OpenCodeInstruct + smoltalk text for the 75/25 tokenizer mix (0 to skip).",
    )
    p.add_argument("--log-every", type=int, default=500)
    return p


if __name__ == "__main__":
    run_cli(build_arg_parser().parse_args())
    # Work around pyarrow/hf-xet background C++ thread PyGILState_Release abort at interpreter finalization.
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
