"""Unit tests for data.schema and data.prepare_ablation_pool."""

from __future__ import annotations

import json
import random
from pathlib import Path

from data.prepare_ablation_pool import (
    NgramDecontaminator,
    build_ablation_pool_from_iterators,
    iter_zstd_jsonl,
    normalize_words,
)
from data.schema import (
    ROLE_ASSISTANT_PROSE,
    ROLE_SYSTEM_AND_ENV,
    ROLE_THINK,
    ROLE_TOOL_ARGS,
    ROLE_TOOL_CALL_META,
    assign_repo_split,
    canonical_repo_name,
    extract_tool_call_blocks,
    render_trajectory_spans,
    spans_to_text,
)


def test_canonical_repo_name_alignment_across_sources() -> None:
    r1 = canonical_repo_name({"repo": "Django-Money/django-money"}, source="open_swe")
    r2 = canonical_repo_name(
        {"instance_id": "django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u"},
        source="swe_smith",
    )
    assert r1 == "django-money/django-money"
    assert r2 == r1
    assert assign_repo_split(r1) == assign_repo_split(r2)

    r3 = canonical_repo_name(
        {"instance_id": "django__channels.a144b4b8.lm_rewrite__9vzepjtr"},
        source="swe_smith",
    )
    assert r3 == "django/channels"


def test_render_spans_open_swe_and_swe_smith_xml_valid_json() -> None:
    # Open-SWE-Traces format with reasoning_content + structured tool_calls
    msgs_open_swe = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix bug in foo.py"},
        {
            "role": "assistant",
            "reasoning_content": "Let me inspect foo.py first.",
            "content": "Checking foo.py.",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": '{"path": "foo.py", "start_line": 1, "end_line": 20}'}}
            ],
        },
        {"role": "tool", "content": "1: def f(): return 1"},
    ]
    spans = render_trajectory_spans(msgs_open_swe)
    roles_present = {r for _, r in spans}
    assert {ROLE_SYSTEM_AND_ENV, ROLE_THINK, ROLE_ASSISTANT_PROSE, ROLE_TOOL_CALL_META, ROLE_TOOL_ARGS} <= roles_present

    full_text = spans_to_text(spans)
    blocks = extract_tool_call_blocks(full_text)
    assert len(blocks) == 1
    payload = json.loads(blocks[0])
    assert payload["name"] == "read_file"
    assert payload["arguments"] == {"path": "foo.py", "start_line": 1, "end_line": 20}

    # Check strictly that ROLE_TOOL_ARGS span equals the exact serialized arguments JSON
    args_spans = [seg for seg, r in spans if r == ROLE_TOOL_ARGS]
    assert len(args_spans) == 1
    assert json.loads(args_spans[0]) == {"path": "foo.py", "start_line": 1, "end_line": 20}

    # SWE-smith XML format + OBSERVATION user turn
    msgs_xml = [
        {"role": "system", "content": "Helper"},
        {"role": "user", "content": "Fix OriginValidator"},
        {
            "role": "assistant",
            "content": "Inspecting file:\n<function=str_replace_editor>\n<parameter=command>view</parameter>\n<parameter=path>/testbed/a.py</parameter>\n</function>",
        },
        {"role": "user", "content": "OBSERVATION:\nline 1"},
    ]
    spans_xml = render_trajectory_spans(msgs_xml)
    xml_blocks = extract_tool_call_blocks(spans_to_text(spans_xml))
    assert len(xml_blocks) == 1
    assert json.loads(xml_blocks[0]) == {
        "name": "str_replace_editor",
        "arguments": {"command": "view", "path": "/testbed/a.py"},
    }
    assert "<tool_response>\nOBSERVATION:\nline 1\n</tool_response>" in spans_to_text(spans_xml)


def test_swe_smith_thought_content_deduplication() -> None:
    msgs = [
        {"role": "user", "content": "Fix bug"},
        {
            "role": "assistant",
            "thought": "Let me find widgets.py",
            "content": "Let me find widgets.py",
            "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "ls"}'}}],
        },
    ]
    spans = render_trajectory_spans(msgs)
    text = spans_to_text(spans)
    assert text.count("Let me find widgets.py") == 1


def test_exact_13gram_decontaminator_matches_naive() -> None:
    rng = random.Random(42)
    vocab = [f"tok{i}" for i in range(40)]
    bench_docs = [" ".join(rng.choices(vocab, k=25)) for _ in range(15)]

    decontam = NgramDecontaminator(n=13, anchor_len=7)
    naive_set: set[tuple[str, ...]] = set()
    for idx, doc in enumerate(bench_docs):
        decontam.add_document(doc, f"bench_{idx}")
        w = normalize_words(doc)
        for i in range(len(w) - 12):
            naive_set.add(tuple(w[i : i + 13]))

    # Plant exact 13-grams at every possible offset mod 7 (0..6) to verify zero false negatives.
    for offset in range(14):
        prefix = [f"pad{k}" for k in range(offset)]
        bench_words = normalize_words(bench_docs[offset % len(bench_docs)])
        injected = bench_words[3:16]
        suffix = [f"end{k}" for k in range(10)]
        doc_text = " ".join(prefix + injected + suffix)
        assert decontam.check(doc_text) is not None, f"Missed 13-gram at offset {offset}"

    # Verify clean documents produce zero false positives.
    for _ in range(50):
        cand = " ".join(f"clean_{rng.randint(0, 5000)}" for _ in range(80))
        words = normalize_words(cand)
        naive_hit = any(tuple(words[i : i + 13]) in naive_set for i in range(len(words) - 12))
        fast_hit = decontam.check(cand) is not None
        assert fast_hit == naive_hit


def test_build_ablation_pool_zero_repo_overlap_and_decontam(tmp_path: Path) -> None:
    decontam = NgramDecontaminator(n=13, anchor_len=7)
    contaminated_snippet = (
        "def has_close_elements numbers list float threshold float bool check if in given list"
    )
    decontam.add_document(contaminated_snippet, "humaneval")

    def make_row(idx: int, repo: str, contaminated: bool = False) -> dict:
        extra = contaminated_snippet if contaminated else f"unique_payload_token_{idx} " * 40
        return {
            "trajectory_id": f"traj-{idx}",
            "repo": repo,
            "language": "python",
            "messages": [
                {"role": "system", "content": "System prompt."},
                {"role": "user", "content": f"Fix issue {idx}: {extra}"},
                {
                    "role": "assistant",
                    "reasoning_content": f"Analyzing repository {repo} issue {idx}.",
                    "tool_calls": [
                        {"function": {"name": "bash", "arguments": json.dumps({"command": f"pytest -k test_{idx}"})}}
                    ],
                },
                {"role": "tool", "content": "1 passed"},
            ],
        }

    # Generate enough distinct repos across open_swe and swe_smith to populate train, val, heldout.
    open_swe_rows = []
    swe_smith_rows = []
    for i in range(180):
        repo = f"org{i % 60}/repo{i % 60}"
        is_bad = (i == 5)
        open_swe_rows.append(("open_swe", "claudecode", make_row(i, repo, contaminated=is_bad)))
    for i in range(180, 260):
        repo_id = f"org{i % 60}__repo{i % 60}.abcdef12.mut__xyz{i}"
        row = make_row(i, repo="", contaminated=False)
        row.pop("repo")
        row["instance_id"] = repo_id
        row["messages"] = json.dumps(row["messages"])
        swe_smith_rows.append(("swe_smith", "tool", row))

    manifest = build_ablation_pool_from_iterators(
        open_swe_iter=iter(open_swe_rows),
        swe_smith_iter=iter(swe_smith_rows),
        output_dir=tmp_path,
        decontam=decontam,
        target_train_bytes=25_000,
        target_val_trajectories=5,
        target_heldout_trajectories=5,
        heldout_permille=150,
        val_permille=150,
        log_every=0,
    )

    assert manifest["repo_overlap_check"]["zero_leakage_verified"] is True
    assert manifest["skipped_reasons"]["decontam_hit"] == 1
    assert manifest["splits"]["train"]["total_bytes"] >= 25_000
    assert manifest["splits"]["val"]["trajectories"] == 5
    assert manifest["splits"]["heldout"]["trajectories"] == 5

    # Independently verify zero repo overlap by reading the persisted .jsonl.zst files.
    train_repos = {r["repo"] for r in iter_zstd_jsonl(tmp_path / "train_trajectories.jsonl.zst")}
    val_repos = {r["repo"] for r in iter_zstd_jsonl(tmp_path / "val_trajectories.jsonl.zst")}
    heldout_repos = {r["repo"] for r in iter_zstd_jsonl(tmp_path / "heldout_trajectories.jsonl.zst")}
    assert train_repos.isdisjoint(val_repos)
    assert train_repos.isdisjoint(heldout_repos)
    assert val_repos.isdisjoint(heldout_repos)
