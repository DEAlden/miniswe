"""Canonical trajectory formatting, special tokens, and per-token role masks.

Single source of truth shared across data preparation, BPE tokenization/packing,
pretraining role-weighted loss, and AgenticBPB evaluation.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

# Fixed special tokens (IDs 0..9 in the 32,768 BPE vocabulary).
PAD_TOKEN = "<|pad|>"
EOT_TOKEN = "<|endoftext|>"
IM_START_TOKEN = "<|im_start|>"
IM_END_TOKEN = "<|im_end|>"
THINK_START_TOKEN = "<think>"
THINK_END_TOKEN = "</think>"
TOOL_CALL_START_TOKEN = "<tool_call>"
TOOL_CALL_END_TOKEN = "</tool_call>"
TOOL_RESP_START_TOKEN = "<tool_response>"
TOOL_RESP_END_TOKEN = "</tool_response>"

SPECIAL_TOKENS: list[str] = [
    PAD_TOKEN,
    EOT_TOKEN,
    IM_START_TOKEN,
    IM_END_TOKEN,
    THINK_START_TOKEN,
    THINK_END_TOKEN,
    TOOL_CALL_START_TOKEN,
    TOOL_CALL_END_TOKEN,
    TOOL_RESP_START_TOKEN,
    TOOL_RESP_END_TOKEN,
]

# uint8 role IDs persisted in *.role.bin shards alongside uint16 token IDs in *.bin.
ROLE_IGNORE = 0            # weight 0.00: padding / masked positions
ROLE_SYSTEM_AND_ENV = 1    # weight 0.05: system, user, tool_response, turn headers, EOT
ROLE_THINK = 2             # weight 0.50: <think>...</think> reasoning trace
ROLE_ASSISTANT_PROSE = 3   # weight 0.50: assistant natural language reply & assistant <|im_end|>
ROLE_TOOL_CALL_META = 4    # weight 1.00: <tool_call> wrapper and tool name
ROLE_TOOL_ARGS = 5         # weight 1.00: strictly the JSON arguments payload (AgenticBPB target)

ROLE_NAMES: dict[int, str] = {
    ROLE_IGNORE: "ignore",
    ROLE_SYSTEM_AND_ENV: "system_and_env",
    ROLE_THINK: "think",
    ROLE_ASSISTANT_PROSE: "assistant_prose",
    ROLE_TOOL_CALL_META: "tool_call_meta",
    ROLE_TOOL_ARGS: "tool_args",
}

DEFAULT_ROLE_WEIGHTS: tuple[float, ...] = (
    0.0,   # ROLE_IGNORE
    0.05,  # ROLE_SYSTEM_AND_ENV
    0.5,   # ROLE_THINK
    0.5,   # ROLE_ASSISTANT_PROSE
    1.0,   # ROLE_TOOL_CALL_META
    1.0,   # ROLE_TOOL_ARGS
)

_COMMIT_SUFFIX_RE = re.compile(r"\.[0-9a-fA-F]{6,40}\..*$")
_XML_FUNC_RE = re.compile(r"<function=([^\s>]+)>(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^\s>]+)>(.*?)</parameter>", re.DOTALL)
_INLINE_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(
    re.escape(TOOL_CALL_START_TOKEN) + r"\s*(.*?)\s*" + re.escape(TOOL_CALL_END_TOKEN),
    re.DOTALL,
)


def role_weights_from_config(loss_weights_cfg: dict[str, float] | None) -> list[float]:
    """Build a 6-element lookup table indexed by ROLE_* IDs from YAML config."""
    if not loss_weights_cfg:
        return list(DEFAULT_ROLE_WEIGHTS)
    w_tool = float(loss_weights_cfg.get("tool_args", 1.0))
    w_think = float(loss_weights_cfg.get("think", 0.5))
    w_prose = float(loss_weights_cfg.get("assistant_prose", 0.5))
    w_env = float(loss_weights_cfg.get("system_and_tool_response", 0.05))
    return [0.0, w_env, w_think, w_prose, w_tool, w_tool]


def canonical_repo_name(record: dict[str, Any], source: str = "") -> str:
    """Extract and normalize an `owner/repo` identifier across SWE trace sources.

    Ensures identical repositories in `Open-SWE-Traces` and `SWE-smith-trajectories`
    hash into the exact same Train / Val / Held-out bucket with zero overlap.
    """
    raw_repo = record.get("repo")
    if isinstance(raw_repo, str) and raw_repo.strip():
        repo = raw_repo.strip()
        if "__" in repo and "/" not in repo:
            repo = repo.replace("__", "/", 1)
    else:
        instance_id = str(record.get("instance_id") or record.get("traj_id") or "").strip()
        if not instance_id:
            return f"unknown/{source or 'generic'}"
        # Strip SWE-smith commit hash suffix like `.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u`
        prefix = _COMMIT_SUFFIX_RE.sub("", instance_id)
        if prefix == instance_id and "." in instance_id:
            prefix = instance_id.split(".", 1)[0]
        if "__" in prefix:
            repo = prefix.replace("__", "/", 1)
        elif "/" in prefix:
            repo = prefix
        else:
            # Fallback for `owner_repo_pr123` patterns
            parts = prefix.split("_")
            repo = f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else prefix

    repo = repo.strip().strip("/").lower()
    repo = re.sub(r"/+", "/", repo)
    return repo or f"unknown/{source or 'generic'}"


def assign_repo_split(
    repo: str,
    *,
    salt: str = "miniswe-v1-repo-split",
    heldout_permille: int = 80,
    val_permille: int = 80,
) -> str:
    """Deterministically assign a canonical repository name to heldout / val / train.

    Uses blake2b over `salt:repo` mod 1000 so split membership depends strictly on
    the repository name and never leaks the same repo across splits.
    """
    if heldout_permille < 0 or val_permille < 0 or heldout_permille + val_permille >= 1000:
        raise ValueError("heldout_permille + val_permille must be in [0, 999]")
    norm_repo = repo.strip().strip("/").lower()
    digest = hashlib.blake2b(f"{salt}:{norm_repo}".encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % 1000
    if bucket < heldout_permille:
        return "heldout"
    if bucket < heldout_permille + val_permille:
        return "val"
    return "train"


def flatten_content(content: Any) -> str:
    """Convert string or Anthropic/OpenAI multimodal content lists into plain UTF-8 text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item and item["text"] is not None:
                    parts.append(str(item["text"]))
                elif "content" in item and item["content"] is not None:
                    parts.append(str(item["content"]))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        if "text" in content and content["text"] is not None:
            return str(content["text"])
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def normalize_tool_call(tc: Any) -> tuple[str, str] | None:
    """Normalize a structured tool call object to `(tool_name, valid_json_args_str)`."""
    if not isinstance(tc, dict):
        return None
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = str(fn.get("name") or "").strip()
    if not name:
        return None
    raw_args = fn.get("arguments")
    if raw_args is None or raw_args == "":
        return name, "{}"
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return name, "{}"
        try:
            parsed = json.loads(stripped)
            return name, json.dumps(parsed, ensure_ascii=False)
        except (json.JSONDecodeError, TypeError):
            return name, json.dumps({"raw_arguments": raw_args}, ensure_ascii=False)
    if isinstance(raw_args, (dict, list)):
        return name, json.dumps(raw_args, ensure_ascii=False)
    return name, json.dumps({"value": raw_args}, ensure_ascii=False)


def parse_xml_tool_calls(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Extract SWE-agent XML `<function=...><parameter=...>` calls into canonical JSON."""
    if "<function=" not in text:
        return text, []
    calls: list[tuple[str, str]] = []
    for match in _XML_FUNC_RE.finditer(text):
        func_name = match.group(1).strip()
        body = match.group(2)
        params: dict[str, str] = {}
        for pmatch in _XML_PARAM_RE.finditer(body):
            pkey = pmatch.group(1).strip()
            pval = pmatch.group(2)
            # Standard SWE-agent XML strips one leading/trailing newline around param values.
            if pval.startswith("\n"):
                pval = pval[1:]
            if pval.endswith("\n"):
                pval = pval[:-1]
            params[pkey] = pval
        if func_name:
            calls.append((func_name, json.dumps(params, ensure_ascii=False)))
    cleaned = _XML_FUNC_RE.sub("", text).strip()
    return cleaned, calls


def _append_span(spans: list[tuple[str, int]], text: str, role_id: int) -> None:
    if not text:
        return
    if spans and spans[-1][1] == role_id:
        spans[-1] = (spans[-1][0] + text, role_id)
    else:
        spans.append((text, role_id))


def render_trajectory_spans(messages: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """Serialize a multi-turn trajectory into canonical `(text, role_id)` spans.

    Every `<tool_call>` block is guaranteed to contain valid JSON of the form:
        {"name": "<tool>", "arguments": <json_args>}
    with `<json_args>` tagged exclusively as `ROLE_TOOL_ARGS` (5) so `AgenticBPB`
    measures bits-per-UTF-8-byte strictly on tool argument payloads.
    """
    spans: list[tuple[str, int]] = []
    has_any_turn = False

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = flatten_content(msg.get("content"))

        if role == "system":
            if content:
                _append_span(
                    spans,
                    f"{IM_START_TOKEN}system\n{content}{IM_END_TOKEN}\n",
                    ROLE_SYSTEM_AND_ENV,
                )
                has_any_turn = True

        elif role == "user":
            if not content:
                continue
            # SWE-smith XML/ticks encode tool observations as user messages prefixed with OBSERVATION:.
            if content.lstrip().startswith("OBSERVATION:"):
                _append_span(
                    spans,
                    f"{IM_START_TOKEN}tool\n{TOOL_RESP_START_TOKEN}\n{content}\n"
                    f"{TOOL_RESP_END_TOKEN}{IM_END_TOKEN}\n",
                    ROLE_SYSTEM_AND_ENV,
                )
            else:
                _append_span(
                    spans,
                    f"{IM_START_TOKEN}user\n{content}{IM_END_TOKEN}\n",
                    ROLE_SYSTEM_AND_ENV,
                )
            has_any_turn = True

        elif role == "tool":
            _append_span(
                spans,
                f"{IM_START_TOKEN}tool\n{TOOL_RESP_START_TOKEN}\n{content}\n"
                f"{TOOL_RESP_END_TOKEN}{IM_END_TOKEN}\n",
                ROLE_SYSTEM_AND_ENV,
            )
            has_any_turn = True

        elif role == "assistant":
            reasoning = flatten_content(msg.get("reasoning_content"))
            if not reasoning:
                reasoning = flatten_content(msg.get("thought"))

            # SWE-smith `tool` split duplicates `thought` into `content`.
            if reasoning and content.strip() == reasoning.strip():
                content = ""

            # Extract inline <think>...</think> blocks if no separate reasoning field exists.
            if not reasoning and THINK_START_TOKEN in content and THINK_END_TOKEN in content:
                think_parts = [m.strip() for m in _INLINE_THINK_RE.findall(content) if m.strip()]
                if think_parts:
                    reasoning = "\n\n".join(think_parts)
                    content = _INLINE_THINK_RE.sub("", content).strip()

            raw_tcs = msg.get("tool_calls")
            tool_calls: list[tuple[str, str]] = []
            if isinstance(raw_tcs, list):
                for tc in raw_tcs:
                    norm = normalize_tool_call(tc)
                    if norm is not None:
                        tool_calls.append(norm)

            if not tool_calls and "<function=" in content:
                content, xml_calls = parse_xml_tool_calls(content)
                tool_calls.extend(xml_calls)

            has_reasoning = bool(reasoning.strip())
            has_content = bool(content.strip())
            has_tools = bool(tool_calls)
            if not (has_reasoning or has_content or has_tools):
                continue

            _append_span(spans, f"{IM_START_TOKEN}assistant\n", ROLE_SYSTEM_AND_ENV)
            if has_reasoning:
                _append_span(
                    spans,
                    f"{THINK_START_TOKEN}\n{reasoning}\n{THINK_END_TOKEN}\n",
                    ROLE_THINK,
                )
            if has_content:
                _append_span(spans, f"{content}\n", ROLE_ASSISTANT_PROSE)
            for tool_name, args_json in tool_calls:
                name_json = json.dumps(tool_name, ensure_ascii=False)
                _append_span(
                    spans,
                    f'{TOOL_CALL_START_TOKEN}\n{{"name": {name_json}, "arguments": ',
                    ROLE_TOOL_CALL_META,
                )
                _append_span(spans, args_json, ROLE_TOOL_ARGS)
                _append_span(spans, f"}}\n{TOOL_CALL_END_TOKEN}\n", ROLE_TOOL_CALL_META)
            _append_span(spans, f"{IM_END_TOKEN}\n", ROLE_ASSISTANT_PROSE)
            has_any_turn = True

    if has_any_turn:
        _append_span(spans, EOT_TOKEN, ROLE_SYSTEM_AND_ENV)
    return spans


def spans_to_text(spans: list[tuple[str, int]]) -> str:
    """Join `(text, role_id)` spans into the full canonical trajectory string."""
    return "".join(text for text, _ in spans)


def extract_tool_call_blocks(text: str) -> list[str]:
    """Extract raw JSON payloads inside `<tool_call>...</tool_call>` blocks."""
    return [m.group(1) for m in _TOOL_CALL_BLOCK_RE.finditer(text)]


def count_tool_args_spans(spans: list[tuple[str, int]]) -> int:
    """Count the number of `ROLE_TOOL_ARGS` spans in a rendered trajectory."""
    return sum(1 for _, r in spans if r == ROLE_TOOL_ARGS)
