#!/usr/bin/env python3
"""Fail-closed HF/OAuth2 queue monitor, auto-archiver, and single-runtime reclaimer.

Designed to run safely inside unattended Remote scheduled turns (`.venv/bin/python`)
WITHOUT touching any `*.colab.dev` host:
  - Reads private HF metadata & bounded small JSON/JSONL files at ONE pinned commit SHA.
  - Strictly verifies completed runs and auto-archives them to `docs/stage1_reports/`
    without overwriting conflicting files, even while the A100 stays alive for the next job.
  - Calls `delete_runtime(expected_runtime_name)` via official Colab OAuth2 Public API
    (through `google-colab-cli`'s Python subprocess with `connectionInfo` stripped) ONCE
    if and only if `--reclaim` is passed, `queue_done.json` exists and matches identity,
    all completed jobs pass strict verification & archive read-back, and any wall-stopped
    job has a verified post-start HF checkpoint (`size > 0`).
  - Default mode is strictly read-only. Never calls `stop-all` or `collect-and-stop`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PINNED_QUOTA_PROJECT = "project-74466d44-394f-41de-8d2"
PINNED_HF_REPO = "DEAlden/miniswe-dev"
PINNED_HF_REPO_TYPE = "model"

DEFAULT_REPORTS_DIR = REPO_ROOT / "docs" / "stage1_reports"
COLAB_CLI_PYTHON = Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python"

MAX_STATUS_BYTES = 1_000_000
MAX_SUMMARY_BYTES = 2_000_000
MAX_METRICS_BYTES = 20_000_000
MAX_LATEST_BYTES = 1_000_000
MAX_REDIRECTS = 5

ALLOWED_CLEAN_STOP_REASONS = frozenset({"all_completed", "wall_budget_reached", "wall_budget_exhausted"})

_URL_RE = re.compile(r"https?://[^\s'\"<>]+")


def _sanitize_text(text: str, extra_secrets: list[str] | None = None) -> str:
    if not text:
        return ""
    out = str(text)
    secrets: list[str] = []
    for env_key in ("HF_TOKEN", "HF_TOKEN_DEALDEN"):
        val = os.environ.get(env_key)
        if val:
            secrets.append(val)
    if extra_secrets:
        secrets.extend(s for s in extra_secrets if s)
    for sec in secrets:
        if len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    out = _URL_RE.sub(
        lambda m: f"https://{urllib.parse.urlparse(m.group(0)).hostname or '<host>'}/[REDACTED]",
        out,
    )
    return out[:600]


def _sanitize_usage(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    return {
        "balance_cu": usage.get("balance_cu"),
        "usage_rate_per_hr": usage.get("usage_rate_per_hr"),
        "active_assignments": usage.get("active_assignments"),
        "returncode": usage.get("returncode"),
    }


def _parse_iso_utc(value: Any) -> dt.datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(dt.timezone.utc)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_exact_int(value: Any) -> bool:
    return type(value) is int


def _extract_runtime_names(runtimes: Any) -> list[str]:
    if not isinstance(runtimes, list):
        raise ValueError("list_runtimes returned a non-list payload")
    names: list[str] = []
    for item in runtimes:
        if not isinstance(item, dict):
            raise ValueError("list_runtimes entry is not a dict")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("list_runtimes entry missing string name")
        names.append(name.strip())
    return names


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            tf.write(data)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _validate_job_file(
    job_file: Path,
    *,
    expected_runtime_name: str,
    expected_queue_id: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if not expected_runtime_name.startswith("runtimes/"):
        errors.append("expected_runtime_name_invalid")
    if not expected_queue_id.strip():
        errors.append("expected_queue_id_empty")
    if not job_file.is_file():
        return None, errors + [f"missing_job_file:{job_file}"]
    try:
        job = json.loads(job_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, errors + [f"job_file_parse_error:{type(exc).__name__}"]
    if not isinstance(job, dict):
        return None, errors + ["job_file_not_object"]

    if job.get("runtime_name") != expected_runtime_name:
        errors.append("runtime_name_mismatch")
    if job.get("queue_id") != expected_queue_id:
        errors.append("queue_id_mismatch")
    if job.get("quota_project") != PINNED_QUOTA_PROJECT:
        errors.append("quota_project_mismatch")
    if job.get("hf_repo") != PINNED_HF_REPO:
        errors.append("hf_repo_mismatch")
    if _parse_iso_utc(job.get("started_at_utc")) is None:
        errors.append("started_at_utc_invalid")

    jobs = job.get("jobs")
    if not isinstance(jobs, list) or len(jobs) == 0:
        errors.append("jobs_missing_or_empty")
    else:
        seen_runs: set[str] = set()
        for idx, spec in enumerate(jobs):
            if not isinstance(spec, dict):
                errors.append(f"job_{idx}_not_object")
                continue
            rname = spec.get("run_name")
            prefix = spec.get("hf_run_prefix")
            if not isinstance(rname, str) or not rname or "/" in rname or ".." in rname:
                errors.append(f"job_{idx}_run_name_invalid")
            elif rname in seen_runs:
                errors.append(f"job_{idx}_duplicate_run_name")
            else:
                seen_runs.add(rname)
            if not isinstance(spec.get("experiment_id"), str) or not spec["experiment_id"]:
                errors.append(f"job_{idx}_experiment_id_invalid")
            if not _is_exact_int(spec.get("seed")):
                errors.append(f"job_{idx}_seed_invalid")
            if not (_is_exact_int(spec.get("expected_steps")) and spec["expected_steps"] > 0):
                errors.append(f"job_{idx}_expected_steps_invalid")
            if not (_is_exact_int(spec.get("expected_tokens_seen")) and spec["expected_tokens_seen"] > 0):
                errors.append(f"job_{idx}_expected_tokens_seen_invalid")
            if not isinstance(prefix, str) or not prefix.strip("/").startswith("stage1/"):
                errors.append(f"job_{idx}_hf_run_prefix_invalid")

    if errors:
        return None, errors
    return job, []


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ProductionColabClient:
    """Thin wrapper allowing ONLY list_runtimes, get_usage, and literal single-runtime delete."""

    def __init__(self, expected_runtime_name: str, quota_project: str = PINNED_QUOTA_PROJECT) -> None:
        if quota_project != PINNED_QUOTA_PROJECT:
            raise ValueError("Refusing to initialize client for non-pinned quota project")
        if not expected_runtime_name.startswith("runtimes/"):
            raise ValueError("Expected runtime name must start with 'runtimes/'")
        if not COLAB_CLI_PYTHON.is_file():
            raise RuntimeError(f"colab-cli Python interpreter not found: {COLAB_CLI_PYTHON}")
        self._expected_runtime_name = expected_runtime_name

    def _run_op(self, op: str, runtime_name: str | None = None, *, timeout: float = 90.0) -> Any:
        if op not in ("list_runtimes", "get_usage", "delete_runtime"):
            raise ValueError(f"Disallowed Colab API op: {op}")
        if op == "delete_runtime" and runtime_name != self._expected_runtime_name:
            raise ValueError(f"Refusing to delete non-pinned runtime: {runtime_name}")

        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            "from scripts.colab_public_api import ColabPublicAPIClient\n"
            f"client = ColabPublicAPIClient(quota_project={PINNED_QUOTA_PROJECT!r})\n"
            f"op = {op!r}\n"
            "if op == 'list_runtimes':\n"
            "    raw = client.list_runtimes()\n"
            "    # Strip connectionInfo immediately so proxy tokens never leave this subprocess.\n"
            "    out = [{'name': r.get('name'), 'runtimeSpec': r.get('runtimeSpec'), 'state': r.get('state')} for r in raw if isinstance(r, dict)]\n"
            "elif op == 'get_usage':\n"
            "    u = client.get_usage()\n"
            "    out = {k: u.get(k) for k in ('balance_cu', 'usage_rate_per_hr', 'active_assignments', 'returncode')}\n"
            "elif op == 'delete_runtime':\n"
            f"    out = client.delete_runtime({self._expected_runtime_name!r})\n"
            "else:\n"
            "    raise SystemExit(2)\n"
            "print('__COLAB_JSON__:' + json.dumps(out, ensure_ascii=False))\n"
        )
        env = os.environ.copy()
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(
            [str(COLAB_CLI_PYTHON), "-u", "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            err_tail = _sanitize_text((proc.stderr or proc.stdout or "").strip()[-400:])
            raise RuntimeError(f"Colab subprocess {op} failed (rc={proc.returncode}): {err_tail}")
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith("__COLAB_JSON__:"):
                return json.loads(line.split("__COLAB_JSON__:", 1)[1])
        raise RuntimeError(f"Colab subprocess {op} produced no JSON marker")

    def list_runtimes(self) -> list[dict[str, Any]]:
        return self._run_op("list_runtimes")

    def get_usage(self) -> dict[str, Any]:
        return self._run_op("get_usage")

    def delete_runtime(self, runtime_name: str) -> dict[str, Any]:
        if runtime_name != self._expected_runtime_name:
            raise ValueError(f"Refusing to delete non-pinned runtime: {runtime_name}")
        return self._run_op("delete_runtime", self._expected_runtime_name)


class ProductionHFClient:
    """Read-only private HF client pinning a single commit SHA with bounded in-memory reads."""

    def __init__(
        self,
        allowed_prefixes: list[str],
        repo_id: str = PINNED_HF_REPO,
        repo_type: str = PINNED_HF_REPO_TYPE,
    ) -> None:
        if repo_id != PINNED_HF_REPO or repo_type != PINNED_HF_REPO_TYPE:
            raise ValueError("Refusing to initialize HF client for non-pinned repo")
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN environment variable is required")
        from huggingface_hub import HfApi

        self._allowed_prefixes = tuple(f"{p.strip('/')}/" for p in allowed_prefixes if p.strip("/"))
        self._token = token
        self._api = HfApi(token=token)
        self._no_redir = urllib.request.build_opener(_NoRedirectHandler)

    def get_commit_sha(self) -> str:
        info = self._api.repo_info(
            repo_id=PINNED_HF_REPO,
            repo_type=PINNED_HF_REPO_TYPE,
            files_metadata=False,
        )
        sha = getattr(info, "sha", None)
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise RuntimeError("HF repo_info returned an invalid commit SHA")
        return sha

    def list_tree(self, prefix: str, revision: str) -> dict[str, int]:
        from huggingface_hub.hf_api import RepoFile

        try:
            entries = list(
                self._api.list_repo_tree(
                    PINNED_HF_REPO,
                    path_in_repo=prefix,
                    revision=revision,
                    recursive=True,
                    repo_type=PINNED_HF_REPO_TYPE,
                )
            )
        except Exception as exc:
            resp = getattr(exc, "response", None)
            status = getattr(resp, "status_code", None)
            if status == 404 or "EntryNotFound" in type(exc).__name__ or "404" in str(exc):
                return {}
            raise
        result: dict[str, int] = {}
        for entry in entries:
            if isinstance(entry, RepoFile):
                result[str(entry.path)] = int(entry.size)
        return result

    def fetch_bytes(self, repo_path: str, revision: str, *, max_bytes: int) -> bytes:
        if not any(repo_path.startswith(pref) for pref in self._allowed_prefixes):
            raise ValueError(f"Refusing to fetch path outside allowed prefixes: {repo_path}")
        if repo_path.endswith(".pt"):
            raise ValueError("Refusing to download checkpoint weight file")

        url = f"https://huggingface.co/{PINNED_HF_REPO}/resolve/{revision}/{repo_path}"
        current_url = url
        for _hop in range(MAX_REDIRECTS + 1):
            parsed = urllib.parse.urlparse(current_url)
            if parsed.scheme != "https" or not parsed.hostname:
                raise RuntimeError("Refusing non-HTTPS HF URL")
            headers = {"Authorization": f"Bearer {self._token}"} if parsed.hostname == "huggingface.co" else {}
            req = urllib.request.Request(current_url, headers=headers, method="GET")
            try:
                with self._no_redir.open(req, timeout=20) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"Unexpected HF HTTP status: {resp.status}")
                    data = resp.read(max_bytes + 1)
                    if len(data) > max_bytes:
                        raise RuntimeError(f"HF file exceeded max_bytes cap ({max_bytes})")
                    return data
            except urllib.error.HTTPError as he:
                if he.code in (301, 302, 303, 307, 308):
                    loc = he.headers.get("Location", "")
                    if not loc:
                        raise RuntimeError(f"HF redirect {he.code} missing Location")
                    current_url = urllib.parse.urljoin(current_url, loc)
                    continue
                raise RuntimeError(f"HF HTTP {he.code} for {repo_path}") from None
        raise RuntimeError(f"Exceeded max redirects ({MAX_REDIRECTS}) for {repo_path}")


def _verify_completed_job_artifacts(
    *,
    job_spec: dict[str, Any],
    started_dt: dt.datetime,
    require_post_start_timestamp: bool,
    tree: dict[str, int],
    summary_bytes: bytes,
    metrics_bytes: bytes,
    latest_bytes: bytes,
) -> tuple[bool, list[str], dict[str, Any]]:
    failed: list[str] = []
    details: dict[str, Any] = {}
    run_name = job_spec["run_name"]
    exp_id = job_spec["experiment_id"]
    seed = job_spec["seed"]
    exp_steps = job_spec["expected_steps"]
    exp_tokens = job_spec["expected_tokens_seen"]
    prefix = job_spec["hf_run_prefix"].strip("/")
    final_ckpt_name = f"step_{exp_steps:07d}.pt"
    final_ckpt_path = f"{prefix}/checkpoints/{final_ckpt_name}"

    try:
        summary = json.loads(summary_bytes.decode("utf-8"))
    except Exception as exc:
        return False, [f"{run_name}:summary_parse_error:{type(exc).__name__}"], details
    if not isinstance(summary, dict):
        failed.append(f"{run_name}:summary_not_object")
    else:
        if summary.get("run_name") != run_name:
            failed.append(f"{run_name}:summary_run_name_mismatch")
        if summary.get("completed") is not True:
            failed.append(f"{run_name}:summary_completed_not_true")
        cfg = summary.get("config")
        if not isinstance(cfg, dict):
            failed.append(f"{run_name}:summary_config_missing")
        else:
            if cfg.get("experiment_id") != exp_id:
                failed.append(f"{run_name}:summary_experiment_id_mismatch")
            if not (_is_exact_int(cfg.get("seed")) and cfg["seed"] == seed):
                failed.append(f"{run_name}:summary_seed_mismatch")
        if not (_is_exact_int(summary.get("final_step")) and summary["final_step"] == exp_steps):
            failed.append(f"{run_name}:summary_final_step_mismatch")
        if not (_is_exact_int(summary.get("total_steps")) and summary["total_steps"] == exp_steps):
            failed.append(f"{run_name}:summary_total_steps_mismatch")
        if not (_is_exact_int(summary.get("tokens_seen")) and summary["tokens_seen"] == exp_tokens):
            failed.append(f"{run_name}:summary_tokens_seen_mismatch")
        upload_errs = summary.get("hf_upload_errors")
        if not (isinstance(upload_errs, list) and len(upload_errs) == 0):
            failed.append(f"{run_name}:summary_hf_upload_errors_nonempty_or_invalid")
        details["summary"] = {
            "run_name": summary.get("run_name"),
            "completed": summary.get("completed"),
            "final_step": summary.get("final_step"),
            "total_steps": summary.get("total_steps"),
            "tokens_seen": summary.get("tokens_seen"),
            "final_step_loss": summary.get("final_step_loss"),
            "best_agentic_bpb": summary.get("best_agentic_bpb"),
            "elapsed_train_sec": summary.get("elapsed_train_sec"),
        }

    try:
        metrics_text = metrics_bytes.decode("utf-8")
    except Exception as exc:
        failed.append(f"{run_name}:metrics_utf8_error:{type(exc).__name__}")
        metrics_text = ""

    raw_lines = [ln for ln in metrics_text.splitlines() if ln.strip()]
    if not raw_lines:
        failed.append(f"{run_name}:metrics_empty")
    matched_final = 0
    contradictory_final = 0
    for idx, ln in enumerate(raw_lines, start=1):
        try:
            rec = json.loads(ln)
        except Exception:
            failed.append(f"{run_name}:metrics_invalid_json_line_{idx}")
            break
        if not isinstance(rec, dict):
            failed.append(f"{run_name}:metrics_non_object_line_{idx}")
            break
        if rec.get("type") == "train" and _is_exact_int(rec.get("step")) and rec["step"] == exp_steps:
            tok_ok = _is_exact_int(rec.get("tokens_seen")) and rec["tokens_seen"] == exp_tokens
            tot_ok = "total_steps" not in rec or (
                _is_exact_int(rec.get("total_steps")) and rec["total_steps"] == exp_steps
            )
            if tok_ok and tot_ok:
                matched_final += 1
            else:
                contradictory_final += 1
    if matched_final < 1:
        failed.append(f"{run_name}:metrics_missing_final_train_record")
    if contradictory_final > 0:
        failed.append(f"{run_name}:metrics_contradictory_final_train_record")
    details["metrics"] = {
        "line_count": len(raw_lines),
        "bytes": len(metrics_bytes),
        "sha256": _sha256_bytes(metrics_bytes),
    }

    try:
        latest = json.loads(latest_bytes.decode("utf-8"))
    except Exception as exc:
        failed.append(f"{run_name}:latest_parse_error:{type(exc).__name__}")
        latest = None
    if not isinstance(latest, dict):
        failed.append(f"{run_name}:latest_not_object")
    else:
        saved_dt = _parse_iso_utc(latest.get("saved_at_utc"))
        if saved_dt is None:
            failed.append(f"{run_name}:latest_saved_at_invalid")
        elif require_post_start_timestamp and saved_dt < started_dt:
            failed.append(f"{run_name}:latest_saved_at_before_start")
        if not (_is_exact_int(latest.get("step")) and latest["step"] == exp_steps):
            failed.append(f"{run_name}:latest_step_mismatch")
        if not (_is_exact_int(latest.get("tokens_seen")) and latest["tokens_seen"] == exp_tokens):
            failed.append(f"{run_name}:latest_tokens_seen_mismatch")
        if latest.get("latest_checkpoint") != final_ckpt_name:
            failed.append(f"{run_name}:latest_checkpoint_name_mismatch")
        ckpt_size = tree.get(final_ckpt_path)
        if not (isinstance(ckpt_size, int) and ckpt_size > 0):
            failed.append(f"{run_name}:final_checkpoint_missing_or_empty")
        details["latest_checkpoint"] = {
            "latest_checkpoint": latest.get("latest_checkpoint"),
            "step": latest.get("step"),
            "tokens_seen": latest.get("tokens_seen"),
            "saved_at_utc": latest.get("saved_at_utc"),
            "matched_size_bytes": ckpt_size,
        }

    return len(failed) == 0, failed, details


def _verify_wall_stopped_job_artifacts(
    *,
    job_spec: dict[str, Any],
    started_dt: dt.datetime,
    tree: dict[str, int],
    summary_bytes: bytes,
    latest_bytes: bytes,
) -> tuple[bool, list[str]]:
    failed: list[str] = []
    run_name = job_spec["run_name"]
    prefix = job_spec["hf_run_prefix"].strip("/")

    try:
        summary = json.loads(summary_bytes.decode("utf-8"))
        latest = json.loads(latest_bytes.decode("utf-8"))
    except Exception as exc:
        return False, [f"{run_name}:wall_stop_parse_error:{type(exc).__name__}"]

    if not isinstance(summary, dict) or not isinstance(latest, dict):
        return False, [f"{run_name}:wall_stop_not_object"]

    if summary.get("run_name") != run_name:
        failed.append(f"{run_name}:wall_stop_run_name_mismatch")
    if summary.get("completed") is not False:
        failed.append(f"{run_name}:wall_stop_completed_not_false")
    cfg = summary.get("config")
    if not isinstance(cfg, dict):
        failed.append(f"{run_name}:wall_stop_config_missing")
    else:
        if cfg.get("experiment_id") != job_spec["experiment_id"]:
            failed.append(f"{run_name}:wall_stop_experiment_id_mismatch")
        if not (_is_exact_int(cfg.get("seed")) and cfg["seed"] == job_spec["seed"]):
            failed.append(f"{run_name}:wall_stop_seed_mismatch")
    upload_errs = summary.get("hf_upload_errors")
    if not (isinstance(upload_errs, list) and len(upload_errs) == 0):
        failed.append(f"{run_name}:wall_stop_hf_upload_errors_nonempty_or_invalid")

    f_step = summary.get("final_step")
    f_tok = summary.get("tokens_seen")
    if not (_is_exact_int(f_step) and f_step > 0):
        failed.append(f"{run_name}:wall_stop_final_step_invalid")
    if not (_is_exact_int(f_tok) and f_tok > 0):
        failed.append(f"{run_name}:wall_stop_tokens_seen_invalid")

    saved_dt = _parse_iso_utc(latest.get("saved_at_utc"))
    if saved_dt is None or saved_dt < started_dt:
        failed.append(f"{run_name}:wall_stop_latest_saved_at_before_start_or_invalid")
    if not (_is_exact_int(latest.get("step")) and latest.get("step") == f_step):
        failed.append(f"{run_name}:wall_stop_latest_step_mismatch")
    if not (_is_exact_int(latest.get("tokens_seen")) and latest.get("tokens_seen") == f_tok):
        failed.append(f"{run_name}:wall_stop_latest_tokens_mismatch")

    ckpt_name = latest.get("latest_checkpoint")
    expected_ckpt = f"step_{f_step:07d}.pt" if _is_exact_int(f_step) and f_step >= 0 else None
    if ckpt_name != expected_ckpt or not isinstance(ckpt_name, str):
        failed.append(f"{run_name}:wall_stop_latest_ckpt_name_mismatch")
    else:
        ckpt_path = f"{prefix}/checkpoints/{ckpt_name}"
        ckpt_sz = tree.get(ckpt_path)
        if not (isinstance(ckpt_sz, int) and ckpt_sz > 0):
            failed.append(f"{run_name}:wall_stop_ckpt_missing_or_empty")

    return len(failed) == 0, failed


def _archive_verified_reports(
    *,
    reports_dir: Path,
    run_name: str,
    summary_bytes: bytes,
    metrics_bytes: bytes,
    write: bool,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Verify conflicts and (when `write=True`) atomically save + read-back verify reports."""
    summary_dst = reports_dir / f"{run_name}_summary.json"
    metrics_dst = reports_dir / f"{run_name}_metrics.jsonl"
    conflicts: list[str] = []
    all_identical = True
    for dst, expected in ((summary_dst, summary_bytes), (metrics_dst, metrics_bytes)):
        if dst.exists():
            try:
                existing = dst.read_bytes()
            except Exception as exc:
                conflicts.append(f"existing_read_error:{dst.name}:{type(exc).__name__}")
                all_identical = False
                continue
            if existing != expected:
                conflicts.append(f"existing_conflict:{dst.name}")
                all_identical = False
        else:
            all_identical = False
    if conflicts:
        return "report_conflict", [], conflicts
    if not write:
        return ("already_present_identical" if all_identical else "ready_to_archive"), [], []

    saved: list[dict[str, Any]] = []
    for dst, expected in ((summary_dst, summary_bytes), (metrics_dst, metrics_bytes)):
        existed_identical = dst.exists()
        if not existed_identical:
            _atomic_write_bytes(dst, expected)
        readback = dst.read_bytes()
        if readback != expected or _sha256_bytes(readback) != _sha256_bytes(expected):
            raise RuntimeError(f"readback_mismatch:{dst.name}")
        saved.append(
            {
                "path": str(dst),
                "bytes": len(readback),
                "sha256": _sha256_bytes(readback),
                "status": "already_present_identical" if existed_identical else "saved_and_verified",
            }
        )
    return ("already_present_identical" if all_identical else "saved_and_verified"), saved, []


def run_queue_check(
    *,
    job_file: Path,
    expected_runtime_name: str,
    expected_queue_id: str,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    reclaim: bool = False,
    colab_client: Any = None,
    hf_client: Any = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    now_dt = dt.datetime.now(dt.timezone.utc)
    out: dict[str, Any] = {
        "checked_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "reclaim" if reclaim else "read_only",
        "expected_runtime_name": expected_runtime_name,
        "expected_queue_id": expected_queue_id,
        "hf_repo": PINNED_HF_REPO,
        "hf_revision_sha": None,
        "elapsed_minutes_since_start": None,
        "action": None,
        "deleted": False,
        "target_absent_after_delete": None,
        "should_pause_trigger": False,
        "queue_status": None,
        "queue_done": None,
        "jobs_report": [],
        "reports_saved": [],
        "failed_checks": [],
        "error": None,
    }

    # Gate 0: Validate local job identity
    job_obj, job_errors = _validate_job_file(
        job_file,
        expected_runtime_name=expected_runtime_name,
        expected_queue_id=expected_queue_id,
    )
    if job_obj is None:
        out["action"] = "local_job_identity_mismatch"
        out["failed_checks"] = job_errors
        return out

    started_dt = _parse_iso_utc(job_obj["started_at_utc"])
    assert started_dt is not None
    out["started_at_utc"] = job_obj["started_at_utc"]
    out["hard_deadline_utc"] = job_obj.get("hard_deadline_utc")
    out["elapsed_minutes_since_start"] = round(max(0.0, (now_dt - started_dt).total_seconds() / 60.0), 2)
    jobs: list[dict[str, Any]] = job_obj["jobs"]
    hf_queue_prefix = str(job_obj.get("hf_queue_prefix") or f"stage1/queues/{expected_queue_id}").strip("/")

    # Gate 1: Official Colab API list_runtimes + usage
    try:
        colab = colab_client if colab_client is not None else ProductionColabClient(expected_runtime_name)
        runtime_names = _extract_runtime_names(colab.list_runtimes())
        usage = _sanitize_usage(colab.get_usage())
    except Exception as exc:
        out["action"] = "colab_api_error"
        out["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
        return out

    target_present = expected_runtime_name in runtime_names
    out["target_present_initial"] = target_present
    out["other_runtime_count"] = len([n for n in runtime_names if n != expected_runtime_name])
    out["usage"] = usage

    # Gate 2: Pin ONE HF commit SHA and inspect queue + per-job metadata
    allowed_prefixes = [hf_queue_prefix] + [j["hf_run_prefix"].strip("/") for j in jobs]
    try:
        hf = hf_client if hf_client is not None else ProductionHFClient(allowed_prefixes=allowed_prefixes)
        sha = hf.get_commit_sha()
        out["hf_revision_sha"] = sha
        q_tree = hf.list_tree(hf_queue_prefix, sha)
    except Exception as exc:
        if not target_present:
            out["action"] = "target_already_absent"
            out["should_pause_trigger"] = True
            out["error"] = _sanitize_text(f"hf_metadata_error_while_absent:{type(exc).__name__}: {exc}")
            return out
        out["action"] = "hf_metadata_error"
        out["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
        return out

    q_status_path = f"{hf_queue_prefix}/queue_status.json"
    q_done_path = f"{hf_queue_prefix}/queue_done.json"
    queue_status: dict[str, Any] | None = None
    queue_done: dict[str, Any] | None = None

    try:
        if q_status_path in q_tree and 0 < q_tree[q_status_path] <= MAX_STATUS_BYTES:
            raw_s = hf.fetch_bytes(q_status_path, sha, max_bytes=MAX_STATUS_BYTES)
            obj_s = json.loads(raw_s.decode("utf-8"))
            if isinstance(obj_s, dict):
                queue_status = obj_s
                out["queue_status"] = {
                    "state": obj_s.get("state"),
                    "current_job": obj_s.get("current_job"),
                    "updated_at_utc": obj_s.get("updated_at_utc"),
                    "remaining_minutes": obj_s.get("remaining_minutes"),
                }
        if q_done_path in q_tree and 0 < q_tree[q_done_path] <= MAX_STATUS_BYTES:
            raw_d = hf.fetch_bytes(q_done_path, sha, max_bytes=MAX_STATUS_BYTES)
            obj_d = json.loads(raw_d.decode("utf-8"))
            if isinstance(obj_d, dict):
                queue_done = obj_d
                out["queue_done"] = {
                    "queue_id": obj_d.get("queue_id"),
                    "runtime_name": obj_d.get("runtime_name"),
                    "finished_at_utc": obj_d.get("finished_at_utc"),
                    "stop_reason": obj_d.get("stop_reason"),
                    "all_completed": obj_d.get("all_completed"),
                    "jobs_count": len(obj_d.get("jobs") or []) if isinstance(obj_d.get("jobs"), list) else None,
                }
    except Exception as exc:
        if not target_present:
            out["action"] = "target_already_absent"
            out["should_pause_trigger"] = True
            out["error"] = _sanitize_text(f"hf_fetch_error_while_absent:{type(exc).__name__}: {exc}")
            return out
        out["action"] = "hf_fetch_error"
        out["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
        return out

    done_jobs_by_name: dict[str, dict[str, Any]] = {}
    if isinstance(queue_done, dict) and isinstance(queue_done.get("jobs"), list):
        for entry in queue_done["jobs"]:
            if isinstance(entry, dict) and isinstance(entry.get("run_name"), str):
                done_jobs_by_name[entry["run_name"]] = entry

    # Inspect every job at pinned SHA; auto-archive strictly verified completed jobs.
    report_conflicts: list[str] = []
    job_states: dict[str, dict[str, Any]] = {}
    for spec in jobs:
        run_name = spec["run_name"]
        prefix = spec["hf_run_prefix"].strip("/")
        summary_path = f"{prefix}/run_summary.json"
        metrics_path = f"{prefix}/metrics.jsonl"
        latest_path = f"{prefix}/checkpoints/latest.json"

        j_rep: dict[str, Any] = {
            "run_name": run_name,
            "experiment_id": spec["experiment_id"],
            "hf_file_count": 0,
            "latest_checkpoint": None,
            "completed_verified": False,
            "wall_stopped_verified": False,
            "archive_status": None,
            "verification_errors": [],
        }
        try:
            tree = hf.list_tree(prefix, sha)
        except Exception as exc:
            j_rep["verification_errors"].append(_sanitize_text(f"list_tree_error:{type(exc).__name__}: {exc}"))
            out["jobs_report"].append(j_rep)
            job_states[run_name] = j_rep
            continue

        j_rep["hf_file_count"] = len(tree)
        latest_bytes: bytes | None = None
        if latest_path in tree and 0 < tree[latest_path] <= MAX_LATEST_BYTES:
            try:
                latest_bytes = hf.fetch_bytes(latest_path, sha, max_bytes=MAX_LATEST_BYTES)
                latest_obj = json.loads(latest_bytes.decode("utf-8"))
                if isinstance(latest_obj, dict):
                    ckpt_name = latest_obj.get("latest_checkpoint")
                    ckpt_full = f"{prefix}/checkpoints/{ckpt_name}" if isinstance(ckpt_name, str) else None
                    j_rep["latest_checkpoint"] = {
                        "latest_checkpoint": ckpt_name,
                        "step": latest_obj.get("step"),
                        "tokens_seen": latest_obj.get("tokens_seen"),
                        "saved_at_utc": latest_obj.get("saved_at_utc"),
                        "best_agentic_bpb": latest_obj.get("best_agentic_bpb"),
                        "matched_size_bytes": tree.get(ckpt_full) if ckpt_full else None,
                    }
            except Exception as exc:
                j_rep["verification_errors"].append(_sanitize_text(f"latest_fetch_error:{type(exc).__name__}: {exc}"))

        if summary_path in tree and 0 < tree[summary_path] <= MAX_SUMMARY_BYTES:
            try:
                summary_bytes = hf.fetch_bytes(summary_path, sha, max_bytes=MAX_SUMMARY_BYTES)
                summary_obj = json.loads(summary_bytes.decode("utf-8"))
            except Exception as exc:
                j_rep["verification_errors"].append(_sanitize_text(f"summary_fetch_error:{type(exc).__name__}: {exc}"))
                out["jobs_report"].append(j_rep)
                job_states[run_name] = j_rep
                continue

            if isinstance(summary_obj, dict) and summary_obj.get("completed") is True:
                if (
                    metrics_path in tree
                    and 0 < tree[metrics_path] <= MAX_METRICS_BYTES
                    and latest_bytes is not None
                ):
                    try:
                        metrics_bytes = hf.fetch_bytes(metrics_path, sha, max_bytes=MAX_METRICS_BYTES)
                    except Exception as exc:
                        j_rep["verification_errors"].append(
                            _sanitize_text(f"metrics_fetch_error:{type(exc).__name__}: {exc}")
                        )
                    else:
                        done_entry = done_jobs_by_name.get(run_name)
                        is_skipped = bool(done_entry and done_entry.get("status") == "skipped_already_completed")
                        v_ok, v_errs, v_details = _verify_completed_job_artifacts(
                            job_spec=spec,
                            started_dt=started_dt,
                            require_post_start_timestamp=(not is_skipped),
                            tree=tree,
                            summary_bytes=summary_bytes,
                            metrics_bytes=metrics_bytes,
                            latest_bytes=latest_bytes,
                        )
                        j_rep["verification"] = v_details
                        if v_ok:
                            j_rep["completed_verified"] = True
                            try:
                                a_status, a_saved, a_conflicts = _archive_verified_reports(
                                    reports_dir=reports_dir,
                                    run_name=run_name,
                                    summary_bytes=summary_bytes,
                                    metrics_bytes=metrics_bytes,
                                    write=reclaim,
                                )
                                j_rep["archive_status"] = a_status
                                if a_conflicts:
                                    report_conflicts.extend(a_conflicts)
                                    j_rep["verification_errors"].extend(a_conflicts)
                                if a_saved:
                                    out["reports_saved"].extend(a_saved)
                            except Exception as exc:
                                j_rep["archive_status"] = "report_save_error"
                                j_rep["verification_errors"].append(
                                    _sanitize_text(f"report_save_error:{type(exc).__name__}: {exc}")
                                )
                        else:
                            j_rep["verification_errors"].extend(v_errs)
                else:
                    j_rep["verification_errors"].append(f"{run_name}:missing_metrics_or_latest_for_completed_summary")
            elif isinstance(summary_obj, dict) and summary_obj.get("completed") is False and latest_bytes is not None:
                ws_ok, ws_errs = _verify_wall_stopped_job_artifacts(
                    job_spec=spec,
                    started_dt=started_dt,
                    tree=tree,
                    summary_bytes=summary_bytes,
                    latest_bytes=latest_bytes,
                )
                j_rep["wall_stopped_verified"] = ws_ok
                if not ws_ok:
                    j_rep["verification_errors"].extend(ws_errs)

        out["jobs_report"].append(j_rep)
        job_states[run_name] = j_rep

    # Case 1: Runtime already absent -> never touch other runtimes, pause this trigger
    if not target_present:
        out["action"] = "target_already_absent"
        out["should_pause_trigger"] = True
        if report_conflicts:
            out["failed_checks"] = report_conflicts
        return out

    # Case 2: Queue still running (no queue_done.json yet)
    if queue_done is None:
        out["action"] = "in_progress"
        if report_conflicts:
            out["failed_checks"] = report_conflicts
        return out

    # Case 3: queue_done.json exists -> run strict terminal gates before reclaiming
    if report_conflicts:
        out["action"] = "report_conflict_abort"
        out["failed_checks"] = report_conflicts
        return out

    failed: list[str] = []
    if queue_done.get("queue_id") != expected_queue_id:
        failed.append("queue_done_queue_id_mismatch")
    if queue_done.get("runtime_name") != expected_runtime_name:
        failed.append("queue_done_runtime_name_mismatch")
    finished_dt = _parse_iso_utc(queue_done.get("finished_at_utc"))
    if finished_dt is None or finished_dt < started_dt:
        failed.append("queue_done_finished_at_before_start_or_invalid")

    stop_reason = queue_done.get("stop_reason")
    if stop_reason not in ALLOWED_CLEAN_STOP_REASONS:
        failed.append(f"queue_done_unclean_stop_reason:{stop_reason}")

    done_jobs = queue_done.get("jobs")
    if not isinstance(done_jobs, list):
        failed.append("queue_done_jobs_not_list")
    else:
        job_names_set = {j["run_name"] for j in jobs}
        for entry in done_jobs:
            if not isinstance(entry, dict):
                failed.append("queue_done_job_entry_not_object")
                continue
            rname = entry.get("run_name")
            if rname not in job_names_set:
                failed.append(f"queue_done_unknown_job:{rname}")
                continue
            j_rep = job_states[rname]
            status = entry.get("status")
            if entry.get("completed") is True:
                if not j_rep["completed_verified"]:
                    failed.extend(j_rep["verification_errors"] or [f"{rname}:completed_not_verified"])
                elif reclaim and j_rep["archive_status"] not in ("saved_and_verified", "already_present_identical"):
                    failed.append(f"{rname}:archive_not_verified:{j_rep['archive_status']}")
            elif status == "stopped_wall_limit" and _is_exact_int(entry.get("returncode")) and entry["returncode"] == 0:
                if not j_rep["wall_stopped_verified"]:
                    failed.extend(j_rep["verification_errors"] or [f"{rname}:wall_stopped_not_verified"])
            else:
                failed.append(f"{rname}:unexpected_terminal_status:{status}:rc={entry.get('returncode')}")

    if stop_reason == "all_completed":
        for spec in jobs:
            rname = spec["run_name"]
            if not job_states[rname]["completed_verified"]:
                failed.append(f"{rname}:missing_completion_for_all_completed")

    if failed:
        out["action"] = "verification_failed"
        out["failed_checks"] = failed
        return out

    if not reclaim:
        out["action"] = "ready_to_reclaim_dry_run"
        return out

    # Gate 5: Re-verify local job identity and official runtime list immediately before deleting
    job_obj2, job_errors2 = _validate_job_file(
        job_file,
        expected_runtime_name=expected_runtime_name,
        expected_queue_id=expected_queue_id,
    )
    if job_obj2 is None:
        out["action"] = "local_job_identity_mismatch"
        out["failed_checks"] = job_errors2
        return out

    try:
        pre_del_names = _extract_runtime_names(colab.list_runtimes())
    except Exception as exc:
        out["action"] = "colab_api_error"
        out["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
        return out

    if expected_runtime_name not in pre_del_names:
        out["action"] = "target_already_absent"
        out["should_pause_trigger"] = True
        return out

    try:
        del_res = colab.delete_runtime(expected_runtime_name)
        out["deleted"] = True
        out["delete_result"] = {
            "runtime_name": del_res.get("runtime_name") if isinstance(del_res, dict) else expected_runtime_name,
            "http_status": del_res.get("http_status") if isinstance(del_res, dict) else None,
            "done": del_res.get("done") if isinstance(del_res, dict) else None,
        }
    except Exception as exc:
        out["action"] = "delete_error"
        out["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
        return out

    sleep_fn(2.0)

    try:
        post_names = _extract_runtime_names(colab.list_runtimes())
        post_usage = _sanitize_usage(colab.get_usage())
        absent = expected_runtime_name not in post_names
        out["target_absent_after_delete"] = absent
        out["post_other_runtime_count"] = len([n for n in post_names if n != expected_runtime_name])
        out["post_usage"] = post_usage
        if absent:
            out["action"] = "reclaimed"
            out["should_pause_trigger"] = True
        else:
            out["action"] = "delete_unverified"
    except Exception as exc:
        out["action"] = "delete_unverified"
        out["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only HF/OAuth2 queue monitor, auto-archiver, and pinned single-runtime reclaimer."
    )
    parser.add_argument("--job-file", type=Path, required=True)
    parser.add_argument("--expected-runtime-name", type=str, required=True)
    parser.add_argument("--expected-queue-id", type=str, required=True)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--reclaim", action="store_true")
    args = parser.parse_args(argv)

    result = run_queue_check(
        job_file=args.job_file,
        expected_runtime_name=args.expected_runtime_name,
        expected_queue_id=args.expected_queue_id,
        reports_dir=args.reports_dir,
        reclaim=bool(args.reclaim),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
