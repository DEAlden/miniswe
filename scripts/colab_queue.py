#!/usr/bin/env python3
"""Kernel-busy 23.15h sequential Colab A100 queue launcher for MiniSWE Stage 1 ablations.

Fixes Colab's headless idle-kernel reaping (~23-25 min after the last Jupyter kernel
execution ends) by running the sequential queue (`E0 -> E1 -> E5 -> E4`) synchronously
inside a single active (`busy`) Jupyter kernel execution, verifying live training
progress over `iopub` up to `verify_min_step` (default 50), and then closing ONLY
the local WebSocket (`runtime.stop(shutdown_kernel=False)`).

Runs under `google-colab-cli`'s Python interpreter (stdlib + `scripts.colab_public_api`
+ `scripts.run_colab` only). Enforces single-shot allocation, literal single-runtime
teardown on startup failure (never `stop-all`), and zero secret leakage.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import queue
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_public_api import (
    DEFAULT_QUOTA_PROJECT,
    ColabPublicAPIClient,
    RuntimeHandle,
    _remote_reassemble_snippet,
    _sanitize_log_text,
    _upload_file_chunked,
    resolve_gpu_candidates,
)
from scripts.run_colab import create_repo_archive

DEFAULT_QUEUE_ID = "q24h_e0_e1_e5_e4_20261227"
DEFAULT_HF_REPO = "DEAlden/miniswe-dev"
DEFAULT_MAX_SESSION_HOURS = 23.15
DEFAULT_MIN_REMAINING_MINUTES = 25.0
DEFAULT_CHECKPOINT_INTERVAL_MINUTES = 15.0
DEFAULT_VERIFY_MIN_STEP = 50
DEFAULT_VERIFY_TIMEOUT_SEC = 900.0

_CLEAN_STOP_REASONS = frozenset({"all_completed", "wall_budget_reached", "wall_budget_exhausted"})

_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\]\s+loss=([0-9.eE+-]+)"
    r"(?:.*?tok/s=([0-9,]+(?:\.[0-9]+)?))?"
    r"(?:.*?vram=([0-9.]+)/([0-9.]+)GB)?"
)
_KERNEL_GONE = frozenset({"dead", "restarting"})


def _utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if ts is None else ts))


def build_queue_jobs_for_experiments(
    experiments: Sequence[str],
    *,
    seed: int = 42,
    config: str = "configs/ablation_100m.yaml",
    total_tokens: int = 3_000_000_000,
    global_batch_tokens: int = 262144,
    micro_batch_size: int = 4,
    seq_len: int = 4096,
    dtype: str = "bfloat16",
    log_every: int = 50,
    eval_every: int = 1000,
    eval_max_tokens: int = 2_000_000,
    keep_latest_checkpoints: int = 3,
    shards_dir: str = "data_shards/ablation_3b",
    hf_shards_prefix: str = "stage0/ablation_3b_shards",
    muon_lr: float | None = None,
    calibrate_e2_muon_lrs: Sequence[float] | None = None,
    calibrate_e2_steps: int = 200,
) -> list[dict[str, Any]]:
    """Build deterministic queue job specs for an ordered sequence of experiment IDs."""
    expected_steps = max(1, math.ceil(int(total_tokens) / int(global_batch_tokens)))
    expected_tokens_seen = expected_steps * int(global_batch_tokens)
    jobs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_exp in experiments:
        exp_id = str(raw_exp).strip().upper()
        if not exp_id:
            continue
        if exp_id in seen:
            raise ValueError(f"Duplicate experiment ID in queue: {exp_id}")
        seen.add(exp_id)
        run_name = f"{exp_id}_seed{int(seed)}"
        job_entry: dict[str, Any] = {
            "run_name": run_name,
            "experiment_id": exp_id,
            "config": config,
            "seed": int(seed),
            "total_tokens": int(total_tokens),
            "expected_steps": expected_steps,
            "expected_tokens_seen": expected_tokens_seen,
            "hf_run_prefix": f"stage1/{run_name}",
            "dtype": dtype,
            "seq_len": int(seq_len),
            "micro_batch_size": int(micro_batch_size),
            "global_batch_tokens": int(global_batch_tokens),
            "log_every": int(log_every),
            "eval_every": int(eval_every),
            "eval_max_tokens": int(eval_max_tokens),
            "keep_latest_checkpoints": int(keep_latest_checkpoints),
            "shards_dir": shards_dir,
            "hf_shards_prefix": hf_shards_prefix,
        }
        if muon_lr is not None and exp_id in ("E2", "A7"):
            job_entry["muon_lr"] = float(muon_lr)
        if calibrate_e2_muon_lrs and exp_id == "E2" and muon_lr is None:
            job_entry["calibrate_muon_lrs"] = [float(x) for x in calibrate_e2_muon_lrs]
            job_entry["calibrate_steps"] = int(calibrate_e2_steps)
        jobs.append(job_entry)
    if not jobs:
        raise ValueError("At least one experiment ID must be specified.")
    return jobs


def build_default_24h_queue_jobs() -> list[dict[str, Any]]:
    """Return the ordered 23.15h single-seed 100M x 3.0B ablation queue (`E0 -> E1 -> E5 -> E4`)."""
    return build_queue_jobs_for_experiments(("E0", "E1", "E5", "E4"))


def build_remote_queue_runner_source(
    *,
    queue_id: str,
    runtime_name: str,
    jobs: list[dict[str, Any]],
    assigned_epoch: float,
    max_session_hours: float = DEFAULT_MAX_SESSION_HOURS,
    min_remaining_minutes_to_start: float = DEFAULT_MIN_REMAINING_MINUTES,
    checkpoint_interval_minutes: float = DEFAULT_CHECKPOINT_INTERVAL_MINUTES,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_queue_prefix: str | None = None,
) -> str:
    """Generate the secret-free Python source executed synchronously inside the Colab Jupyter kernel."""
    q_prefix = (hf_queue_prefix or f"stage1/queues/{queue_id}").strip("/")
    hard_deadline_epoch = float(assigned_epoch) + float(max_session_hours) * 3600.0
    started_at_utc = _utc_iso(assigned_epoch)
    hard_deadline_utc = _utc_iso(hard_deadline_epoch)

    cfg = {
        "queue_id": queue_id,
        "runtime_name": runtime_name,
        "jobs": jobs,
        "assigned_epoch": float(assigned_epoch),
        "hard_deadline_epoch": hard_deadline_epoch,
        "started_at_utc": started_at_utc,
        "hard_deadline_utc": hard_deadline_utc,
        "max_session_hours": float(max_session_hours),
        "min_remaining_minutes_to_start": float(min_remaining_minutes_to_start),
        "checkpoint_interval_minutes": float(checkpoint_interval_minutes),
        "hf_repo": hf_repo,
        "hf_queue_prefix": q_prefix,
    }
    cfg_literal = json.dumps(cfg, indent=2, ensure_ascii=False)

    return f'''"""Auto-generated kernel-busy sequential training queue runner (NO secrets stored)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CONFIG = json.loads({cfg_literal!r})

MILESTONE_TOKENS = (
    "[hf-pull]",
    "[resume]",
    "[train]",
    "[step ",
    "[eval ",
    "[stop]",
    "[done]",
    "[ckpt-warn]",
    "[signal]",
    "Traceback",
    "Error",
    "Exception",
)


def _utc_iso(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if ts is None else ts))


def _redact(text):
    if not text:
        return ""
    out = str(text)
    tok = os.environ.get("HF_TOKEN", "")
    if tok and len(tok) >= 6:
        out = out.replace(tok, "[REDACTED]")
    return out


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{{path.name}}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    os.replace(tmp, path)


def _upload_hf_json(local_path, remote_name, commit_msg, hf_errors):
    token = os.environ.get("HF_TOKEN")
    if not token:
        hf_errors.append("HF_TOKEN missing during status upload")
        return False
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=f"{{CONFIG['hf_queue_prefix']}}/{{remote_name}}",
            repo_id=CONFIG["hf_repo"],
            repo_type="model",
            commit_message=commit_msg,
        )
        return True
    except Exception as exc:
        msg = _redact(f"HF upload {{remote_name}} failed: {{type(exc).__name__}}: {{exc}}")[:400]
        hf_errors.append(msg)
        print(f"[queue-warn] {{msg}}", flush=True)
        return False


def _check_hf_job_completed(job):
    token = os.environ.get("HF_TOKEN")
    if not token:
        return False, None
    try:
        from huggingface_hub import hf_hub_download
        dl = hf_hub_download(
            repo_id=CONFIG["hf_repo"],
            repo_type="model",
            filename=f"{{job['hf_run_prefix']}}/run_summary.json",
            token=token,
        )
        summary = json.loads(Path(dl).read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            return False, None
        cfg = summary.get("config") or {{}}
        ok = (
            summary.get("run_name") == job["run_name"]
            and summary.get("completed") is True
            and cfg.get("experiment_id") == job["experiment_id"]
            and type(cfg.get("seed")) is int
            and cfg.get("seed") == job["seed"]
            and type(summary.get("final_step")) is int
            and type(summary.get("total_steps")) is int
            and summary.get("final_step") == summary.get("total_steps") == job["expected_steps"]
            and type(summary.get("tokens_seen")) is int
            and summary.get("tokens_seen") == job["expected_tokens_seen"]
            and isinstance(summary.get("hf_upload_errors"), list)
            and len(summary.get("hf_upload_errors")) == 0
        )
        return ok, summary
    except Exception:
        return False, None


def _build_pretrain_cmd(job, remaining_min):
    run_name = job["run_name"]
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "train.01_pretrain",
        "--run-dir", f"runs/{{run_name}}",
        "--run-name", run_name,
        "--experiment-id", str(job["experiment_id"]),
        "--config", str(job["config"]),
        "--seed", str(job["seed"]),
        "--dtype", str(job.get("dtype", "bfloat16")),
        "--seq-len", str(job.get("seq_len", 4096)),
        "--micro-batch-size", str(job.get("micro_batch_size", 4)),
        "--global-batch-tokens", str(job.get("global_batch_tokens", 262144)),
        "--total-tokens", str(job["total_tokens"]),
        "--compile",
        "--log-every", str(job.get("log_every", 50)),
        "--eval-every", str(job.get("eval_every", 1000)),
        "--eval-max-tokens", str(job.get("eval_max_tokens", 2000000)),
        "--checkpoint-interval-minutes", f"{{CONFIG['checkpoint_interval_minutes']:.2f}}",
        "--keep-latest-checkpoints", str(job.get("keep_latest_checkpoints", 3)),
        "--max-wall-minutes", f"{{remaining_min:.1f}}",
        "--resume", "auto",
        "--shards-dir", str(job.get("shards_dir", "data_shards/ablation_3b")),
        "--hf-shards-prefix", str(job.get("hf_shards_prefix", "stage0/ablation_3b_shards")),
        "--upload-hf",
        "--hf-repo", CONFIG["hf_repo"],
        "--hf-run-prefix", str(job["hf_run_prefix"]),
    ]
    if job.get("muon_lr") is not None:
        cmd.extend(["--muon-lr", str(job["muon_lr"])])
    return cmd


def _maybe_calibrate_muon_lr(job, env, hf_errors):
    cal_lrs = job.get("calibrate_muon_lrs")
    if not cal_lrs or job.get("muon_lr") is not None:
        return None
    cal_steps = int(job.get("calibrate_steps", 200))
    cal_remote_path = f"{{job['hf_run_prefix']}}/E2_lr_calibration.json"
    token = os.environ.get("HF_TOKEN")
    # Reuse prior HF calibration report if resuming E2 across sessions.
    if token:
        try:
            from huggingface_hub import hf_hub_download
            dl = hf_hub_download(
                repo_id=CONFIG["hf_repo"],
                repo_type="model",
                filename=cal_remote_path,
                token=token,
            )
            prev = json.loads(Path(dl).read_text(encoding="utf-8"))
            if isinstance(prev, dict) and prev.get("recommended_muon_lr"):
                rec = float(prev["recommended_muon_lr"])
                job["muon_lr"] = rec
                print(f"[e2-cal] Reusing archived HF calibration: recommended_muon_lr={{rec}}", flush=True)
                return prev
        except Exception:
            pass

    cal_results = []
    for cand_lr in cal_lrs:
        tag = f"E2_cal_lr_{{float(cand_lr):.0e}}".replace("+", "").replace("-", "m")
        cdir = Path("/content/miniswe/runs") / tag
        cdir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-u", "-m", "train.01_pretrain",
            "--run-dir", str(cdir),
            "--run-name", tag,
            "--experiment-id", str(job["experiment_id"]),
            "--config", str(job["config"]),
            "--seed", str(job["seed"]),
            "--dtype", str(job.get("dtype", "bfloat16")),
            "--seq-len", str(job.get("seq_len", 4096)),
            "--micro-batch-size", str(job.get("micro_batch_size", 4)),
            "--global-batch-tokens", str(job.get("global_batch_tokens", 262144)),
            "--max-steps", str(cal_steps),
            "--muon-lr", str(cand_lr),
            "--warmup-ratio", "0.10",
            "--wsd-stable-only",
            "--compile",
            "--log-every", "50",
            "--eval-every", str(cal_steps),
            "--eval-max-tokens", str(job.get("eval_max_tokens", 2000000)),
            "--checkpoint-interval-minutes", "999",
            "--keep-latest-checkpoints", "0",
            "--max-wall-minutes", "60",
            "--shards-dir", str(job.get("shards_dir", "data_shards/ablation_3b")),
            "--hf-shards-prefix", str(job.get("hf_shards_prefix", "stage0/ablation_3b_shards")),
            "--hf-repo", CONFIG["hf_repo"],
        ]
        print(f"[e2-cal] Running {{cal_steps}}-step calibration for muon_lr={{cand_lr}}...", flush=True)
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd="/content/miniswe", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            cl = _redact(raw_line).rstrip("\\n")
            if cl and _is_milestone(cl):
                print(f"[e2-cal:{{cand_lr}}] {{cl}}", flush=True)
        rc = int(proc.wait())
        sp = cdir / "run_summary.json"
        summ = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {{}}
        fe = summ.get("final_eval") or {{}}
        entry = {{
            "muon_lr": float(cand_lr),
            "returncode": rc,
            "elapsed_sec": round(time.time() - t0, 2),
            "final_step": summ.get("final_step"),
            "final_step_loss": summ.get("final_step_loss"),
            "agentic_bpb": fe.get("agentic_bpb"),
            "agentic_bpb_plus_01think": fe.get("agentic_bpb_plus_01think"),
            "bpb_output_tokens": fe.get("bpb_output_tokens"),
            "bpb_think": fe.get("bpb_think"),
            "bpb_all": fe.get("bpb_all"),
        }}
        cal_results.append(entry)
        print(f"[e2-cal] Done muon_lr={{cand_lr}}: rc={{rc}} AgenticBPB={{entry['agentic_bpb']}} OutBPB={{entry['bpb_output_tokens']}}", flush=True)

    valid = [r for r in cal_results if r["returncode"] == 0 and r["agentic_bpb"] is not None]
    best = min(valid, key=lambda r: r["agentic_bpb"]) if valid else None
    rec_lr = float(best["muon_lr"]) if best else float(cal_lrs[0])
    job["muon_lr"] = rec_lr
    cal_payload = {{
        "experiment_id": job["experiment_id"],
        "calibration_steps": cal_steps,
        "seed": job["seed"],
        "warmup_ratio": 0.10,
        "wsd_stable_only": True,
        "candidates": cal_results,
        "recommended_muon_lr": rec_lr,
        "calibrated_at_utc": _utc_iso(),
    }}
    cal_local = Path("/content/miniswe/runs") / job["run_name"] / "E2_lr_calibration.json"
    _write_json(cal_local, cal_payload)
    if token:
        try:
            from huggingface_hub import HfApi
            HfApi(token=token).upload_file(
                path_or_fileobj=str(cal_local),
                path_in_repo=cal_remote_path,
                repo_id=CONFIG["hf_repo"],
                repo_type="model",
                commit_message=f"cal: E2 200-step muon_lr={{rec_lr}}",
            )
        except Exception as exc:
            hf_errors.append(_redact(f"HF upload E2_lr_calibration.json failed: {{type(exc).__name__}}: {{exc}}")[:400])
    _emit_event({{"event": "e2_calibration_done", "recommended_muon_lr": rec_lr, "candidates": cal_results}})
    return cal_payload


def _prune_completed_local_ckpts(run_dir):
    ckpt_dir = run_dir / "checkpoints"
    removed = []
    if ckpt_dir.is_dir():
        for pt in sorted(ckpt_dir.glob("step_*.pt")):
            try:
                pt.unlink()
                removed.append(pt.name)
            except OSError:
                pass
    return removed


def _emit_event(payload):
    print("QUEUE_EVENT:" + json.dumps(payload, ensure_ascii=False), flush=True)


def _is_milestone(line):
    return any(tok in line for tok in MILESTONE_TOKENS)


def run_queue():
    os.chdir("/content/miniswe")
    queue_dir = Path("/content/miniswe/runs") / CONFIG["queue_id"]
    queue_dir.mkdir(parents=True, exist_ok=True)
    status_path = queue_dir / "queue_status.json"
    done_path = queue_dir / "queue_done.json"

    hf_errors = []
    results = []
    stop_reason = "all_jobs_processed"
    consecutive_failures = 0
    active_child = {{"proc": None}}

    def _on_signal(signum, _frame):
        proc = active_child.get("proc")
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    old_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    old_sigint = signal.signal(signal.SIGINT, _on_signal)

    def _publish_status(current_job=None, state="running"):
        payload = {{
            "queue_id": CONFIG["queue_id"],
            "runtime_name": CONFIG["runtime_name"],
            "state": state,
            "current_job": current_job,
            "updated_at_utc": _utc_iso(),
            "started_at_utc": CONFIG["started_at_utc"],
            "hard_deadline_utc": CONFIG["hard_deadline_utc"],
            "remaining_minutes": round(max(0.0, (CONFIG["hard_deadline_epoch"] - time.time()) / 60.0), 2),
            "stop_reason": stop_reason if state != "running" else None,
            "jobs": results,
            "hf_status_upload_errors": list(hf_errors[-20:]),
        }}
        _write_json(status_path, payload)
        _upload_hf_json(
            status_path,
            "queue_status.json",
            f"queue: status {{CONFIG['queue_id']}} ({{state}}{{':' + current_job if current_job else ''}})",
            hf_errors,
        )

    try:
        for idx, job in enumerate(CONFIG["jobs"]):
            run_name = job["run_name"]
            already_done, remote_summary = _check_hf_job_completed(job)
            if already_done:
                entry = {{
                    "index": idx,
                    "run_name": run_name,
                    "experiment_id": job["experiment_id"],
                    "status": "skipped_already_completed",
                    "completed": True,
                    "returncode": 0,
                    "final_step": (remote_summary or {{}}).get("final_step"),
                    "total_steps": (remote_summary or {{}}).get("total_steps"),
                    "tokens_seen": (remote_summary or {{}}).get("tokens_seen"),
                    "best_agentic_bpb": (remote_summary or {{}}).get("best_agentic_bpb"),
                    "hf_upload_errors": (remote_summary or {{}}).get("hf_upload_errors", []),
                    "finished_at_utc": _utc_iso(),
                }}
                results.append(entry)
                _emit_event({{"event": "job_skipped", "run_name": run_name, "experiment_id": job["experiment_id"]}})
                _publish_status(current_job=None, state="running")
                continue

            remaining_min = (CONFIG["hard_deadline_epoch"] - time.time()) / 60.0
            if remaining_min < CONFIG["min_remaining_minutes_to_start"]:
                stop_reason = "wall_budget_exhausted"
                print(
                    f"[queue] Stopping before {{run_name}}: remaining_min={{remaining_min:.1f}} < {{CONFIG['min_remaining_minutes_to_start']:.1f}}",
                    flush=True,
                )
                break

            run_dir = Path("/content/miniswe/runs") / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "colab_train.log"
            summary_path = run_dir / "run_summary.json"
            if summary_path.exists():
                try:
                    summary_path.unlink()
                except OSError:
                    pass

            env = os.environ.copy()
            env["PYTHONPATH"] = "/content/miniswe"
            env["PYTHONUNBUFFERED"] = "1"
            if job.get("calibrate_muon_lrs") and job.get("muon_lr") is None:
                _publish_status(current_job=f"{{run_name}}:calibrate_muon_lr", state="running")
                _maybe_calibrate_muon_lr(job, env, hf_errors)
                remaining_min = (CONFIG["hard_deadline_epoch"] - time.time()) / 60.0
                if remaining_min < CONFIG["min_remaining_minutes_to_start"]:
                    stop_reason = "wall_budget_exhausted"
                    break

            cmd = _build_pretrain_cmd(job, remaining_min)
            job_started_utc = _utc_iso()

            with open(log_path, "a", encoding="utf-8", buffering=1) as lf:
                lf.write(f"[queue-runner] Starting {{run_name}} at {{job_started_utc}} remaining_min={{remaining_min:.1f}}\\n")
                lf.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd="/content/miniswe",
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                active_child["proc"] = proc
                _emit_event(
                    {{
                        "event": "job_started",
                        "run_name": run_name,
                        "experiment_id": job["experiment_id"],
                        "pid": int(proc.pid),
                        "remaining_min": round(remaining_min, 1),
                    }}
                )
                _publish_status(current_job=run_name, state="running")

                tail_lines = []
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    clean_line = _redact(raw_line)
                    lf.write(clean_line)
                    stripped = clean_line.rstrip("\\n")
                    if stripped:
                        tail_lines.append(stripped)
                        if len(tail_lines) > 30:
                            tail_lines.pop(0)
                    if _is_milestone(stripped):
                        print(stripped, flush=True)
                rc = int(proc.wait())
                active_child["proc"] = None
                lf.write(f"[queue-runner] Exited {{run_name}} rc={{rc}} at {{_utc_iso()}}\\n")
                lf.flush()

            summary = None
            if summary_path.exists():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except Exception:
                    summary = None

            completed = bool(isinstance(summary, dict) and summary.get("completed") is True)
            upload_errs = summary.get("hf_upload_errors") if isinstance(summary, dict) else None
            pruned_ckpts = []
            if rc == 0 and completed and isinstance(upload_errs, list) and len(upload_errs) == 0:
                pruned_ckpts = _prune_completed_local_ckpts(run_dir)
                consecutive_failures = 0
                status_label = "completed"
            elif rc == 0 and not completed:
                consecutive_failures = 0
                status_label = "stopped_wall_limit"
            else:
                consecutive_failures += 1
                status_label = "failed"

            entry = {{
                "index": idx,
                "run_name": run_name,
                "experiment_id": job["experiment_id"],
                "status": status_label,
                "started_at_utc": job_started_utc,
                "finished_at_utc": _utc_iso(),
                "returncode": rc,
                "completed": completed,
                "final_step": summary.get("final_step") if isinstance(summary, dict) else None,
                "total_steps": summary.get("total_steps") if isinstance(summary, dict) else None,
                "tokens_seen": summary.get("tokens_seen") if isinstance(summary, dict) else None,
                "best_agentic_bpb": summary.get("best_agentic_bpb") if isinstance(summary, dict) else None,
                "hf_upload_errors": upload_errs if isinstance(upload_errs, list) else None,
                "pruned_local_checkpoints": pruned_ckpts,
                "error_tail": tail_lines[-10:] if status_label == "failed" else [],
            }}
            results.append(entry)
            _emit_event(
                {{
                    "event": "job_finished",
                    "run_name": run_name,
                    "status": status_label,
                    "returncode": rc,
                    "completed": completed,
                    "final_step": entry["final_step"],
                }}
            )
            _publish_status(current_job=None, state="running")

            if rc == 0 and not completed:
                stop_reason = "wall_budget_reached"
                break
            if consecutive_failures >= 2:
                stop_reason = "consecutive_failures"
                break
        else:
            if all(r.get("completed") is True for r in results) and len(results) == len(CONFIG["jobs"]):
                stop_reason = "all_completed"
    except BaseException as exc:
        stop_reason = f"runner_exception:{{type(exc).__name__}}"
        print(f"[queue-error] {{_redact(f'{{type(exc).__name__}}: {{exc}}')}}", flush=True)
        raise
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        signal.signal(signal.SIGINT, old_sigint)
        all_completed = bool(len(results) == len(CONFIG["jobs"]) and all(r.get("completed") is True for r in results))
        done_payload = {{
            "queue_id": CONFIG["queue_id"],
            "runtime_name": CONFIG["runtime_name"],
            "started_at_utc": CONFIG["started_at_utc"],
            "finished_at_utc": _utc_iso(),
            "hard_deadline_utc": CONFIG["hard_deadline_utc"],
            "stop_reason": stop_reason,
            "all_completed": all_completed,
            "jobs": results,
            "hf_status_upload_errors": list(hf_errors[-20:]),
        }}
        _write_json(done_path, done_payload)
        _upload_hf_json(
            done_path,
            "queue_done.json",
            f"queue: done {{CONFIG['queue_id']}} ({{stop_reason}})",
            hf_errors,
        )
        _emit_event(
            {{
                "event": "queue_finished",
                "queue_id": CONFIG["queue_id"],
                "stop_reason": stop_reason,
                "all_completed": all_completed,
            }}
        )
    return done_payload


if __name__ == "__main__":
    run_queue()
'''


def _parse_step_line(line: str) -> dict[str, Any] | None:
    m = _STEP_RE.search(line)
    if not m:
        return None
    step = int(m.group(1))
    total_steps = int(m.group(2))
    loss = float(m.group(3))
    tok_s = float(m.group(4).replace(",", "")) if m.group(4) else None
    vram_used = float(m.group(5)) if m.group(5) else None
    vram_total = float(m.group(6)) if m.group(6) else None
    return {
        "step": step,
        "total_steps": total_steps,
        "loss": loss,
        "tokens_per_sec": tok_s,
        "vram_used_gb": vram_used,
        "vram_total_gb": vram_total,
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _reconnect_runtime_to_kernel(
    client: ColabPublicAPIClient,
    handle: RuntimeHandle,
    *,
    kernel_id: str | None,
) -> Any:
    """Attach a fresh ColabRuntime WebSocket to an already-running remote kernel."""
    from scripts.colab_public_api import _default_runtime_factory

    if getattr(client, "_runtime_factory", None) is _default_runtime_factory:
        from colab_cli.runtime import ColabRuntime

        return ColabRuntime(handle.url, handle.token, kernel_id=kernel_id)
    return client._runtime_factory(handle)


def _delete_single_runtime_and_verify(
    client: ColabPublicAPIClient,
    runtime_name: str,
) -> dict[str, Any]:
    """Delete ONLY the literal specified runtime name (never stop-all) and verify absence."""
    res: dict[str, Any] = {"runtime_name": runtime_name, "deleted": False, "absent_verified": False}
    try:
        del_resp = client.delete_runtime(runtime_name)
        res["delete_http_status"] = del_resp.get("http_status")
        res["deleted"] = True
    except Exception as exc:
        res["delete_error"] = _sanitize_log_text(f"{type(exc).__name__}: {exc}")

    try:
        remaining = [str(r.get("name")) for r in client.list_runtimes() if isinstance(r, dict) and r.get("name")]
        res["remaining_runtimes"] = remaining
        res["absent_verified"] = runtime_name not in remaining
    except Exception as exc:
        res["list_error"] = _sanitize_log_text(f"{type(exc).__name__}: {exc}")

    try:
        u = client.get_usage()
        res["usage"] = {
            "balance_cu": u.get("balance_cu"),
            "usage_rate_per_hr": u.get("usage_rate_per_hr"),
            "active_assignments": u.get("active_assignments"),
            "returncode": u.get("returncode"),
        }
    except Exception as exc:
        res["usage_error"] = _sanitize_log_text(f"{type(exc).__name__}: {exc}")
    return res


def launch_kernel_busy_queue(
    *,
    client: ColabPublicAPIClient,
    repo_root: Path = REPO_ROOT,
    gpu_candidates: list[str],
    queue_id: str = DEFAULT_QUEUE_ID,
    jobs: list[dict[str, Any]] | None = None,
    max_session_hours: float = DEFAULT_MAX_SESSION_HOURS,
    min_remaining_minutes_to_start: float = DEFAULT_MIN_REMAINING_MINUTES,
    checkpoint_interval_minutes: float = DEFAULT_CHECKPOINT_INTERVAL_MINUTES,
    verify_min_step: int = DEFAULT_VERIFY_MIN_STEP,
    verify_timeout_sec: float = DEFAULT_VERIFY_TIMEOUT_SEC,
    high_mem: bool = False,
    hf_repo: str = DEFAULT_HF_REPO,
    local_output_dir: Path | None = None,
    keep_attached: bool = False,
    auto_reclaim_on_finish: bool = True,
) -> dict[str, Any]:
    """Allocate a single Colab GPU runtime, start the queue inside a busy kernel, and verify progress."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is required for HF shard/ckpt/status sync.")

    queue_jobs = list(jobs) if jobs is not None else build_default_24h_queue_jobs()
    if not queue_jobs:
        raise ValueError("Queue jobs list must be non-empty.")

    out_dir = Path(local_output_dir) if local_output_dir else (repo_root / "runs" / queue_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    job_file = out_dir / "colab_queue_job.json"
    hf_queue_prefix = f"stage1/queues/{queue_id}"

    # Pre-check: refuse to allocate if any runtime is already active.
    existing = client.list_runtimes()
    if existing:
        names = [str(r.get("name")) for r in existing if isinstance(r, dict)]
        return {
            "queue_id": queue_id,
            "assigned": False,
            "started": False,
            "error_reason": "EXISTING_ACTIVE_RUNTIME",
            "error": f"Refusing to launch: active runtimes already present: {names}",
            "existing_runtimes": names,
        }

    report: dict[str, Any] = {
        "queue_id": queue_id,
        "api": "colaboratory.googleapis.com/v1beta",
        "quota_project": client.quota_project,
        "gpu_requested": list(gpu_candidates),
        "gpu_assigned": None,
        "high_mem": bool(high_mem),
        "assigned": False,
        "started": False,
        "runtime_name": None,
        "cu_per_hr": None,
        "hardware": None,
        "started_at_utc": None,
        "hard_deadline_utc": None,
        "max_session_hours": float(max_session_hours),
        "checkpoint_interval_minutes": float(checkpoint_interval_minutes),
        "kernel_id": None,
        "first_job_run_name": None,
        "first_job_pid": None,
        "verified_step": None,
        "verified_loss": None,
        "verified_tok_per_sec": None,
        "verified_vram_gb": None,
        "hf_repo": hf_repo,
        "hf_queue_prefix": hf_queue_prefix,
        "jobs": queue_jobs,
        "error": None,
        "error_reason": None,
        "teardown": None,
    }

    handle: RuntimeHandle | None = None
    runtime: Any = None
    launch_succeeded = False
    try:
        with tempfile.TemporaryDirectory(prefix="miniswe_colab_queue_") as tmp:
            archive_path = create_repo_archive(repo_root, Path(tmp) / "miniswe_code.tar.gz")
            archive_size = archive_path.stat().st_size

            handle, meta = client.create_runtime_with_fallback(
                gpu_candidates,
                prefix=f"mswe-{queue_id[:10]}",
                high_mem=high_mem,
            )
            report["assign_elapsed_sec"] = meta.get("assign_elapsed_sec")
            report["runtime_name"] = meta.get("runtime_name")
            report["gpu_assigned"] = meta.get("gpu_assigned")
            report["allocation_attempts"] = meta.get("allocation_attempts", [])
            report["error"] = meta.get("error")
            report["error_reason"] = meta.get("error_reason")
            if handle is None:
                return report

            assigned_epoch = time.time()
            report["assigned"] = True
            report["started_at_utc"] = _utc_iso(assigned_epoch)
            report["hard_deadline_utc"] = _utc_iso(assigned_epoch + float(max_session_hours) * 3600.0)

            client._sleep(1.0)
            live_usage = client.get_usage()
            report["cu_per_hr"] = live_usage.get("usage_rate_per_hr")
            report["initial_balance_cu"] = live_usage.get("balance_cu")
            print(
                f"[colab-queue] Assigned {handle.name} ({report['gpu_assigned']}) in "
                f"{meta.get('assign_elapsed_sec')}s rate={report['cu_per_hr']} CU/hr "
                f"balance={report['initial_balance_cu']}",
                flush=True,
            )

            contents = client._contents_factory(handle)
            print(f"[colab-queue] Uploading code archive ({archive_size:,} bytes)...", flush=True)
            uploaded_parts = _upload_file_chunked(contents, archive_path, "/content/miniswe_code.tar.gz")
            if len(uploaded_parts) > 1:
                print(f"[colab-queue] Uploaded archive in {len(uploaded_parts)} chunks.", flush=True)
            reassemble_code = _remote_reassemble_snippet("/content/miniswe_code.tar.gz", uploaded_parts)

        runtime = client._runtime_factory(handle)
        report["hardware"] = client._probe_hardware(runtime)
        print(f"[colab-queue] Hardware: {json.dumps(report['hardware'])}", flush=True)

        runner_src = build_remote_queue_runner_source(
            queue_id=queue_id,
            runtime_name=handle.name,
            jobs=queue_jobs,
            assigned_epoch=assigned_epoch,
            max_session_hours=max_session_hours,
            min_remaining_minutes_to_start=min_remaining_minutes_to_start,
            checkpoint_interval_minutes=checkpoint_interval_minutes,
            hf_repo=hf_repo,
            hf_queue_prefix=hf_queue_prefix,
        )
        remote_queue_dir = f"/content/miniswe/runs/{queue_id}"
        remote_runner_path = f"{remote_queue_dir}/_kernel_queue_runner.py"

        setup_script = (
            "import json, os, subprocess, sys, tarfile\n"
            "os.makedirs('/content/miniswe', exist_ok=True)\n"
            f"{reassemble_code}"
            "archive = '/content/miniswe_code.tar.gz'\n"
            "if not os.path.exists(archive) and os.path.exists('/miniswe_code.tar.gz'):\n"
            "    archive = '/miniswe_code.tar.gz'\n"
            "with tarfile.open(archive, 'r:gz') as tf:\n"
            "    tf.extractall('/content/miniswe')\n"
            "os.chdir('/content/miniswe')\n"
            f"os.makedirs({remote_queue_dir!r}, exist_ok=True)\n"
            "pip_proc = subprocess.run(\n"
            "    [sys.executable, '-m', 'pip', 'install', '-q', "
            "'tokenizers>=0.21,<1.0', 'zstandard', 'pyyaml', 'huggingface-hub>=2.0', 'hf-xet', 'tqdm'],\n"
            "    capture_output=True, text=True,\n"
            ")\n"
            "if pip_proc.returncode != 0:\n"
            "    tail = (pip_proc.stdout + '\\n' + pip_proc.stderr)[-1500:]\n"
            "    print('SETUP_JSON:' + json.dumps({'ok': False, 'error': 'pip install failed', 'returncode': pip_proc.returncode, 'log_tail': tail}), flush=True)\n"
            "else:\n"
            f"    with open({remote_runner_path!r}, 'w', encoding='utf-8') as rf:\n"
            f"        rf.write({runner_src!r})\n"
            f"    print('SETUP_JSON:' + json.dumps({{'ok': True, 'runner_path': {remote_runner_path!r}}}), flush=True)\n"
        )
        setup_outputs = runtime.execute_code(setup_script, timeout=300.0)
        setup_info = client._extract_marked_json(setup_outputs, "SETUP_JSON:")
        if not setup_info or not setup_info.get("ok"):
            tail = _sanitize_log_text(str((setup_info or {}).get("log_tail") or ""), [handle.token])
            raise RuntimeError(f"Remote queue setup failed: {(setup_info or {}).get('error')} {tail}".strip())

        # Phase 2: Execute queue synchronously inside the Jupyter kernel so it stays BUSY.
        # HF_TOKEN is set purely in kernel memory over TLS and never written into any script on disk.
        cell_code = (
            "import importlib.util, os, sys\n"
            f"os.environ['HF_TOKEN'] = {hf_token!r}\n"
            "os.environ['PYTHONPATH'] = '/content/miniswe'\n"
            "os.environ['PYTHONUNBUFFERED'] = '1'\n"
            "os.chdir('/content/miniswe')\n"
            f"_spec = importlib.util.spec_from_file_location('miniswe_kernel_queue', {remote_runner_path!r})\n"
            "_mod = importlib.util.module_from_spec(_spec)\n"
            "_spec.loader.exec_module(_mod)\n"
            "_mod.run_queue()\n"
        )
        ws_client = runtime.kernel_client._manager.client
        msg_id = ws_client.execute(cell_code, allow_stdin=False)
        report["kernel_id"] = getattr(runtime, "kernel_id", None)

        deadline = time.monotonic() + float(verify_timeout_sec)
        line_buf = ""
        verified = False
        queue_all_done = False
        queue_finished_event: dict[str, Any] | None = None
        seen_idle = False

        def _handle_line(raw_line: str) -> None:
            nonlocal verified, queue_all_done, queue_finished_event
            clean = _sanitize_log_text(raw_line, [handle.token]).rstrip("\r")
            if not clean:
                return
            print(f"[kernel] {clean}", flush=True)
            if clean.startswith("QUEUE_EVENT:"):
                try:
                    ev = json.loads(clean.split("QUEUE_EVENT:", 1)[1])
                except Exception:
                    return
                ev_type = ev.get("event")
                if ev_type == "job_started":
                    if report.get("first_job_run_name") is None:
                        report["first_job_run_name"] = ev.get("run_name")
                        report["first_job_pid"] = ev.get("pid")
                    report["current_job_run_name"] = ev.get("run_name")
                    report["current_job_pid"] = ev.get("pid")
                    if report.get("started"):
                        _write_json_atomic(job_file, report)
                elif ev_type == "job_finished":
                    report["last_finished_job"] = ev
                    if report.get("started"):
                        _write_json_atomic(job_file, report)
                elif ev_type == "queue_finished":
                    queue_finished_event = ev
                    report["queue_finished_event"] = ev
                    if ev.get("all_completed") is True:
                        queue_all_done = True
                return
            parsed = _parse_step_line(clean)
            if parsed is not None and math.isfinite(parsed["loss"]):
                report["verified_step"] = parsed["step"]
                report["verified_loss"] = parsed["loss"]
                report["verified_tok_per_sec"] = parsed["tokens_per_sec"]
                report["verified_vram_gb"] = parsed["vram_used_gb"]
                if parsed["step"] >= int(verify_min_step):
                    verified = True

        while not verified:
            if time.monotonic() >= deadline:
                if report["verified_step"] is not None and report["verified_step"] >= 1:
                    print(
                        f"[colab-queue] Soft wait timeout reached with live step={report['verified_step']}; "
                        "preserving runtime and continuing.",
                        flush=True,
                    )
                    report["verify_soft_timeout_kept_alive"] = True
                    verified = True
                    break
                raise RuntimeError(
                    f"Timed out waiting for step >= {verify_min_step} after {verify_timeout_sec}s "
                    f"(last_step={report['verified_step']})"
                )
            if not ws_client.connection_ready.is_set():
                if report["verified_step"] is not None and report["verified_step"] >= 1:
                    print(
                        f"[colab-queue] WebSocket disconnected after live step={report['verified_step']}; "
                        "preserving runtime without deleting.",
                        flush=True,
                    )
                    report["ws_dropped_after_step1"] = True
                    verified = True
                    break
                raise RuntimeError("Kernel WebSocket connection lost before startup verification completed.")
            try:
                msg = ws_client.get_iopub_msg(timeout=1.0)
            except queue.Empty:
                continue

            header = msg.get("header") or {}
            content = msg.get("content") or {}
            msg_type = header.get("msg_type")
            if msg_type == "status" and content.get("execution_state") in _KERNEL_GONE:
                raise RuntimeError(f"Kernel entered {content.get('execution_state')} before verification completed.")
            if (msg.get("parent_header") or {}).get("msg_id") != msg_id:
                continue

            if msg_type == "stream":
                line_buf += str(content.get("text") or "")
                while "\n" in line_buf:
                    line, line_buf = line_buf.split("\n", 1)
                    _handle_line(line)
            elif msg_type == "error":
                ename = _sanitize_log_text(str(content.get("ename") or "KernelError"), [handle.token])
                evalue = _sanitize_log_text(str(content.get("evalue") or ""), [handle.token])
                tb = _sanitize_log_text("\n".join(content.get("traceback") or [])[-800:], [handle.token])
                raise RuntimeError(f"Kernel execution error: {ename}: {evalue}\n{tb}")
            elif msg_type == "status" and content.get("execution_state") == "idle":
                if line_buf:
                    _handle_line(line_buf)
                    line_buf = ""
                seen_idle = True
                if queue_all_done or queue_finished_event is not None:
                    verified = True
                    break
                if not verified:
                    raise RuntimeError(
                        f"Kernel returned to idle before reaching step >= {verify_min_step} "
                        f"(last_step={report['verified_step']})"
                    )

        # Immediately mark launch succeeded & persist metadata so NOTHING below can ever kill a healthy runtime.
        report["started"] = True
        report["error"] = None
        report["error_reason"] = None
        report["keep_attached"] = bool(keep_attached)
        launch_succeeded = True
        _write_json_atomic(job_file, report)

        if not keep_attached or report.get("ws_dropped_after_step1"):
            # Detach local WebSocket ONLY; leave the remote Jupyter kernel busy running the queue!
            try:
                runtime.stop(shutdown_kernel=False)
            except Exception:
                pass
            runtime = None
            print(
                f"[colab-queue] Verified live kernel-busy queue: runtime={handle.name} "
                f"step={report['verified_step']} loss={report['verified_loss']} "
                f"tok/s={report['verified_tok_per_sec']} vram={report['verified_vram_gb']}GB "
                f"job_file={job_file}",
                flush=True,
            )
            return report

        # Phase 3 (--keep-attached): keep official Jupyter WebSocket open to prevent 25m idle reaping,
        # automatically reconnecting with a refreshed proxy token if a transient proxy/network drop occurs.
        print(
            f"[colab-queue] Verified step={report['verified_step']}; staying attached until queue completes "
            f"(auto_reclaim_on_finish={auto_reclaim_on_finish}).",
            flush=True,
        )
        attached_error: str | None = None
        max_consecutive_reconnects = 6
        consecutive_reconnect_failures = 0
        ws_reconnect_count = 0
        last_connected_at = time.monotonic()
        hard_stop_monotonic = time.monotonic() + float(max_session_hours) * 3600.0 + 900.0
        try:
            while not seen_idle:
                if time.monotonic() >= hard_stop_monotonic:
                    report["attached_detached_reason"] = "attached_deadline_reached"
                    print(
                        "[colab-queue] Attached monitor reached session deadline + 15m; "
                        "detaching without deleting runtime.",
                        flush=True,
                    )
                    break
                if not ws_client.connection_ready.is_set():
                    if not hasattr(client, "get_runtime_handle") or not report.get("kernel_id"):
                        report["attached_detached_reason"] = "ws_disconnected"
                        print(
                            "[colab-queue] WebSocket disconnected while attached; preserving runtime without deleting.",
                            flush=True,
                        )
                        break

                    # If previous connection stayed healthy for >= 60s, reset consecutive failure counter.
                    if (time.monotonic() - last_connected_at) >= 60.0:
                        consecutive_reconnect_failures = 0

                    reconnected = False
                    while consecutive_reconnect_failures < max_consecutive_reconnects:
                        consecutive_reconnect_failures += 1
                        backoff_sec = min(30.0, 5.0 * (2 ** (consecutive_reconnect_failures - 1)))
                        print(
                            f"[colab-queue] WebSocket disconnected while attached; attempting reconnect "
                            f"{consecutive_reconnect_failures}/{max_consecutive_reconnects} in {backoff_sec:.0f}s "
                            "(preserving runtime without deleting)...",
                            flush=True,
                        )
                        if runtime is not None:
                            try:
                                runtime.stop(shutdown_kernel=False)
                            except Exception:
                                pass
                            runtime = None
                        client._sleep(backoff_sec)
                        try:
                            fresh_handle = client.get_runtime_handle(handle.name)
                        except Exception as exc:
                            print(
                                f"[colab-queue] Reconnect handle refresh failed: "
                                f"{_sanitize_log_text(f'{type(exc).__name__}: {exc}', [handle.token])}",
                                flush=True,
                            )
                            continue
                        if fresh_handle is None:
                            report["attached_detached_reason"] = "runtime_gone"
                            print(
                                f"[colab-queue] Runtime {handle.name} is no longer active during reconnect; "
                                "stopping monitor without deleting.",
                                flush=True,
                            )
                            break
                        try:
                            handle = fresh_handle
                            runtime = _reconnect_runtime_to_kernel(
                                client,
                                fresh_handle,
                                kernel_id=report.get("kernel_id"),
                            )
                            ws_client = runtime.kernel_client._manager.client
                            if ws_client.connection_ready.is_set():
                                ws_reconnect_count += 1
                                report["ws_reconnect_count"] = ws_reconnect_count
                                last_connected_at = time.monotonic()
                                _write_json_atomic(job_file, report)
                                print(
                                    f"[colab-queue] Reconnected WebSocket to {handle.name} "
                                    f"kernel={report.get('kernel_id')} (reconnect #{ws_reconnect_count}).",
                                    flush=True,
                                )
                                reconnected = True
                                break
                        except Exception as exc:
                            print(
                                f"[colab-queue] Reconnect WebSocket attach failed: "
                                f"{_sanitize_log_text(f'{type(exc).__name__}: {exc}', [handle.token])}",
                                flush=True,
                            )
                            if runtime is not None:
                                try:
                                    runtime.stop(shutdown_kernel=False)
                                except Exception:
                                    pass
                                runtime = None
                    if reconnected:
                        continue
                    if not report.get("attached_detached_reason"):
                        report["attached_detached_reason"] = "ws_disconnected"
                        print(
                            "[colab-queue] WebSocket reconnect retries exhausted; "
                            "preserving runtime without deleting.",
                            flush=True,
                        )
                    break
                try:
                    msg = ws_client.get_iopub_msg(timeout=1.0)
                except queue.Empty:
                    continue

                header = msg.get("header") or {}
                content = msg.get("content") or {}
                msg_type = header.get("msg_type")
                if msg_type == "status" and content.get("execution_state") in _KERNEL_GONE:
                    attached_error = f"Kernel entered {content.get('execution_state')} while attached"
                    break
                if (msg.get("parent_header") or {}).get("msg_id") != msg_id:
                    continue

                if msg_type == "stream":
                    line_buf += str(content.get("text") or "")
                    while "\n" in line_buf:
                        line, line_buf = line_buf.split("\n", 1)
                        _handle_line(line)
                elif msg_type == "error":
                    ename = _sanitize_log_text(str(content.get("ename") or "KernelError"), [handle.token])
                    evalue = _sanitize_log_text(str(content.get("evalue") or ""), [handle.token])
                    tb = _sanitize_log_text("\n".join(content.get("traceback") or [])[-800:], [handle.token])
                    attached_error = f"Kernel error while attached: {ename}: {evalue} {tb}"
                    break
                elif msg_type == "status" and content.get("execution_state") == "idle":
                    if line_buf:
                        _handle_line(line_buf)
                        line_buf = ""
                    seen_idle = True
                    break
        except KeyboardInterrupt:
            report["attached_detached_reason"] = "keyboard_interrupt"
            print(
                "[colab-queue] Interrupted locally; detaching WebSocket and preserving runtime without deleting.",
                flush=True,
            )
        finally:
            if runtime is not None:
                try:
                    runtime.stop(shutdown_kernel=False)
                except Exception:
                    pass
                runtime = None

        if attached_error:
            report["attached_end_warning"] = attached_error
            _write_json_atomic(job_file, report)
            return report

        if report.get("attached_detached_reason"):
            _write_json_atomic(job_file, report)
            return report

        stop_reason = (queue_finished_event or {}).get("stop_reason")
        if queue_finished_event is not None and stop_reason in _CLEAN_STOP_REASONS:
            if auto_reclaim_on_finish:
                report["reclaim"] = _delete_single_runtime_and_verify(client, handle.name)
        else:
            report["attached_end_warning"] = (
                f"Kernel returned idle without clean queue stop_reason (stop_reason={stop_reason!r}); "
                "runtime preserved for manual inspection."
            )
        _write_json_atomic(job_file, report)
        return report
    except BaseException as exc:
        report["error"] = _sanitize_log_text(f"{type(exc).__name__}: {exc}", [handle.token] if handle else None)
        report["error_reason"] = report.get("error_reason") or "START_QUEUE_FAILED"
        if runtime is not None:
            try:
                runtime.stop(shutdown_kernel=False)
            except Exception:
                pass
        if handle is not None and not launch_succeeded:
            report["teardown"] = _delete_single_runtime_and_verify(client, handle.name)
            fail_file = out_dir / f"colab_queue_failed_{time.strftime('%Y%m%dT%H%MZ', time.gmtime())}.json"
            try:
                _write_json_atomic(fail_file, report)
            except Exception:
                pass
        return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MiniSWE Kernel-Busy Colab A100 Sequential Queue Launcher")
    p.add_argument("--quota-project", type=str, default=DEFAULT_QUOTA_PROJECT)
    sub = p.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start-queue", help="Allocate one GPU (single-shot) and launch a kernel-busy queue.")
    p_start.add_argument("--gpu", type=str, default="A100")
    p_start.add_argument("--fallback-gpus", nargs="*", default=[])
    p_start.add_argument("--no-fallback", action="store_true")
    p_start.add_argument("--high-mem", action="store_true")
    p_start.add_argument("--queue-id", type=str, default=DEFAULT_QUEUE_ID)
    p_start.add_argument("--experiments", nargs="+", default=None, help="Ordered experiment IDs (default: E0 E1 E5 E4)")
    p_start.add_argument("--seed", type=int, default=42)
    p_start.add_argument("--muon-lr", type=float, default=None, help="Optional calibrated Muon LR applied to E2/A7 jobs.")
    p_start.add_argument(
        "--calibrate-e2-muon-lrs",
        nargs="+",
        type=float,
        default=None,
        help="Run in-session E2 Muon LR calibration across these candidates before full E2 training.",
    )
    p_start.add_argument("--calibrate-e2-steps", type=int, default=200, help="Steps per E2 Muon LR calibration candidate.")
    p_start.add_argument("--max-session-hours", type=float, default=DEFAULT_MAX_SESSION_HOURS)
    p_start.add_argument("--min-remaining-minutes", type=float, default=DEFAULT_MIN_REMAINING_MINUTES)
    p_start.add_argument("--checkpoint-interval-minutes", type=float, default=DEFAULT_CHECKPOINT_INTERVAL_MINUTES)
    p_start.add_argument("--verify-min-step", type=int, default=DEFAULT_VERIFY_MIN_STEP)
    p_start.add_argument("--verify-timeout-sec", type=float, default=DEFAULT_VERIFY_TIMEOUT_SEC)
    p_start.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    p_start.add_argument("--local-output-dir", type=str, default="")
    p_start.add_argument("--keep-attached", action="store_true", help="Keep Jupyter WebSocket open until queue ends.")
    p_start.add_argument("--no-auto-reclaim", action="store_true", help="Do not delete runtime at clean end of --keep-attached.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.command == "start-queue":
        client = ColabPublicAPIClient(quota_project=args.quota_project)
        gpu_candidates = resolve_gpu_candidates(args.gpu, list(args.fallback_gpus), no_fallback=args.no_fallback)
        out_dir = Path(args.local_output_dir) if args.local_output_dir else (REPO_ROOT / "runs" / args.queue_id)
        jobs = (
            build_queue_jobs_for_experiments(
                args.experiments,
                seed=args.seed,
                muon_lr=args.muon_lr,
                calibrate_e2_muon_lrs=args.calibrate_e2_muon_lrs,
                calibrate_e2_steps=args.calibrate_e2_steps,
            )
            if args.experiments
            else build_queue_jobs_for_experiments(
                ("E0", "E1", "E5", "E4"),
                seed=args.seed,
                muon_lr=args.muon_lr,
                calibrate_e2_muon_lrs=args.calibrate_e2_muon_lrs,
                calibrate_e2_steps=args.calibrate_e2_steps,
            )
        )
        rep = launch_kernel_busy_queue(
            client=client,
            repo_root=REPO_ROOT,
            gpu_candidates=gpu_candidates,
            queue_id=args.queue_id,
            jobs=jobs,
            max_session_hours=args.max_session_hours,
            min_remaining_minutes_to_start=args.min_remaining_minutes,
            checkpoint_interval_minutes=args.checkpoint_interval_minutes,
            verify_min_step=args.verify_min_step,
            verify_timeout_sec=args.verify_timeout_sec,
            high_mem=args.high_mem,
            hf_repo=args.hf_repo,
            local_output_dir=out_dir,
            keep_attached=bool(args.keep_attached),
            auto_reclaim_on_finish=(not args.no_auto_reclaim),
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if not rep.get("started"):
            sys.exit(1)


if __name__ == "__main__":
    main()
