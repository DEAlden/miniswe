#!/usr/bin/env python3
"""Sequential local GPU pretraining queue for the RTX A6000 (48 GB) host.

Defaults to a disjoint experiment lineup (`E4 E6 E7 E8 E14`) so it can run 24/7
in parallel with a Colab A100 queue (`E0 E1 E5 E3`) while both sync rolling
checkpoints and final reports through `DEAlden/miniswe-dev`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_queue import DEFAULT_HF_REPO, build_queue_jobs_for_experiments

DEFAULT_LOCAL_EXPERIMENTS = ("E4", "E6", "E7", "E8", "E14")
DEFAULT_REPORTS_DIR = REPO_ROOT / "docs" / "stage1_reports"
DEFAULT_STATUS_FILE = REPO_ROOT / "runs" / "local_queue" / "local_queue_status.json"


def _utc_iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if ts is None else ts))


def _redact(text: str) -> str:
    if not text:
        return ""
    out = str(text)
    for key in ("HF_TOKEN", "HF_TOKEN_DEALDEN"):
        val = os.environ.get(key)
        if val and len(val) >= 6:
            out = out.replace(val, "[REDACTED]")
    return out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _is_verified_completed_summary(summary: Any, job: dict[str, Any]) -> bool:
    if not isinstance(summary, dict):
        return False
    cfg = summary.get("config")
    if not isinstance(cfg, dict):
        return False
    upload_errs = summary.get("hf_upload_errors")
    return (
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
        and isinstance(upload_errs, list)
        and len(upload_errs) == 0
    )


def check_local_completed(reports_dir: Path, job: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    summary_path = reports_dir / f"{job['run_name']}_summary.json"
    if not summary_path.is_file():
        return False, None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False, None
    return _is_verified_completed_summary(summary, job), summary


def check_hf_completed(hf_repo: str, job: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    token = os.environ.get("HF_TOKEN")
    if not token:
        return False, None
    try:
        from huggingface_hub import hf_hub_download

        dl = hf_hub_download(
            repo_id=hf_repo,
            repo_type="model",
            filename=f"{job['hf_run_prefix']}/run_summary.json",
            token=token,
        )
        summary = json.loads(Path(dl).read_text(encoding="utf-8"))
    except Exception:
        return False, None
    return _is_verified_completed_summary(summary, job), summary


def archive_reports_conflict_safe(
    *,
    run_dir: Path,
    reports_dir: Path,
    run_name: str,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    pairs = [
        (run_dir / "run_summary.json", reports_dir / f"{run_name}_summary.json"),
        (run_dir / "metrics.jsonl", reports_dir / f"{run_name}_metrics.jsonl"),
    ]
    for src, _dst in pairs:
        if not src.is_file():
            return "missing_source", [], [f"missing_source:{src.name}"]

    conflicts: list[str] = []
    all_identical = True
    loaded: list[tuple[Path, bytes]] = []
    for src, dst in pairs:
        expected = src.read_bytes()
        loaded.append((dst, expected))
        if dst.exists():
            existing = dst.read_bytes()
            if existing != expected:
                conflicts.append(f"existing_conflict:{dst.name}")
                all_identical = False
        else:
            all_identical = False

    if conflicts:
        return "report_conflict", [], conflicts

    saved: list[dict[str, Any]] = []
    for dst, expected in loaded:
        existed = dst.exists()
        if not existed:
            _atomic_write_bytes(dst, expected)
        readback = dst.read_bytes()
        if readback != expected or _sha256_bytes(readback) != _sha256_bytes(expected):
            raise RuntimeError(f"readback_mismatch:{dst.name}")
        saved.append(
            {
                "path": str(dst),
                "bytes": len(readback),
                "sha256": _sha256_bytes(readback),
                "status": "already_present_identical" if existed else "saved_and_verified",
            }
        )
    return ("already_present_identical" if all_identical else "saved_and_verified"), saved, []


def build_local_pretrain_cmd(
    job: dict[str, Any],
    *,
    checkpoint_interval_minutes: float = 15.0,
    keep_latest_checkpoints: int = 3,
    upload_hf: bool = True,
    hf_repo: str = DEFAULT_HF_REPO,
    compile_model: bool = True,
) -> list[str]:
    run_name = job["run_name"]
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "train.01_pretrain",
        "--run-dir", f"runs/{run_name}",
        "--run-name", run_name,
        "--experiment-id", str(job["experiment_id"]),
        "--config", str(job["config"]),
        "--seed", str(job["seed"]),
        "--dtype", str(job.get("dtype", "bfloat16")),
        "--seq-len", str(job.get("seq_len", 4096)),
        "--micro-batch-size", str(job.get("micro_batch_size", 4)),
        "--global-batch-tokens", str(job.get("global_batch_tokens", 262144)),
        "--total-tokens", str(job["total_tokens"]),
        "--log-every", str(job.get("log_every", 50)),
        "--eval-every", str(job.get("eval_every", 1000)),
        "--eval-max-tokens", str(job.get("eval_max_tokens", 2_000_000)),
        "--checkpoint-interval-minutes", f"{checkpoint_interval_minutes:.2f}",
        "--keep-latest-checkpoints", str(keep_latest_checkpoints),
        "--max-wall-minutes", "0",
        "--resume", "auto",
        "--shards-dir", str(job.get("shards_dir", "data_shards/ablation_3b")),
        "--hf-shards-prefix", str(job.get("hf_shards_prefix", "stage0/ablation_3b_shards")),
        "--hf-repo", hf_repo,
        "--hf-run-prefix", str(job["hf_run_prefix"]),
    ]
    if compile_model:
        cmd.append("--compile")
    if upload_hf:
        cmd.append("--upload-hf")
    return cmd


def _prune_local_ckpts(run_dir: Path) -> list[str]:
    ckpt_dir = run_dir / "checkpoints"
    removed: list[str] = []
    if ckpt_dir.is_dir():
        for pt in sorted(ckpt_dir.glob("step_*.pt")):
            try:
                pt.unlink()
                removed.append(pt.name)
            except OSError:
                pass
    return removed


def run_local_queue(
    *,
    jobs: list[dict[str, Any]],
    repo_root: Path = REPO_ROOT,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    status_file: Path = DEFAULT_STATUS_FILE,
    checkpoint_interval_minutes: float = 15.0,
    keep_latest_checkpoints: int = 3,
    upload_hf: bool = True,
    hf_repo: str = DEFAULT_HF_REPO,
    compile_model: bool = True,
    prune_completed_local_ckpts: bool = False,
    dry_run: bool = False,
    hf_completed_fn: Callable[[str, dict[str, Any]], tuple[bool, dict[str, Any] | None]] = check_hf_completed,
    subprocess_fn: Callable[..., int] | None = None,
) -> dict[str, Any]:
    effective_upload = bool(upload_hf and os.environ.get("HF_TOKEN"))
    started_at_utc = _utc_iso()
    results: list[dict[str, Any]] = []

    def _save_status(state: str, current_job: str | None = None) -> dict[str, Any]:
        payload = {
            "mode": "dry_run" if dry_run else "local_gpu",
            "state": state,
            "current_job": current_job,
            "started_at_utc": started_at_utc,
            "updated_at_utc": _utc_iso(),
            "upload_hf": effective_upload,
            "hf_repo": hf_repo,
            "compile": bool(compile_model),
            "jobs": results,
        }
        if not dry_run:
            _atomic_write_bytes(status_file, (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        return payload

    for idx, job in enumerate(jobs):
        run_name = job["run_name"]
        cmd = build_local_pretrain_cmd(
            job,
            checkpoint_interval_minutes=checkpoint_interval_minutes,
            keep_latest_checkpoints=keep_latest_checkpoints,
            upload_hf=effective_upload,
            hf_repo=hf_repo,
            compile_model=compile_model,
        )
        local_done, local_summary = check_local_completed(reports_dir, job)
        if local_done:
            results.append(
                {
                    "index": idx,
                    "run_name": run_name,
                    "experiment_id": job["experiment_id"],
                    "status": "skipped_local_completed",
                    "completed": True,
                    "returncode": 0,
                    "final_step": (local_summary or {}).get("final_step"),
                    "best_agentic_bpb": (local_summary or {}).get("best_agentic_bpb"),
                }
            )
            _save_status("running")
            continue

        hf_done, hf_summary = (hf_completed_fn(hf_repo, job) if effective_upload else (False, None))
        if hf_done:
            results.append(
                {
                    "index": idx,
                    "run_name": run_name,
                    "experiment_id": job["experiment_id"],
                    "status": "skipped_hf_completed",
                    "completed": True,
                    "returncode": 0,
                    "final_step": (hf_summary or {}).get("final_step"),
                    "best_agentic_bpb": (hf_summary or {}).get("best_agentic_bpb"),
                }
            )
            _save_status("running")
            continue

        if dry_run:
            results.append(
                {
                    "index": idx,
                    "run_name": run_name,
                    "experiment_id": job["experiment_id"],
                    "status": "planned",
                    "completed": False,
                    "command": cmd,
                }
            )
            continue

        run_dir = repo_root / "runs" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "local_train.log"
        summary_path = run_dir / "run_summary.json"
        if summary_path.exists():
            try:
                summary_path.unlink()
            except OSError:
                pass

        _save_status("running", current_job=run_name)
        print(f"[local-queue] Starting {run_name} ({idx + 1}/{len(jobs)}): {' '.join(cmd)}", flush=True)
        job_started_utc = _utc_iso()

        if subprocess_fn is not None:
            rc = int(subprocess_fn(cmd=cmd, cwd=repo_root, log_path=log_path))
        else:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(repo_root)
            env["PYTHONUNBUFFERED"] = "1"
            with open(log_path, "a", encoding="utf-8", buffering=1) as lf:
                lf.write(f"[local-queue] Starting {run_name} at {job_started_utc}\n")
                lf.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(repo_root),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                )
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    clean = _redact(raw_line)
                    lf.write(clean)
                    print(clean, end="", flush=True)
                rc = int(proc.wait())
                lf.write(f"[local-queue] Exited {run_name} rc={rc} at {_utc_iso()}\n")
                lf.flush()

        summary: dict[str, Any] | None = None
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary = None

        completed = bool(isinstance(summary, dict) and summary.get("completed") is True)
        upload_errs = summary.get("hf_upload_errors") if isinstance(summary, dict) else None
        upload_clean = (not effective_upload) or (isinstance(upload_errs, list) and len(upload_errs) == 0)

        archive_status = None
        archive_conflicts: list[str] = []
        pruned: list[str] = []
        if rc == 0 and completed and upload_clean:
            archive_status, _saved, archive_conflicts = archive_reports_conflict_safe(
                run_dir=run_dir,
                reports_dir=reports_dir,
                run_name=run_name,
            )
            if prune_completed_local_ckpts and effective_upload and archive_status in ("saved_and_verified", "already_present_identical"):
                pruned = _prune_local_ckpts(run_dir)
            status_label = "completed" if not archive_conflicts else "completed_report_conflict"
        else:
            status_label = "failed"

        results.append(
            {
                "index": idx,
                "run_name": run_name,
                "experiment_id": job["experiment_id"],
                "status": status_label,
                "started_at_utc": job_started_utc,
                "finished_at_utc": _utc_iso(),
                "returncode": rc,
                "completed": completed,
                "final_step": summary.get("final_step") if isinstance(summary, dict) else None,
                "best_agentic_bpb": summary.get("best_agentic_bpb") if isinstance(summary, dict) else None,
                "hf_upload_errors": upload_errs if isinstance(upload_errs, list) else None,
                "archive_status": archive_status,
                "archive_conflicts": archive_conflicts,
                "pruned_local_checkpoints": pruned,
            }
        )
        _save_status("running")
        if rc != 0:
            print(f"[local-queue] Stopping queue because {run_name} exited rc={rc}.", flush=True)
            return _save_status("stopped_on_failure")

    final_state = "dry_run" if dry_run else ("all_completed" if all(r.get("completed") for r in results) else "finished")
    return _save_status(final_state)


def parse_micro_batch_overrides(items: list[str] | None) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for raw in items or []:
        for part in str(raw).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Invalid --micro-batch-size-overrides entry (expected EXP=INT): {part}")
            exp, val = part.split("=", 1)
            exp_id = exp.strip().upper()
            mbs = int(val.strip())
            if not exp_id or mbs <= 0:
                raise ValueError(f"Invalid --micro-batch-size-overrides entry: {part}")
            overrides[exp_id] = mbs
    return overrides


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sequential local GPU queue runner (default disjoint lineup for RTX A6000 48 GB).")
    p.add_argument("--experiments", nargs="+", default=list(DEFAULT_LOCAL_EXPERIMENTS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", type=str, default="configs/ablation_100m.yaml")
    p.add_argument("--total-tokens", type=int, default=3_000_000_000)
    p.add_argument("--global-batch-tokens", type=int, default=262144)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument(
        "--micro-batch-size-overrides",
        nargs="*",
        default=[],
        help="Optional per-experiment micro-batch overrides (e.g. E9=2 E14=2); grad_accum auto-scales to preserve global_batch_tokens.",
    )
    p.add_argument("--checkpoint-interval-minutes", type=float, default=15.0)
    p.add_argument("--keep-latest-checkpoints", type=int, default=3)
    p.add_argument("--shards-dir", type=str, default="data_shards/ablation_3b")
    p.add_argument("--hf-shards-prefix", type=str, default="stage0/ablation_3b_shards")
    p.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    p.add_argument("--status-file", type=Path, default=DEFAULT_STATUS_FILE)
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile (useful on native Windows without Triton)")
    p.add_argument("--no-upload-hf", action="store_true")
    p.add_argument("--prune-completed-local-ckpts", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    mbs_overrides = parse_micro_batch_overrides(args.micro_batch_size_overrides)
    jobs = build_queue_jobs_for_experiments(
        args.experiments,
        seed=args.seed,
        config=args.config,
        total_tokens=args.total_tokens,
        global_batch_tokens=args.global_batch_tokens,
        micro_batch_size=args.micro_batch_size,
        shards_dir=args.shards_dir,
        hf_shards_prefix=args.hf_shards_prefix,
        keep_latest_checkpoints=args.keep_latest_checkpoints,
    )
    for job in jobs:
        exp_id = str(job["experiment_id"]).upper()
        if exp_id in mbs_overrides:
            job["micro_batch_size"] = mbs_overrides[exp_id]
    out = run_local_queue(
        jobs=jobs,
        reports_dir=args.reports_dir,
        status_file=args.status_file,
        checkpoint_interval_minutes=args.checkpoint_interval_minutes,
        keep_latest_checkpoints=args.keep_latest_checkpoints,
        upload_hf=(not args.no_upload_hf),
        hf_repo=args.hf_repo,
        compile_model=(not args.no_compile),
        prune_completed_local_ckpts=bool(args.prune_completed_local_ckpts),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out.get("state") in ("dry_run", "all_completed", "finished") else 1


if __name__ == "__main__":
    raise SystemExit(main())
