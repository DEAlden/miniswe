#!/usr/bin/env python3
"""Colab CLI safe GPU prober and auto-relay pretraining orchestrator for MiniSWE.

Enforces all AGENTS.md Section 3 safety rules:
  - Forces COLAB_CLI_ASSIGN_RETRIES=0 (or at most 1) — never retries GPU assignment in a loop.
  - Always runs `colab stop` in try/finally (and on SIGINT/SIGTERM) and verifies
    `Active assignments: 0` and `Usage rate: 0.00/hr` before returning.
  - Syncs source code via `git archive` tarball (no GitHub credentials sent to Colab) and
    passes `HF_TOKEN` solely through `colab exec --env` without logging secrets.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from scripts.colab_public_api import DEFAULT_QUOTA_PROJECT

_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active assignments:\s*([0-9]+)", re.IGNORECASE)

_REMOTE_HARDWARE_PROBE_PY = r"""
import json, os, shutil, torch
info = {
    "torch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
    "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    "cpu_count": os.cpu_count(),
    "disk_free_gb": round(shutil.disk_usage("/content").free / (1024**3), 2),
}
try:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                info["ram_total_gb"] = round(int(line.split()[1]) / (1024**2), 2)
                break
except Exception:
    info["ram_total_gb"] = None
print("PROBE_JSON:" + json.dumps(info))
"""


def parse_usage_output(text: str) -> dict[str, Any]:
    """Parse `colab usage` output into structured balance, hourly CU rate, and active count."""
    bal = _BALANCE_RE.search(text)
    rate = _RATE_RE.search(text)
    act = _ACTIVE_RE.search(text)
    return {
        "balance_cu": float(bal.group(1)) if bal else None,
        "usage_rate_per_hr": float(rate.group(1)) if rate else None,
        "active_assignments": int(act.group(1)) if act else None,
        "raw": text.strip(),
    }


class ColabRunner:
    """Thin, testable wrapper over `google-colab-cli` with strict retry=0 and stop-verification guards."""

    def __init__(
        self,
        *,
        colab_bin: str = "colab",
        auth: str = "oauth2",
        public_api: bool = False,
        assign_retries: int = 0,
        request_timeout: float = 180.0,
        retry_backoff: float = 30.0,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        if assign_retries < 0 or assign_retries > 1:
            raise ValueError(
                f"AGENTS.md safety policy restricts assign_retries to 0 or 1, got {assign_retries}"
            )
        self.colab_bin = colab_bin
        self.auth = auth
        self.public_api = public_api
        self.assign_retries = assign_retries
        self.request_timeout = float(request_timeout)
        self.retry_backoff = float(retry_backoff)
        self._run = subprocess_runner

    def _base_cmd(self) -> list[str]:
        cmd = [self.colab_bin, "--auth", self.auth]
        if self.public_api:
            cmd.append("--public-api")
        return cmd

    def _safe_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["COLAB_CLI_ASSIGN_RETRIES"] = str(self.assign_retries)
        env["COLAB_CLI_REQUEST_TIMEOUT"] = str(int(self.request_timeout))
        env["COLAB_CLI_RETRY_BACKOFF"] = str(int(self.retry_backoff))
        return env

    def exec_cli(
        self,
        args: list[str],
        *,
        timeout: float | None = 120.0,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = self._base_cmd() + args
        proc = self._run(
            cmd,
            env=self._safe_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
                f"stdout: {proc.stdout[-800:]}\nstderr: {proc.stderr[-800:]}"
            )
        return proc

    def get_usage(self) -> dict[str, Any]:
        proc = self.exec_cli(["usage"], timeout=60.0)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        parsed = parse_usage_output(combined)
        parsed["returncode"] = proc.returncode
        return parsed

    def stop_and_verify_zero(self, session_name: str | None = None) -> dict[str, Any]:
        """Stop the given session (or all sessions) and verify Active assignments == 0 and rate == 0.00/hr."""
        stop_args = ["stop", "-s", session_name] if session_name else ["stop", "--all"]
        self.exec_cli(stop_args, timeout=90.0)
        time.sleep(1.0)
        usage = self.get_usage()
        if usage.get("active_assignments") not in (0, None) or (
            usage.get("usage_rate_per_hr") is not None and usage["usage_rate_per_hr"] > 0.0
        ):
            self.exec_cli(["stop", "--all"], timeout=90.0)
            time.sleep(1.5)
            usage = self.get_usage()
        usage["zero_verified"] = (
            usage.get("active_assignments") == 0
            and usage.get("usage_rate_per_hr") is not None
            and usage["usage_rate_per_hr"] == 0.0
        )
        return usage

    def probe_gpu(
        self,
        gpu: str,
        *,
        high_mem: bool = False,
    ) -> dict[str, Any]:
        """Single-shot probe of one Colab GPU type (retries=0), measuring live CU/hr then stopping immediately."""
        session_name = f"probe_{gpu.lower()}"
        t0 = time.time()
        pre_usage = self.get_usage()
        record: dict[str, Any] = {
            "gpu_requested": gpu,
            "high_mem": high_mem,
            "auth": self.auth,
            "public_api": self.public_api,
            "assign_retries": self.assign_retries,
            "probed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pre_usage": pre_usage,
            "assigned": False,
            "assign_elapsed_sec": None,
            "hardware": None,
            "live_usage": None,
            "cu_per_hr": None,
            "post_stop_usage": None,
            "error": None,
        }

        new_args = ["new", "--gpu", gpu, "-s", session_name]
        if high_mem:
            new_args.append("--high-mem")

        try:
            t_assign = time.time()
            sub_timeout = max(180.0, (self.assign_retries + 1) * (self.request_timeout + self.retry_backoff) + 60.0)
            proc = self.exec_cli(new_args, timeout=sub_timeout)
            record["assign_elapsed_sec"] = round(time.time() - t_assign, 2)
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if proc.returncode != 0:
                record["error"] = combined[-1200:]
                return record

            record["assigned"] = True
            # Measure exact live CU/hr rate while session is running.
            time.sleep(1.0)
            live_usage = self.get_usage()
            record["live_usage"] = live_usage
            record["cu_per_hr"] = live_usage.get("usage_rate_per_hr")

            # Inspect actual GPU device, VRAM, BF16 support, RAM, and disk inside the Colab VM.
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(_REMOTE_HARDWARE_PROBE_PY)
                probe_script = tf.name
            try:
                ex = self.exec_cli(["exec", "-s", session_name, "-f", probe_script, "--timeout", "60"], timeout=90.0)
                out_text = (ex.stdout or "") + "\n" + (ex.stderr or "")
                for line in out_text.splitlines():
                    if line.startswith("PROBE_JSON:"):
                        record["hardware"] = json.loads(line.split("PROBE_JSON:", 1)[1])
                        break
                if record["hardware"] is None:
                    record["hardware"] = {"raw_output": out_text[-800:]}
            finally:
                try:
                    os.unlink(probe_script)
                except OSError:
                    pass
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            # Always stop immediately and verify 0 active assignments & 0.00/hr rate.
            record["post_stop_usage"] = self.stop_and_verify_zero(session_name if record["assigned"] else None)
            record["total_elapsed_sec"] = round(time.time() - t0, 2)

        return record


_COLAB_ARCHIVE_PATHS: tuple[str, ...] = (
    "agent",
    "configs",
    "data",
    "eval",
    "export",
    "model",
    "scripts",
    "tokenizer",
    "train",
    "pyproject.toml",
)


def create_repo_archive(repo_root: Path, archive_path: Path) -> Path:
    """Create a clean tar.gz archive of the current repository code (runtime paths only)."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    # Inspect tracked top-level entries in HEAD and archive only runtime directories/files
    # so uv.lock, docs/assets PNGs, data_raw/data_shards, and secrets are never bundled.
    ls_proc = subprocess.run(
        ["git", "ls-tree", "--name-only", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    selected: list[str] = []
    if ls_proc.returncode == 0:
        head_entries = set(ls_proc.stdout.splitlines())
        selected = [p for p in _COLAB_ARCHIVE_PATHS if p in head_entries]

    cmd = ["git", "archive", "--format=tar.gz", "-o", str(archive_path), "HEAD"]
    if selected:
        cmd.extend(["--", *selected])

    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git archive failed: {proc.stderr}")
    return archive_path


def resolve_colab_python(colab_bin: str = "colab") -> str:
    """Resolve the Python interpreter that owns `colab_cli` by inspecting `colab`'s shebang."""
    exe = shutil.which(colab_bin)
    if not exe:
        cand_exe = Path.home() / ".local" / "bin" / colab_bin
        if cand_exe.is_file():
            exe = str(cand_exe)
    if exe:
        try:
            with open(exe, "r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline().strip()
            if first_line.startswith("#!"):
                cand = first_line[2:].strip().split()[0]
                if Path(cand).is_file():
                    return cand
        except OSError:
            pass
    return sys.executable


def _ensure_run_args(run_name: str, pretrain_args: list[str]) -> list[str]:
    args = list(pretrain_args)
    if args and args[0] == "--":
        args = args[1:]
    if "--run-name" not in args and not any(a.startswith("--run-name=") for a in args):
        args = ["--run-name", run_name] + args
    if "--run-dir" not in args and not any(a.startswith("--run-dir=") for a in args):
        args = ["--run-dir", f"runs/{run_name}"] + args
    return args


def run_pretrain_via_public_api(
    *,
    repo_root: Path,
    gpu: str,
    run_name: str,
    pretrain_args: list[str],
    local_output_dir: Path,
    fallback_gpus: list[str] | None = None,
    no_fallback: bool = False,
    quota_project: str = DEFAULT_QUOTA_PROJECT,
    high_mem: bool = False,
    max_relay_sessions: int = 1,
    exec_timeout_sec: float = 0.0,
    colab_python: str | None = None,
) -> dict[str, Any]:
    """Run `train/01_pretrain.py` on Colab via official `v1beta/runtimes` Public API with auto-relay."""
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN environment variable is required to pass to Colab for HF shard/ckpt sync.")

    local_output_dir.mkdir(parents=True, exist_ok=True)
    py_exe = colab_python or resolve_colab_python()
    helper_script = Path(__file__).with_name("colab_public_api.py")
    base_args = _ensure_run_args(run_name, pretrain_args)
    session_reports: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="miniswe_colab_pub_") as tmp:
        archive_path = create_repo_archive(repo_root, Path(tmp) / "miniswe_code.tar.gz")

        for relay_idx in range(1, max_relay_sessions + 1):
            cur_args = list(base_args)
            if relay_idx > 1 and "--resume" not in cur_args and not any(a.startswith("--resume=") for a in cur_args):
                cur_args.extend(["--resume", "auto"])

            report_file = Path(tmp) / f"session_{relay_idx}.json"
            cmd = [
                py_exe,
                "-u",
                str(helper_script),
                "--quota-project",
                quota_project,
                "run-pretrain",
                "--archive",
                str(archive_path),
                "--gpu",
                gpu,
                "--run-name",
                run_name,
                "--local-output-dir",
                str(local_output_dir),
                "--exec-timeout-sec",
                str(exec_timeout_sec),
                "--report-json",
                str(report_file),
            ]
            if fallback_gpus:
                cmd.append("--fallback-gpus")
                cmd.extend(fallback_gpus)
            if no_fallback:
                cmd.append("--no-fallback")
            if high_mem:
                cmd.append("--high-mem")
            cmd.append("--")
            cmd.extend(cur_args)

            env = os.environ.copy()
            env["PYTHONPATH"] = str(repo_root)
            proc = subprocess.run(cmd, env=env, check=False)

            if report_file.exists():
                sess_rep = json.loads(report_file.read_text(encoding="utf-8"))
            else:
                sess_rep = {
                    "run_name": run_name,
                    "gpu": gpu,
                    "assigned": False,
                    "returncode": proc.returncode,
                    "error": f"Public API helper exited with code {proc.returncode} without writing report",
                }
            sess_rep["relay_index"] = relay_idx
            session_reports.append(sess_rep)

            if sess_rep.get("summary") and sess_rep["summary"].get("completed"):
                break
            if not sess_rep.get("assigned") or sess_rep.get("returncode") not in (0, None):
                break

    report = {
        "run_name": run_name,
        "gpu": gpu,
        "backend": "public-api",
        "quota_project": quota_project,
        "sessions": session_reports,
        "completed": bool(session_reports and (session_reports[-1].get("summary") or {}).get("completed")),
    }
    (local_output_dir / "colab_relay_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def start_pretrain_via_public_api(
    *,
    repo_root: Path,
    gpu: str,
    run_name: str,
    pretrain_args: list[str],
    local_output_dir: Path,
    fallback_gpus: list[str] | None = None,
    no_fallback: bool = False,
    quota_project: str = DEFAULT_QUOTA_PROJECT,
    high_mem: bool = False,
    job_file: Path | None = None,
    colab_python: str | None = None,
) -> dict[str, Any]:
    """Package `git archive HEAD` and launch detached background training via Colab Public API."""
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN environment variable is required to pass to Colab for HF shard/ckpt sync.")

    local_output_dir.mkdir(parents=True, exist_ok=True)
    job_path = job_file or (local_output_dir / "colab_job.json")
    py_exe = colab_python or resolve_colab_python()
    helper_script = Path(__file__).with_name("colab_public_api.py")
    base_args = _ensure_run_args(run_name, pretrain_args)

    with tempfile.TemporaryDirectory(prefix="miniswe_colab_start_") as tmp:
        archive_path = create_repo_archive(repo_root, Path(tmp) / "miniswe_code.tar.gz")
        report_file = Path(tmp) / "start_report.json"
        cmd = [
            py_exe,
            "-u",
            str(helper_script),
            "--quota-project",
            quota_project,
            "start-pretrain",
            "--archive",
            str(archive_path),
            "--gpu",
            gpu,
            "--run-name",
            run_name,
            "--local-output-dir",
            str(local_output_dir),
            "--job-file",
            str(job_path),
            "--report-json",
            str(report_file),
        ]
        if fallback_gpus is not None:
            cmd.append("--fallback-gpus")
            cmd.extend(fallback_gpus)
        if no_fallback:
            cmd.append("--no-fallback")
        if high_mem:
            cmd.append("--high-mem")
        cmd.append("--")
        cmd.extend(base_args)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root)
        proc = subprocess.run(cmd, env=env, check=False)

        if report_file.exists():
            return json.loads(report_file.read_text(encoding="utf-8"))
        return {
            "run_name": run_name,
            "gpu_requested": [gpu] + (list(fallback_gpus) if fallback_gpus and not no_fallback else []),
            "assigned": False,
            "started": False,
            "returncode": proc.returncode,
            "error": f"Public API helper exited with code {proc.returncode} without writing report",
        }


def status_via_public_api(
    *,
    repo_root: Path,
    run_name: str = "",
    job_file: Path | None = None,
    runtime_name: str = "",
    remote_run_dir: str = "",
    tail_lines: int = 40,
    download_logs: bool = False,
    local_output_dir: Path | None = None,
    quota_project: str = DEFAULT_QUOTA_PROJECT,
    colab_python: str | None = None,
) -> int:
    """Query status of a detached Colab Public API job without stopping it."""
    py_exe = colab_python or resolve_colab_python()
    helper_script = Path(__file__).with_name("colab_public_api.py")
    cmd = [
        py_exe,
        "-u",
        str(helper_script),
        "--quota-project",
        quota_project,
        "status",
        "--tail-lines",
        str(tail_lines),
    ]
    resolved_job = job_file or (Path("runs") / run_name / "colab_job.json" if run_name else None)
    if resolved_job is not None:
        cmd.extend(["--job-file", str(resolved_job)])
    if run_name:
        cmd.extend(["--run-name", run_name])
    if runtime_name:
        cmd.extend(["--runtime-name", runtime_name])
    if remote_run_dir:
        cmd.extend(["--remote-run-dir", remote_run_dir])
    if download_logs:
        cmd.append("--download-logs")
    if local_output_dir is not None:
        cmd.extend(["--local-output-dir", str(local_output_dir)])
    elif run_name:
        cmd.extend(["--local-output-dir", str(Path("runs") / run_name)])

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    return subprocess.run(cmd, env=env, check=False).returncode


def collect_and_stop_via_public_api(
    *,
    repo_root: Path,
    run_name: str = "",
    job_file: Path | None = None,
    runtime_name: str = "",
    remote_run_dir: str = "",
    local_output_dir: Path | None = None,
    grace_sec: float = 120.0,
    force: bool = False,
    quota_project: str = DEFAULT_QUOTA_PROJECT,
    colab_python: str | None = None,
) -> int:
    """Gracefully stop a detached Colab job, collect logs/summary, destroy runtime, and verify zero usage."""
    py_exe = colab_python or resolve_colab_python()
    helper_script = Path(__file__).with_name("colab_public_api.py")
    resolved_out = local_output_dir or (Path("runs") / run_name if run_name else None)
    resolved_job = job_file or (resolved_out / "colab_job.json" if resolved_out is not None else None)
    cmd = [
        py_exe,
        "-u",
        str(helper_script),
        "--quota-project",
        quota_project,
        "collect-and-stop",
        "--grace-sec",
        str(grace_sec),
    ]
    if resolved_job is not None:
        cmd.extend(["--job-file", str(resolved_job)])
    if run_name:
        cmd.extend(["--run-name", run_name])
    if runtime_name:
        cmd.extend(["--runtime-name", runtime_name])
    if remote_run_dir:
        cmd.extend(["--remote-run-dir", remote_run_dir])
    if resolved_out is not None:
        cmd.extend(["--local-output-dir", str(resolved_out)])
    if force:
        cmd.append("--force")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    return subprocess.run(cmd, env=env, check=False).returncode


def run_pretrain_on_colab(
    runner: ColabRunner,
    *,
    repo_root: Path,
    gpu: str,
    run_name: str,
    pretrain_args: list[str],
    local_output_dir: Path,
    high_mem: bool = False,
    max_relay_sessions: int = 1,
    exec_timeout_sec: float = 0.0,
) -> dict[str, Any]:
    """Provision a Colab GPU via legacy CLI, upload repo archive, execute `train/01_pretrain.py`, and stop cleanly."""
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is required to pass to Colab for HF shard/ckpt sync.")

    local_output_dir.mkdir(parents=True, exist_ok=True)
    base_args = _ensure_run_args(run_name, pretrain_args)
    session_reports: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="miniswe_colab_") as tmp:
        archive_path = create_repo_archive(repo_root, Path(tmp) / "miniswe_code.tar.gz")

        for relay_idx in range(1, max_relay_sessions + 1):
            session_name = f"mswe_{run_name[:12]}_{relay_idx}".replace("-", "_").lower()
            cur_args = list(base_args)
            if relay_idx > 1 and "--resume" not in cur_args:
                cur_args.extend(["--resume", "auto"])

            bootstrap_py = Path(tmp) / f"launch_{relay_idx}.py"
            bootstrap_py.write_text(
                f"""import os, subprocess, sys, tarfile
os.makedirs("/content/miniswe", exist_ok=True)
with tarfile.open("/content/miniswe_code.tar.gz", "r:gz") as tf:
    tf.extractall("/content/miniswe")
os.chdir("/content/miniswe")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "tokenizers>=0.21,<1.0", "zstandard", "pyyaml", "huggingface-hub>=2.0", "hf-xet", "tqdm"],
    check=True,
)
cmd_list = [sys.executable, "-u", "-m", "train.01_pretrain", *{cur_args!r}]
print("[colab-launch] Executing:", " ".join(cmd_list), flush=True)
env = os.environ.copy()
env["PYTHONPATH"] = "/content/miniswe"
env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(cmd_list, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
sys.exit(proc.wait())
""",
                encoding="utf-8",
            )

            sess_rep: dict[str, Any] = {
                "relay_index": relay_idx,
                "session_name": session_name,
                "gpu": gpu,
                "assigned": False,
                "returncode": None,
                "cu_per_hr": None,
                "post_stop_usage": None,
                "summary": None,
            }

            new_args = ["new", "--gpu", gpu, "-s", session_name]
            if high_mem:
                new_args.append("--high-mem")

            interrupted = {"flag": False}

            def _on_sig(signum: int, _frame: Any) -> None:
                interrupted["flag"] = True
                raise KeyboardInterrupt(f"Interrupted by signal {signum}")

            old_sigterm = signal.signal(signal.SIGTERM, _on_sig)
            old_sigint = signal.signal(signal.SIGINT, _on_sig)

            try:
                proc_new = runner.exec_cli(new_args, timeout=120.0)
                if proc_new.returncode != 0:
                    sess_rep["error"] = ((proc_new.stdout or "") + "\n" + (proc_new.stderr or ""))[-1000:]
                    session_reports.append(sess_rep)
                    break
                sess_rep["assigned"] = True
                live_usage = runner.get_usage()
                sess_rep["cu_per_hr"] = live_usage.get("usage_rate_per_hr")

                runner.exec_cli(["upload", "-s", session_name, str(archive_path), "/content/miniswe_code.tar.gz"], check=True, timeout=120.0)
                # Run training with live streaming output; pass HF_TOKEN solely via --env (never logged).
                exec_cmd = runner._base_cmd() + [
                    "exec",
                    "-s",
                    session_name,
                    "-f",
                    str(bootstrap_py),
                    "--timeout",
                    str(exec_timeout_sec),
                    "--env",
                    f"HF_TOKEN={hf_token}",
                ]
                proc_exec = subprocess.run(exec_cmd, env=runner._safe_env(), check=False)
                sess_rep["returncode"] = proc_exec.returncode

                # Pull back run_summary.json and metrics.jsonl before tearing down VM.
                remote_run_dir = f"/content/miniswe/runs/{run_name}"
                for fname in ("run_summary.json", "metrics.jsonl"):
                    runner.exec_cli(
                        ["download", "-s", session_name, f"{remote_run_dir}/{fname}", str(local_output_dir / fname)],
                        timeout=60.0,
                    )
                summary_file = local_output_dir / "run_summary.json"
                if summary_file.exists():
                    sess_rep["summary"] = json.loads(summary_file.read_text(encoding="utf-8"))
            finally:
                signal.signal(signal.SIGTERM, old_sigterm)
                signal.signal(signal.SIGINT, old_sigint)
                sess_rep["post_stop_usage"] = runner.stop_and_verify_zero(session_name if sess_rep["assigned"] else None)
                session_reports.append(sess_rep)

            if interrupted["flag"]:
                break
            if sess_rep.get("summary") and sess_rep["summary"].get("completed"):
                break
            if sess_rep.get("returncode") not in (0, None):
                break

    report = {
        "run_name": run_name,
        "gpu": gpu,
        "backend": "legacy-cli",
        "sessions": session_reports,
        "completed": bool(session_reports and (session_reports[-1].get("summary") or {}).get("completed")),
    }
    (local_output_dir / "colab_relay_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MiniSWE Colab GPU prober and pretrain orchestrator.")
    p.add_argument("--backend", choices=("public-api", "legacy-cli"), default="public-api")
    p.add_argument("--quota-project", type=str, default=DEFAULT_QUOTA_PROJECT)
    p.add_argument("--auth", choices=("oauth2", "adc"), default="oauth2")
    p.add_argument("--public-api", action="store_true")
    p.add_argument("--assign-retries", type=int, default=0, choices=(0, 1))
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--retry-backoff", type=float, default=30.0)

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("usage", help="Show current Colab compute unit balance, rate, and active sessions.")
    sub.add_parser("stop-all", help="Stop all active Colab sessions and verify zero usage.")

    p_probe = sub.add_parser("probe", help="Single-shot probe of specified GPUs (retries<=1) with immediate stop.")
    p_probe.add_argument("--gpus", nargs="+", default=["G4", "H100", "A100", "L4"])
    p_probe.add_argument("--high-mem", action="store_true")
    p_probe.add_argument("--output-json", type=str, default="docs/stage1_reports/colab_public_api_probe.json")

    p_run = sub.add_parser("run-pretrain", help="Run train/01_pretrain.py on Colab GPU with guaranteed cleanup.")
    p_run.add_argument("--gpu", type=str, required=True)
    p_run.add_argument("--fallback-gpus", nargs="*", default=[])
    p_run.add_argument("--no-fallback", action="store_true")
    p_run.add_argument("--run-name", type=str, required=True)
    p_run.add_argument("--high-mem", action="store_true")
    p_run.add_argument("--max-relay-sessions", type=int, default=1)
    p_run.add_argument("--exec-timeout-sec", type=float, default=0.0)
    p_run.add_argument("--local-output-dir", type=str, default="")
    p_run.add_argument("pretrain_args", nargs=argparse.REMAINDER, help="Arguments passed after `--` to train/01_pretrain.py")

    p_start = sub.add_parser("start-pretrain", help="Launch detached background pretraining on Colab GPU (A100->L4 fallback).")
    p_start.add_argument("--run-name", type=str, required=True)
    p_start.add_argument("--gpu", type=str, default="A100")
    p_start.add_argument("--fallback-gpus", nargs="*", default=["L4"])
    p_start.add_argument("--no-fallback", action="store_true")
    p_start.add_argument("--high-mem", action="store_true")
    p_start.add_argument("--local-output-dir", type=str, default="")
    p_start.add_argument("--job-file", type=str, default="")
    p_start.add_argument("pretrain_args", nargs=argparse.REMAINDER, help="Arguments passed after `--` to train/01_pretrain.py")

    p_status = sub.add_parser("status", help="Inspect a detached Colab training job without stopping it.")
    p_status.add_argument("--run-name", type=str, default="")
    p_status.add_argument("--job-file", type=str, default="")
    p_status.add_argument("--runtime-name", type=str, default="")
    p_status.add_argument("--remote-run-dir", type=str, default="")
    p_status.add_argument("--tail-lines", type=int, default=40)
    p_status.add_argument("--download-logs", action="store_true")
    p_status.add_argument("--local-output-dir", type=str, default="")

    p_collect = sub.add_parser("collect-and-stop", help="Stop detached Colab job gracefully, collect logs, destroy runtime.")
    p_collect.add_argument("--run-name", type=str, default="")
    p_collect.add_argument("--job-file", type=str, default="")
    p_collect.add_argument("--runtime-name", type=str, default="")
    p_collect.add_argument("--remote-run-dir", type=str, default="")
    p_collect.add_argument("--local-output-dir", type=str, default="")
    p_collect.add_argument("--grace-sec", type=float, default=120.0)
    p_collect.add_argument("--force", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    if args.backend == "public-api":
        repo_root = Path.cwd()
        py_exe = resolve_colab_python()
        helper_script = Path(__file__).with_name("colab_public_api.py")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root)

        if args.command == "usage":
            rc = subprocess.run(
                [py_exe, str(helper_script), "--quota-project", args.quota_project, "usage"],
                env=env,
                check=False,
            ).returncode
            sys.exit(rc)
        elif args.command == "stop-all":
            rc = subprocess.run(
                [py_exe, str(helper_script), "--quota-project", args.quota_project, "stop-all"],
                env=env,
                check=False,
            ).returncode
            sys.exit(rc)
        elif args.command == "probe":
            cmd = [
                py_exe,
                "-u",
                str(helper_script),
                "--quota-project",
                args.quota_project,
                "probe",
                "--gpus",
                *args.gpus,
                "--output-json",
                args.output_json,
            ]
            if args.high_mem:
                cmd.append("--high-mem")
            rc = subprocess.run(cmd, env=env, check=False).returncode
            sys.exit(rc)
        elif args.command == "run-pretrain":
            out_dir = Path(args.local_output_dir or f"runs/{args.run_name}")
            rep = run_pretrain_via_public_api(
                repo_root=repo_root,
                gpu=args.gpu,
                run_name=args.run_name,
                pretrain_args=list(args.pretrain_args),
                local_output_dir=out_dir,
                fallback_gpus=list(args.fallback_gpus),
                no_fallback=args.no_fallback,
                quota_project=args.quota_project,
                high_mem=args.high_mem,
                max_relay_sessions=args.max_relay_sessions,
                exec_timeout_sec=args.exec_timeout_sec,
                colab_python=py_exe,
            )
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            if not rep.get("completed") and (
                not rep.get("sessions") or rep["sessions"][-1].get("returncode") not in (0, None)
            ):
                sys.exit(1)
            return
        elif args.command == "start-pretrain":
            out_dir = Path(args.local_output_dir or f"runs/{args.run_name}")
            job_file = Path(args.job_file) if args.job_file else (out_dir / "colab_job.json")
            rep = start_pretrain_via_public_api(
                repo_root=repo_root,
                gpu=args.gpu,
                run_name=args.run_name,
                pretrain_args=list(args.pretrain_args),
                local_output_dir=out_dir,
                fallback_gpus=list(args.fallback_gpus),
                no_fallback=args.no_fallback,
                quota_project=args.quota_project,
                high_mem=args.high_mem,
                job_file=job_file,
                colab_python=py_exe,
            )
            print(json.dumps(rep, indent=2, ensure_ascii=False))
            if not rep.get("started"):
                sys.exit(1)
            return
        elif args.command == "status":
            job_file = Path(args.job_file) if args.job_file else None
            out_dir = Path(args.local_output_dir) if args.local_output_dir else None
            rc = status_via_public_api(
                repo_root=repo_root,
                run_name=args.run_name,
                job_file=job_file,
                runtime_name=args.runtime_name,
                remote_run_dir=args.remote_run_dir,
                tail_lines=args.tail_lines,
                download_logs=args.download_logs,
                local_output_dir=out_dir,
                quota_project=args.quota_project,
                colab_python=py_exe,
            )
            sys.exit(rc)
        elif args.command == "collect-and-stop":
            job_file = Path(args.job_file) if args.job_file else None
            out_dir = Path(args.local_output_dir) if args.local_output_dir else None
            rc = collect_and_stop_via_public_api(
                repo_root=repo_root,
                run_name=args.run_name,
                job_file=job_file,
                runtime_name=args.runtime_name,
                remote_run_dir=args.remote_run_dir,
                local_output_dir=out_dir,
                grace_sec=args.grace_sec,
                force=args.force,
                quota_project=args.quota_project,
                colab_python=py_exe,
            )
            sys.exit(rc)

    if args.command in ("start-pretrain", "status", "collect-and-stop"):
        raise NotImplementedError(f"{args.command} is only supported with --backend public-api")

    runner = ColabRunner(
        auth=args.auth,
        public_api=args.public_api,
        assign_retries=args.assign_retries,
        request_timeout=args.request_timeout,
        retry_backoff=args.retry_backoff,
    )

    if args.command == "usage":
        print(json.dumps(runner.get_usage(), indent=2, ensure_ascii=False))
    elif args.command == "stop-all":
        print(json.dumps(runner.stop_and_verify_zero(None), indent=2, ensure_ascii=False))
    elif args.command == "probe":
        results = []
        for gpu in args.gpus:
            print(f"[colab-probe] Single-shot probe for {gpu} (COLAB_CLI_ASSIGN_RETRIES={args.assign_retries})...", flush=True)
            rec = runner.probe_gpu(gpu, high_mem=args.high_mem)
            results.append(rec)
            print(
                f"[colab-probe] {gpu}: assigned={rec['assigned']} cu/hr={rec['cu_per_hr']} "
                f"elapsed={rec['assign_elapsed_sec']}s zero_verified={rec['post_stop_usage'].get('zero_verified')}",
                flush=True,
            )
        out = {
            "probed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "results": results,
        }
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.command == "run-pretrain":
        out_dir = Path(args.local_output_dir or f"runs/{args.run_name}")
        rep = run_pretrain_on_colab(
            runner,
            repo_root=Path.cwd(),
            gpu=args.gpu,
            run_name=args.run_name,
            pretrain_args=list(args.pretrain_args),
            local_output_dir=out_dir,
            high_mem=args.high_mem,
            max_relay_sessions=args.max_relay_sessions,
            exec_timeout_sec=args.exec_timeout_sec,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
