#!/usr/bin/env python3
"""Official Google Colab Public API (`colaboratory.googleapis.com/v1beta/runtimes`) client.

Replaces the deprecated legacy `/tun/m/assign` tunnel endpoint (which returns server-side 503s)
with the official async Long-Running Operation `v1beta/runtimes` API while strictly enforcing
AGENTS.md Section 3 safety guarantees:
  - Single-shot allocation only (never retries in a loop on `NO_RUNTIMES` or 5xx).
  - Guaranteed `DELETE /v1beta/{runtime_name}` + verification of empty runtimes and
    `Active assignments: 0` / `Usage rate: 0.00/hr` in `finally` and on SIGINT/SIGTERM.
  - Zero secret leakage: OAuth tokens, runtime proxy tokens, and `HF_TOKEN` are never printed,
    serialized into reports, passed on command lines, or written to `colab-cli` history logs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

PUBLIC_API_BASE = "https://colaboratory.googleapis.com"
DEFAULT_QUOTA_PROJECT = os.environ.get("COLAB_QUOTA_PROJECT", "project-74466d44-394f-41de-8d2")
HIGH_MEM_ONLY_ACCELERATORS = frozenset({"L4", "V5E1", "V6E1"})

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
print("PROBE_JSON:" + json.dumps(info), flush=True)
"""


def parse_usage_text(text: str) -> dict[str, Any]:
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


def build_runtime_spec(gpu: str, *, high_mem: bool = False) -> dict[str, str]:
    """Build a Public API `runtimeSpec` dict for the requested accelerator and memory shape."""
    acc = gpu.strip().upper()
    if acc in ("CPU", "NONE", ""):
        return {
            "variant": "VARIANT_CPU",
            "shape": "SHAPE_HIGHMEM" if high_mem else "SHAPE_STANDARD",
        }
    shape = "SHAPE_HIGHMEM" if (high_mem and acc not in HIGH_MEM_ONLY_ACCELERATORS) else "SHAPE_STANDARD"
    return {
        "variant": "VARIANT_GPU",
        "accelerator": acc,
        "shape": shape,
    }


def make_runtime_id(prefix: str) -> str:
    """Create a valid RFC-1035 runtimeId (lowercase [a-z0-9-], starts with letter, <= 30 chars)."""
    slug = re.sub(r"[^a-z0-9-]+", "-", prefix.lower()).strip("-")
    if not slug or not slug[0].isalpha():
        slug = f"mswe-{slug}" if slug else "mswe"
    slug = slug[:20].rstrip("-")
    suffix = uuid.uuid4().hex[:6]
    return f"{slug}-{suffix}"


def extract_operation_error_reason(err: dict[str, Any] | None) -> str | None:
    """Extract structured Google RPC ErrorInfo `reason` (e.g. `NO_RUNTIMES`) from an LRO error."""
    if not isinstance(err, dict):
        return None
    for detail in err.get("details") or []:
        if isinstance(detail, dict) and detail.get("reason"):
            return str(detail["reason"])
    return None


@dataclasses.dataclass
class RuntimeHandle:
    """In-memory connection handle for an active Colab runtime (never serialized to disk)."""

    name: str
    url: str
    token: str
    endpoint: str
    expire_time: str | None = None
    version: str | None = None
    accelerator: str = "NONE"
    shape: str = "SHAPE_STANDARD"


def _default_usage_fn(colab_bin: str = "colab") -> dict[str, Any]:
    proc = subprocess.run(
        [colab_bin, "--auth", "oauth2", "usage"],
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    parsed = parse_usage_text(combined)
    parsed["returncode"] = proc.returncode
    return parsed


def _make_live_http_request() -> Callable[..., tuple[int, Any]]:
    from colab_cli.auth import AuthProvider, get_credentials

    oauth_cfg = os.path.expanduser("~/.colab-cli-oauth-config.json")
    session = get_credentials(oauth_cfg, provider=AuthProvider.OAUTH2)

    def _req(
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> tuple[int, Any]:
        resp = session.request(
            method,
            url,
            headers=headers,
            params=params,
            json=json_body,
            timeout=timeout,
        )
        try:
            body: Any = resp.json()
        except Exception:
            body = resp.text
        return resp.status_code, body

    return _req


def _default_runtime_factory(handle: RuntimeHandle) -> Any:
    from colab_cli.runtime import ColabRuntime

    return ColabRuntime(handle.url, handle.token)


def _default_contents_factory(handle: RuntimeHandle) -> Any:
    from colab_cli.contents import ContentsClient
    from colab_cli.state import SessionState

    state = SessionState(
        name=handle.name.removeprefix("runtimes/"),
        token=handle.token,
        url=handle.url,
        endpoint=handle.endpoint,
        accelerator=handle.accelerator,
    )
    return ContentsClient(state)


def _exit_code_from_kernel_outputs(outputs: list[dict[str, Any]]) -> int:
    code = 0
    for out in outputs:
        if out.get("output_type") != "error":
            continue
        if out.get("ename") == "SystemExit":
            evalue = str(out.get("evalue") or "").strip()
            if evalue in ("", "None", "0"):
                continue
            try:
                ec = int(evalue)
            except ValueError:
                ec = 1
            if ec != 0:
                code = ec
        else:
            return 1
    return code


def _stream_kernel_output(out: dict[str, Any]) -> None:
    otype = out.get("output_type")
    if otype == "stream":
        stream = sys.stderr if out.get("name") == "stderr" else sys.stdout
        stream.write(out.get("text", ""))
        stream.flush()
    elif otype == "error":
        if out.get("ename") == "SystemExit":
            evalue = str(out.get("evalue") or "").strip()
            if evalue not in ("", "None"):
                try:
                    int(evalue)
                except ValueError:
                    sys.stderr.write(f"{evalue}\n")
                    sys.stderr.flush()
            return
        tb = out.get("traceback") or []
        if tb:
            sys.stderr.write("".join(tb) + "\n")
        else:
            sys.stderr.write(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}\n")
        sys.stderr.flush()


def _resolve_remote_run_dir(run_name: str, pretrain_args: list[str]) -> str:
    """Resolve the remote `--run-dir` inside `/content/miniswe`."""
    for idx, arg in enumerate(pretrain_args):
        if arg == "--run-dir" and idx + 1 < len(pretrain_args):
            rd = pretrain_args[idx + 1]
            return rd if rd.startswith("/") else f"/content/miniswe/{rd.lstrip('./')}"
        if arg.startswith("--run-dir="):
            rd = arg.split("=", 1)[1]
            return rd if rd.startswith("/") else f"/content/miniswe/{rd.lstrip('./')}"
    return f"/content/miniswe/runs/{run_name}"


class ColabPublicAPIClient:
    """Single-shot, zero-leakage client for Google Colab Public API `v1beta/runtimes`."""

    def __init__(
        self,
        *,
        quota_project: str = DEFAULT_QUOTA_PROJECT,
        api_base: str = PUBLIC_API_BASE,
        http_request: Callable[..., tuple[int, Any]] | None = None,
        usage_fn: Callable[[], dict[str, Any]] | None = None,
        runtime_factory: Callable[[RuntimeHandle], Any] | None = None,
        contents_factory: Callable[[RuntimeHandle], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        poll_interval_sec: float = 1.5,
        poll_timeout_sec: float = 180.0,
    ) -> None:
        if not quota_project or not quota_project.strip():
            raise ValueError("quota_project is required for Colab Public API (set COLAB_QUOTA_PROJECT or --quota-project)")
        self.quota_project = quota_project.strip()
        self.api_base = api_base.rstrip("/")
        self._http = http_request
        self._usage_fn = usage_fn or _default_usage_fn
        self._runtime_factory = runtime_factory or _default_runtime_factory
        self._contents_factory = contents_factory or _default_contents_factory
        self._sleep = sleep_fn
        self.poll_interval_sec = float(poll_interval_sec)
        self.poll_timeout_sec = float(poll_timeout_sec)

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "X-Goog-User-Project": self.quota_project,
            "X-Colab-Client-Agent": "colab-cli",
        }

    def _req(
        self,
        method: str,
        path_or_url: str,
        *,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> tuple[int, Any]:
        if self._http is None:
            self._http = _make_live_http_request()
        url = path_or_url if path_or_url.startswith("http") else f"{self.api_base}/{path_or_url.lstrip('/')}"
        return self._http(
            method,
            url,
            headers=self._headers(),
            params=params,
            json_body=json_body,
            timeout=timeout,
        )

    def list_runtimes(self) -> list[dict[str, Any]]:
        status, body = self._req("GET", "/v1beta/runtimes")
        if status >= 400:
            raise RuntimeError(f"GET /v1beta/runtimes failed (HTTP {status}): {str(body)[:500]}")
        if isinstance(body, dict):
            return list(body.get("runtimes") or [])
        return []

    def get_usage(self) -> dict[str, Any]:
        return self._usage_fn()

    def create_runtime_once(
        self,
        gpu: str,
        *,
        runtime_id: str | None = None,
        high_mem: bool = False,
    ) -> tuple[RuntimeHandle | None, dict[str, Any]]:
        """Single-shot `POST /v1beta/runtimes` + LRO poll. Never retries on `NO_RUNTIMES` or 5xx."""
        rid = runtime_id or make_runtime_id(f"mswe-{gpu.lower()}")
        spec = build_runtime_spec(gpu, high_mem=high_mem)
        t0 = time.time()
        meta: dict[str, Any] = {
            "accelerator": spec.get("accelerator", "CPU"),
            "shape": spec["shape"],
            "api": "colaboratory.googleapis.com/v1beta",
            "quota_project": self.quota_project,
            "runtime_id": rid,
            "assigned": False,
            "assign_elapsed_sec": None,
            "runtime_name": None,
            "version": None,
            "error": None,
            "error_reason": None,
        }

        status, body = self._req(
            "POST",
            "/v1beta/runtimes",
            params={"runtimeId": rid},
            json_body={"runtimeSpec": spec},
            timeout=60.0,
        )
        if status >= 400:
            meta["assign_elapsed_sec"] = round(time.time() - t0, 2)
            meta["error"] = body if isinstance(body, dict) else f"HTTP {status}: {str(body)[:800]}"
            meta["error_reason"] = extract_operation_error_reason(body if isinstance(body, dict) else None)
            return None, meta

        op = body if isinstance(body, dict) else {}
        op_name = op.get("name")
        deadline = time.time() + self.poll_timeout_sec
        while not op.get("done"):
            if time.time() >= deadline:
                meta["assign_elapsed_sec"] = round(time.time() - t0, 2)
                meta["error"] = f"Timed out polling operation {op_name} after {self.poll_timeout_sec}s"
                meta["error_reason"] = "POLL_TIMEOUT"
                return None, meta
            self._sleep(self.poll_interval_sec)
            if not op_name:
                break
            p_status, p_body = self._req("GET", f"/v1beta/{op_name.lstrip('/')}", timeout=60.0)
            if p_status >= 400:
                meta["assign_elapsed_sec"] = round(time.time() - t0, 2)
                meta["error"] = f"Poll HTTP {p_status}: {str(p_body)[:600]}"
                return None, meta
            op = p_body if isinstance(p_body, dict) else {}

        meta["assign_elapsed_sec"] = round(time.time() - t0, 2)
        if op.get("error"):
            meta["error"] = op["error"]
            meta["error_reason"] = extract_operation_error_reason(op["error"])
            return None, meta

        resp = op.get("response") or {}
        conn = resp.get("connectionInfo") or {}
        rt_name = resp.get("name") or f"runtimes/{rid}"
        url = conn.get("url")
        token = conn.get("token")
        if not url or not token:
            meta["error"] = "Runtime created without connectionInfo url/token"
            meta["runtime_name"] = rt_name
            return None, meta

        meta["assigned"] = True
        meta["runtime_name"] = rt_name
        meta["version"] = resp.get("version")
        handle = RuntimeHandle(
            name=rt_name,
            url=url,
            token=token,
            endpoint=conn.get("endpoint") or rt_name.removeprefix("runtimes/"),
            expire_time=conn.get("expireTime"),
            version=resp.get("version"),
            accelerator=spec.get("accelerator", "NONE"),
            shape=spec["shape"],
        )
        return handle, meta

    def delete_runtime(self, runtime_name: str, *, wait_sec: float = 30.0) -> dict[str, Any]:
        """Delete a single runtime cleanly via `DELETE /v1beta/{runtime_name}?allowMissing=true`."""
        path = f"/v1beta/{runtime_name.lstrip('/')}"
        status, body = self._req("DELETE", path, params={"allowMissing": "true"}, timeout=60.0)
        res: dict[str, Any] = {"runtime_name": runtime_name, "http_status": status, "done": True}
        if status < 400 and isinstance(body, dict) and body.get("name") and not body.get("done"):
            op_name = body["name"]
            deadline = time.time() + wait_sec
            while time.time() < deadline:
                self._sleep(1.0)
                ps, pb = self._req("GET", f"/v1beta/{op_name.lstrip('/')}", timeout=30.0)
                if ps >= 400 or (isinstance(pb, dict) and pb.get("done")):
                    break
        return res

    def stop_all_and_verify_zero(self, runtime_name: str | None = None) -> dict[str, Any]:
        """Delete the specified runtime plus any stragglers, then verify 0 active runtimes & 0.00/hr."""
        deleted: list[dict[str, Any]] = []
        if runtime_name:
            try:
                deleted.append(self.delete_runtime(runtime_name))
            except Exception as exc:
                deleted.append({"runtime_name": runtime_name, "error": f"{type(exc).__name__}: {exc}"})

        try:
            active = self.list_runtimes()
        except Exception:
            active = []
        for rt in active:
            rname = rt.get("name")
            if rname and rname != runtime_name:
                try:
                    deleted.append(self.delete_runtime(rname))
                except Exception as exc:
                    deleted.append({"runtime_name": rname, "error": f"{type(exc).__name__}: {exc}"})

        self._sleep(1.0)
        remaining_names: list[str] = []
        try:
            remaining_names = [str(r.get("name")) for r in self.list_runtimes() if r.get("name")]
        except Exception:
            remaining_names = []

        usage = self.get_usage()
        # Re-check once after short delay if CU meter lags deletion by ~1s.
        if (
            not remaining_names
            and (
                usage.get("active_assignments") not in (0, None)
                or (usage.get("usage_rate_per_hr") is not None and usage["usage_rate_per_hr"] > 0.0)
            )
        ):
            self._sleep(2.0)
            usage = self.get_usage()

        usage["deleted_runtimes"] = deleted
        usage["remaining_public_runtimes"] = remaining_names
        usage["zero_verified"] = (
            len(remaining_names) == 0
            and usage.get("active_assignments") == 0
            and usage.get("usage_rate_per_hr") is not None
            and usage["usage_rate_per_hr"] == 0.0
        )
        return usage

    def _probe_hardware(self, runtime: Any) -> dict[str, Any]:
        outputs = runtime.execute_code(_REMOTE_HARDWARE_PROBE_PY, timeout=60.0)
        chunks: list[str] = []
        for out in outputs:
            if out.get("output_type") == "stream":
                chunks.append(out.get("text", ""))
        text = "".join(chunks)
        for line in text.splitlines():
            if line.startswith("PROBE_JSON:"):
                return json.loads(line.split("PROBE_JSON:", 1)[1])
        return {"raw_output": text[-800:]}

    def probe_gpu(self, gpu: str, *, high_mem: bool = False) -> dict[str, Any]:
        """Single-shot probe of one GPU via Public API, measuring hardware & live CU/hr then stopping."""
        t0 = time.time()
        pre_usage = self.get_usage()
        record: dict[str, Any] = {
            "gpu_requested": gpu,
            "high_mem": high_mem,
            "api": "colaboratory.googleapis.com/v1beta",
            "quota_project": self.quota_project,
            "probed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pre_usage": pre_usage,
            "assigned": False,
            "assign_elapsed_sec": None,
            "runtime_name": None,
            "hardware": None,
            "live_usage": None,
            "cu_per_hr": None,
            "post_stop_usage": None,
            "error": None,
            "error_reason": None,
        }
        handle: RuntimeHandle | None = None
        runtime: Any = None
        try:
            handle, meta = self.create_runtime_once(
                gpu,
                runtime_id=make_runtime_id(f"probe-{gpu.lower()}"),
                high_mem=high_mem,
            )
            record["assign_elapsed_sec"] = meta["assign_elapsed_sec"]
            record["runtime_name"] = meta["runtime_name"]
            record["error"] = meta["error"]
            record["error_reason"] = meta["error_reason"]
            if handle is None:
                return record

            record["assigned"] = True
            self._sleep(1.0)
            live_usage = self.get_usage()
            record["live_usage"] = live_usage
            record["cu_per_hr"] = live_usage.get("usage_rate_per_hr")

            runtime = self._runtime_factory(handle)
            record["hardware"] = self._probe_hardware(runtime)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if runtime is not None:
                try:
                    runtime.stop()
                except Exception:
                    pass
            record["post_stop_usage"] = self.stop_all_and_verify_zero(
                handle.name if handle is not None else record.get("runtime_name")
            )
            record["total_elapsed_sec"] = round(time.time() - t0, 2)
        return record

    def run_pretrain(
        self,
        *,
        archive_path: Path,
        gpu: str,
        run_name: str,
        pretrain_args: list[str],
        local_output_dir: Path,
        high_mem: bool = False,
        exec_timeout_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Provision one Public API GPU runtime, run `train/01_pretrain.py` with live streaming, pull logs, and stop."""
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise RuntimeError("HF_TOKEN environment variable is required to pass to Colab for HF shard/ckpt sync.")

        local_output_dir.mkdir(parents=True, exist_ok=True)
        remote_run_dir = _resolve_remote_run_dir(run_name, pretrain_args)

        sess_rep: dict[str, Any] = {
            "run_name": run_name,
            "gpu": gpu,
            "high_mem": high_mem,
            "api": "colaboratory.googleapis.com/v1beta",
            "quota_project": self.quota_project,
            "assigned": False,
            "assign_elapsed_sec": None,
            "runtime_name": None,
            "hardware": None,
            "cu_per_hr": None,
            "returncode": None,
            "error": None,
            "error_reason": None,
            "downloaded_files": [],
            "post_stop_usage": None,
            "summary": None,
        }

        handle: RuntimeHandle | None = None
        runtime: Any = None
        active_ref: dict[str, str | None] = {"name": None}

        def _on_sig(signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt(f"Interrupted by signal {signum}")

        old_sigterm = signal.signal(signal.SIGTERM, _on_sig)
        old_sigint = signal.signal(signal.SIGINT, _on_sig)

        try:
            print(f"[colab-public] Requesting single-shot {gpu} runtime on {self.quota_project}...", flush=True)
            handle, meta = self.create_runtime_once(
                gpu,
                runtime_id=make_runtime_id(f"mswe-{run_name[:12]}"),
                high_mem=high_mem,
            )
            sess_rep["assign_elapsed_sec"] = meta["assign_elapsed_sec"]
            sess_rep["runtime_name"] = meta["runtime_name"]
            sess_rep["error"] = meta["error"]
            sess_rep["error_reason"] = meta["error_reason"]
            if handle is None:
                print(
                    f"[colab-public] Allocation did not succeed: reason={meta['error_reason']} "
                    f"elapsed={meta['assign_elapsed_sec']}s",
                    flush=True,
                )
                return sess_rep

            active_ref["name"] = handle.name
            sess_rep["assigned"] = True
            self._sleep(1.0)
            live_usage = self.get_usage()
            sess_rep["cu_per_hr"] = live_usage.get("usage_rate_per_hr")
            print(
                f"[colab-public] Assigned {handle.name} in {meta['assign_elapsed_sec']}s "
                f"(live rate: {sess_rep['cu_per_hr']} CU/hr)",
                flush=True,
            )

            contents = self._contents_factory(handle)
            print(f"[colab-public] Uploading code archive ({archive_path.stat().st_size:,} bytes)...", flush=True)
            contents.upload(str(archive_path), "/content/miniswe_code.tar.gz")

            runtime = self._runtime_factory(handle)
            sess_rep["hardware"] = self._probe_hardware(runtime)
            print(f"[colab-public] Hardware: {json.dumps(sess_rep['hardware'])}", flush=True)

            # Inject HF_TOKEN directly into remote kernel memory (never printed, never saved to disk or history).
            remote_script = (
                "import os, subprocess, sys, tarfile\n"
                f"os.environ['HF_TOKEN'] = {hf_token!r}\n"
                "os.makedirs('/content/miniswe', exist_ok=True)\n"
                "archive = '/content/miniswe_code.tar.gz'\n"
                "if not os.path.exists(archive) and os.path.exists('/miniswe_code.tar.gz'):\n"
                "    archive = '/miniswe_code.tar.gz'\n"
                "with tarfile.open(archive, 'r:gz') as tf:\n"
                "    tf.extractall('/content/miniswe')\n"
                "os.chdir('/content/miniswe')\n"
                "print('[colab-launch] Installing lightweight runtime deps...', flush=True)\n"
                "pip_proc = subprocess.run(\n"
                "    [sys.executable, '-m', 'pip', 'install', '-q', 'tokenizers>=0.21,<1.0', 'zstandard', 'pyyaml', 'huggingface-hub>=2.0', 'hf-xet', 'tqdm'],\n"
                "    capture_output=True, text=True,\n"
                ")\n"
                "if pip_proc.returncode != 0:\n"
                "    sys.stderr.write(pip_proc.stdout + '\\n' + pip_proc.stderr + '\\n')\n"
                "    sys.exit(pip_proc.returncode)\n"
                f"cmd_list = [sys.executable, '-u', '-m', 'train.01_pretrain', *{pretrain_args!r}]\n"
                "print('[colab-launch] Executing:', ' '.join(cmd_list), flush=True)\n"
                "env = os.environ.copy()\n"
                "env['PYTHONPATH'] = '/content/miniswe'\n"
                "env['PYTHONUNBUFFERED'] = '1'\n"
                "proc = subprocess.Popen(cmd_list, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                "assert proc.stdout is not None\n"
                "for line in proc.stdout:\n"
                "    sys.stdout.write(line)\n"
                "    sys.stdout.flush()\n"
                "rc = proc.wait()\n"
                "print(f'[colab-launch] Training exited with rc={rc}', flush=True)\n"
                "sys.exit(rc)\n"
            )

            outputs = runtime.execute_code(
                remote_script,
                output_hook=_stream_kernel_output,
                timeout=exec_timeout_sec if exec_timeout_sec > 0 else None,
            )
            sess_rep["returncode"] = _exit_code_from_kernel_outputs(outputs)

            # Download artifacts before tearing down the runtime.
            for fname in ("run_summary.json", "metrics.jsonl"):
                remote_file = f"{remote_run_dir}/{fname}"
                local_file = local_output_dir / fname
                try:
                    contents.download(remote_file, str(local_file))
                    sess_rep["downloaded_files"].append(fname)
                except Exception as exc:
                    print(f"[colab-public] Note: could not download {remote_file}: {exc}", flush=True)

            summary_path = local_output_dir / "run_summary.json"
            if summary_path.exists():
                sess_rep["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
        except BaseException as exc:
            sess_rep["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            signal.signal(signal.SIGTERM, old_sigterm)
            signal.signal(signal.SIGINT, old_sigint)
            if runtime is not None:
                try:
                    runtime.stop()
                except Exception:
                    pass
            print("[colab-public] Tearing down runtime and verifying zero active usage...", flush=True)
            sess_rep["post_stop_usage"] = self.stop_all_and_verify_zero(active_ref["name"])
            print(
                f"[colab-public] Teardown verified={sess_rep['post_stop_usage'].get('zero_verified')} "
                f"(active={sess_rep['post_stop_usage'].get('active_assignments')}, "
                f"rate={sess_rep['post_stop_usage'].get('usage_rate_per_hr')}/hr)",
                flush=True,
            )
        return sess_rep


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MiniSWE Google Colab Public API (v1beta/runtimes) helper.")
    p.add_argument("--quota-project", type=str, default=DEFAULT_QUOTA_PROJECT)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("usage", help="Show Colab CU balance, rate, active count, and Public API runtimes.")
    sub.add_parser("stop-all", help="Delete all active Public API runtimes and verify zero usage.")

    p_probe = sub.add_parser("probe", help="Single-shot probe of GPUs via Public API with immediate stop.")
    p_probe.add_argument("--gpus", nargs="+", default=["G4", "H100", "A100", "L4"])
    p_probe.add_argument("--high-mem", action="store_true")
    p_probe.add_argument("--output-json", type=str, default="docs/stage1_reports/colab_public_api_probe.json")

    p_run = sub.add_parser("run-pretrain", help="Run train/01_pretrain.py on a Public API Colab GPU.")
    p_run.add_argument("--archive", type=str, required=True)
    p_run.add_argument("--gpu", type=str, required=True)
    p_run.add_argument("--run-name", type=str, required=True)
    p_run.add_argument("--local-output-dir", type=str, required=True)
    p_run.add_argument("--high-mem", action="store_true")
    p_run.add_argument("--exec-timeout-sec", type=float, default=0.0)
    p_run.add_argument("--report-json", type=str, default="")
    p_run.add_argument("pretrain_args", nargs=argparse.REMAINDER)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    client = ColabPublicAPIClient(quota_project=args.quota_project)

    if args.command == "usage":
        usage = client.get_usage()
        usage["public_runtimes"] = [r.get("name") for r in client.list_runtimes()]
        print(json.dumps(usage, indent=2, ensure_ascii=False))
    elif args.command == "stop-all":
        print(json.dumps(client.stop_all_and_verify_zero(), indent=2, ensure_ascii=False))
    elif args.command == "probe":
        results = []
        for gpu in args.gpus:
            print(f"[colab-public-probe] Single-shot probe for {gpu}...", flush=True)
            rec = client.probe_gpu(gpu, high_mem=args.high_mem)
            results.append(rec)
            print(
                f"[colab-public-probe] {gpu}: assigned={rec['assigned']} cu/hr={rec['cu_per_hr']} "
                f"reason={rec['error_reason']} elapsed={rec['assign_elapsed_sec']}s "
                f"zero_verified={rec['post_stop_usage'].get('zero_verified')}",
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
        p_args = list(args.pretrain_args)
        if p_args and p_args[0] == "--":
            p_args = p_args[1:]
        rep = client.run_pretrain(
            archive_path=Path(args.archive),
            gpu=args.gpu,
            run_name=args.run_name,
            pretrain_args=p_args,
            local_output_dir=Path(args.local_output_dir),
            high_mem=args.high_mem,
            exec_timeout_sec=args.exec_timeout_sec,
        )
        if args.report_json:
            Path(args.report_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if rep.get("returncode") not in (0, None) or not rep.get("assigned"):
            sys.exit(int(rep.get("returncode") or 1))


if __name__ == "__main__":
    main()
