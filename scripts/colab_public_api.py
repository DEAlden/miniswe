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
import shutil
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
DEFAULT_DETACHED_GPU_ORDER = ("A100", "L4")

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


def resolve_gpu_candidates(
    gpu: str,
    fallback_gpus: list[str] | tuple[str, ...] | None = None,
    *,
    no_fallback: bool = False,
) -> list[str]:
    """Resolve an ordered, deduplicated list of GPU candidates for single-shot allocation."""
    raw = gpu.strip()
    if raw.lower() == "auto":
        base = list(DEFAULT_DETACHED_GPU_ORDER)
    elif "," in raw:
        base = [g.strip().upper() for g in raw.split(",") if g.strip()]
    else:
        base = [raw.upper()] if raw else []

    if not no_fallback and fallback_gpus:
        base.extend(g.strip().upper() for g in fallback_gpus if g and g.strip())

    out: list[str] = []
    seen: set[str] = set()
    for g in base:
        if g not in seen:
            seen.add(g)
            out.append(g)
    if not out:
        raise ValueError("At least one GPU candidate must be specified.")
    return out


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


def _resolve_colab_bin(colab_bin: str = "colab") -> str:
    """Resolve the `colab` executable, falling back to `~/.local/bin/colab`."""
    found = shutil.which(colab_bin)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / colab_bin
    if candidate.is_file():
        return str(candidate)
    return colab_bin


def _sanitize_log_text(text: str, extra_secrets: list[str] | None = None) -> str:
    """Redact HF_TOKEN and any provided secret values from log text before displaying or saving."""
    if not text:
        return ""
    secrets: list[str] = []
    for env_key in ("HF_TOKEN", "HF_TOKEN_DEALDEN"):
        val = os.environ.get(env_key)
        if val:
            secrets.append(val)
    if extra_secrets:
        secrets.extend(s for s in extra_secrets if s)
    out = text
    for sec in secrets:
        if len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    return out


def _download_remote_file(contents: Any, remote_path: str, local_path: Path) -> bool:
    """Download a file from Colab Contents API, retrying without `/content/` prefix on 404."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [remote_path]
    if remote_path.startswith("/content/"):
        candidates.append(remote_path.removeprefix("/content/"))
    for idx, rp in enumerate(candidates):
        try:
            contents.download(rp, str(local_path))
            return True
        except FileNotFoundError:
            if idx + 1 < len(candidates):
                continue
            return False
        except Exception as exc:
            print(f"[colab-public] Note: could not download {rp}: {exc}", flush=True)
            return False
    return False


DEFAULT_UPLOAD_CHUNK_BYTES = 120_000


def _upload_file_chunked(
    contents: Any,
    local_path: Path,
    remote_path: str,
    *,
    max_raw_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
) -> list[str]:
    """Upload a file via Colab Contents API, splitting into chunks when larger than max_raw_bytes."""
    data = local_path.read_bytes()
    if len(data) <= max_raw_bytes:
        contents.upload(str(local_path), remote_path)
        return [remote_path]

    uploaded_parts: list[str] = []
    with tempfile.TemporaryDirectory(prefix="miniswe_upload_chunks_") as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, offset in enumerate(range(0, len(data), max_raw_bytes)):
            part_local = tmp_root / f"part{idx:04d}"
            part_local.write_bytes(data[offset : offset + max_raw_bytes])
            part_remote = f"{remote_path}.part{idx:04d}"
            contents.upload(str(part_local), part_remote)
            uploaded_parts.append(part_remote)
    return uploaded_parts


def _remote_reassemble_snippet(remote_path: str, uploaded_parts: list[str]) -> str:
    """Return Python code (assuming `os` is imported) to reassemble chunked uploads and remove parts."""
    if uploaded_parts == [remote_path]:
        return ""
    return (
        f"_reasm_parts = {uploaded_parts!r}\n"
        f"_reasm_dst = {remote_path!r}\n"
        "with open(_reasm_dst, 'wb') as _out_f:\n"
        "    for _p in _reasm_parts:\n"
        "        _src = None\n"
        "        for _cand in (_p, _p.removeprefix('/content'), _p.removeprefix('/content/')):\n"
        "            if _cand and os.path.exists(_cand):\n"
        "                _src = _cand\n"
        "                break\n"
        "        if _src is None:\n"
        "            raise FileNotFoundError(f'Missing uploaded archive chunk: {_p}')\n"
        "        with open(_src, 'rb') as _in_f:\n"
        "            _out_f.write(_in_f.read())\n"
        "        os.remove(_src)\n"
    )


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
    resolved = _resolve_colab_bin(colab_bin)
    proc = subprocess.run(
        [resolved, "--auth", "oauth2", "usage"],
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

    def create_runtime_with_fallback(
        self,
        gpu_candidates: list[str],
        *,
        prefix: str,
        high_mem: bool = False,
    ) -> tuple[RuntimeHandle | None, dict[str, Any]]:
        """Try each GPU candidate strictly once in order; abort immediately on TOO_MANY_ACTIVE_RUNTIMES."""
        attempts: list[dict[str, Any]] = []
        last_meta: dict[str, Any] = {
            "assigned": False,
            "gpu_assigned": None,
            "error": "No GPU candidates provided",
            "error_reason": None,
            "allocation_attempts": attempts,
        }
        for gpu in gpu_candidates:
            print(
                f"[colab-public] Requesting single-shot {gpu} runtime on {self.quota_project}...",
                flush=True,
            )
            handle, meta = self.create_runtime_once(
                gpu,
                runtime_id=make_runtime_id(f"{prefix}-{gpu.lower()}"),
                high_mem=high_mem,
            )
            attempts.append(
                {
                    "gpu": gpu,
                    "assigned": bool(handle is not None),
                    "assign_elapsed_sec": meta.get("assign_elapsed_sec"),
                    "runtime_name": meta.get("runtime_name"),
                    "error_reason": meta.get("error_reason"),
                    "error": meta.get("error"),
                }
            )
            last_meta = dict(meta)
            last_meta["allocation_attempts"] = attempts
            if handle is not None:
                last_meta["gpu_assigned"] = gpu
                return handle, last_meta
            print(
                f"[colab-public] {gpu} allocation did not succeed: "
                f"reason={meta.get('error_reason')} elapsed={meta.get('assign_elapsed_sec')}s",
                flush=True,
            )
            if meta.get("error_reason") == "TOO_MANY_ACTIVE_RUNTIMES":
                break
        last_meta["gpu_assigned"] = None
        return None, last_meta

    def get_runtime_handle(self, runtime_name: str | None = None) -> RuntimeHandle | None:
        """Reconnect to an active runtime via GET /v1beta/runtimes without storing proxy tokens on disk."""
        runtimes = self.list_runtimes()
        chosen: dict[str, Any] | None = None
        if runtime_name:
            target_short = runtime_name.removeprefix("runtimes/")
            for rt in runtimes:
                name = str(rt.get("name") or "")
                if name == runtime_name or name.removeprefix("runtimes/") == target_short:
                    chosen = rt
                    break
        elif len(runtimes) == 1:
            chosen = runtimes[0]

        if not chosen:
            return None
        conn = chosen.get("connectionInfo") or {}
        url = conn.get("url")
        token = conn.get("token")
        rt_name = str(chosen.get("name") or runtime_name or "")
        if not url or not token or not rt_name:
            return None
        spec = chosen.get("runtimeSpec") or {}
        return RuntimeHandle(
            name=rt_name,
            url=url,
            token=token,
            endpoint=conn.get("endpoint") or rt_name.removeprefix("runtimes/"),
            expire_time=conn.get("expireTime"),
            version=chosen.get("version"),
            accelerator=spec.get("accelerator", "NONE"),
            shape=spec.get("shape", "SHAPE_STANDARD"),
        )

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
        fallback_gpus: list[str] | None = None,
        no_fallback: bool = False,
        high_mem: bool = False,
        exec_timeout_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Provision one Public API GPU runtime, run `train/01_pretrain.py` with live streaming, pull logs, and stop."""
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise RuntimeError("HF_TOKEN environment variable is required to pass to Colab for HF shard/ckpt sync.")

        gpu_candidates = resolve_gpu_candidates(gpu, fallback_gpus, no_fallback=no_fallback)
        local_output_dir.mkdir(parents=True, exist_ok=True)
        remote_run_dir = _resolve_remote_run_dir(run_name, pretrain_args)

        sess_rep: dict[str, Any] = {
            "run_name": run_name,
            "gpu": gpu,
            "gpu_candidates": gpu_candidates,
            "gpu_assigned": None,
            "high_mem": high_mem,
            "api": "colaboratory.googleapis.com/v1beta",
            "quota_project": self.quota_project,
            "assigned": False,
            "assign_elapsed_sec": None,
            "allocation_attempts": [],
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
            handle, meta = self.create_runtime_with_fallback(
                gpu_candidates,
                prefix=f"mswe-{run_name[:12]}",
                high_mem=high_mem,
            )
            sess_rep["assign_elapsed_sec"] = meta.get("assign_elapsed_sec")
            sess_rep["runtime_name"] = meta.get("runtime_name")
            sess_rep["gpu_assigned"] = meta.get("gpu_assigned")
            sess_rep["allocation_attempts"] = meta.get("allocation_attempts", [])
            sess_rep["error"] = meta.get("error")
            sess_rep["error_reason"] = meta.get("error_reason")
            if handle is None:
                return sess_rep

            active_ref["name"] = handle.name
            sess_rep["assigned"] = True
            self._sleep(1.0)
            live_usage = self.get_usage()
            sess_rep["cu_per_hr"] = live_usage.get("usage_rate_per_hr")
            print(
                f"[colab-public] Assigned {handle.name} ({sess_rep['gpu_assigned']}) in {meta['assign_elapsed_sec']}s "
                f"(live rate: {sess_rep['cu_per_hr']} CU/hr)",
                flush=True,
            )

            contents = self._contents_factory(handle)
            print(f"[colab-public] Uploading code archive ({archive_path.stat().st_size:,} bytes)...", flush=True)
            uploaded_parts = _upload_file_chunked(contents, archive_path, "/content/miniswe_code.tar.gz")
            if len(uploaded_parts) > 1:
                print(f"[colab-public] Uploaded code archive in {len(uploaded_parts)} chunks.", flush=True)
            reassemble_code = _remote_reassemble_snippet("/content/miniswe_code.tar.gz", uploaded_parts)

            runtime = self._runtime_factory(handle)
            sess_rep["hardware"] = self._probe_hardware(runtime)
            print(f"[colab-public] Hardware: {json.dumps(sess_rep['hardware'])}", flush=True)

            # Inject HF_TOKEN directly into remote kernel memory (never printed, never saved to disk or history).
            remote_script = (
                "import os, subprocess, sys, tarfile\n"
                f"os.environ['HF_TOKEN'] = {hf_token!r}\n"
                "os.makedirs('/content/miniswe', exist_ok=True)\n"
                f"{reassemble_code}"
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
                if _download_remote_file(contents, remote_file, local_file):
                    sess_rep["downloaded_files"].append(fname)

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

    @staticmethod
    def _load_job_file(job_file: Path | None) -> dict[str, Any]:
        if job_file and job_file.exists():
            return json.loads(job_file.read_text(encoding="utf-8"))
        return {}

    @staticmethod
    def _write_json_safe(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @staticmethod
    def _extract_marked_json(outputs: list[dict[str, Any]], marker: str) -> dict[str, Any] | None:
        chunks: list[str] = []
        for out in outputs:
            if out.get("output_type") == "stream":
                chunks.append(out.get("text", ""))
        text = "".join(chunks)
        for line in reversed(text.splitlines()):
            if line.startswith(marker):
                return json.loads(line.split(marker, 1)[1])
        return None

    def start_pretrain(
        self,
        *,
        archive_path: Path,
        gpu_candidates: list[str],
        run_name: str,
        pretrain_args: list[str],
        local_output_dir: Path,
        high_mem: bool = False,
        job_file: Path | None = None,
    ) -> dict[str, Any]:
        """Provision a GPU runtime (single-shot per candidate), launch detached training, and detach cleanly."""
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise RuntimeError("HF_TOKEN environment variable is required to pass to Colab for HF shard/ckpt sync.")

        local_output_dir.mkdir(parents=True, exist_ok=True)
        job_path = job_file or (local_output_dir / "colab_job.json")
        remote_run_dir = _resolve_remote_run_dir(run_name, pretrain_args)
        remote_log_path = f"{remote_run_dir}/colab_train.log"
        remote_launcher_log = f"{remote_run_dir}/colab_launcher.log"
        remote_pid_path = f"{remote_run_dir}/colab_train.pid"
        remote_rc_path = f"{remote_run_dir}/colab_train.rc"
        remote_done_path = f"{remote_run_dir}/colab_train.done"
        remote_runner_path = f"{remote_run_dir}/_detached_runner.py"

        job_record: dict[str, Any] = {
            "run_name": run_name,
            "api": "colaboratory.googleapis.com/v1beta",
            "quota_project": self.quota_project,
            "gpu_requested": gpu_candidates,
            "gpu_assigned": None,
            "high_mem": high_mem,
            "assigned": False,
            "started": False,
            "assign_elapsed_sec": None,
            "allocation_attempts": [],
            "runtime_name": None,
            "remote_run_dir": remote_run_dir,
            "remote_log_path": remote_log_path,
            "remote_pid_path": remote_pid_path,
            "remote_rc_path": remote_rc_path,
            "remote_done_path": remote_done_path,
            "pid": None,
            "cu_per_hr": None,
            "hardware": None,
            "started_at_utc": None,
            "local_output_dir": str(local_output_dir),
            "pretrain_args": list(pretrain_args),
            "stopped": False,
            "error": None,
            "error_reason": None,
            "post_stop_usage": None,
        }

        handle: RuntimeHandle | None = None
        runtime: Any = None
        try:
            handle, meta = self.create_runtime_with_fallback(
                gpu_candidates,
                prefix=f"mswe-{run_name[:10]}",
                high_mem=high_mem,
            )
            job_record["assign_elapsed_sec"] = meta.get("assign_elapsed_sec")
            job_record["runtime_name"] = meta.get("runtime_name")
            job_record["gpu_assigned"] = meta.get("gpu_assigned")
            job_record["allocation_attempts"] = meta.get("allocation_attempts", [])
            job_record["error"] = meta.get("error")
            job_record["error_reason"] = meta.get("error_reason")
            if handle is None:
                return job_record

            job_record["assigned"] = True
            self._sleep(1.0)
            live_usage = self.get_usage()
            job_record["cu_per_hr"] = live_usage.get("usage_rate_per_hr")
            print(
                f"[colab-public] Assigned {handle.name} ({job_record['gpu_assigned']}) in "
                f"{meta.get('assign_elapsed_sec')}s (live rate: {job_record['cu_per_hr']} CU/hr)",
                flush=True,
            )

            contents = self._contents_factory(handle)
            print(f"[colab-public] Uploading code archive ({archive_path.stat().st_size:,} bytes)...", flush=True)
            uploaded_parts = _upload_file_chunked(contents, archive_path, "/content/miniswe_code.tar.gz")
            if len(uploaded_parts) > 1:
                print(f"[colab-public] Uploaded code archive in {len(uploaded_parts)} chunks.", flush=True)
            reassemble_code = _remote_reassemble_snippet("/content/miniswe_code.tar.gz", uploaded_parts)

            runtime = self._runtime_factory(handle)
            job_record["hardware"] = self._probe_hardware(runtime)
            print(f"[colab-public] Hardware: {json.dumps(job_record['hardware'])}", flush=True)

            # _detached_runner.py contains NO secrets; HF_TOKEN is passed solely via subprocess env in memory.
            runner_code = (
                "import datetime, json, os, signal, subprocess, sys\n"
                f"RUN_DIR = {remote_run_dir!r}\n"
                f"LOG_PATH = {remote_log_path!r}\n"
                f"RC_PATH = {remote_rc_path!r}\n"
                f"DONE_PATH = {remote_done_path!r}\n"
                f"CMD = [sys.executable, '-u', '-m', 'train.01_pretrain', *{pretrain_args!r}]\n"
                "os.makedirs(RUN_DIR, exist_ok=True)\n"
                "child = None\n"
                "def _forward_sig(signum, _frame):\n"
                "    if child is not None and child.poll() is None:\n"
                "        try:\n"
                "            child.terminate()\n"
                "        except Exception:\n"
                "            pass\n"
                "signal.signal(signal.SIGTERM, _forward_sig)\n"
                "signal.signal(signal.SIGINT, _forward_sig)\n"
                "rc = 1\n"
                "try:\n"
                "    with open(LOG_PATH, 'a', encoding='utf-8', buffering=1) as lf:\n"
                "        lf.write(f'[detached-runner] Starting: {\" \".join(CMD)}\\n')\n"
                "        lf.flush()\n"
                "        child = subprocess.Popen(\n"
                "            CMD,\n"
                "            cwd='/content/miniswe',\n"
                "            stdin=subprocess.DEVNULL,\n"
                "            stdout=lf,\n"
                "            stderr=subprocess.STDOUT,\n"
                "            env=os.environ.copy(),\n"
                "        )\n"
                "        rc = int(child.wait())\n"
                "        lf.write(f'[detached-runner] Exited with rc={rc}\\n')\n"
                "        lf.flush()\n"
                "finally:\n"
                "    with open(RC_PATH, 'w', encoding='utf-8') as rf:\n"
                "        rf.write(f'{rc}\\n')\n"
                "    done_obj = {\n"
                "        'returncode': rc,\n"
                "        'finished_at_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),\n"
                "    }\n"
                "    with open(DONE_PATH, 'w', encoding='utf-8') as df:\n"
                "        json.dump(done_obj, df, indent=2)\n"
                "        df.write('\\n')\n"
                "sys.exit(rc)\n"
            )

            launch_script = (
                "import json, os, subprocess, sys, tarfile, time\n"
                "os.makedirs('/content/miniswe', exist_ok=True)\n"
                f"{reassemble_code}"
                "archive = '/content/miniswe_code.tar.gz'\n"
                "if not os.path.exists(archive) and os.path.exists('/miniswe_code.tar.gz'):\n"
                "    archive = '/miniswe_code.tar.gz'\n"
                "with tarfile.open(archive, 'r:gz') as tf:\n"
                "    tf.extractall('/content/miniswe')\n"
                "os.chdir('/content/miniswe')\n"
                f"run_dir = {remote_run_dir!r}\n"
                "os.makedirs(run_dir, exist_ok=True)\n"
                "pip_proc = subprocess.run(\n"
                "    [sys.executable, '-m', 'pip', 'install', '-q', 'tokenizers>=0.21,<1.0', 'zstandard', 'pyyaml', 'huggingface-hub>=2.0', 'hf-xet', 'tqdm'],\n"
                "    capture_output=True, text=True,\n"
                ")\n"
                "if pip_proc.returncode != 0:\n"
                "    tail = (pip_proc.stdout + '\\n' + pip_proc.stderr)[-1500:]\n"
                "    print('LAUNCH_JSON:' + json.dumps({'started': False, 'error': 'pip install failed', 'returncode': pip_proc.returncode, 'log_tail': tail}), flush=True)\n"
                "    sys.exit(0)\n"
                f"for p in ({remote_rc_path!r}, {remote_done_path!r}):\n"
                "    if os.path.exists(p):\n"
                "        os.remove(p)\n"
                f"runner_path = {remote_runner_path!r}\n"
                f"with open(runner_path, 'w', encoding='utf-8') as rf:\n"
                f"    rf.write({runner_code!r})\n"
                "env = os.environ.copy()\n"
                f"env['HF_TOKEN'] = {hf_token!r}\n"
                "env['PYTHONPATH'] = '/content/miniswe'\n"
                "env['PYTHONUNBUFFERED'] = '1'\n"
                f"launcher_lf = open({remote_launcher_log!r}, 'ab')\n"
                "proc = subprocess.Popen(\n"
                "    [sys.executable, '-u', runner_path],\n"
                "    cwd='/content/miniswe',\n"
                "    env=env,\n"
                "    stdin=subprocess.DEVNULL,\n"
                "    stdout=launcher_lf,\n"
                "    stderr=subprocess.STDOUT,\n"
                "    start_new_session=True,\n"
                "    close_fds=True,\n"
                ")\n"
                "launcher_lf.close()\n"
                f"with open({remote_pid_path!r}, 'w', encoding='utf-8') as pf:\n"
                "    pf.write(f'{proc.pid}\\n')\n"
                "time.sleep(1.5)\n"
                "poll_rc = proc.poll()\n"
                "if poll_rc is not None and poll_rc != 0:\n"
                "    log_tail = ''\n"
                f"    for lp in ({remote_log_path!r}, {remote_launcher_log!r}):\n"
                "        if os.path.exists(lp):\n"
                "            with open(lp, 'r', encoding='utf-8', errors='replace') as lf:\n"
                "                log_tail += lf.read()[-1500:]\n"
                "    print('LAUNCH_JSON:' + json.dumps({'started': False, 'pid': proc.pid, 'returncode': poll_rc, 'log_tail': log_tail[-1500:]}), flush=True)\n"
                "else:\n"
                "    print('LAUNCH_JSON:' + json.dumps({'started': True, 'pid': proc.pid, 'returncode': poll_rc}), flush=True)\n"
            )

            outputs = runtime.execute_code(launch_script, timeout=300.0)
            launch_info = self._extract_marked_json(outputs, "LAUNCH_JSON:")
            if not launch_info or not launch_info.get("started"):
                sanitized_tail = _sanitize_log_text(
                    str((launch_info or {}).get("log_tail") or ""),
                    [handle.token],
                )
                err_msg = (launch_info or {}).get("error") or "Detached launcher failed to start"
                if sanitized_tail:
                    err_msg = f"{err_msg}: {sanitized_tail}"
                raise RuntimeError(err_msg)

            job_record["started"] = True
            job_record["pid"] = int(launch_info["pid"])
            job_record["started_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            job_record["error"] = None
            job_record["error_reason"] = None
            self._write_json_safe(job_path, job_record)
            print(
                f"[colab-public] Detached training started: runtime={handle.name} "
                f"gpu={job_record['gpu_assigned']} pid={job_record['pid']} job_file={job_path}",
                flush=True,
            )
            return job_record
        except BaseException as exc:
            job_record["error"] = _sanitize_log_text(
                f"{type(exc).__name__}: {exc}",
                [handle.token] if handle else None,
            )
            if handle is not None:
                print("[colab-public] Launch failed; tearing down runtime to avoid CU leak...", flush=True)
                if runtime is not None:
                    try:
                        runtime.stop()
                    except Exception:
                        pass
                    runtime = None
                job_record["post_stop_usage"] = self.stop_all_and_verify_zero(handle.name)
                job_record["stopped"] = bool(job_record["post_stop_usage"].get("zero_verified"))
            job_record["started"] = False
            self._write_json_safe(job_path, job_record)
            return job_record
        finally:
            if runtime is not None:
                try:
                    # shutdown_kernel=False keeps the remote VM and detached process alive.
                    runtime.stop()
                except Exception:
                    pass

    def get_detached_status(
        self,
        *,
        runtime_name: str | None = None,
        remote_run_dir: str | None = None,
        pid: int | None = None,
        job_file: Path | None = None,
        tail_lines: int = 40,
        download_logs: bool = False,
        local_output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Reconnect to an active runtime via GET /v1beta/runtimes and inspect detached job status."""
        job = self._load_job_file(job_file)
        rt_name = runtime_name or job.get("runtime_name")
        run_dir = remote_run_dir or job.get("remote_run_dir")
        job_pid = pid if pid is not None else job.get("pid")
        out_dir = local_output_dir or (Path(job["local_output_dir"]) if job.get("local_output_dir") else None)

        usage = self.get_usage()
        handle = self.get_runtime_handle(rt_name)
        if handle is None:
            res: dict[str, Any] = {
                "run_name": job.get("run_name"),
                "runtime_name": rt_name,
                "runtime_alive": False,
                "state": "gone",
                "usage": usage,
                "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if job_file and job:
                job["last_status"] = res
                self._write_json_safe(job_file, job)
            return res

        if not run_dir:
            run_dir = f"/content/miniswe/runs/{job.get('run_name') or 'run'}"
        remote_log_path = f"{run_dir}/colab_train.log"
        remote_pid_path = f"{run_dir}/colab_train.pid"
        remote_rc_path = f"{run_dir}/colab_train.rc"
        remote_done_path = f"{run_dir}/colab_train.done"
        remote_metrics_path = f"{run_dir}/metrics.jsonl"
        remote_summary_path = f"{run_dir}/run_summary.json"

        status_script = (
            "import json, os, subprocess\n"
            f"pid = {job_pid!r}\n"
            f"if pid is None and os.path.exists({remote_pid_path!r}):\n"
            "    try:\n"
            f"        pid = int(open({remote_pid_path!r}).read().strip())\n"
            "    except Exception:\n"
            "        pid = None\n"
            "alive = False\n"
            "if pid is not None:\n"
            "    try:\n"
            "        os.kill(int(pid), 0)\n"
            "        stat_path = f'/proc/{int(pid)}/stat'\n"
            "        if os.path.exists(stat_path):\n"
            "            st = open(stat_path).read().split(') ', 1)[1].split()[0]\n"
            "            alive = (st != 'Z')\n"
            "        else:\n"
            "            alive = True\n"
            "    except OSError:\n"
            "        alive = False\n"
            "done_info = None\n"
            f"if os.path.exists({remote_done_path!r}):\n"
            "    try:\n"
            f"        done_info = json.load(open({remote_done_path!r}, encoding='utf-8'))\n"
            "    except Exception:\n"
            "        done_info = None\n"
            "rc = done_info.get('returncode') if isinstance(done_info, dict) else None\n"
            f"if rc is None and os.path.exists({remote_rc_path!r}):\n"
            "    try:\n"
            f"        rc = int(open({remote_rc_path!r}).read().strip())\n"
            "    except Exception:\n"
            "        rc = None\n"
            "summary = None\n"
            f"if os.path.exists({remote_summary_path!r}):\n"
            "    try:\n"
            f"        summary = json.load(open({remote_summary_path!r}, encoding='utf-8'))\n"
            "    except Exception:\n"
            "        summary = None\n"
            "latest_metric = None\n"
            "metric_count = 0\n"
            f"if os.path.exists({remote_metrics_path!r}):\n"
            f"    with open({remote_metrics_path!r}, 'r', encoding='utf-8', errors='replace') as mf:\n"
            "        for line in mf:\n"
            "            s = line.strip()\n"
            "            if not s:\n"
            "                continue\n"
            "            metric_count += 1\n"
            "            try:\n"
            "                latest_metric = json.loads(s)\n"
            "            except Exception:\n"
            "                pass\n"
            "log_tail = ''\n"
            f"if os.path.exists({remote_log_path!r}):\n"
            f"    with open({remote_log_path!r}, 'r', encoding='utf-8', errors='replace') as lf:\n"
            "        lines = lf.read().splitlines()\n"
            f"        log_tail = '\\n'.join(lines[-{max(1, int(tail_lines))}:])\n"
            "gpu_tel = None\n"
            "try:\n"
            "    p = subprocess.run(\n"
            "        ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],\n"
            "        capture_output=True, text=True, timeout=10,\n"
            "    )\n"
            "    if p.returncode == 0 and p.stdout.strip():\n"
            "        parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(',')]\n"
            "        if len(parts) == 3:\n"
            "            gpu_tel = {'util_pct': float(parts[0]), 'mem_used_mib': float(parts[1]), 'mem_total_mib': float(parts[2])}\n"
            "except Exception:\n"
            "    gpu_tel = None\n"
            "out = {\n"
            "    'pid': pid,\n"
            "    'process_alive': alive,\n"
            "    'done_info': done_info,\n"
            "    'returncode': rc,\n"
            "    'summary': summary,\n"
            "    'latest_metric': latest_metric,\n"
            "    'metric_count': metric_count,\n"
            "    'log_tail': log_tail,\n"
            "    'gpu_telemetry': gpu_tel,\n"
            "}\n"
            "print('STATUS_JSON:' + json.dumps(out), flush=True)\n"
        )

        runtime: Any = None
        downloaded: list[str] = []
        try:
            runtime = self._runtime_factory(handle)
            outputs = runtime.execute_code(status_script, timeout=60.0)
            info = self._extract_marked_json(outputs, "STATUS_JSON:") or {}
            log_tail = _sanitize_log_text(str(info.get("log_tail") or ""), [handle.token])
            done_info = info.get("done_info")
            rc = info.get("returncode")
            summary = info.get("summary")
            alive = bool(info.get("process_alive"))

            if alive and not done_info:
                state = "running"
            elif (isinstance(summary, dict) and summary.get("completed")) or rc == 0:
                state = "completed"
            elif rc not in (None, 0):
                state = "failed"
            else:
                state = "stopped"

            if download_logs and out_dir is not None:
                contents = self._contents_factory(handle)
                for fname in ("metrics.jsonl", "colab_train.log", "run_summary.json"):
                    local_file = out_dir / fname
                    if _download_remote_file(contents, f"{run_dir}/{fname}", local_file):
                        downloaded.append(fname)
                        if fname == "colab_train.log":
                            sanitized = _sanitize_log_text(
                                local_file.read_text(encoding="utf-8", errors="replace"),
                                [handle.token],
                            )
                            local_file.write_text(sanitized, encoding="utf-8")

            res = {
                "run_name": job.get("run_name"),
                "runtime_name": handle.name,
                "runtime_alive": True,
                "gpu_assigned": job.get("gpu_assigned") or handle.accelerator,
                "pid": info.get("pid"),
                "process_alive": alive,
                "state": state,
                "returncode": rc,
                "done_info": done_info,
                "metric_count": info.get("metric_count", 0),
                "latest_metric": info.get("latest_metric"),
                "gpu_telemetry": info.get("gpu_telemetry"),
                "summary": summary,
                "log_tail": log_tail,
                "downloaded_files": downloaded,
                "usage": usage,
                "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if job_file and job:
                job["last_status"] = {k: v for k, v in res.items() if k != "log_tail"}
                self._write_json_safe(job_file, job)
            return res
        finally:
            if runtime is not None:
                try:
                    runtime.stop()
                except Exception:
                    pass

    def collect_and_stop(
        self,
        *,
        runtime_name: str | None = None,
        remote_run_dir: str | None = None,
        pid: int | None = None,
        local_output_dir: Path | None = None,
        job_file: Path | None = None,
        grace_sec: float = 120.0,
        force: bool = False,
    ) -> dict[str, Any]:
        """Gracefully stop (unless force=True), download artifacts, destroy runtime, and verify zero usage."""
        job = self._load_job_file(job_file)
        rt_name = runtime_name or job.get("runtime_name")
        run_dir = remote_run_dir or job.get("remote_run_dir") or f"/content/miniswe/runs/{job.get('run_name') or 'run'}"
        job_pid = pid if pid is not None else job.get("pid")
        out_dir = local_output_dir or Path(job.get("local_output_dir") or f"runs/{job.get('run_name') or 'run'}")
        out_dir.mkdir(parents=True, exist_ok=True)

        report: dict[str, Any] = {
            "run_name": job.get("run_name"),
            "runtime_name": rt_name,
            "remote_run_dir": run_dir,
            "gpu_assigned": job.get("gpu_assigned"),
            "stop_info": None,
            "downloaded_files": [],
            "summary": None,
            "post_stop_usage": None,
            "error": None,
            "collected_at_utc": None,
        }

        handle = self.get_runtime_handle(rt_name)
        runtime: Any = None
        try:
            if handle is not None:
                report["runtime_name"] = handle.name
                if not force:
                    remote_pid_path = f"{run_dir}/colab_train.pid"
                    remote_done_path = f"{run_dir}/colab_train.done"
                    remote_rc_path = f"{run_dir}/colab_train.rc"
                    stop_script = (
                        "import json, os, signal, time\n"
                        f"pid = {job_pid!r}\n"
                        f"if pid is None and os.path.exists({remote_pid_path!r}):\n"
                        "    try:\n"
                        f"        pid = int(open({remote_pid_path!r}).read().strip())\n"
                        "    except Exception:\n"
                        "        pid = None\n"
                        "def _is_alive(p):\n"
                        "    if p is None:\n"
                        "        return False\n"
                        "    try:\n"
                        "        os.kill(int(p), 0)\n"
                        "        sp = f'/proc/{int(p)}/stat'\n"
                        "        if os.path.exists(sp):\n"
                        "            st = open(sp).read().split(') ', 1)[1].split()[0]\n"
                        "            return st != 'Z'\n"
                        "        return True\n"
                        "    except OSError:\n"
                        "        return False\n"
                        "was_running = _is_alive(pid)\n"
                        "sent_sigterm = False\n"
                        "if was_running:\n"
                        "    try:\n"
                        "        os.kill(int(pid), signal.SIGTERM)\n"
                        "        sent_sigterm = True\n"
                        "    except OSError:\n"
                        "        pass\n"
                        f"    deadline = time.time() + {max(0.0, float(grace_sec))!r}\n"
                        "    while time.time() < deadline:\n"
                        f"        if os.path.exists({remote_done_path!r}) or not _is_alive(pid):\n"
                        "            break\n"
                        "        time.sleep(2.0)\n"
                        "exited_cleanly = not _is_alive(pid)\n"
                        "rc = None\n"
                        f"if os.path.exists({remote_done_path!r}):\n"
                        "    try:\n"
                        f"        rc = json.load(open({remote_done_path!r}, encoding='utf-8')).get('returncode')\n"
                        "    except Exception:\n"
                        "        rc = None\n"
                        f"elif os.path.exists({remote_rc_path!r}):\n"
                        "    try:\n"
                        f"        rc = int(open({remote_rc_path!r}).read().strip())\n"
                        "    except Exception:\n"
                        "        rc = None\n"
                        "print('STOP_JSON:' + json.dumps({'pid': pid, 'was_running': was_running, 'sent_sigterm': sent_sigterm, 'exited_cleanly': exited_cleanly, 'returncode': rc}), flush=True)\n"
                    )
                    runtime = self._runtime_factory(handle)
                    outputs = runtime.execute_code(stop_script, timeout=max(60.0, float(grace_sec) + 30.0))
                    report["stop_info"] = self._extract_marked_json(outputs, "STOP_JSON:")

                contents = self._contents_factory(handle)
                for fname in ("run_summary.json", "metrics.jsonl", "colab_train.log", "colab_train.done"):
                    local_file = out_dir / fname
                    if _download_remote_file(contents, f"{run_dir}/{fname}", local_file):
                        report["downloaded_files"].append(fname)
                        if fname == "colab_train.log":
                            sanitized = _sanitize_log_text(
                                local_file.read_text(encoding="utf-8", errors="replace"),
                                [handle.token],
                            )
                            local_file.write_text(sanitized, encoding="utf-8")

                summary_path = out_dir / "run_summary.json"
                if summary_path.exists():
                    report["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
        except BaseException as exc:
            report["error"] = _sanitize_log_text(
                f"{type(exc).__name__}: {exc}",
                [handle.token] if handle else None,
            )
            raise
        finally:
            if runtime is not None:
                try:
                    runtime.stop()
                except Exception:
                    pass
            print("[colab-public] Tearing down runtime and verifying zero active usage...", flush=True)
            report["post_stop_usage"] = self.stop_all_and_verify_zero(handle.name if handle else rt_name)
            report["collected_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(
                f"[colab-public] Teardown verified={report['post_stop_usage'].get('zero_verified')} "
                f"(active={report['post_stop_usage'].get('active_assignments')}, "
                f"rate={report['post_stop_usage'].get('usage_rate_per_hr')}/hr)",
                flush=True,
            )
            self._write_json_safe(out_dir / "colab_collect_report.json", report)
            if job_file and job:
                job["stopped"] = True
                job["collected_at_utc"] = report["collected_at_utc"]
                job["post_stop_usage"] = report["post_stop_usage"]
                self._write_json_safe(job_file, job)

        return report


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
    p_run.add_argument("--fallback-gpus", nargs="*", default=[])
    p_run.add_argument("--no-fallback", action="store_true")
    p_run.add_argument("--run-name", type=str, required=True)
    p_run.add_argument("--local-output-dir", type=str, required=True)
    p_run.add_argument("--high-mem", action="store_true")
    p_run.add_argument("--exec-timeout-sec", type=float, default=0.0)
    p_run.add_argument("--report-json", type=str, default="")
    p_run.add_argument("pretrain_args", nargs=argparse.REMAINDER)

    p_start = sub.add_parser("start-pretrain", help="Launch detached background training on Colab GPU (A100->L4 fallback).")
    p_start.add_argument("--archive", type=str, required=True)
    p_start.add_argument("--gpu", type=str, default="A100")
    p_start.add_argument("--fallback-gpus", nargs="*", default=["L4"])
    p_start.add_argument("--no-fallback", action="store_true")
    p_start.add_argument("--run-name", type=str, required=True)
    p_start.add_argument("--local-output-dir", type=str, required=True)
    p_start.add_argument("--high-mem", action="store_true")
    p_start.add_argument("--job-file", type=str, default="")
    p_start.add_argument("--report-json", type=str, default="")
    p_start.add_argument("pretrain_args", nargs=argparse.REMAINDER)

    p_status = sub.add_parser("status", help="Inspect a detached Colab training job without stopping it.")
    p_status.add_argument("--job-file", type=str, default="")
    p_status.add_argument("--run-name", type=str, default="")
    p_status.add_argument("--runtime-name", type=str, default="")
    p_status.add_argument("--remote-run-dir", type=str, default="")
    p_status.add_argument("--pid", type=int, default=None)
    p_status.add_argument("--tail-lines", type=int, default=40)
    p_status.add_argument("--download-logs", action="store_true")
    p_status.add_argument("--local-output-dir", type=str, default="")

    p_collect = sub.add_parser("collect-and-stop", help="Stop detached job gracefully, download logs, destroy runtime.")
    p_collect.add_argument("--job-file", type=str, default="")
    p_collect.add_argument("--run-name", type=str, default="")
    p_collect.add_argument("--runtime-name", type=str, default="")
    p_collect.add_argument("--remote-run-dir", type=str, default="")
    p_collect.add_argument("--pid", type=int, default=None)
    p_collect.add_argument("--local-output-dir", type=str, default="")
    p_collect.add_argument("--grace-sec", type=float, default=120.0)
    p_collect.add_argument("--force", action="store_true")
    p_collect.add_argument("--report-json", type=str, default="")
    return p


def _strip_remainder_dash(args_list: list[str]) -> list[str]:
    p_args = list(args_list)
    if p_args and p_args[0] == "--":
        p_args = p_args[1:]
    return p_args


def _resolve_job_file_arg(job_file: str, run_name: str, local_output_dir: str) -> Path | None:
    if job_file:
        return Path(job_file)
    if local_output_dir:
        return Path(local_output_dir) / "colab_job.json"
    if run_name:
        return Path("runs") / run_name / "colab_job.json"
    return None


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
        p_args = _strip_remainder_dash(args.pretrain_args)
        rep = client.run_pretrain(
            archive_path=Path(args.archive),
            gpu=args.gpu,
            run_name=args.run_name,
            pretrain_args=p_args,
            local_output_dir=Path(args.local_output_dir),
            fallback_gpus=list(args.fallback_gpus),
            no_fallback=args.no_fallback,
            high_mem=args.high_mem,
            exec_timeout_sec=args.exec_timeout_sec,
        )
        if args.report_json:
            Path(args.report_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if rep.get("returncode") not in (0, None) or not rep.get("assigned"):
            sys.exit(int(rep.get("returncode") or 1))
    elif args.command == "start-pretrain":
        p_args = _strip_remainder_dash(args.pretrain_args)
        gpu_candidates = resolve_gpu_candidates(args.gpu, list(args.fallback_gpus), no_fallback=args.no_fallback)
        job_path = Path(args.job_file) if args.job_file else (Path(args.local_output_dir) / "colab_job.json")
        rep = client.start_pretrain(
            archive_path=Path(args.archive),
            gpu_candidates=gpu_candidates,
            run_name=args.run_name,
            pretrain_args=p_args,
            local_output_dir=Path(args.local_output_dir),
            high_mem=args.high_mem,
            job_file=job_path,
        )
        if args.report_json:
            Path(args.report_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if not rep.get("started"):
            sys.exit(1)
    elif args.command == "status":
        job_path = _resolve_job_file_arg(args.job_file, args.run_name, args.local_output_dir)
        out_dir = Path(args.local_output_dir) if args.local_output_dir else (Path("runs") / args.run_name if args.run_name else None)
        rep = client.get_detached_status(
            runtime_name=args.runtime_name or None,
            remote_run_dir=args.remote_run_dir or None,
            pid=args.pid,
            job_file=job_path,
            tail_lines=args.tail_lines,
            download_logs=args.download_logs,
            local_output_dir=out_dir,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif args.command == "collect-and-stop":
        job_path = _resolve_job_file_arg(args.job_file, args.run_name, args.local_output_dir)
        out_dir = Path(args.local_output_dir) if args.local_output_dir else (Path("runs") / args.run_name if args.run_name else None)
        rep = client.collect_and_stop(
            runtime_name=args.runtime_name or None,
            remote_run_dir=args.remote_run_dir or None,
            pid=args.pid,
            local_output_dir=out_dir,
            job_file=job_path,
            grace_sec=args.grace_sec,
            force=args.force,
        )
        if args.report_json:
            Path(args.report_json).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if not (rep.get("post_stop_usage") or {}).get("zero_verified"):
            sys.exit(1)


if __name__ == "__main__":
    main()
