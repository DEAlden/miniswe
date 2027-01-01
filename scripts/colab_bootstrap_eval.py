#!/usr/bin/env python3
"""Run Stage 1 per-window `val_000` Bootstrap extraction for HF-hosted checkpoints on Colab.

Follows AGENTS.md §3 iron rules:
  - Single-shot GPU allocation (default L4 @ 2.73 CU/hr, never loops on NO_RUNTIMES).
  - Pulls `val_000` + checkpoints inside Google Cloud (0 local proxy GB) and uploads compact
    per-window `.npz` + `.json` files (~1 MB each) to `DEAlden/miniswe-dev/stage1/bootstrap_val000/`.
  - Guarantees single-runtime deletion + verification (`Active assignments: 0`, `0.00/hr`) in `finally`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from scripts.colab_public_api import (
    ColabPublicAPIClient,
    DEFAULT_QUOTA_PROJECT,
    _remote_reassemble_snippet,
    _sanitize_log_text,
    _upload_file_chunked,
    resolve_gpu_candidates,
)
from scripts.colab_queue import _delete_single_runtime_and_verify

REPO_ROOT = Path(__file__).resolve().parent.parent
_RUNTIME_DIRS = ("configs", "data", "eval", "model", "scripts", "tokenizer", "train")


def _create_working_tree_archive(repo_root: Path, archive_path: Path) -> Path:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tf:
        for rel_dir in _RUNTIME_DIRS:
            base = repo_root / rel_dir
            if not base.exists():
                continue
            for fp in sorted(base.rglob("*")):
                if not fp.is_file():
                    continue
                if "__pycache__" in fp.parts or fp.suffix in (".pyc", ".pyo"):
                    continue
                tf.add(fp, arcname=fp.relative_to(repo_root).as_posix())
    return archive_path


def run_colab_bootstrap_extract(
    *,
    experiments: list[str],
    gpu_candidates: list[str],
    quota_project: str = DEFAULT_QUOTA_PROJECT,
    colab_bin: str = "colab",
    hf_repo: str = "DEAlden/miniswe-dev",
    hf_out_prefix: str = "stage1/bootstrap_val000",
    batch_size: int = 4,
    seq_len: int = 4096,
    max_tokens: int = 0,
    timeout_sec: float = 5400.0,
) -> dict[str, Any]:
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is required.")

    client = ColabPublicAPIClient(quota_project=quota_project)
    existing = client.list_runtimes()
    if existing:
        names = [str(r.get("name")) for r in existing if isinstance(r, dict)]
        return {
            "ok": False,
            "error_reason": "EXISTING_ACTIVE_RUNTIME",
            "error": f"Active runtime(s) already present: {names}",
        }

    handle = None
    runtime = None
    report: dict[str, Any] = {
        "ok": False,
        "experiments": experiments,
        "gpu_requested": gpu_candidates,
        "gpu_assigned": None,
        "runtime_name": None,
        "hardware": None,
        "hf_repo": hf_repo,
        "hf_out_prefix": hf_out_prefix,
        "error": None,
        "reclaim": None,
    }

    try:
        with tempfile.TemporaryDirectory(prefix="miniswe_colab_boot_") as tmp:
            archive_path = _create_working_tree_archive(REPO_ROOT, Path(tmp) / "miniswe_code.tar.gz")
            archive_size = archive_path.stat().st_size

            handle, meta = client.create_runtime_with_fallback(
                gpu_candidates,
                prefix="mswe-boot",
                high_mem=False,
            )
            report["assign_elapsed_sec"] = meta.get("assign_elapsed_sec")
            report["runtime_name"] = meta.get("runtime_name")
            report["gpu_assigned"] = meta.get("gpu_assigned")
            if handle is None:
                report["error"] = meta.get("error")
                report["error_reason"] = meta.get("error_reason")
                return report

            client._sleep(1.0)
            usage = client.get_usage()
            report["cu_per_hr"] = usage.get("usage_rate_per_hr")
            report["initial_balance_cu"] = usage.get("balance_cu")
            print(
                f"[colab-boot] Assigned {handle.name} ({report['gpu_assigned']}) in "
                f"{meta.get('assign_elapsed_sec')}s rate={report['cu_per_hr']} CU/hr "
                f"balance={report['initial_balance_cu']}",
                flush=True,
            )

            contents = client._contents_factory(handle)
            print(f"[colab-boot] Uploading code archive ({archive_size:,} bytes)...", flush=True)
            uploaded_parts = _upload_file_chunked(contents, archive_path, "/content/miniswe_code.tar.gz")
            reassemble_code = _remote_reassemble_snippet("/content/miniswe_code.tar.gz", uploaded_parts)

        runtime = client._runtime_factory(handle)
        report["hardware"] = client._probe_hardware(runtime)
        print(f"[colab-boot] Hardware: {json.dumps(report['hardware'])}", flush=True)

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
            "pip_proc = subprocess.run(\n"
            "    [sys.executable, '-m', 'pip', 'install', '-q', "
            "'tokenizers>=0.21,<1.0', 'zstandard', 'pyyaml', 'huggingface-hub>=2.0', 'hf-xet'],\n"
            "    capture_output=True, text=True,\n"
            ")\n"
            "if pip_proc.returncode != 0:\n"
            "    tail = (pip_proc.stdout + '\\n' + pip_proc.stderr)[-1500:]\n"
            "    print('SETUP_JSON:' + json.dumps({'ok': False, 'log_tail': tail}), flush=True)\n"
            "else:\n"
            "    print('SETUP_JSON:' + json.dumps({'ok': True}), flush=True)\n"
        )
        setup_outputs = runtime.execute_code(setup_script, timeout=300.0)
        setup_info = client._extract_marked_json(setup_outputs, "SETUP_JSON:")
        if not setup_info or not setup_info.get("ok"):
            raise RuntimeError(f"Remote setup failed: {setup_info}")

        exp_list_repr = repr(experiments)
        run_script = (
            "import json, os, subprocess, sys\n"
            "from pathlib import Path\n"
            "from huggingface_hub import hf_hub_download\n"
            f"os.environ['HF_TOKEN'] = {hf_token!r}\n"
            "os.environ['PYTHONPATH'] = '/content/miniswe'\n"
            "os.environ['PYTHONUNBUFFERED'] = '1'\n"
            "os.chdir('/content/miniswe')\n"
            f"hf_repo = {hf_repo!r}\n"
            "tok_dir = Path('data_shards/tokenizer_32k')\n"
            "sh_dir = Path('data_shards/ablation_3b')\n"
            "tok_dir.mkdir(parents=True, exist_ok=True)\n"
            "sh_dir.mkdir(parents=True, exist_ok=True)\n"
            "for remote, local in [\n"
            "    ('stage0/tokenizer_32k/tokenizer.json', tok_dir / 'tokenizer.json'),\n"
            "    ('stage0/ablation_3b_shards/val_000.bin.zst', sh_dir / 'val_000.bin.zst'),\n"
            "    ('stage0/ablation_3b_shards/val_000.role.bin.zst', sh_dir / 'val_000.role.bin.zst'),\n"
            "]:\n"
            "    if not local.exists():\n"
            "        dl = hf_hub_download(repo_id=hf_repo, repo_type='model', filename=remote, token=os.environ['HF_TOKEN'])\n"
            "        local.write_bytes(Path(dl).read_bytes())\n"
            "        print(f'[colab-boot] Pulled {remote} ({local.stat().st_size:,} bytes)', flush=True)\n"
            "cmd = [\n"
            "    sys.executable, '-m', 'eval.bootstrap_stage1', 'extract',\n"
            f"    '--experiments', *{exp_list_repr},\n"
            "    '--config', 'configs/ablation_100m.yaml',\n"
            "    '--shards-dir', 'data_shards/ablation_3b',\n"
            "    '--tokenizer', 'data_shards/tokenizer_32k/tokenizer.json',\n"
            "    '--prefix', 'val',\n"
            f"    '--seq-len', {str(seq_len)!r},\n"
            f"    '--batch-size', {str(batch_size)!r},\n"
            f"    '--max-tokens', {str(max_tokens)!r},\n"
            "    '--out-dir', 'runs/bootstrap_val000',\n"
            f"    '--hf-repo', {hf_repo!r},\n"
            "    '--hf-pull-checkpoints',\n"
            "    '--delete-downloaded-ckpt',\n"
            "    '--upload-hf',\n"
            f"    '--hf-out-prefix', {hf_out_prefix!r},\n"
            "]\n"
            "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
            "assert proc.stdout is not None\n"
            "for line in proc.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = proc.wait()\n"
            "print('BOOT_DONE_JSON:' + json.dumps({'returncode': rc}), flush=True)\n"
        )

        ws_client = runtime.kernel_client._manager.client
        msg_id = ws_client.execute(run_script, allow_stdin=False)
        deadline = time.monotonic() + float(timeout_sec)
        rc: int | None = None
        line_buf = ""

        while time.monotonic() < deadline:
            try:
                msg = ws_client.get_iopub_msg(timeout=10.0)
            except Exception as exc:
                if type(exc).__name__ in ("Empty", "TimeoutError"):
                    continue
                raise
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            mtype = msg.get("header", {}).get("msg_type")
            content = msg.get("content", {})
            if mtype == "stream":
                text = content.get("text", "")
                line_buf += text
                while "\n" in line_buf:
                    line, line_buf = line_buf.split("\n", 1)
                    clean = _sanitize_log_text(line, [handle.token, hf_token]).rstrip("\r")
                    if clean:
                        print(f"[kernel] {clean}", flush=True)
                        if clean.startswith("BOOT_DONE_JSON:"):
                            rc = json.loads(clean.split("BOOT_DONE_JSON:", 1)[1]).get("returncode")
            elif mtype == "error":
                tb = "\n".join(content.get("traceback", []))
                clean_tb = _sanitize_log_text(tb, [handle.token, hf_token])
                print(f"[kernel-error]\n{clean_tb}", flush=True)
                report["error"] = f"{content.get('ename')}: {content.get('evalue')}"
                break
            elif mtype == "status" and content.get("execution_state") == "idle":
                if line_buf.strip():
                    clean = _sanitize_log_text(line_buf, [handle.token, hf_token]).strip()
                    print(f"[kernel] {clean}", flush=True)
                    if clean.startswith("BOOT_DONE_JSON:"):
                        rc = json.loads(clean.split("BOOT_DONE_JSON:", 1)[1]).get("returncode")
                break

        report["returncode"] = rc
        report["ok"] = (rc == 0)
        if rc != 0 and report["error"] is None:
            report["error"] = f"Remote bootstrap extract exited with rc={rc}"
    except Exception as exc:
        report["error"] = _sanitize_log_text(f"{type(exc).__name__}: {exc}", [hf_token])
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception:
                pass
        if handle is not None:
            print(f"[colab-boot] Reclaiming {handle.name}...", flush=True)
            report["reclaim"] = _delete_single_runtime_and_verify(client, handle.name)

    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run Stage 1 val_000 bootstrap extraction for HF checkpoints on Colab")
    p.add_argument("--experiments", nargs="+", required=True)
    p.add_argument("--gpu", type=str, default="L4")
    p.add_argument("--fallback-gpus", nargs="*", default=[])
    p.add_argument("--no-fallback", action="store_true")
    p.add_argument("--quota-project", type=str, default=DEFAULT_QUOTA_PROJECT)
    p.add_argument("--colab-bin", type=str, default="colab")
    p.add_argument("--hf-repo", type=str, default="DEAlden/miniswe-dev")
    p.add_argument("--hf-out-prefix", type=str, default="stage1/bootstrap_val000")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--timeout-sec", type=float, default=5400.0)
    args = p.parse_args()

    gpus = resolve_gpu_candidates(args.gpu, args.fallback_gpus, no_fallback=args.no_fallback)
    report = run_colab_bootstrap_extract(
        experiments=[e.strip().upper() for e in args.experiments],
        gpu_candidates=gpus,
        quota_project=args.quota_project,
        colab_bin=args.colab_bin,
        hf_repo=args.hf_repo,
        hf_out_prefix=args.hf_out_prefix,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_tokens=args.max_tokens,
        timeout_sec=args.timeout_sec,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    sys.exit(0 if report.get("ok") else 1)


if __name__ == "__main__":
    main()
