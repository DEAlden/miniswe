"""Unit tests for scripts.run_colab (retries=0 policy, usage parsing, guaranteed stop on failure)."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from scripts.run_colab import ColabRunner, parse_usage_output


def test_parse_usage_output() -> None:
    sample = (
        "Current balance: 4634.58 compute units\n"
        "Usage rate: 8.12/hr\n"
        "Active assignments: 1\n"
    )
    parsed = parse_usage_output(sample)
    assert parsed["balance_cu"] == pytest.approx(4634.58)
    assert parsed["usage_rate_per_hr"] == pytest.approx(8.12)
    assert parsed["active_assignments"] == 1


def test_colab_runner_rejects_high_retry_counts() -> None:
    with pytest.raises(ValueError, match="assign_retries"):
        ColabRunner(assign_retries=2)


def test_probe_gpu_sets_retries_zero_and_always_stops_on_503_and_success() -> None:
    calls: list[tuple[list[str], str]] = []

    def fake_run(cmd: list[str], *, env: dict[str, str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, env.get("COLAB_CLI_ASSIGN_RETRIES", "")))
        if "usage" in cmd:
            # Show live rate if we are currently inside an active mock session
            in_live = any("new" in c for c, _ in calls) and not any("stop" in c for c, _ in calls)
            if in_live:
                out = "Current balance: 4634.50 compute units\nUsage rate: 7.50/hr\nActive assignments: 1\n"
            else:
                out = "Current balance: 4634.50 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if "new" in cmd:
            if "H100" in cmd:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="HTTP 503 Service Unavailable")
            return subprocess.CompletedProcess(cmd, 0, stdout="Session READY.\n", stderr="")
        if "exec" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout='PROBE_JSON:{"gpu_name":"NVIDIA G4","vram_total_gb":96.0,"bf16_supported":true}\n',
                stderr="",
            )
        if "stop" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Stopped.\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    runner = ColabRunner(assign_retries=0, subprocess_runner=fake_run)
    rec_g4 = runner.probe_gpu("G4")
    assert rec_g4["assigned"] is True
    assert rec_g4["cu_per_hr"] == pytest.approx(7.50)
    assert rec_g4["hardware"]["gpu_name"] == "NVIDIA G4"
    assert rec_g4["post_stop_usage"]["zero_verified"] is True
    assert all(r == "0" for _, r in calls)
    assert any("stop" in c for c, _ in calls)

    # Also test 503 path: single shot (no retry loop!) + cleanup verification still runs.
    calls.clear()
    rec_h100 = runner.probe_gpu("H100")
    assert rec_h100["assigned"] is False
    assert "503" in (rec_h100["error"] or "")
    assert sum(1 for c, _ in calls if "new" in c) == 1
    assert rec_h100["post_stop_usage"]["zero_verified"] is True


def test_public_api_probe_l4_success_and_no_runtimes_single_shot() -> None:
    from scripts.colab_public_api import ColabPublicAPIClient, RuntimeHandle, build_runtime_spec, make_runtime_id

    assert build_runtime_spec("L4", high_mem=True) == {
        "variant": "VARIANT_GPU",
        "accelerator": "L4",
        "shape": "SHAPE_STANDARD",
    }
    assert build_runtime_spec("A100", high_mem=True)["shape"] == "SHAPE_HIGHMEM"
    rid = make_runtime_id("A0_mech100")
    assert rid[0].isalpha() and len(rid) <= 30 and "_" not in rid

    active_runtimes: dict[str, dict[str, Any]] = {}
    post_count = {"G4": 0, "L4": 0}
    delete_calls: list[str] = []

    def fake_http(method: str, url: str, *, headers: Any = None, params: Any = None, json_body: Any = None, timeout: float = 60.0):
        assert headers["X-Goog-User-Project"] == "test-proj"
        if method == "POST" and url.endswith("/v1beta/runtimes"):
            acc = json_body["runtimeSpec"]["accelerator"]
            post_count[acc] += 1
            return 200, {"name": f"operations/op-{acc.lower()}", "done": False}
        if method == "GET" and "/v1beta/operations/op-g4" in url:
            return 200, {
                "name": "operations/op-g4",
                "done": True,
                "error": {
                    "code": 9,
                    "message": "CreateAssignment: resource_exhausted",
                    "details": [{"reason": "NO_RUNTIMES", "domain": "colaboratory.googleapis.com"}],
                },
            }
        if method == "GET" and "/v1beta/operations/op-l4" in url:
            rt = {
                "name": "runtimes/probe-l4-abc",
                "version": "1",
                "connectionInfo": {
                    "url": "https://proxy.example.test",
                    "token": "SUPER_SECRET_PROXY_TOKEN",
                    "endpoint": "m-s-abc",
                    "expireTime": "2026-12-26T03:00:00Z",
                },
            }
            active_runtimes[rt["name"]] = rt
            return 200, {"name": "operations/op-l4", "done": True, "response": rt}
        if method == "GET" and url.endswith("/v1beta/runtimes"):
            return 200, {"runtimes": list(active_runtimes.values())}
        if method == "DELETE" and "/v1beta/runtimes/" in url:
            name = "runtimes/" + url.split("/v1beta/runtimes/", 1)[1]
            delete_calls.append(name)
            active_runtimes.pop(name, None)
            return 200, {"done": True}
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    def fake_usage() -> dict[str, Any]:
        if active_runtimes:
            return {"balance_cu": 4634.58, "usage_rate_per_hr": 2.73, "active_assignments": len(active_runtimes)}
        return {"balance_cu": 4634.58, "usage_rate_per_hr": 0.0, "active_assignments": 0}

    class FakeRuntime:
        def __init__(self, handle: RuntimeHandle) -> None:
            self.handle = handle
            self.stopped = False

        def execute_code(self, code: str, **kwargs: Any) -> list[dict[str, Any]]:
            return [{"output_type": "stream", "name": "stdout", "text": 'PROBE_JSON:{"gpu_name":"NVIDIA L4","vram_total_gb":22.03,"bf16_supported":true}\n'}]

        def stop(self) -> None:
            self.stopped = True

    client = ColabPublicAPIClient(
        quota_project="test-proj",
        http_request=fake_http,
        usage_fn=fake_usage,
        runtime_factory=FakeRuntime,
        sleep_fn=lambda _s: None,
    )

    rec_g4 = client.probe_gpu("G4")
    assert rec_g4["assigned"] is False
    assert rec_g4["error_reason"] == "NO_RUNTIMES"
    assert post_count["G4"] == 1  # Strictly single-shot!
    assert rec_g4["post_stop_usage"]["zero_verified"] is True

    rec_l4 = client.probe_gpu("L4")
    assert rec_l4["assigned"] is True
    assert rec_l4["cu_per_hr"] == pytest.approx(2.73)
    assert rec_l4["hardware"]["gpu_name"] == "NVIDIA L4"
    assert rec_l4["post_stop_usage"]["zero_verified"] is True
    assert "runtimes/probe-l4-abc" in delete_calls
    # Ensure runtime proxy token is NEVER leaked into returned metadata!
    assert "SUPER_SECRET_PROXY_TOKEN" not in str(rec_l4)


def test_public_api_run_pretrain_end_to_end_and_zero_leakage(tmp_path: Any, monkeypatch: Any) -> None:
    import json
    from scripts.colab_public_api import ColabPublicAPIClient, RuntimeHandle

    monkeypatch.setenv("HF_TOKEN", "hf_FAKE_SECRET_DO_NOT_LEAK")
    archive = tmp_path / "code.tar.gz"
    archive.write_bytes(b"fake-archive")
    out_dir = tmp_path / "out"

    active: dict[str, dict[str, Any]] = {}
    uploaded: list[tuple[str, str]] = []
    downloaded: list[tuple[str, str]] = []

    def fake_http(method: str, url: str, **kwargs: Any):
        if method == "POST" and url.endswith("/v1beta/runtimes"):
            rt = {
                "name": "runtimes/mswe-a0-123",
                "connectionInfo": {"url": "https://p.test", "token": "PROXY_SECRET_XYZ", "endpoint": "ep1"},
            }
            active[rt["name"]] = rt
            return 200, {"name": "operations/op1", "done": True, "response": rt}
        if method == "GET" and url.endswith("/v1beta/runtimes"):
            return 200, {"runtimes": list(active.values())}
        if method == "DELETE":
            active.clear()
            return 200, {"done": True}
        raise AssertionError(f"Unexpected: {method} {url}")

    class FakeContents:
        def upload(self, local_path: str, remote_path: str) -> None:
            uploaded.append((local_path, remote_path))

        def download(self, remote_path: str, local_path: str) -> None:
            downloaded.append((remote_path, local_path))
            if remote_path.endswith("run_summary.json"):
                with open(local_path, "w", encoding="utf-8") as f:
                    json.dump({"completed": True, "final_step": 100}, f)
            else:
                with open(local_path, "w", encoding="utf-8") as f:
                    f.write('{"step": 100}\n')

    class FakeRuntime:
        def __init__(self, _h: RuntimeHandle) -> None:
            self.calls = 0

        def execute_code(self, code: str, output_hook: Any = None, timeout: Any = None) -> list[dict[str, Any]]:
            self.calls += 1
            if self.calls == 1:
                return [{"output_type": "stream", "name": "stdout", "text": 'PROBE_JSON:{"gpu_name":"NVIDIA L4"}\n'}]
            assert "train.01_pretrain" in code
            return [{"output_type": "stream", "name": "stdout", "text": "[done]\n"}]

        def stop(self) -> None:
            pass

    client = ColabPublicAPIClient(
        quota_project="test-proj",
        http_request=fake_http,
        usage_fn=lambda: {
            "balance_cu": 4634.58,
            "usage_rate_per_hr": 2.73 if active else 0.0,
            "active_assignments": len(active),
        },
        runtime_factory=FakeRuntime,
        contents_factory=lambda _h: FakeContents(),
        sleep_fn=lambda _s: None,
    )

    rep = client.run_pretrain(
        archive_path=archive,
        gpu="L4",
        run_name="A0_mech100",
        pretrain_args=["--run-name", "A0_mech100", "--max-steps", "100"],
        local_output_dir=out_dir,
    )
    assert rep["assigned"] is True
    assert rep["returncode"] == 0
    assert rep["summary"]["completed"] is True
    assert rep["post_stop_usage"]["zero_verified"] is True
    assert uploaded == [(str(archive), "/content/miniswe_code.tar.gz")]
    assert any(r.endswith("/runs/A0_mech100/run_summary.json") for r, _ in downloaded)
    rep_str = json.dumps(rep)
    assert "hf_FAKE_SECRET_DO_NOT_LEAK" not in rep_str
    assert "PROXY_SECRET_XYZ" not in rep_str


def test_resolve_gpu_candidates_and_fallback_a100_to_l4() -> None:
    from scripts.colab_public_api import ColabPublicAPIClient, resolve_gpu_candidates

    assert resolve_gpu_candidates("auto") == ["A100", "L4"]
    assert resolve_gpu_candidates("A100", ["L4", "A100"]) == ["A100", "L4"]
    assert resolve_gpu_candidates("A100", ["L4"], no_fallback=True) == ["A100"]
    assert resolve_gpu_candidates("a100, l4") == ["A100", "L4"]

    # Case 1: A100 returns NO_RUNTIMES -> single-shot fallback to L4 succeeds.
    post_count = {"A100": 0, "L4": 0}

    def fake_http_fallback(method: str, url: str, *, json_body: Any = None, **kwargs: Any):
        if method == "POST" and url.endswith("/v1beta/runtimes"):
            acc = json_body["runtimeSpec"]["accelerator"]
            post_count[acc] += 1
            if acc == "A100":
                return 200, {
                    "name": "operations/op-a100",
                    "done": True,
                    "error": {"code": 9, "details": [{"reason": "NO_RUNTIMES"}]},
                }
            return 200, {
                "name": "operations/op-l4",
                "done": True,
                "response": {
                    "name": "runtimes/mswe-l4-ok",
                    "connectionInfo": {"url": "https://p.test", "token": "SECRET_TOK", "endpoint": "ep"},
                },
            }
        raise AssertionError(f"Unexpected: {method} {url}")

    client = ColabPublicAPIClient(
        quota_project="test-proj",
        http_request=fake_http_fallback,
        usage_fn=lambda: {"balance_cu": 100.0, "usage_rate_per_hr": 0.0, "active_assignments": 0},
        sleep_fn=lambda _s: None,
    )
    handle, meta = client.create_runtime_with_fallback(["A100", "L4"], prefix="mswe-test")
    assert handle is not None and meta["gpu_assigned"] == "L4"
    assert post_count == {"A100": 1, "L4": 1}
    assert len(meta["allocation_attempts"]) == 2
    assert meta["allocation_attempts"][0]["error_reason"] == "NO_RUNTIMES"

    # Case 2: TOO_MANY_ACTIVE_RUNTIMES on A100 aborts immediately without trying L4.
    post_count_busy = {"A100": 0, "L4": 0}

    def fake_http_busy(method: str, url: str, *, json_body: Any = None, **kwargs: Any):
        if method == "POST" and url.endswith("/v1beta/runtimes"):
            acc = json_body["runtimeSpec"]["accelerator"]
            post_count_busy[acc] += 1
            return 200, {
                "name": "operations/op-busy",
                "done": True,
                "error": {"code": 9, "details": [{"reason": "TOO_MANY_ACTIVE_RUNTIMES"}]},
            }
        raise AssertionError(f"Unexpected: {method} {url}")

    client_busy = ColabPublicAPIClient(
        quota_project="test-proj",
        http_request=fake_http_busy,
        usage_fn=lambda: {"balance_cu": 100.0, "usage_rate_per_hr": 0.0, "active_assignments": 0},
        sleep_fn=lambda _s: None,
    )
    handle2, meta2 = client_busy.create_runtime_with_fallback(["A100", "L4"], prefix="mswe-test")
    assert handle2 is None
    assert meta2["error_reason"] == "TOO_MANY_ACTIVE_RUNTIMES"
    assert post_count_busy == {"A100": 1, "L4": 0}


def test_detached_lifecycle_start_status_collect_and_stop_zero_leakage(tmp_path: Any, monkeypatch: Any) -> None:
    import json
    from scripts.colab_public_api import ColabPublicAPIClient, RuntimeHandle

    monkeypatch.setenv("HF_TOKEN", "hf_DETACHED_SECRET_TOKEN")
    archive = tmp_path / "code.tar.gz"
    archive.write_bytes(b"fake-archive")
    out_dir = tmp_path / "out"
    job_file = out_dir / "colab_job.json"

    active: dict[str, dict[str, Any]] = {}
    delete_calls: list[str] = []
    status_seq = {"step": 0}

    def fake_http(method: str, url: str, *, json_body: Any = None, **kwargs: Any):
        if method == "POST" and url.endswith("/v1beta/runtimes"):
            rt = {
                "name": "runtimes/mswe-e0-abc123",
                "runtimeSpec": {"accelerator": json_body["runtimeSpec"]["accelerator"]},
                "connectionInfo": {
                    "url": "https://p.test",
                    "token": "DETACHED_PROXY_SECRET",
                    "endpoint": "ep-det",
                },
            }
            active[rt["name"]] = rt
            return 200, {"name": "operations/op-start", "done": True, "response": rt}
        if method == "GET" and url.endswith("/v1beta/runtimes"):
            return 200, {"runtimes": list(active.values())}
        if method == "DELETE":
            delete_calls.append(url)
            active.clear()
            return 200, {"done": True}
        raise AssertionError(f"Unexpected: {method} {url}")

    class FakeContents:
        def upload(self, local_path: str, remote_path: str) -> None:
            assert remote_path == "/content/miniswe_code.tar.gz"

        def download(self, remote_path: str, local_path: str) -> None:
            if remote_path.startswith("/content/"):
                # Verify `/content/` fallback works seamlessly.
                raise FileNotFoundError(remote_path)
            with open(local_path, "w", encoding="utf-8") as f:
                if remote_path.endswith("run_summary.json"):
                    json.dump({"completed": True, "final_step": 100}, f)
                elif remote_path.endswith("colab_train.done"):
                    json.dump({"returncode": 0}, f)
                elif remote_path.endswith("colab_train.log"):
                    f.write("tok=hf_DETACHED_SECRET_TOKEN proxy=DETACHED_PROXY_SECRET ok\n")
                else:
                    f.write('{"step": 100}\n')

    class FakeRuntime:
        def __init__(self, _h: RuntimeHandle) -> None:
            self.stopped = False

        def execute_code(self, code: str, **kwargs: Any) -> list[dict[str, Any]]:
            if "PROBE_JSON:" in code:
                return [{"output_type": "stream", "name": "stdout", "text": 'PROBE_JSON:{"gpu_name":"NVIDIA A100-SXM4-40GB"}\n'}]
            if "LAUNCH_JSON:" in code:
                assert "_detached_runner.py" in code
                return [{"output_type": "stream", "name": "stdout", "text": 'LAUNCH_JSON:{"started":true,"pid":4242,"returncode":null}\n'}]
            if "STATUS_JSON:" in code:
                status_seq["step"] += 1
                if status_seq["step"] == 1:
                    payload = {
                        "pid": 4242,
                        "process_alive": True,
                        "done_info": None,
                        "returncode": None,
                        "summary": None,
                        "latest_metric": {"step": 20},
                        "metric_count": 2,
                        "log_tail": "line with hf_DETACHED_SECRET_TOKEN and DETACHED_PROXY_SECRET",
                        "gpu_telemetry": {"util_pct": 98.0, "mem_used_mib": 12000.0, "mem_total_mib": 40960.0},
                    }
                else:
                    payload = {
                        "pid": 4242,
                        "process_alive": False,
                        "done_info": {"returncode": 0},
                        "returncode": 0,
                        "summary": {"completed": True, "final_step": 100},
                        "latest_metric": {"step": 100},
                        "metric_count": 10,
                        "log_tail": "done",
                        "gpu_telemetry": {"util_pct": 0.0, "mem_used_mib": 10.0, "mem_total_mib": 40960.0},
                    }
                return [{"output_type": "stream", "name": "stdout", "text": "STATUS_JSON:" + json.dumps(payload) + "\n"}]
            if "STOP_JSON:" in code:
                return [{"output_type": "stream", "name": "stdout", "text": 'STOP_JSON:{"pid":4242,"was_running":false,"sent_sigterm":false,"exited_cleanly":true,"returncode":0}\n'}]
            raise AssertionError(f"Unexpected remote script: {code[:120]}")

        def stop(self) -> None:
            self.stopped = True

    client = ColabPublicAPIClient(
        quota_project="test-proj",
        http_request=fake_http,
        usage_fn=lambda: {
            "balance_cu": 4634.12,
            "usage_rate_per_hr": 9.59 if active else 0.0,
            "active_assignments": len(active),
        },
        runtime_factory=FakeRuntime,
        contents_factory=lambda _h: FakeContents(),
        sleep_fn=lambda _s: None,
    )

    started = client.start_pretrain(
        archive_path=archive,
        gpu_candidates=["A100", "L4"],
        run_name="E0_mech100",
        pretrain_args=["--run-name", "E0_mech100", "--max-steps", "100"],
        local_output_dir=out_dir,
        job_file=job_file,
    )
    assert started["assigned"] is True
    assert started["started"] is True
    assert started["gpu_assigned"] == "A100"
    assert started["pid"] == 4242
    assert len(active) == 1  # Runtime must remain alive after detached launch!
    assert delete_calls == []
    job_raw = job_file.read_text(encoding="utf-8")
    assert "hf_DETACHED_SECRET_TOKEN" not in job_raw
    assert "DETACHED_PROXY_SECRET" not in job_raw

    st1 = client.get_detached_status(job_file=job_file)
    assert st1["runtime_alive"] is True
    assert st1["state"] == "running"
    assert len(active) == 1
    assert "hf_DETACHED_SECRET_TOKEN" not in st1["log_tail"]
    assert "DETACHED_PROXY_SECRET" not in st1["log_tail"]

    st2 = client.get_detached_status(job_file=job_file)
    assert st2["state"] == "completed"
    assert st2["summary"]["completed"] is True

    collected = client.collect_and_stop(job_file=job_file, local_output_dir=out_dir)
    assert collected["post_stop_usage"]["zero_verified"] is True
    assert collected["summary"]["completed"] is True
    assert "run_summary.json" in collected["downloaded_files"]
    assert "colab_train.log" in collected["downloaded_files"]
    assert len(active) == 0
    assert delete_calls
    log_text = (out_dir / "colab_train.log").read_text(encoding="utf-8")
    assert "hf_DETACHED_SECRET_TOKEN" not in log_text
    assert "DETACHED_PROXY_SECRET" not in log_text
    for text in (json.dumps(started), json.dumps(collected), job_file.read_text(encoding="utf-8")):
        assert "hf_DETACHED_SECRET_TOKEN" not in text
        assert "DETACHED_PROXY_SECRET" not in text


def test_start_pretrain_cleans_up_runtime_on_launch_failure(tmp_path: Any, monkeypatch: Any) -> None:
    from scripts.colab_public_api import ColabPublicAPIClient, RuntimeHandle

    monkeypatch.setenv("HF_TOKEN", "hf_FAIL_SECRET_TOKEN")
    archive = tmp_path / "code.tar.gz"
    archive.write_bytes(b"fake-archive")
    out_dir = tmp_path / "out_fail"
    active: dict[str, dict[str, Any]] = {}

    def fake_http(method: str, url: str, **kwargs: Any):
        if method == "POST" and url.endswith("/v1beta/runtimes"):
            rt = {
                "name": "runtimes/mswe-fail-1",
                "connectionInfo": {"url": "https://p.test", "token": "FAIL_PROXY_TOK", "endpoint": "ep"},
            }
            active[rt["name"]] = rt
            return 200, {"name": "operations/op1", "done": True, "response": rt}
        if method == "GET" and url.endswith("/v1beta/runtimes"):
            return 200, {"runtimes": list(active.values())}
        if method == "DELETE":
            active.clear()
            return 200, {"done": True}
        raise AssertionError(f"Unexpected: {method} {url}")

    class FakeContents:
        def upload(self, local_path: str, remote_path: str) -> None:
            pass

    class FakeRuntime:
        def __init__(self, _h: RuntimeHandle) -> None:
            pass

        def execute_code(self, code: str, **kwargs: Any) -> list[dict[str, Any]]:
            if "PROBE_JSON:" in code:
                return [{"output_type": "stream", "name": "stdout", "text": 'PROBE_JSON:{"gpu_name":"NVIDIA A100"}\n'}]
            return [
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": 'LAUNCH_JSON:{"started":false,"error":"pip install failed","log_tail":"bad hf_FAIL_SECRET_TOKEN"}\n',
                }
            ]

        def stop(self) -> None:
            pass

    client = ColabPublicAPIClient(
        quota_project="test-proj",
        http_request=fake_http,
        usage_fn=lambda: {
            "balance_cu": 4634.12,
            "usage_rate_per_hr": 9.59 if active else 0.0,
            "active_assignments": len(active),
        },
        runtime_factory=FakeRuntime,
        contents_factory=lambda _h: FakeContents(),
        sleep_fn=lambda _s: None,
    )

    rep = client.start_pretrain(
        archive_path=archive,
        gpu_candidates=["A100", "L4"],
        run_name="E0_fail",
        pretrain_args=["--max-steps", "10"],
        local_output_dir=out_dir,
    )
    assert rep["assigned"] is True
    assert rep["started"] is False
    assert rep["stopped"] is True
    assert rep["post_stop_usage"]["zero_verified"] is True
    assert len(active) == 0
    assert "hf_FAIL_SECRET_TOKEN" not in str(rep)
    assert "FAIL_PROXY_TOK" not in str(rep)


def test_run_colab_detached_arg_parser() -> None:
    from scripts.run_colab import build_arg_parser

    parser = build_arg_parser()
    a_start = parser.parse_args(["start-pretrain", "--run-name", "E0_mech100", "--", "--max-steps", "100"])
    assert a_start.command == "start-pretrain"
    assert a_start.gpu == "A100"
    assert a_start.fallback_gpus == ["L4"]
    assert a_start.pretrain_args == ["--", "--max-steps", "100"]

    a_status = parser.parse_args(["status", "--run-name", "E0_mech100", "--tail-lines", "25"])
    assert a_status.command == "status"
    assert a_status.tail_lines == 25

    a_collect = parser.parse_args(["collect-and-stop", "--run-name", "E0_mech100", "--grace-sec", "60"])
    assert a_collect.command == "collect-and-stop"
    assert a_collect.grace_sec == pytest.approx(60.0)


def test_create_repo_archive_excludes_docs_and_uv_lock(tmp_path: Any) -> None:
    import tarfile
    from pathlib import Path
    from scripts.run_colab import create_repo_archive

    repo_root = Path(__file__).resolve().parent.parent
    archive_path = create_repo_archive(repo_root, tmp_path / "miniswe_code.tar.gz")
    size = archive_path.stat().st_size
    assert size < 180_000, f"Expected trimmed runtime archive < 180 KB, got {size} bytes"

    with tarfile.open(archive_path, "r:gz") as tf:
        names = set(tf.getnames())
    assert "train/01_pretrain.py" in names
    assert "configs/ablation_100m.yaml" in names
    assert "uv.lock" not in names
    assert not any(n == "docs" or n.startswith("docs/") for n in names)


def test_upload_file_chunked_splits_large_archive_and_reassembles(tmp_path: Any) -> None:
    import os
    from scripts.colab_public_api import _remote_reassemble_snippet, _upload_file_chunked

    # Small payload uploads directly in a single PUT with empty reassembly snippet.
    small_file = tmp_path / "small.tar.gz"
    small_bytes = b"x" * 1_000
    small_file.write_bytes(small_bytes)
    small_calls: list[tuple[str, bytes]] = []

    class SmallContents:
        def upload(self, local_path: str, remote_path: str) -> None:
            with open(local_path, "rb") as f:
                small_calls.append((remote_path, f.read()))

    small_parts = _upload_file_chunked(
        SmallContents(),
        small_file,
        "/content/small.tar.gz",
        max_raw_bytes=120_000,
    )
    assert small_parts == ["/content/small.tar.gz"]
    assert len(small_calls) == 1
    assert small_calls[0][1] == small_bytes
    assert _remote_reassemble_snippet("/content/small.tar.gz", small_parts) == ""

    # Large payload splits into 3 chunks <= 120,000 bytes and reassembles bit-for-bit.
    large_file = tmp_path / "large.tar.gz"
    large_bytes = bytes((i * 31) % 256 for i in range(300_000))
    large_file.write_bytes(large_bytes)
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    remote_dst = str(remote_dir / "large.tar.gz")
    large_calls: list[tuple[str, int]] = []

    class LargeContents:
        def upload(self, local_path: str, remote_path: str) -> None:
            with open(local_path, "rb") as f:
                chunk = f.read()
            assert len(chunk) <= 120_000
            large_calls.append((remote_path, len(chunk)))
            with open(remote_path, "wb") as out_f:
                out_f.write(chunk)

    parts = _upload_file_chunked(
        LargeContents(),
        large_file,
        remote_dst,
        max_raw_bytes=120_000,
    )
    assert parts == [f"{remote_dst}.part0000", f"{remote_dst}.part0001", f"{remote_dst}.part0002"]
    assert [size for _, size in large_calls] == [120_000, 120_000, 60_000]

    snippet = _remote_reassemble_snippet(remote_dst, parts)
    assert snippet
    exec(snippet, {"os": os})
    assert (remote_dir / "large.tar.gz").read_bytes() == large_bytes
    assert all(not (remote_dir / f"large.tar.gz.part{i:04d}").exists() for i in range(3))
