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
