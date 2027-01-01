"""Offline unit tests for scripts/colab_queue.py and scripts/check_colab_queue.py."""

from __future__ import annotations

import json
import queue
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from scripts import check_colab_queue as checker
from scripts import colab_queue as cq

RUNTIME_NAME = "runtimes/mswe-q24h-a100-abc123"
OTHER_RUNTIME = "runtimes/mswe-other-gpu-999999"
QUEUE_ID = "q24h_e0_e1_e5_e4_test"
STARTED_AT = "2026-12-27T06:00:00Z"
FINISHED_AT = "2026-12-28T05:09:00Z"
SHA = "a" * 40


def _make_job_file(tmp_path: Path, jobs: list[dict[str, Any]] | None = None, **overrides: Any) -> Path:
    data: dict[str, Any] = {
        "queue_id": QUEUE_ID,
        "runtime_name": RUNTIME_NAME,
        "quota_project": checker.PINNED_QUOTA_PROJECT,
        "hf_repo": checker.PINNED_HF_REPO,
        "hf_queue_prefix": f"stage1/queues/{QUEUE_ID}",
        "started_at_utc": STARTED_AT,
        "hard_deadline_utc": "2026-12-28T05:09:00Z",
        "jobs": jobs if jobs is not None else cq.build_default_24h_queue_jobs(),
    }
    data.update(overrides)
    p = tmp_path / "colab_queue_job.json"
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return p


def _completed_artifacts(
    spec: dict[str, Any],
    *,
    saved_at: str = "2026-12-27T13:30:00Z",
    completed: Any = True,
    upload_errors: list[str] | None = None,
    ckpt_size: int = 123456,
    metrics_lines: list[dict[str, Any]] | None = None,
) -> dict[str, bytes]:
    prefix = spec["hf_run_prefix"]
    step = spec["expected_steps"]
    tokens = spec["expected_tokens_seen"]
    ckpt_name = f"step_{step:07d}.pt"
    summary = {
        "run_name": spec["run_name"],
        "completed": completed,
        "final_step": step,
        "total_steps": step,
        "tokens_seen": tokens,
        "final_step_loss": 2.34,
        "best_agentic_bpb": 1.12,
        "elapsed_train_sec": 27000.0,
        "hf_upload_errors": [] if upload_errors is None else upload_errors,
        "config": {"experiment_id": spec["experiment_id"], "seed": spec["seed"]},
    }
    if metrics_lines is None:
        metrics_lines = [
            {"type": "train", "step": 1, "total_steps": step, "tokens_seen": 262144, "loss": 10.5},
            {"type": "train", "step": step, "total_steps": step, "tokens_seen": tokens, "loss": 2.34},
        ]
    metrics_bytes = ("\n".join(json.dumps(x) for x in metrics_lines) + "\n").encode("utf-8")
    latest = {
        "latest_checkpoint": ckpt_name,
        "step": step,
        "tokens_seen": tokens,
        "saved_at_utc": saved_at,
        "best_agentic_bpb": 1.12,
    }
    return {
        f"{prefix}/run_summary.json": json.dumps(summary).encode("utf-8"),
        f"{prefix}/metrics.jsonl": metrics_bytes,
        f"{prefix}/checkpoints/latest.json": json.dumps(latest).encode("utf-8"),
        f"{prefix}/checkpoints/{ckpt_name}": b"x" * ckpt_size,  # size only via tree
    }


def _wall_stopped_artifacts(
    spec: dict[str, Any],
    *,
    step: int = 4000,
    saved_at: str = "2026-12-28T05:08:00Z",
    upload_errors: list[str] | None = None,
    ckpt_size: int = 99999,
) -> dict[str, bytes]:
    prefix = spec["hf_run_prefix"]
    tokens = step * 262144
    ckpt_name = f"step_{step:07d}.pt"
    summary = {
        "run_name": spec["run_name"],
        "completed": False,
        "final_step": step,
        "total_steps": spec["expected_steps"],
        "tokens_seen": tokens,
        "hf_upload_errors": [] if upload_errors is None else upload_errors,
        "config": {"experiment_id": spec["experiment_id"], "seed": spec["seed"]},
    }
    latest = {
        "latest_checkpoint": ckpt_name,
        "step": step,
        "tokens_seen": tokens,
        "saved_at_utc": saved_at,
    }
    return {
        f"{prefix}/run_summary.json": json.dumps(summary).encode("utf-8"),
        f"{prefix}/checkpoints/latest.json": json.dumps(latest).encode("utf-8"),
        f"{prefix}/checkpoints/{ckpt_name}": b"w" * ckpt_size,
    }


class FakeHF:
    def __init__(self, files: dict[str, bytes], *, sha: str = SHA, size_overrides: dict[str, int] | None = None) -> None:
        self.files = dict(files)
        self.sha = sha
        self.size_overrides = size_overrides or {}
        self.fetched: list[str] = []

    def get_commit_sha(self) -> str:
        return self.sha

    def list_tree(self, prefix: str, revision: str) -> dict[str, int]:
        assert revision == self.sha
        pref = prefix.strip("/") + "/"
        out: dict[str, int] = {}
        for k, v in self.files.items():
            if k.startswith(pref):
                out[k] = self.size_overrides.get(k, len(v))
        return out

    def fetch_bytes(self, repo_path: str, revision: str, *, max_bytes: int) -> bytes:
        assert revision == self.sha
        assert not repo_path.endswith(".pt")
        self.fetched.append(repo_path)
        data = self.files[repo_path]
        assert len(data) <= max_bytes
        return data


class FakeColab:
    def __init__(self, runtimes: list[str], balance: float = 4600.0, rate: float = 9.59) -> None:
        self.runtimes = list(runtimes)
        self.balance = balance
        self.rate = rate
        self.deleted: list[str] = []

    def list_runtimes(self) -> list[dict[str, Any]]:
        return [{"name": n} for n in self.runtimes]

    def get_usage(self) -> dict[str, Any]:
        return {
            "balance_cu": self.balance,
            "usage_rate_per_hr": self.rate if self.runtimes else 0.0,
            "active_assignments": len(self.runtimes),
            "returncode": 0,
        }

    def delete_runtime(self, runtime_name: str) -> dict[str, Any]:
        self.deleted.append(runtime_name)
        if runtime_name in self.runtimes:
            self.runtimes.remove(runtime_name)
        return {"runtime_name": runtime_name, "http_status": 200, "done": True}


# ---------------------------------------------------------------------------
# colab_queue.py tests
# ---------------------------------------------------------------------------


def test_default_24h_queue_spec() -> None:
    jobs = cq.build_default_24h_queue_jobs()
    assert [j["run_name"] for j in jobs] == ["E0_seed42", "E1_seed42", "E5_seed42", "E4_seed42"]
    assert [j["experiment_id"] for j in jobs] == ["E0", "E1", "E5", "E4"]
    for j in jobs:
        assert j["seed"] == 42
        assert j["total_tokens"] == 3_000_000_000
        assert j["expected_steps"] == 11445
        assert j["expected_tokens_seen"] == 3_000_238_080
        assert j["hf_run_prefix"] == f"stage1/{j['run_name']}"


def test_generated_runner_compiles_and_contains_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token_value_12345")
    src = cq.build_remote_queue_runner_source(
        queue_id=QUEUE_ID,
        runtime_name=RUNTIME_NAME,
        jobs=cq.build_default_24h_queue_jobs(),
        assigned_epoch=1798351200.0,
        max_session_hours=23.15,
        checkpoint_interval_minutes=15.0,
    )
    compile(src, "_kernel_queue_runner.py", "exec")
    assert "hf_super_secret_token_value_12345" not in src
    assert '"checkpoint_interval_minutes": 15.0' in src
    ns: dict[str, Any] = {}
    exec(compile(src, "_kernel_queue_runner.py", "exec"), ns)
    cmd = ns["_build_pretrain_cmd"](cq.build_default_24h_queue_jobs()[0], 1234.56)
    idx_ckpt = cmd.index("--checkpoint-interval-minutes")
    assert cmd[idx_ckpt + 1] == "15.00"
    idx_wall = cmd.index("--max-wall-minutes")
    assert cmd[idx_wall + 1] == "1234.6"
    assert "remaining_min" in src
    assert "queue_status.json" in src
    assert "queue_done.json" in src
    assert "skipped_already_completed" in src


class _FakeContents:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, str]] = []

    def upload(self, local_path: str, remote_path: str) -> None:
        self.uploads.append((local_path, remote_path))


class _FakeWSClient:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.messages = list(messages)
        self.idx = 0
        self.executed_code: list[str] = []
        self.connection_ready = types.SimpleNamespace(is_set=lambda: True)

    def execute(self, code: str, allow_stdin: bool = False) -> str:
        assert allow_stdin is False
        self.executed_code.append(code)
        return "msg-123"

    def get_iopub_msg(self, timeout: float = 1.0) -> dict[str, Any]:
        if self.idx >= len(self.messages):
            raise queue.Empty
        m = self.messages[self.idx]
        self.idx += 1
        return m


class _FakeRuntime:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.ws = _FakeWSClient(messages)
        self.kernel_client = types.SimpleNamespace(_manager=types.SimpleNamespace(client=self.ws))
        self.kernel_id = "kern-001"
        self.stop_calls: list[bool] = []

    def execute_code(self, code: str, timeout: float = 60.0) -> list[dict[str, Any]]:
        if "SETUP_JSON:" in code:
            return [{"output_type": "stream", "text": 'SETUP_JSON:{"ok": true, "runner_path": "/content/x.py"}\n'}]
        return [{"output_type": "stream", "text": 'PROBE_JSON:{"gpu_name": "A100"}\n'}]

    def stop(self, shutdown_kernel: bool = False) -> None:
        self.stop_calls.append(shutdown_kernel)


class _FakeLaunchClient:
    def __init__(
        self,
        *,
        existing: list[str] | None = None,
        handle: Any = None,
        meta: dict[str, Any] | None = None,
        runtime: _FakeRuntime | None = None,
    ) -> None:
        self.quota_project = checker.PINNED_QUOTA_PROJECT
        self._existing = list(existing or [])
        self._handle = handle
        self._meta = meta or {"assigned": False, "error_reason": "NO_RUNTIMES", "assign_elapsed_sec": 1.2}
        self._runtime = runtime
        self._contents = _FakeContents()
        self.create_calls = 0
        self.deleted: list[str] = []

    def _sleep(self, _sec: float) -> None:
        pass

    def _contents_factory(self, _handle: Any) -> _FakeContents:
        return self._contents

    def _runtime_factory(self, _handle: Any) -> _FakeRuntime:
        assert self._runtime is not None
        return self._runtime

    def _probe_hardware(self, _runtime: Any) -> dict[str, Any]:
        return {"gpu_name": "NVIDIA A100-SXM4-40GB", "vram_total_gb": 39.49}

    def _extract_marked_json(self, outputs: list[dict[str, Any]], marker: str) -> dict[str, Any] | None:
        for out in outputs:
            txt = out.get("text", "")
            for line in txt.splitlines():
                if line.startswith(marker):
                    return json.loads(line.split(marker, 1)[1])
        return None

    def list_runtimes(self) -> list[dict[str, Any]]:
        return [{"name": n} for n in self._existing]

    def get_usage(self) -> dict[str, Any]:
        return {"balance_cu": 4628.33, "usage_rate_per_hr": 9.59 if self._existing or self._handle else 0.0, "active_assignments": len(self._existing), "returncode": 0}

    def create_runtime_with_fallback(self, gpu_candidates: list[str], *, prefix: str, high_mem: bool = False):
        self.create_calls += 1
        if self._handle is not None:
            self._existing.append(self._handle.name)
        return self._handle, dict(self._meta)

    def delete_runtime(self, runtime_name: str) -> dict[str, Any]:
        self.deleted.append(runtime_name)
        if runtime_name in self._existing:
            self._existing.remove(runtime_name)
        return {"runtime_name": runtime_name, "http_status": 200, "done": True}


def _stream_msg(text: str) -> dict[str, Any]:
    return {"header": {"msg_type": "stream"}, "parent_header": {"msg_id": "msg-123"}, "content": {"text": text}}


def test_launch_kernel_busy_queue_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-999", endpoint="ep")
    msgs = [
        _stream_msg('QUEUE_EVENT:{"event":"job_started","run_name":"E0_seed42","experiment_id":"E0","pid":777}\n'),
        _stream_msg("[step      1/11445] loss=10.5372 grad=2.1 lr=1.0e-5 tok/s=2,159 vram=12.48/39.5GB (headroom=68.4%)\n"),
        _stream_msg("[step     50/11445] loss=6.8147 grad=1.4 lr=1.1e-4 tok/s=111,182 vram=12.48/39.5GB (headroom=68.4%)\n"),
    ]
    rt = _FakeRuntime(msgs)
    client = _FakeLaunchClient(
        handle=handle,
        meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 29.5},
        runtime=rt,
    )
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        verify_min_step=50,
        local_output_dir=tmp_path / "out",
    )
    assert rep["assigned"] is True
    assert rep["started"] is True
    assert rep["verified_step"] == 50
    assert rep["first_job_pid"] == 777
    assert rep["verified_tok_per_sec"] == 111182.0
    assert rt.stop_calls == [False]  # shutdown_kernel=False ONLY
    assert client.deleted == []
    saved = (tmp_path / "out" / "colab_queue_job.json").read_text(encoding="utf-8")
    assert "hf_test_secret_token_xyz" not in saved
    assert "tok-secret-999" not in saved


def test_launch_kernel_busy_queue_startup_error_deletes_single_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-999", endpoint="ep")
    msgs = [
        {
            "header": {"msg_type": "error"},
            "parent_header": {"msg_id": "msg-123"},
            "content": {"ename": "RuntimeError", "evalue": "boom", "traceback": ["line1"]},
        }
    ]
    rt = _FakeRuntime(msgs)
    client = _FakeLaunchClient(
        handle=handle,
        meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 12.0},
        runtime=rt,
    )
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        local_output_dir=tmp_path / "out",
    )
    assert rep["assigned"] is True
    assert rep["started"] is False
    assert rt.stop_calls == [False]
    assert client.deleted == [RUNTIME_NAME]
    assert rep["teardown"]["absent_verified"] is True


def test_launch_kernel_busy_queue_no_runtimes_single_shot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    client = _FakeLaunchClient(handle=None)
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        local_output_dir=tmp_path / "out",
    )
    assert rep["assigned"] is False
    assert rep["started"] is False
    assert client.create_calls == 1
    assert client.deleted == []


def test_launch_kernel_busy_queue_refuses_when_active_runtime_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    client = _FakeLaunchClient(existing=[OTHER_RUNTIME])
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        local_output_dir=tmp_path / "out",
    )
    assert rep["assigned"] is False
    assert rep["error_reason"] == "EXISTING_ACTIVE_RUNTIME"
    assert client.create_calls == 0


# ---------------------------------------------------------------------------
# check_colab_queue.py tests
# ---------------------------------------------------------------------------


def test_checker_in_progress_auto_archives_e0_keeps_runtime(tmp_path: Path) -> None:
    jobs = cq.build_default_24h_queue_jobs()
    job_file = _make_job_file(tmp_path, jobs=jobs)
    reports_dir = tmp_path / "reports"
    files = _completed_artifacts(jobs[0])
    files[f"{jobs[1]['hf_run_prefix']}/checkpoints/latest.json"] = json.dumps(
        {"latest_checkpoint": "step_0001000.pt", "step": 1000, "tokens_seen": 262144000, "saved_at_utc": "2026-12-27T14:30:00Z"}
    ).encode("utf-8")
    files[f"{jobs[1]['hf_run_prefix']}/checkpoints/step_0001000.pt"] = b"z" * 500
    files[f"stage1/queues/{QUEUE_ID}/queue_status.json"] = json.dumps(
        {"state": "running", "current_job": "E1_seed42", "updated_at_utc": "2026-12-27T14:00:00Z", "remaining_minutes": 900.0}
    ).encode("utf-8")

    colab = FakeColab([RUNTIME_NAME])
    res = checker.run_queue_check(
        job_file=job_file,
        expected_runtime_name=RUNTIME_NAME,
        expected_queue_id=QUEUE_ID,
        reports_dir=reports_dir,
        reclaim=True,
        colab_client=colab,
        hf_client=FakeHF(files),
        sleep_fn=lambda _: None,
    )
    assert res["action"] == "in_progress"
    assert res["deleted"] is False
    assert res["should_pause_trigger"] is False
    assert colab.deleted == []
    assert (reports_dir / "E0_seed42_summary.json").is_file()
    assert (reports_dir / "E0_seed42_metrics.jsonl").is_file()
    assert res["jobs_report"][0]["archive_status"] == "saved_and_verified"
    assert res["jobs_report"][1]["latest_checkpoint"]["step"] == 1000


def test_checker_reclaims_single_runtime_on_verified_wall_stop(tmp_path: Path) -> None:
    jobs = cq.build_default_24h_queue_jobs()
    job_file = _make_job_file(tmp_path, jobs=jobs)
    reports_dir = tmp_path / "reports"
    files: dict[str, bytes] = {}
    for j in jobs[:3]:
        files.update(_completed_artifacts(j))
    files.update(_wall_stopped_artifacts(jobs[3], step=4000))
    files[f"stage1/queues/{QUEUE_ID}/queue_done.json"] = json.dumps(
        {
            "queue_id": QUEUE_ID,
            "runtime_name": RUNTIME_NAME,
            "finished_at_utc": FINISHED_AT,
            "stop_reason": "wall_budget_reached",
            "all_completed": False,
            "jobs": [
                {"run_name": "E0_seed42", "status": "completed", "returncode": 0, "completed": True},
                {"run_name": "E1_seed42", "status": "completed", "returncode": 0, "completed": True},
                {"run_name": "E5_seed42", "status": "completed", "returncode": 0, "completed": True},
                {"run_name": "E4_seed42", "status": "stopped_wall_limit", "returncode": 0, "completed": False},
            ],
        }
    ).encode("utf-8")

    colab = FakeColab([RUNTIME_NAME, OTHER_RUNTIME])
    res = checker.run_queue_check(
        job_file=job_file,
        expected_runtime_name=RUNTIME_NAME,
        expected_queue_id=QUEUE_ID,
        reports_dir=reports_dir,
        reclaim=True,
        colab_client=colab,
        hf_client=FakeHF(files),
        sleep_fn=lambda _: None,
    )
    assert res["action"] == "reclaimed"
    assert res["deleted"] is True
    assert res["target_absent_after_delete"] is True
    assert res["should_pause_trigger"] is True
    assert colab.deleted == [RUNTIME_NAME]
    assert colab.runtimes == [OTHER_RUNTIME]  # unrelated runtime untouched
    for name in ("E0_seed42", "E1_seed42", "E5_seed42"):
        assert (reports_dir / f"{name}_summary.json").is_file()
        assert (reports_dir / f"{name}_metrics.jsonl").is_file()


def test_checker_read_only_never_writes_or_deletes(tmp_path: Path) -> None:
    jobs = cq.build_default_24h_queue_jobs()[:1]
    job_file = _make_job_file(tmp_path, jobs=jobs)
    reports_dir = tmp_path / "reports"
    files = _completed_artifacts(jobs[0])
    files[f"stage1/queues/{QUEUE_ID}/queue_done.json"] = json.dumps(
        {
            "queue_id": QUEUE_ID,
            "runtime_name": RUNTIME_NAME,
            "finished_at_utc": FINISHED_AT,
            "stop_reason": "all_completed",
            "all_completed": True,
            "jobs": [{"run_name": "E0_seed42", "status": "completed", "returncode": 0, "completed": True}],
        }
    ).encode("utf-8")

    colab = FakeColab([RUNTIME_NAME])
    res = checker.run_queue_check(
        job_file=job_file,
        expected_runtime_name=RUNTIME_NAME,
        expected_queue_id=QUEUE_ID,
        reports_dir=reports_dir,
        reclaim=False,
        colab_client=colab,
        hf_client=FakeHF(files),
        sleep_fn=lambda _: None,
    )
    assert res["action"] == "ready_to_reclaim_dry_run"
    assert res["deleted"] is False
    assert res["should_pause_trigger"] is False
    assert colab.deleted == []
    assert not reports_dir.exists()


@pytest.mark.parametrize(
    "case",
    [
        "wrong_queue_id",
        "wrong_runtime_name",
        "stale_saved_at",
        "completed_string_true",
        "nonempty_upload_errors",
        "corrupted_metrics",
        "zero_byte_ckpt",
        "unclean_stop_reason",
    ],
)
def test_checker_fail_closed_rejections(tmp_path: Path, case: str) -> None:
    jobs = cq.build_default_24h_queue_jobs()[:1]
    spec = jobs[0]
    job_file = _make_job_file(tmp_path, jobs=jobs)
    reports_dir = tmp_path / "reports"
    size_overrides: dict[str, int] = {}

    if case == "stale_saved_at":
        files = _completed_artifacts(spec, saved_at="2026-12-27T05:00:00Z")
    elif case == "completed_string_true":
        files = _completed_artifacts(spec, completed="true")
    elif case == "nonempty_upload_errors":
        files = _completed_artifacts(spec, upload_errors=["boom"])
    elif case == "corrupted_metrics":
        files = _completed_artifacts(spec)
        files[f"{spec['hf_run_prefix']}/metrics.jsonl"] = b"{bad json\n"
    elif case == "zero_byte_ckpt":
        files = _completed_artifacts(spec)
        size_overrides[f"{spec['hf_run_prefix']}/checkpoints/step_0011445.pt"] = 0
    else:
        files = _completed_artifacts(spec)

    done = {
        "queue_id": "other_q" if case == "wrong_queue_id" else QUEUE_ID,
        "runtime_name": OTHER_RUNTIME if case == "wrong_runtime_name" else RUNTIME_NAME,
        "finished_at_utc": FINISHED_AT,
        "stop_reason": "consecutive_failures" if case == "unclean_stop_reason" else "all_completed",
        "all_completed": case != "unclean_stop_reason",
        "jobs": [{"run_name": "E0_seed42", "status": "completed", "returncode": 0, "completed": True}],
    }
    files[f"stage1/queues/{QUEUE_ID}/queue_done.json"] = json.dumps(done).encode("utf-8")

    colab = FakeColab([RUNTIME_NAME])
    res = checker.run_queue_check(
        job_file=job_file,
        expected_runtime_name=RUNTIME_NAME,
        expected_queue_id=QUEUE_ID,
        reports_dir=reports_dir,
        reclaim=True,
        colab_client=colab,
        hf_client=FakeHF(files, size_overrides=size_overrides),
        sleep_fn=lambda _: None,
    )
    assert res["action"] == "verification_failed"
    assert res["deleted"] is False
    assert res["should_pause_trigger"] is False
    assert colab.deleted == []


def test_checker_report_conflict_aborts_without_overwrite_or_delete(tmp_path: Path) -> None:
    jobs = cq.build_default_24h_queue_jobs()[:1]
    job_file = _make_job_file(tmp_path, jobs=jobs)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True)
    (reports_dir / "E0_seed42_summary.json").write_text('{"different": true}\n', encoding="utf-8")
    files = _completed_artifacts(jobs[0])
    files[f"stage1/queues/{QUEUE_ID}/queue_done.json"] = json.dumps(
        {
            "queue_id": QUEUE_ID,
            "runtime_name": RUNTIME_NAME,
            "finished_at_utc": FINISHED_AT,
            "stop_reason": "all_completed",
            "all_completed": True,
            "jobs": [{"run_name": "E0_seed42", "status": "completed", "returncode": 0, "completed": True}],
        }
    ).encode("utf-8")
    colab = FakeColab([RUNTIME_NAME])
    res = checker.run_queue_check(
        job_file=job_file,
        expected_runtime_name=RUNTIME_NAME,
        expected_queue_id=QUEUE_ID,
        reports_dir=reports_dir,
        reclaim=True,
        colab_client=colab,
        hf_client=FakeHF(files),
        sleep_fn=lambda _: None,
    )
    assert res["action"] == "report_conflict_abort"
    assert res["deleted"] is False
    assert res["should_pause_trigger"] is False
    assert colab.deleted == []
    assert (reports_dir / "E0_seed42_summary.json").read_text(encoding="utf-8") == '{"different": true}\n'


def test_checker_local_job_identity_mismatch(tmp_path: Path) -> None:
    job_file = _make_job_file(tmp_path, runtime_name=OTHER_RUNTIME)
    colab = FakeColab([RUNTIME_NAME])
    res = checker.run_queue_check(
        job_file=job_file,
        expected_runtime_name=RUNTIME_NAME,
        expected_queue_id=QUEUE_ID,
        reports_dir=tmp_path / "reports",
        reclaim=True,
        colab_client=colab,
        hf_client=FakeHF({}),
        sleep_fn=lambda _: None,
    )
    assert res["action"] == "local_job_identity_mismatch"
    assert res["deleted"] is False
    assert colab.deleted == []


def test_checker_target_already_absent_archives_completed_and_leaves_others(tmp_path: Path) -> None:
    jobs = cq.build_default_24h_queue_jobs()[:2]
    job_file = _make_job_file(tmp_path, jobs=jobs)
    reports_dir = tmp_path / "reports"
    files = _completed_artifacts(jobs[0])
    colab = FakeColab([OTHER_RUNTIME])
    res = checker.run_queue_check(
        job_file=job_file,
        expected_runtime_name=RUNTIME_NAME,
        expected_queue_id=QUEUE_ID,
        reports_dir=reports_dir,
        reclaim=True,
        colab_client=colab,
        hf_client=FakeHF(files),
        sleep_fn=lambda _: None,
    )
    assert res["action"] == "target_already_absent"
    assert res["deleted"] is False
    assert res["should_pause_trigger"] is True
    assert colab.deleted == []
    assert colab.runtimes == [OTHER_RUNTIME]
    assert (reports_dir / "E0_seed42_summary.json").is_file()


# ---------------------------------------------------------------------------
# Permanent non-kill guard, --keep-attached, custom experiments & local_queue
# ---------------------------------------------------------------------------


def test_launch_soft_timeout_after_step1_preserves_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-999", endpoint="ep")
    msgs = [
        _stream_msg('QUEUE_EVENT:{"event":"job_started","run_name":"E0_seed42","experiment_id":"E0","pid":777}\n'),
        _stream_msg("[step      1/11445] loss=10.5372 grad=7.87 lr=2.18e-06 tok/s=2,173 vram=11.56/39.5GB (headroom=70.7%)\n"),
    ]
    rt = _FakeRuntime(msgs)
    client = _FakeLaunchClient(
        handle=handle,
        meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 30.0},
        runtime=rt,
    )
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        verify_min_step=50,
        verify_timeout_sec=0.05,
        local_output_dir=tmp_path / "out",
    )
    assert rep["assigned"] is True
    assert rep["started"] is True
    assert rep["verified_step"] == 1
    assert rep.get("verify_soft_timeout_kept_alive") is True
    assert client.deleted == []
    assert rt.stop_calls == [False]
    assert (tmp_path / "out" / "colab_queue_job.json").is_file()


def test_launch_ws_drop_after_step1_preserves_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-999", endpoint="ep")
    msgs = [
        _stream_msg("[step      1/11445] loss=10.5372 grad=7.87 lr=2.18e-06 tok/s=2,173 vram=11.56/39.5GB\n"),
    ]
    rt = _FakeRuntime(msgs)
    orig_get = rt.ws.get_iopub_msg
    ready_state = {"ok": True}
    rt.ws.connection_ready = types.SimpleNamespace(is_set=lambda: ready_state["ok"])

    def _drop_after_first(timeout: float = 1.0) -> dict[str, Any]:
        try:
            return orig_get(timeout=timeout)
        except queue.Empty:
            ready_state["ok"] = False
            raise

    rt.ws.get_iopub_msg = _drop_after_first  # type: ignore[method-assign]
    client = _FakeLaunchClient(
        handle=handle,
        meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 20.0},
        runtime=rt,
    )
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        verify_min_step=50,
        verify_timeout_sec=5.0,
        local_output_dir=tmp_path / "out",
    )
    assert rep["started"] is True
    assert rep.get("ws_dropped_after_step1") is True
    assert client.deleted == []
    assert rt.stop_calls == [False]


def test_launch_timeout_before_step1_deletes_single_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-999", endpoint="ep")
    rt = _FakeRuntime([])
    client = _FakeLaunchClient(
        handle=handle,
        meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 12.0},
        runtime=rt,
    )
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        verify_min_step=50,
        verify_timeout_sec=0.05,
        local_output_dir=tmp_path / "out",
    )
    assert rep["started"] is False
    assert rep["verified_step"] is None
    assert client.deleted == [RUNTIME_NAME]
    assert rep["teardown"]["absent_verified"] is True


def test_launch_keep_attached_reclaims_only_on_clean_queue_finish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-999", endpoint="ep")
    msgs = [
        _stream_msg('QUEUE_EVENT:{"event":"job_started","run_name":"E0_seed42","experiment_id":"E0","pid":101}\n'),
        _stream_msg("[step     50/11445] loss=6.8147 grad=1.4 lr=1.1e-4 tok/s=111,182 vram=12.48/39.5GB\n"),
        _stream_msg('QUEUE_EVENT:{"event":"queue_finished","queue_id":"q","stop_reason":"all_completed","all_completed":true}\n'),
        {"header": {"msg_type": "status"}, "parent_header": {"msg_id": "msg-123"}, "content": {"execution_state": "idle"}},
    ]
    rt = _FakeRuntime(msgs)
    client = _FakeLaunchClient(
        handle=handle,
        meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 22.0},
        runtime=rt,
    )
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        verify_min_step=50,
        keep_attached=True,
        auto_reclaim_on_finish=True,
        local_output_dir=tmp_path / "out",
    )
    assert rep["started"] is True
    assert rep["keep_attached"] is True
    assert rep["reclaim"]["absent_verified"] is True
    assert client.deleted == [RUNTIME_NAME]
    assert rt.stop_calls == [False]
    assert (tmp_path / "out" / "colab_queue_job.json").is_file()


def test_launch_keep_attached_ws_drop_preserves_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-999", endpoint="ep")
    msgs = [
        _stream_msg("[step     50/11445] loss=6.8147 grad=1.4 lr=1.1e-4 tok/s=111,182 vram=12.48/39.5GB\n"),
    ]
    rt = _FakeRuntime(msgs)
    orig_get = rt.ws.get_iopub_msg
    ready_state = {"ok": True}
    rt.ws.connection_ready = types.SimpleNamespace(is_set=lambda: ready_state["ok"])

    def _drop_after_step50(timeout: float = 1.0) -> dict[str, Any]:
        try:
            return orig_get(timeout=timeout)
        except queue.Empty:
            ready_state["ok"] = False
            raise

    rt.ws.get_iopub_msg = _drop_after_step50  # type: ignore[method-assign]
    client = _FakeLaunchClient(
        handle=handle,
        meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 22.0},
        runtime=rt,
    )
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        verify_min_step=50,
        keep_attached=True,
        auto_reclaim_on_finish=True,
        local_output_dir=tmp_path / "out",
    )
    assert rep["started"] is True
    assert rep.get("attached_detached_reason") == "ws_disconnected"
    assert client.deleted == []
    assert rt.stop_calls == [False]


def test_custom_experiments_and_local_queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import local_queue as lq

    assert lq.DEFAULT_LOCAL_EXPERIMENTS == ("E4", "E6", "E7", "E8", "E14")
    # Disjoint from recommended Colab Wave 1 lineup (E0 E1 E5 E3)
    assert set(lq.DEFAULT_LOCAL_EXPERIMENTS).isdisjoint({"E0", "E1", "E5", "E3"})

    custom_jobs = cq.build_queue_jobs_for_experiments(["e0", "e3"], seed=42)
    assert [j["run_name"] for j in custom_jobs] == ["E0_seed42", "E3_seed42"]
    assert all(j["expected_steps"] == 11445 and j["expected_tokens_seen"] == 3_000_238_080 for j in custom_jobs)

    muon_jobs = cq.build_queue_jobs_for_experiments(["E13", "E2"], seed=42, muon_lr=1e-3)
    assert "muon_lr" not in muon_jobs[0]
    assert muon_jobs[1]["muon_lr"] == 1e-3
    src_muon = cq.build_remote_queue_runner_source(
        queue_id="q_muon_test",
        runtime_name=RUNTIME_NAME,
        jobs=muon_jobs,
        assigned_epoch=1700000000.0,
    )
    ns_muon: dict[str, Any] = {}
    exec(compile(src_muon, "_kernel_queue_runner.py", "exec"), ns_muon)
    cmd_e13 = ns_muon["_build_pretrain_cmd"](muon_jobs[0], 600.0)
    cmd_e2 = ns_muon["_build_pretrain_cmd"](muon_jobs[1], 600.0)
    assert "--muon-lr" not in cmd_e13
    assert cmd_e2[cmd_e2.index("--muon-lr") + 1] == "0.001"

    cal_jobs = cq.build_queue_jobs_for_experiments(
        ["E13", "E2"], seed=42, calibrate_e2_muon_lrs=[5e-4, 1e-3, 2e-3], calibrate_e2_steps=200
    )
    assert "calibrate_muon_lrs" not in cal_jobs[0]
    assert cal_jobs[1]["calibrate_muon_lrs"] == [5e-4, 1e-3, 2e-3]
    assert cal_jobs[1]["calibrate_steps"] == 200
    src_cal = cq.build_remote_queue_runner_source(
        queue_id="q_cal_test", runtime_name=RUNTIME_NAME, jobs=cal_jobs, assigned_epoch=1700000000.0
    )
    compile(src_cal, "_kernel_queue_runner_cal.py", "exec")
    assert "_maybe_calibrate_muon_lr" in src_cal
    assert "E2_lr_calibration.json" in src_cal

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True)
    # Pre-mark E4_seed42 as locally completed
    e4_job, e6_job = cq.build_queue_jobs_for_experiments(["E4", "E6"], seed=42)
    e4_files = _completed_artifacts(e4_job)
    (reports_dir / "E4_seed42_summary.json").write_bytes(e4_files[f"{e4_job['hf_run_prefix']}/run_summary.json"])

    # Pre-populate conflicting report for E6_seed42 to verify conflict safety
    e6_summary = json.dumps(
        {
            "run_name": "E6_seed42",
            "completed": True,
            "final_step": 11445,
            "total_steps": 11445,
            "tokens_seen": 3_000_238_080,
            "hf_upload_errors": [],
            "config": {"experiment_id": "E6", "seed": 42},
        }
    ).encode("utf-8")

    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    called_runs: list[str] = []

    def _fake_subproc(*, cmd: list[str], cwd: Path, log_path: Path) -> int:
        run_name = cmd[cmd.index("--run-name") + 1]
        called_runs.append(run_name)
        rdir = cwd / "runs" / run_name
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "run_summary.json").write_bytes(e6_summary)
        (rdir / "metrics.jsonl").write_text('{"type":"train","step":11445}\n', encoding="utf-8")
        return 0

    out = lq.run_local_queue(
        jobs=[e4_job, e6_job],
        repo_root=tmp_path,
        reports_dir=reports_dir,
        status_file=tmp_path / "status.json",
        upload_hf=True,
        hf_completed_fn=lambda _repo, _job: (False, None),
        subprocess_fn=_fake_subproc,
    )
    assert called_runs == ["E6_seed42"]
    assert out["jobs"][0]["status"] == "skipped_local_completed"
    assert out["jobs"][1]["archive_status"] == "saved_and_verified"
    assert (reports_dir / "E6_seed42_summary.json").read_bytes() == e6_summary

    # Conflict check refuses to overwrite differing existing file
    (reports_dir / "E6_seed42_summary.json").write_text('{"different": true}\n', encoding="utf-8")
    st, _saved, conflicts = lq.archive_reports_conflict_safe(
        run_dir=tmp_path / "runs" / "E6_seed42",
        reports_dir=reports_dir,
        run_name="E6_seed42",
    )
    assert st == "report_conflict"
    assert "existing_conflict:E6_seed42_summary.json" in conflicts
    assert (reports_dir / "E6_seed42_summary.json").read_text(encoding="utf-8") == '{"different": true}\n'


def test_local_queue_no_compile_flag(tmp_path: Path) -> None:
    from scripts import local_queue as lq

    job = cq.build_queue_jobs_for_experiments(["E4"], seed=42)[0]
    cmd_default = lq.build_local_pretrain_cmd(job)
    cmd_no_compile = lq.build_local_pretrain_cmd(job, compile_model=False)
    assert "--compile" in cmd_default
    assert "--compile" not in cmd_no_compile

    args_default = lq.build_arg_parser().parse_args(["--experiments", "E4"])
    args_no_compile = lq.build_arg_parser().parse_args(["--experiments", "E4", "--no-compile"])
    assert args_default.no_compile is False
    assert args_no_compile.no_compile is True

    out = lq.run_local_queue(
        jobs=[job],
        repo_root=tmp_path,
        reports_dir=tmp_path / "reports",
        status_file=tmp_path / "status.json",
        upload_hf=False,
        compile_model=False,
        dry_run=True,
    )
    assert out["compile"] is False
    assert "--compile" not in out["jobs"][0]["command"]

    assert lq.parse_micro_batch_overrides(["e9=2", "E14=2"]) == {"E9": 2, "E14": 2}
    assert lq.parse_micro_batch_overrides(["E9=2,E14=2"]) == {"E9": 2, "E14": 2}


def test_launch_keep_attached_ws_auto_reconnects_and_finishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle1 = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-1", endpoint="ep")
    handle2 = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-2", endpoint="ep")

    rt1 = _FakeRuntime(
        [_stream_msg("[step     50/11445] loss=6.8147 grad=1.4 lr=1.1e-4 tok/s=111,182 vram=12.48/39.5GB\n")]
    )
    orig_get = rt1.ws.get_iopub_msg
    ready1 = {"ok": True}
    rt1.ws.connection_ready = types.SimpleNamespace(is_set=lambda: ready1["ok"])

    def _drop_after_step50(timeout: float = 1.0) -> dict[str, Any]:
        try:
            return orig_get(timeout=timeout)
        except queue.Empty:
            ready1["ok"] = False
            raise

    rt1.ws.get_iopub_msg = _drop_after_step50  # type: ignore[method-assign]

    rt2 = _FakeRuntime(
        [
            _stream_msg("[step    100/11445] loss=5.5000 grad=1.0 lr=1.5e-4 tok/s=112,000 vram=12.48/39.5GB\n"),
            _stream_msg('QUEUE_EVENT:{"event":"queue_finished","queue_id":"q","stop_reason":"all_completed","all_completed":true}\n'),
            {"header": {"msg_type": "status"}, "parent_header": {"msg_id": "msg-123"}, "content": {"execution_state": "idle"}},
        ]
    )

    class _ReconnectClient(_FakeLaunchClient):
        def __init__(self) -> None:
            super().__init__(
                handle=handle1,
                meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 10.0},
                runtime=rt1,
            )
            self.factory_calls = 0
            self.handle_refreshes = 0

        def _runtime_factory(self, _handle: Any) -> _FakeRuntime:
            self.factory_calls += 1
            return rt1 if self.factory_calls == 1 else rt2

        def get_runtime_handle(self, runtime_name: str | None = None) -> Any:
            assert runtime_name == RUNTIME_NAME
            self.handle_refreshes += 1
            return handle2

    client = _ReconnectClient()
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        verify_min_step=50,
        keep_attached=True,
        auto_reclaim_on_finish=True,
        local_output_dir=tmp_path / "out",
    )
    assert rep["started"] is True
    assert rep.get("ws_reconnect_count") == 1
    assert rep["verified_step"] == 100
    assert client.handle_refreshes == 1
    assert rep["reclaim"]["absent_verified"] is True
    assert client.deleted == [RUNTIME_NAME]
    assert rt1.stop_calls == [False]
    assert rt2.stop_calls == [False]


def test_launch_keep_attached_ws_reconnect_runtime_gone_does_not_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token_xyz")
    monkeypatch.setattr(cq, "create_repo_archive", lambda _root, dst: (dst.write_bytes(b"tarbytes"), dst)[1])
    handle1 = cq.RuntimeHandle(name=RUNTIME_NAME, url="https://example.invalid", token="tok-secret-1", endpoint="ep")
    rt1 = _FakeRuntime(
        [_stream_msg("[step     50/11445] loss=6.8147 grad=1.4 lr=1.1e-4 tok/s=111,182 vram=12.48/39.5GB\n")]
    )
    orig_get = rt1.ws.get_iopub_msg
    ready1 = {"ok": True}
    rt1.ws.connection_ready = types.SimpleNamespace(is_set=lambda: ready1["ok"])

    def _drop(timeout: float = 1.0) -> dict[str, Any]:
        try:
            return orig_get(timeout=timeout)
        except queue.Empty:
            ready1["ok"] = False
            raise

    rt1.ws.get_iopub_msg = _drop  # type: ignore[method-assign]

    class _GoneClient(_FakeLaunchClient):
        def get_runtime_handle(self, runtime_name: str | None = None) -> None:
            return None

    client = _GoneClient(
        handle=handle1,
        meta={"assigned": True, "runtime_name": RUNTIME_NAME, "gpu_assigned": "A100", "assign_elapsed_sec": 10.0},
        runtime=rt1,
    )
    rep = cq.launch_kernel_busy_queue(
        client=client,
        repo_root=tmp_path,
        gpu_candidates=["A100"],
        queue_id=QUEUE_ID,
        verify_min_step=50,
        keep_attached=True,
        auto_reclaim_on_finish=True,
        local_output_dir=tmp_path / "out",
    )
    assert rep["started"] is True
    assert rep.get("attached_detached_reason") == "runtime_gone"
    assert client.deleted == []
    assert rt1.stop_calls == [False]



