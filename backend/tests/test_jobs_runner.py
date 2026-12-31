from __future__ import annotations

from pathlib import Path

from app.services import jobs
from app.services import pipeline


def test_diagnostic_server_cleanup_leaves_desktop_workers_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("PAPER_EVAL_ROOT", str(tmp_path))
    monkeypatch.setenv("PAPER_EVAL_BACKEND_PORT", "8000")
    desktop = jobs._worker_pid_file()
    desktop.parent.mkdir()
    desktop.write_text('{"workers": []}')
    monkeypatch.setenv("PAPER_EVAL_BACKEND_PORT", "8765")
    diagnostic = jobs._worker_pid_file()
    diagnostic.write_text('{"workers": []}')
    jobs._cleanup_orphan_workers()
    assert desktop.exists() and not diagnostic.exists()
    monkeypatch.delenv("PAPER_EVAL_BACKEND_PORT")
    assert jobs._worker_pid_file() == desktop


def test_job_runner_init_does_not_recover_jobs(monkeypatch) -> None:
    def fail_recovery() -> int:
        raise AssertionError("job recovery should not run during construction")

    monkeypatch.setattr(jobs, "_recover_stale_running_jobs", fail_recovery)

    runner = jobs.JobRunner()

    assert runner.status()["stale_jobs_recovered"] == 0


def test_pipeline_job_execution_lock_blocks_duplicate_runner(monkeypatch, tmp_path) -> None:
    def fake_artifacts_dir(document_id: int) -> Path:
        return tmp_path / f"doc_{document_id}" / "artifacts"

    monkeypatch.setattr(pipeline, "artifacts_dir", fake_artifacts_dir)

    first = pipeline._acquire_job_execution_lock(17, 23)
    assert first is not None
    try:
        assert pipeline._acquire_job_execution_lock(17, 23) is None
    finally:
        pipeline._release_job_execution_lock(first)

    second = pipeline._acquire_job_execution_lock(17, 23)
    assert second is not None
    pipeline._release_job_execution_lock(second)
