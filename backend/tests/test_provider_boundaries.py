from contextvars import Context

import pytest
from fastapi import HTTPException

from app.api.routes import _check_submission_provider, _report_provider
from app.core.config import load_settings, pin_worker_provider, settings
from app.services.analysis import openai_usage as usage


def test_auto_pins_local_for_workers_even_if_project_key_appears(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.setenv("OPENAI_API_CALLS_ENABLED", "true")
    monkeypatch.setenv("PSYCHPAPER_OPENAI_API_KEY", "unrelated-shell-value")
    local = load_settings(tmp_path)
    assert local.llm_provider_normalized == "local" and not local.openai_configured
    pin_worker_provider(local)
    path = tmp_path / "secrets" / "openai.env"
    path.parent.mkdir()
    path.write_text("PSYCHPAPER_OPENAI_API_KEY=synthetic-project-value\n")
    path.chmod(0o600)
    assert load_settings(tmp_path).llm_provider_normalized == "local"


def test_project_key_is_private_and_scope_is_pinned(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_CALLS_ENABLED", "true")
    monkeypatch.setenv("OPENAI_USAGE_GUARDRAILS_ENABLED", "false")
    monkeypatch.setenv("PSYCHPAPER_OPENAI_API_KEY", "unrelated-shell-value")
    with pytest.raises(ValueError, match="requires"):
        load_settings(tmp_path)
    path = tmp_path / "secrets" / "openai.env"
    path.parent.mkdir()
    path.write_text("PSYCHPAPER_OPENAI_API_KEY=synthetic-project-value\nOPENAI_API_CALLS_ENABLED=false\n")
    path.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        load_settings(tmp_path)
    path.chmod(0o600)
    config = load_settings(tmp_path)
    assert config.resolved_openai_api_key == "synthetic-project-value"
    assert config.resolved_openai_api_key not in repr(config)
    assert config.resolved_openai_api_key not in config.model_dump_json()
    assert config.openai_base_url == "https://api.openai.com/v1"
    assert config.openai_usage_guardrails_enabled
    pin_worker_provider(config)
    path.write_text("")
    with pytest.raises(ValueError, match="requires"):
        load_settings(tmp_path)


def test_hosted_submission_requires_provider_and_local_origin(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(settings, "psychpaper_openai_api_key", "synthetic-project-value")
    for header, origin, code in [(None, None, 409), ("openai", "https://example.org", 403)]:
        with pytest.raises(HTTPException) as err:
            _check_submission_provider(header, origin)
        assert err.value.status_code == code
    _check_submission_provider("openai", "tauri://localhost")
    _check_submission_provider("openai", "http://127.0.0.1:8000")
    assert _report_provider({}, {"diagnostics": {"local_gpu": {"local_gpu_mode": "gpu_active"}}}) == "local"
    monkeypatch.setattr(settings, "llm_provider", "local")
    assert _report_provider({}, {"diagnostics": {"provider": "openai"}}) == "openai"


def test_monthly_limit_includes_unknown_usage_across_jobs(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(settings, "openai_usage_log_path", tmp_path / "ledger")
    monkeypatch.setattr(settings, "openai_max_cost_per_month_usd", 0.01)
    args = dict(model="gpt-6.1-terra", modality="ocr", estimated_input_tokens=1000, max_output_tokens=1000)
    with pytest.raises(usage.OpenAIBudgetExceeded, match="Missing job"):
        Context().run(lambda: usage.reserve_openai_call(**args))
    usage.set_usage_context(job_id=801, document_id=88, stage="ocr")
    rid = usage.reserve_openai_call(**args)
    row = usage.record_openai_result(reservation_id=rid, model=args["model"], modality="ocr", usage={})
    assert row["status"] == "uncertain"
    usage.set_usage_context(job_id=802, document_id=89, stage="ocr")
    with pytest.raises(usage.OpenAIBudgetExceeded, match="monthly"):
        usage.reserve_openai_call(**args)
    assert usage.parse_openai_usage({"prompt_tokens": 42, "completion_tokens": 16})["total_tokens"] == 58


def test_truncated_transcript_is_billed_but_never_returned(monkeypatch, tmp_path):
    from app.services.analysis import llm

    class Truncated:
        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "incomplete", "output_text": "partial",
                    "usage": {"input_tokens": 1000, "output_tokens": 2400}}

    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(settings, "psychpaper_openai_api_key", "test-only")
    ledger = tmp_path / "ledger"
    monkeypatch.setattr(settings, "openai_usage_log_path", ledger)
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **kw: Truncated())
    usage.set_usage_context(job_id=804, document_id=91, stage="ocr")
    with pytest.raises(RuntimeError, match="did not complete"):
        llm._openai_completion(model="gpt-6.1-terra", messages=[], temperature=0, modality="ocr", max_tokens=2400)
    assert usage.summarize_openai_usage(job_id=804)["estimated_cost_usd"] == pytest.approx(0.013)
    assert '"unusable"' in ledger.read_text()
    assert "partial" not in ledger.read_text()
