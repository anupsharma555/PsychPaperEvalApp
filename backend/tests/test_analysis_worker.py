from __future__ import annotations

from contextvars import Context
import json
import multiprocessing as mp
import os
from time import sleep

import pytest

from app.services.analysis import openai_usage, reconcile, runner, synthesis
from app.services.analysis.worker import run_worker


def _report(size: int) -> dict:
    return {"text": "x" * size, "context": openai_usage.current_usage_context()}


def _crash() -> dict:
    os._exit(17)


def _hang() -> dict:
    sleep(30)
    return {}


@pytest.mark.parametrize("size,stage", [(256, "reconcile"), (524288, "synthesis")])
def test_spawned_worker_returns_full_report_and_job_context(size, stage):
    def run():
        openai_usage.set_usage_context(job_id=31, document_id=14, stage=stage)
        return run_worker(_report, size, timeout_seconds=8)

    result = Context().run(run)
    assert result.payload == {
        "text": "x" * size,
        "context": {"job_id": 31, "document_id": 14, "stage": stage},
    }
    assert result.exitcode == 0
    assert not result.timed_out
    assert result.timings["task_seconds"] >= 0
    assert result.timings["transfer_seconds"] >= 0


def test_spawned_worker_distinguishes_crash_from_timeout_and_reaps_both():
    children_before = set(mp.active_children())
    crashed = run_worker(_crash, timeout_seconds=8)
    assert crashed.exitcode == 17 and not crashed.timed_out and not crashed.payload
    timed_out = run_worker(_hang, timeout_seconds=0.3)
    assert timed_out.timed_out and not timed_out.payload
    assert not set(mp.active_children()) - children_before


def test_hosted_text_timeout_does_not_repeat_paid_work(monkeypatch):
    calls = []

    def timeout(*args, **kwargs):
        calls.append(args)
        return {}, {}, "timeout"

    def fallback(chunks, *, force_llm_enabled):
        assert force_llm_enabled is False
        return {"analysis_notes": []}

    monkeypatch.setattr(runner.settings, "llm_provider", "openai")
    monkeypatch.setattr(runner.settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(runner.settings, "analysis_text_llm_enabled", True)
    monkeypatch.setattr(runner.settings, "analysis_text_subprocess_guard_enabled", True)
    monkeypatch.setattr(runner.settings, "analysis_local_text_subprocess_retry_enabled", True)
    monkeypatch.setattr(runner, "_run_analysis_subprocess", timeout)
    monkeypatch.setattr(runner, "analyze_text", fallback)
    _, _, reason = Context().run(runner._analyze_text_guarded, [{"content": "text"}])
    assert reason == "subprocess_fallback:timeout"
    assert len(calls) == 1


@pytest.mark.parametrize("response,accepted", [("", False), ("invalid", False), ("{}", False), ("valid", True)])
def test_hosted_report_uses_one_grounded_synthesis_pass(monkeypatch, response, accepted):
    methods = "Investigators followed 80 participants for 12 weeks."
    results = "The mean score decreased by 3.5 points after 12 weeks."
    rows = [{"section": "methods", "summary": methods}, {"section": "results", "summary": results}]
    calls = []

    def fake_chat(prompt, system):
        calls.append(system)
        return json.dumps({"sections": rows}) if response == "valid" else response

    monkeypatch.setattr(synthesis.settings, "llm_provider", "openai")
    monkeypatch.setattr(synthesis.settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(synthesis.settings, "analysis_narrative_overrides_enabled", True)
    monkeypatch.setattr(synthesis.settings, "analysis_narrative_overrides_subprocess_guard_enabled", True)
    monkeypatch.setattr(synthesis.settings, "analysis_section_verifier_enabled", False)
    monkeypatch.setattr(synthesis.settings, "analysis_section_extraction_enabled", True)
    monkeypatch.setattr(synthesis.settings, "analysis_openai_section_extraction_enabled", False)
    monkeypatch.setattr(synthesis, "chat_text_deep", fake_chat)
    packets = [
        {
            "statement": row["summary"],
            "section_label": row["section"],
            "anchor": f"section:{row['section']}:1",
            "evidence_refs": [f"section:{row['section']}:1"],
            "confidence": 0.95,
            "section_confidence": 0.95,
            "category": row["section"],
        }
        for row in rows
    ]
    summary = synthesis.synthesize_report({"evidence_packets": packets}, {}, {}, {}, {})
    assert calls == [synthesis.EXECUTIVE_REPORT_SYNTHESIS_SYSTEM]
    assert summary["section_diagnostics"]["narrative_synthesis_applied"] is accepted
    assert summary["section_diagnostics"]["narrative_synthesis_usage"]["parsed_outputs"] == int(accepted)
    if accepted:
        assert summary["executive_report"]["synthesized_sections"] == ["methods", "results"]
        assert summary["executive_summary"] == summary["executive_report"]["overview"]


def test_hosted_budget_failure_stops_deep_work(monkeypatch):
    def blocked(prompt, system):
        raise openai_usage.OpenAIBudgetExceeded("Monthly limit")

    monkeypatch.setattr(synthesis.settings, "llm_provider", "openai")
    monkeypatch.setattr(synthesis.settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(synthesis, "chat_text_deep", blocked)
    monkeypatch.setattr(reconcile, "chat_text_deep", blocked)
    with pytest.raises(openai_usage.OpenAIBudgetExceeded):
        synthesis._run_deep_json_prompt(prompt="test", system_prompt="test", timeout_seconds=10, guard_enabled=True)
    with pytest.raises(openai_usage.OpenAIBudgetExceeded):
        reconcile._run_reconcile_prompt("test")


@pytest.mark.parametrize("value", ["3.2%", "-3.2 mg", "-3.2", "-3.8%"])
def test_generated_results_cannot_change_signed_estimate_or_supply_their_own_evidence(value):
    source = "The observed change in score was −3.2% after treatment."
    fabricated = source.replace("−3.2%", value)
    raw = {"sections": [
        {"section": "introduction", "summary": "We evaluated maintenance therapy in adults."},
        {"section": "methods", "summary": "Participants completed a questionnaire at baseline."},
        {"section": "results", "summary": fabricated, "central_finding": fabricated},
    ]}
    fallback = {"sections": [
        {"section": row["section"], "bullets": [{"text": row["summary"], "anchors": ["section:1"]}]}
        for row in raw["sections"][:2]
    ]}
    support = {"sections": {"results": [{"statement": source, "evidence_refs": ["section:results:1"]}]}}
    report = synthesis._normalize_llm_executive_report(raw, fallback_report=fallback, support_payload=support)
    result = next(row for row in report["sections"] if row["section"] == "results")
    assert not result["summary"]
    assert "central_finding" not in result
    assert synthesis._executive_section_payload_supports("results", source.replace("−", "-"), support)
