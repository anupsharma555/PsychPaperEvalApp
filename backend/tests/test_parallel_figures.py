from contextvars import Context
import json
from threading import Event, Lock, get_ident

from PIL import Image
import pytest

from app.services.analysis import figure_analysis as figures, llm, openai_usage


def _chunks(path, count):
    return [
        {
            "anchor": f"F{i}",
            "meta": json.dumps({
                "path": str(path),
                "caption": f"Figure {i}. Scores improved by {i} points after treatment.",
                "ocr_text": "Group scores by treatment",
            }),
        }
        for i in range(1, count + 1)
    ]


def _run(chunks):
    def analyze():
        openai_usage.set_usage_context(job_id=111, document_id=222, stage="figure")
        return figures.analyze_figures(chunks)

    return Context().run(analyze)


@pytest.fixture
def image_path(monkeypatch, tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (40, 30), "white").save(path)
    monkeypatch.setattr(llm.settings, "llm_provider", "openai")
    monkeypatch.setattr(llm.settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(llm.settings, "openai_api_mode", "responses")
    monkeypatch.setattr(llm.settings, "openai_usage_guardrails_enabled", True)
    monkeypatch.setattr(llm.settings, "openai_usage_log_path", tmp_path / "usage.jsonl")
    monkeypatch.setattr(llm.settings, "analysis_max_figures", 8)
    monkeypatch.setattr(llm, "_openai_api_key", lambda: "mock")
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: pytest.fail("unexpected network request"))
    llm.reset_model_usage_counters()
    yield path
    llm.reset_model_usage_counters()


class _Response:
    def __init__(self, anchor):
        self.anchor = anchor

    def raise_for_status(self):
        pass

    def json(self):
        packet = {
            "anchor": self.anchor,
            "statement": f"Scores improved by {self.anchor[1:]} points.",
            "evidence_refs": [self.anchor],
            "category": "stats",
            "confidence": 0.95,
        }
        return {
            "output_text": json.dumps({"evidence_packets": [packet]}),
            "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        }


@pytest.mark.skipif(openai_usage.fcntl is None, reason="concurrent reservations require ledger file locking")
def test_out_of_order_requests_preserve_order_context_and_usage(image_path, monkeypatch):
    first_started = Event()
    released = Event()
    lock = Lock()
    active = peak = 0
    finished = []

    def post(url, *, json, **kwargs):
        nonlocal active, peak
        prompt = json["input"][0]["content"][0]["text"]
        anchor = prompt.split("Anchor: ")[1].splitlines()[0]
        with lock:
            active += 1
            peak = max(peak, active)
        if anchor == "F1":
            first_started.set()
            if not released.wait(3):
                pytest.fail("second request did not overlap the first")
        elif anchor == "F2" and not first_started.wait(3):
            pytest.fail("first request did not start")
        with lock:
            finished.append(anchor)
            active -= 1
        if anchor == "F2":
            released.set()
        return _Response(anchor)

    monkeypatch.setattr(llm.httpx, "post", post)
    chunks = _chunks(image_path, 5)
    chunks.insert(1, {"anchor": "skip", "meta": '{"source":"page_raster_fallback"}'})
    result = _run(chunks)
    assert peak == 2 and finished[:2] == ["F2", "F1"]
    packets = result["evidence_packets"]
    assert [p["anchor"] for p in packets] == ["F1", "F2", "F3", "F4", "F5"]
    assert all(f"Figure {i}." in p["source_excerpt"] for i, p in enumerate(packets, 1))
    diagnostics = result["diagnostics"]
    assert diagnostics["chunks_considered"] == 6
    assert diagnostics["vision_calls"] == diagnostics["vision_success"] == 5
    assert diagnostics["vision_skipped"] == {"page_raster_fallback": 1}
    assert len(diagnostics["prompt_chars"]) == 5
    totals = openai_usage.summarize_openai_usage(job_id=111, document_id=222)
    assert totals["by_stage"]["figure"]["calls"] == 5
    assert totals["total_tokens"] == llm.snapshot_model_usage_counters()["openai_total_tokens"] == 90
    entries = [json.loads(r) for r in llm.settings.openai_usage_log_path.read_text().splitlines()]
    assert len(entries) == 10
    assert all((e["job_id"], e["document_id"], e["stage"]) == (111, 222, "figure") for e in entries)


def test_budget_refusal_prevents_another_pair_or_fallback(image_path, monkeypatch):
    sent = []
    monkeypatch.setattr(llm.settings, "openai_max_calls_per_run", 1)
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: sent.append(1) or _Response("F1"))
    with pytest.raises(openai_usage.OpenAIBudgetExceeded, match="call cap"):
        _run(_chunks(image_path, 5))
    assert len(sent) == 1
    assert llm.snapshot_model_usage_counters()["vision_calls"] == 2
    assert openai_usage.summarize_openai_usage(job_id=111)["calls"] == 1


def test_vision_error_falls_back_once_and_caption_only_stays_in_place(image_path, monkeypatch):
    chunks = _chunks(image_path, 4)
    chunks[1]["meta"] = json.dumps({"caption": "Figure 2. Scores improved by 2 points after treatment."})
    chunks[3]["meta"] = json.dumps({"path": str(image_path), "caption": "Figure 4. Scores improved by 4 points."})
    prompts = []
    ocr_attempts = []

    def failed_vision(*args, **kwargs):
        raise RuntimeError("vision unavailable")

    def text(prompt, system):
        prompts.append(prompt)
        if "Anchor: F3" in prompt:
            raise RuntimeError("OCR unavailable")
        return _Response("F1" if "Anchor: F1" in prompt else "F2").json()["output_text"]

    monkeypatch.setattr(figures, "chat_with_images", failed_vision)
    monkeypatch.setattr(figures, "chat_text_fast", text)
    monkeypatch.setattr(figures, "_safe_ocr_text", lambda path: ocr_attempts.append(path) or "")
    result = _run(chunks)
    diag = result["diagnostics"]
    assert diag["vision_calls"] == diag["vision_failures"] == 3
    assert diag["caption_only_calls"] == diag["caption_only_success"] == 1
    assert diag["ocr_fallback_calls"] == 2 and diag["ocr_fallback_success"] == 1
    assert len(ocr_attempts) == 1
    assert len(prompts) == 3 and len(diag["prompt_chars"]) == 6
    assert [p["anchor"] for p in result["evidence_packets"]] == ["F1", "F2", "F3", "F4"]
    assert "vision_and_ocr_llm_failed" in result["evidence_packets"][2]["quality_flags"]
    assert "vision_llm_failed" in result["evidence_packets"][3]["quality_flags"]


@pytest.mark.parametrize("provider", ["local", "openai"])
def test_local_or_unlocked_ledger_runs_on_caller_thread(image_path, monkeypatch, provider):
    monkeypatch.setattr(llm.settings, "llm_provider", provider)
    monkeypatch.setattr(llm.settings, "analysis_local_evidence_first_enabled", False)
    monkeypatch.setattr(llm.settings, "analysis_local_figure_caption_first_enabled", False)
    if provider == "openai":
        monkeypatch.setattr(openai_usage, "fcntl", None)
    seen = []
    monkeypatch.setattr(figures, "chat_with_images", lambda *a, **k: seen.append(get_ident()) or "{}")
    result = _run(_chunks(image_path, 3))
    assert seen == [get_ident()] * 3
    assert [p["finding_id"] for p in result["evidence_packets"]] == [f"figure-extractive-{i}" for i in range(1, 4)]
