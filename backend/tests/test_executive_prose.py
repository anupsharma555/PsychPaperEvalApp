import pytest

from app.services.analysis import synthesis


def evidence(statement, index):
    anchor = f"section:body:{index}"
    return {"statement": statement, "anchor": anchor, "evidence_refs": [anchor], "confidence": 0.9}


def test_rejected_statistics_fall_back_to_a_complete_interpretation(monkeypatch):
    methods = "Investigators interviewed participants twice."
    results = "Scores improved after the second visit."
    interpretation = "Selective follow-up may explain the apparent improvement."
    damaged = "Adjusted comparisons used z.1.96 and p,0.05."
    prior = f"Discussion: {damaged} In contrast, we used regression; In contrast."
    source = {
        "methods": [evidence(methods, 1)],
        "results": [evidence(results, 2)],
        "discussion": [
            evidence(damaged, 3),
            evidence("In contrast, we used regression to adjust for age.", 4),
            evidence(interpretation, 5),
            evidence(interpretation, 6),
        ],
    }
    raw = {"sections": [
        {"section": "methods", "summary": methods},
        {"section": "results", "summary": f"{results} {results}"},
        {"section": "discussion", "summary": "Adjusted comparisons used z > 1.96 and p < 0.05."},
    ]}
    monkeypatch.setattr(synthesis.settings, "analysis_narrative_overrides_enabled", True)
    monkeypatch.setattr(synthesis, "_run_deep_json_prompt", lambda **kwargs: raw)
    trace = {}
    report = synthesis._build_executive_report(extractive_evidence=source, fallback_summary=prior, trace=trace)
    sections = trace["sections"]
    assert sections["results"]["summary_source"] == "model"
    assert sections["discussion"]["model_supplied_summary"]
    assert sections["discussion"]["summary_source"] == "fallback"
    assert sections["introduction"]["summary_source"] == "omitted"
    assert sections["methods"]["evidence_refs"] == [["section:body:1"]]
    assert methods not in str(trace)
    assert report["synthesized_sections"] == ["methods", "results"]
    assert report["overview"] == f"Methods: {methods}\nResults: {results}\nDiscussion: {interpretation}"
    discussion = next(r for r in report["sections"] if r["section"] == "discussion")
    assert [bullet["anchors"] for bullet in discussion["bullets"]] == [["section:body:5"]]
    detailed = synthesis._enrich_detailed_sections_with_executive_report(
        {"discussion": {}}, report, fallback_summary=prior
    )
    assert detailed["discussion"]["summary"] == interpretation.rstrip(".")


def test_no_usable_evidence_omits_fallback_instead_of_reprinting_damaged_text(monkeypatch):
    monkeypatch.setattr(synthesis, "_llm_executive_report_synthesis", lambda **kwargs: {})
    source = {"discussion": [
        evidence("Further research is needed.", 1),
        evidence("The study acknowledged limitations.", 2),
        evidence("The response differed significantly at p,0.05.", 3),
        {**evidence("The study confirmed a lasting effect.", 4), "is_untrusted": True},
        {"statement": "The study found no side effects."},
    ]}
    report = synthesis._build_executive_report(extractive_evidence=source, fallback_summary="Discussion: In contrast.")
    assert not report["overview"]
    assert not report["total_evidence_items"]


@pytest.mark.parametrize("stat", ["p < 0.05", "z = −1.96", "p = .03"])
def test_preserves_valid_comparisons_and_never_clips_a_qualifier(stat):
    sentence = f"The association persisted after adjustment ({stat}), but the estimate was imprecise."
    assert synthesis._executive_prose(sentence, 200) == sentence.rstrip(".")
    assert synthesis._executive_prose(sentence, len(sentence) - 5) == ""


def test_structured_abstract_survives_compaction_with_sample_flow_and_limitations(monkeypatch):
    records = [
        {"anchor": "section:body:0", "content": "Objective: Investigators examined response to exposure."},
        {"anchor": "section:body:1", "content": "Method: The analysis included 72 adults."},
        {"anchor": "section:Results:2", "content": "Exposure increased response and decreased discomfort."},
        {"anchor": "section:Results:3", "content": "Conclusions: The association warrants prospective testing."},
        {"anchor": "section:Participants:4", "content": (
            "At baseline 86 participants were assessed. The final sample for analysis included 72 adults (Table 1)."
        )},
        {"anchor": "section:Limitations:5", "content": "Cross-sectional observations cannot establish causation."},
        {"anchor": "section:Conclusion:6", "content": "Invalid material from an attachment.", "asset_kind": "supplement"},
    ]
    sources = synthesis._with_primary_sources({}, records)
    payload = synthesis._executive_report_synthesis_payload(sources)
    compact = synthesis._compact_executive_synthesis_prompt_payload(
        payload, detail_limit=0, rows_per_section=1, focus_slot_limit=0, strip_excerpts=True
    )
    assert compact["sections"]["results"][0]["statement"] == records[2]["content"]
    assert compact["sections"]["methods"][0]["evidence_refs"] == ["section:Participants:4"]
    assert len(compact["sections"]["methods"]) == 2
    assert len(compact["sections"]["conclusion"]) == 1
    monkeypatch.setattr(synthesis, "_llm_executive_report_synthesis", lambda **kwargs: {})
    report = synthesis._build_executive_report(extractive_evidence=sources, fallback_summary="")
    assert "86 participants were assessed" in report["overview"]
    assert "72 adults" in report["overview"]
    assert "cannot establish causation" in report["overview"]
    model_output = {"sections": [
        {"section": "methods", "summary": "At baseline 86 participants were assessed."},
        {"section": "results", "summary": records[2]["content"]},
        {"section": "discussion", "summary": records[5]["content"]},
    ]}
    normalized = synthesis._normalize_llm_executive_report(
        model_output, fallback_report=report, support_payload=compact
    )
    assert "methods" not in normalized["synthesized_sections"]
    assert "72 adults" in normalized["overview"]


def test_single_abstract_and_author_conclusion_outrank_tuning_details_and_fragments(monkeypatch):
    records = [
        {"anchor": "abstract", "content": (
            "We studied conversational behavior. We collected 14k annotated responses. "
            "Results show that engagement remained unchanged across 36k exchanges."
        )},
        {"anchor": "section:Conclusion:7", "content": "The model identifies distinct response patterns."},
    ]
    sources = synthesis._with_primary_sources({
        "methods": [evidence("The training batch size was eight.", 4)],
        "conclusion": [evidence("The objective function for this model is.", 6)],
    }, records)
    monkeypatch.setattr(synthesis, "_llm_executive_report_synthesis", lambda **kwargs: {})
    report = synthesis._build_executive_report(extractive_evidence=sources, fallback_summary="")
    assert "14k annotated responses" in report["overview"]
    assert "36k exchanges" in report["overview"]
    assert "The model identifies distinct response patterns" in report["overview"]
    assert "objective function" not in str(report)
    assert synthesis._quantities("14k responses") == synthesis._quantities("14,000 responses")
    assert synthesis._quantities("14k responses") != synthesis._quantities("14 responses")


def test_separate_dataset_denominators_and_performance_survive_prompt_compaction():
    records = [
        {"anchor": "section:Dataset:2", "content": "The cohort included 85 participants."},
        {"anchor": "section:Results:8", "content": "The classifier achieved 87% accuracy."},
        {"anchor": "section:Independent dataset:12", "content": "We included 310 subjects."},
        {"anchor": "section:External validation:13", "content": "The classifier achieved 70% accuracy."},
        {"anchor": "section:Related work:1", "content": "Another model achieved 99% accuracy."},
    ]
    e = synthesis._with_primary_sources({}, records)
    payload = synthesis._executive_report_synthesis_payload(e)
    text = synthesis._executive_report_synthesis_prompt_text(payload, max_chars=1300)
    for number in ("85", "310", "87%", "70%"):
        assert number in text
    assert "99%" not in text


def test_validate_only_displayed_sentences_and_require_visible_denominator(monkeypatch):
    methods = "The final analytic sample comprised 47 participants."
    results = "Symptoms declined by 12% after treatment."
    evidence_row = {**evidence(methods, 1), "primary_source": "sample"}
    support = {"sections": {"methods": [evidence_row], "results": [evidence(results, 2)]}}
    fallback = {"sections": [{"section": k, "bullets": []} for k in support["sections"]]}
    monkeypatch.setitem(synthesis.EXEC_REPORT_SECTION_SUMMARY_MAX_CHARS, "methods", len(methods))
    raw = {"sections": [
        {"section": "methods", "summary": methods + " An unsupported 99 people dropped out."},
        {"section": "results", "summary": results},
    ]}

    def normalize():
        return synthesis._normalize_llm_executive_report(raw, fallback_report=fallback, support_payload=support)

    assert normalize()["overview"] == f"Methods: {methods}\nResults: {results}"
    raw["sections"][0]["summary"] = methods.replace("47", "99")
    assert not normalize()
    raw["sections"][0]["summary"] = "The analytic sample comprised participants. " + methods
    assert not normalize()


def test_sample_flow_survives_a_caption_with_a_numbered_instrument():
    records = [
        {"anchor": "abstract", "content": "Methods: Visitors were randomly assigned to two questionnaires. "
         "Results: Of the visitors who viewed a survey (n=1,254), 627 participants were randomized to each arm."},
        {"anchor": "section:Participants:1", "content": "Web page 3: after scale X-8, participants saw a sample response."},
        {"anchor": "section:Sample characteristics:2", "content":
         "Among visitors who submitted a response (n=687), 32% left early. "
         "Among those who engaged (n=436), 34% clicked an item."},
    ]
    primary = synthesis._with_primary_sources({}, records)
    samples = [r["statement"] for r in primary["methods"] if r["primary_source"] == "sample"]
    text = " ".join(samples)
    assert all(n in text for n in ["1,254", "687", "436"])
    assert "X-8" not in text
    assert not synthesis._sample_sentences(["After scale X-8, participants saw a sample response."], "")
    assert not synthesis._executive_prose("The supplied excerpt is incomplete.", 300)
