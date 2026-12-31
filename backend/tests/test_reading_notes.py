from app.services.analysis.reading_notes import add_reading_notes, add_sample_details
from app.services.analysis.synthesis import _attach_v1_compat_fields
from app.services.report_retention import _render_saved_html, _render_saved_markdown


def test_explanations_appear_once_with_their_section_and_survive_save():
    intro = {"section": "introduction", "summary": "The trial used the TIS-6."}
    results = {"section": "results", "summary": "The odds ratio was 0.72 (95% CI 0.42–1.07)."}
    conclusion = {"section": "conclusion", "summary": "The TIS-6 odds ratio was imprecise."}
    report = {"sections": [intro, results, conclusion]}
    records = [{"anchor": "section:Measures:1", "content": "We used the Trial Intake Scale-6 (TIS-6)."}]
    add_reading_notes(report, records)
    assert intro["key_terms"] == [
        {"term": "TIS-6", "explanation": "Trial Intake Scale-6", "anchor": "section:Measures:1"}
    ]
    assert [r["term"] for r in results["key_terms"]] == ["Odds ratio (OR)", "Confidence interval (CI)"]
    assert "key_terms" not in conclusion
    payload = {"summary_json": _attach_v1_compat_fields({
        "executive_report": report, "executive_summary": results["summary"],
    })}
    for render in [_render_saved_html, _render_saved_markdown]:
        text = render(payload)
        assert "Trial Intake Scale-6" in text and "higher odds" in text
        assert "0.72 (95% CI 0.42–1.07)" in text


def test_no_invented_ambiguous_or_redundant_expansions():
    row = {"section": "methods", "summary": "Items A OR B, ABC, TS and Total Score (TS) were recorded."}
    records = [
        {"anchor": "a", "content": "Active Brain Circuit (ABC). Alternative Base Case (ABC)."},
        {"anchor": "b", "content": "The Total Score (TS) was recorded."},
        {"anchor": "c", "content": "Outer Region (OR) was excluded.", "is_untrusted": True},
    ]
    add_reading_notes({"sections": [row]}, records)
    assert "key_terms" not in row


def test_stage_totals_have_anchors_and_do_not_sum_subgroups_or_repeat_counts():
    methods = {"section": "methods", "summary": "Of 1200 visitors, 650 and 550 received different letters."}
    executive = {"sections": [methods]}
    sources = [
        {"anchor": "section:Participants:1", "primary_source": "sample", "statement":
         "Among visitors who entered screening (n=1,200), 40% left. "
         "Among visitors who completed screening (n=720), 50% responded."},
        {"primary_source": "sample", "statement": "Among visitors who responded (n=360), 80% stayed."},
        {"anchor": "section:Other:5", "is_untrusted": True, "primary_source": "sample",
         "statement": "Among visitors who responded (n=450), 84% stayed."},
    ]
    add_sample_details(executive, sources)
    assert methods["sample_details"] == [
        {"group": "Visitors who completed screening", "count": "720", "anchor": "section:Participants:1"}
    ]
    for render in (_render_saved_markdown, _render_saved_html):
        text = render({"summary_json": {"executive_report": executive, "executive_summary": methods["summary"]}})
        assert "Visitors who completed screening — 720" in text
