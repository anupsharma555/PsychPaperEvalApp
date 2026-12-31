import pytest

from app.api.routes import _sanitize_summary_payload, _scientific_detail_card
from app.services.analysis import synthesis
from app.services.analysis.reader import reader_artifact


def test_raw_table_row_is_evidence_only_even_with_a_results_label():
    row = {"section_label": "results", "evidence_refs": ["table:T4"],
           "statement": "Table row reports learning rate: 1€; Diserete-unifom; €-5."}
    actual = {**row, "statement": "The final table row reports a mean decrease of 3.5 points."}
    assert _scientific_detail_card([row, actual]) == _scientific_detail_card([actual])
    assert _scientific_detail_card([actual])
    assert reader_artifact("Table: " + row["statement"])
    assert _sanitize_summary_payload({"key_findings": [row["statement"]]})["key_findings"] == []


def test_reader_prefers_whole_results_and_keeps_original_evidence():
    finding = "The study found no difference. The confidence interval was wide."
    debris = "A score is defined by X = Σ (q − μ), t=1, indexed by group."
    table = "Table: Extracted Table 7 content reports caption: Appendix. columns: ??; %; €."
    evidence = [{"statement": debris, "evidence_refs": ["section:Methods:2"]}]
    report = {
        "executive_report": {"sections": [{"section": "results", "summary": finding}]},
        "key_findings": ["Index Terms—measurement, sample", table],
        "scientific_details": evidence,
        "extractive_evidence": {"results": evidence},
        "presentation_evidence": {"results": evidence},
        "sections_compact": {"results": evidence},
        "sections": {"results": {"items": evidence}},
    }
    assert synthesis._attach_v1_compat_fields(dict(report))["key_findings"] == [finding]
    view = _sanitize_summary_payload(report)
    assert view["key_findings"] == [finding]
    assert view["extractive_evidence"]["results"][0]["statement"] == debris
    assert view["presentation_evidence"]["results"] == view["sections_compact"]["results"] == []
    assert view["sections"]["results"]["items"] == []
    assert not _scientific_detail_card(evidence)
    assert reader_artifact(table)


@pytest.mark.parametrize("statement", [
    "The estimate was negative (β = −0.7, 95% CI −1.0 to −0.4).",
    "The difference was not significant, t(12) = 1.08, p = 0.30.",
    "The adjusted odds ratio was 1.1 (95% CI 0.8–1.4).",
    "Costs fell from €120 to €95 per month.",
])
def test_valid_results_survive_reader_filter(statement):
    assert not reader_artifact(statement, "results")


def test_human_genotype_comparisons_and_preclinical_work_do_not_trigger_trial_safety_flags():
    kind = synthesis._infer_paper_type({"text_chunk_records": [{"content":
        "Genotype frequencies in patients and healthy controls were compared using a PCR assay."}]})
    assert kind == "observational study"
    for label in (kind, "laboratory/preclinical study"):
        assert "safety_or_adverse_events" not in {
            r["slot_key"] for r in synthesis._active_synthesis_focus_rules(label)
        }
        assert not synthesis._critical_missing_synthesis_focus_slots(
            paper_type=label, focus_slots=[{"slot_key": "safety_or_adverse_events", "status": "missing"}],
        )


def test_objective_and_explicit_constraints_in_unstructured_sections():
    source = synthesis._with_primary_sources({}, [
        {"anchor": "section:Introduction:3", "content":
         "The aim of the present study was to assess whether attendance predicted outcomes."},
        {"anchor": "section:Discussion:12", "content":
         "The current study had some limitations. First, the sample came from only one site."},
    ])
    assert "attendance" in source["introduction"][0]["statement"]
    assert source["discussion"][0]["statement"] == "First, the sample came from only one site."


def test_review_gives_distinct_topics_space_without_inventing_a_cohort():
    records = [{"anchor": "abstract", "content": "We review approaches across diagnoses."}]
    for i, topic in enumerate(["Shared features", "Age", "Age", "Clinical interpretation"]):
        records.append({"anchor": f"section:{topic}:{i}", "content":
                        f"Earlier studies found that the measure changed in group {i}."})
    evidence = synthesis._with_primary_sources({}, records)
    assert synthesis._infer_paper_type({"text_chunk_records": records}) == "review"
    assert synthesis._infer_paper_type({"sections": evidence}) == "review"
    assert [s["anchor"] for s in evidence["results"]] == [
        "section:Shared features:0", "section:Age:1", "section:Clinical interpretation:3",
    ]


def test_display_limit_does_not_discard_evidence_or_allow_unsupported_counts():
    source = ("The investigators studied a small sample of 80 adults at one hospital using the same "
              "outcome measure in every comparison, and only participants returning for an interview "
              "were assessed for the primary outcome, which may limit generalization of the results "
              "to people who do not attend follow-up visits at large hospitals in the same region.")
    brief = "The authors note the sample was small, with only 80 adults from one hospital."
    row = {"primary_source": "interpretation", "evidence_refs": ["section:Discussion:3"], "statement": source}
    payload = {"sections": {"discussion": [row]}}
    assert not synthesis._executive_prose(source, 320)
    assert synthesis._executive_section_payload_supports("discussion", brief, payload)
    assert not synthesis._executive_section_payload_supports("discussion", brief.replace("80", "84"), payload)
    row["is_untrusted"] = True
    assert not synthesis._executive_section_payload_supports("discussion", brief, payload)
