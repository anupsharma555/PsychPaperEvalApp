from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from app.services import native_pdf
from app.services.analysis.synthesis import _with_primary_sources


def _primary(blocks):
    return _with_primary_sources({}, [{"anchor": row["anchor"], "content": row["text"]} for row in blocks])


def test_native_structured_abstract_and_body_keep_sample_and_directions():
    blocks = native_pdf._blocks(
        "Article title\nObjective: Compare scores.\nMethod: We assessed 96 adults.\n\n"
        "Prior studies suggest a difference.\n\nResults: Scores decreased by 3.5% and increased by 1.2%.\n"
        "Conclusions: The observed effects differed.\n\nMETHODS\nParticipants\n"
        "For this study, 101 participants were assessed. The ﬁnal sample for analysis included 96 people.\n"
        "RESULTS\nEstimates were −0.08 (95% CI −0.11 to −0.05), p<0.001.\n"
        "CONCLUSIONS\nOnly the second group improved.\nREFERENCES\nExcluded citation."
    )
    assert len({b["anchor"] for b in blocks}) == len(blocks)
    assert all(json.loads(b["meta"])["source"] == "pdftotext" for b in blocks)
    evidence = _primary(blocks)
    sample = next(r for r in evidence["methods"] if r["primary_source"] == "sample")
    assert "101 participants" in sample["statement"] and "96 people" in sample["statement"]
    assert "decreased by 3.5% and increased by 1.2%" in evidence["results"][0]["statement"]
    assert "second group improved" in evidence["conclusion"][-1]["statement"]
    body = " ".join(b["text"] for b in blocks)
    assert "−0.08 (95% CI −0.11 to −0.05), p<0.001" in body
    assert "Excluded citation" not in body


def test_native_unstructured_abstract_and_numbered_headings():
    blocks = native_pdf._blocks(
        "Title\nAbstract—We evaluated two groups. Results show increased accuracy.\n"
        "Index Terms—precision\nI. I NTRODUCTION\nThe study motivation.\n"
        "II. M ETHODS\nWe trained two models.\nB. Results\nAccuracy was 77.2%.\n"
        "3\n\nConclusion\nThe proposed model improved accuracy."
    )
    assert blocks[0]["anchor"] == "abstract"
    assert "Index Terms" not in blocks[0]["text"]
    assert json.loads(blocks[-2]["meta"])["section_norm"] == "results"
    assert _primary(blocks)["results"][0]["statement"] == "Results show increased accuracy."
    assert _primary(blocks)["conclusion"][0]["statement"] == "The proposed model improved accuracy."


def test_spaced_heading_and_combined_results_do_not_blend_with_front_matter():
    rows = native_pdf._blocks(
        "Repository cover sheet.\fTitle\nKeywords:\nAssessment\na b s t r a c t\nWe evaluated 25 adults.\n"
        "© 2020 Example\nThe study began in spring.\n4. Results & discussion\nAll 25 completed follow-up."
    )
    assert rows[0]["anchor"] == "abstract" and rows[0]["text"] == "We evaluated 25 adults."
    assert json.loads(rows[-1]["meta"])["section_norm"] == "results"


def test_missing_tool_and_conversion_failure_are_visible(monkeypatch):
    monkeypatch.setattr(native_pdf.shutil, "which", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="Install Poppler"):
        native_pdf.native_text_blocks(Path("example.pdf"))
    monkeypatch.setattr(native_pdf.shutil, "which", lambda *a, **kw: "/opt/homebrew/bin/pdftotext")

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(native_pdf.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="could not read"):
        native_pdf.native_text_blocks(Path("example.pdf"))


def test_scan_without_embedded_text_returns_empty_for_ocr(monkeypatch):
    def finder(name, path=None):
        return "/opt/homebrew/bin/pdftotext" if path and "/opt/homebrew/bin" in path else None

    def convert(args, **kwargs):
        assert args[0] == "/opt/homebrew/bin/pdftotext" and args[-1] == "-"
        assert "-layout" not in args and "-raw" not in args and kwargs["check"]
        return subprocess.CompletedProcess(args, 0, stdout=b"\x0c\n \x0c")

    monkeypatch.setattr(native_pdf.shutil, "which", finder)
    monkeypatch.setattr(native_pdf.subprocess, "run", convert)
    assert native_pdf.native_text_blocks(Path("example.pdf")) == []


def test_diagnostic_abbreviation_does_not_start_a_roman_numbered_heading():
    rows = native_pdf._blocks(
        "IV. Discussion\nWe included disorders such as\nMDD. The model uses a single assessment\n"
        "per participant. There are limitations of our approach. Measurements were cross-sectional."
    )
    assert "such as MDD." in rows[0]["text"]
    assert "cross-sectional" in _primary(rows)["discussion"][0]["statement"]


def test_multiline_title_and_results_crossing_a_page_boundary():
    rows = native_pdf._blocks(
        "JOURNAL OF EXAMPLE RESEARCH\nExample et al\nOriginal Paper\n"
        "A trial of two interventions:\nWeekly versus daily feedback\nExample A1, Example B2\n"
        + "Department of research\n" * 65 +
        "Abstract\nMethods: We recruited 250 adults.\nResults: The trial enrolled 240 participants and\n"
        "https://example.org/article\nJournal 2025 | vol. 4 | e123 | p. 1\n(page number not for citation purposes)\n"
        "\fJOURNAL OF EXAMPLE RESEARCH\nExample et al\nretained 211 (87.9%).\nConclusions: Retention was high.\n"
        "Trial Registration: Example ID\nKEYWORDS\nintervention\nIntroduction\nPrior literature.\n"
        "https://example.org/article\nResults\nSample Characteristics\nAll 240 participants submitted responses."
    )
    assert json.loads(rows[0]["meta"])["paper_title"] == "A trial of two interventions: Weekly versus daily feedback"
    assert rows[0]["anchor"] == "abstract"
    evidence = _primary(rows)
    assert evidence["results"][0]["statement"] == "The trial enrolled 240 participants and retained 211 (87.9%)."
    assert evidence["conclusion"][0]["statement"] == "Retention was high."
    assert "Trial Registration:" in next(r["text"] for r in rows if "Registration" in r["anchor"])
    assert rows[-1]["anchor"].startswith("section:Sample characteristics:")
    assert json.loads(rows[-1]["meta"])["section_norm"] == "results"
    assert not any("example.org/article" in r["text"] for r in rows)


def test_recover_only_broken_pages_and_restore_missing_spaces(monkeypatch):
    normal = (
        "Abstract\nBackground: We compared\nCorrespondence\nContact details\nseveral treatments.\n"
        "Methods: We enrolled 50 adults.\nResults: No differences were observed.\n"
        "\f2 | M ATERIAL AND M ETHODS\n2.1 | Participants\nWe selected 50 adults.\n"
        "\fConclusions\nWe observed no\nAcknowledgments\nThanks."
    )
    raw = (
        "Correspondence\nContact details\nAbstract\nBackground: We compared several treat-\nments.\n"
        "Methods: We enrolled 50 adults.\nResults: Nodifferenceswereobserved.\n"
        "\fUnusable alternate text.\fConclusions\nWe observed no difference.\nAcknowledgments\nThanks."
    )

    def convert(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=(raw if "-raw" in args else normal).encode())

    monkeypatch.setattr(native_pdf.shutil, "which", lambda *a, **kw: "pdftotext")
    monkeypatch.setattr(native_pdf.subprocess, "run", convert)
    rows = native_pdf.native_text_blocks(Path("example.pdf"))
    assert rows[0]["text"] == "Background: We compared several treatments."
    assert "paper_title" not in json.loads(rows[0]["meta"])
    assert next(r for r in rows if "Participants" in r["anchor"])["text"] == "We selected 50 adults."
    evidence = _primary(rows)
    assert evidence["results"][0]["statement"] == "No differences were observed."
    assert evidence["conclusion"][0]["statement"] == "We observed no difference."


def test_review_sections_separate_examples_and_citation_statistics():
    rows = native_pdf._blocks(
        "Abstract\nThis review discusses prior work.\nIntroduction\nBackground literature.\n"
        "1. Developing a new framework\nWe summarize three perspectives.\n"
        "Conclusions\nThe studies used different methods.\fBox 1 A worked example\n"
        "For illustration, r = 0.6.\fCitation diversity statement\nCitations were 38% from group A."
    )
    assert any(r["anchor"].startswith("section:Developing a new framework:") for r in rows)
    assert "r = 0.6" in rows[-1]["text"] and "Box 1" in rows[-1]["anchor"]
    assert not any("38%" in r["text"] for r in rows)
    assert [r["statement"] for r in _primary(rows)["conclusion"]] == ["The studies used different methods."]


def test_rotated_numeric_columns_do_not_interrupt_study_limitations(monkeypatch):
    paragraphs = [
        "There were important limitations. First, we observed a small\nsample drawn from a single region.",
        "Second, the study considered only two measurements taken\nat the beginning of each study period.",
        "Third, the relationship between the two measurements and\nthe outcome remains unclear in this sample.",
        "A larger follow-up study would help address these questions\nacross several populations and settings.",
    ]
    cells = ["5 (0.32)\n\n.24", "12 (0.43)\n\n.15", "0.91 (0.75-1.31)\n\n.61", "5 (0.32)\n\n.12"]
    mixed = "\n\n".join(f"{cell}\n\n{text}" for cell, text in zip(cells, paragraphs))
    correct = "\n".join([*paragraphs, "Table 2. Secondary analyses", *cells])
    # Keep default order on a separate page with an ordinary, contiguous table.
    intact = "Discussion\nBackground before the table.\n" + "\n".join(cells) + "\n" + paragraphs[0]

    def convert(args, **kwargs):
        content = "Unusable text.\f" + correct if "-raw" in args else intact + "\f" + mixed
        return subprocess.CompletedProcess(args, 0, stdout=content.encode())

    monkeypatch.setattr(native_pdf.shutil, "which", lambda *a, **kw: "pdftotext")
    monkeypatch.setattr(native_pdf.subprocess, "run", convert)
    rows = native_pdf.native_text_blocks(Path("example.pdf"))
    text = " ".join(r["text"] for r in rows)
    assert "Background before the table." in text and "Unusable text" not in text
    assert " ".join("\n".join(paragraphs).split()) in text
    assert text.count("0.91 (0.75-1.31)") == 2
