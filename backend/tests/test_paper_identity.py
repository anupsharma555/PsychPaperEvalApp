from __future__ import annotations

import subprocess

import pytest

from app.services import paper_identity


def test_extensionless_local_preprint_preserves_byline_and_version_date(tmp_path, monkeypatch):
    path = tmp_path / "stored-paper"
    path.touch()
    first = (
        "1\n\nA New Method for Comparing\nLocal Networks and Shared Features\nAcross Datasets\n\n"
        "arXiv:2401.00000v2 [cs.AI] 2 Jun 2025\n\n"
        "A. Exa\u0301mple, B. Demo-Family, C. O’Example, and\nD. Testname\nAbstract—We compare networks.\n"
    )

    def run(command, **kwargs):
        assert str(path) in command and kwargs["timeout"] <= 5
        if command[0].endswith("pdftotext"):
            assert command[1:5] == ["-f", "1", "-l", "2"]
            content = first
        else:
            content = "Title: Untitled\nCreationDate: 2026-01-01\nAuthor: Example Research Office"
        return subprocess.CompletedProcess(command, 0, content.encode())

    monkeypatch.setattr(paper_identity.shutil, "which", lambda name, path=None: name if path else None)
    monkeypatch.setattr(paper_identity.subprocess, "run", run)
    assert paper_identity.extract_paper_identity(path) == {
        "title": "A New Method for Comparing Local Networks and Shared Features Across Datasets",
        "authors": ["A. Exámple", "B. Demo-Family", "C. O’Example", "D. Testname"],
        "preprint_server": "arXiv", "arxiv_id": "2401.00000v2",
        "date": "2025-06-02", "metadata_source": "native_pdf",
    }


def test_journal_uses_its_own_citation_after_structured_abstract():
    text = (
        "EXAMPLE JOURNAL\n\nOriginal Paper\n\nA prospective comparison of two interventions\n"
        "Á. Example1,2, PhD; B. Demo-Family1, BA; C. van Example2, MD\n1\nDepartment of Methods\n"
        "Abstract\nResults: Participants attended the sessions.\nExample J 2025 | vol. 5 | e7 | p. 1\n"
        "\fConclusions: A larger study is needed.\nTrial registration: https://doi.org/10.0000/other\n"
        "(Example J 2025;5:e7) doi: 10.0000/example\n"
    )
    assert paper_identity._identity(text, {}) == {
        "title": "A prospective comparison of two interventions",
        "authors": ["Á. Example", "B. Demo-Family", "C. van Example"], "journal": "Example J",
        "date": "2025", "doi": "10.0000/example", "metadata_source": "native_pdf",
    }


@pytest.mark.parametrize("server", ["medRxiv", "bioRxiv"])
def test_explicit_preprint_line_keeps_doi_and_posted_date(server):
    text = (
        f"{server} preprint doi: https://doi.org/10.0000/2025.05.01.0000; this version posted May 12, 2025.\n"
        "A simple model of changing observations\nA. Example1 | B. Sample2\nAbstract\nAn introduction."
    )
    identity = paper_identity._identity(text, {})
    assert identity["preprint_server"] == server and "journal" not in identity
    assert identity["doi"] == "10.0000/2025.05.01.0000" and identity["date"] == "2025-05-12"
    assert identity["title"] == "A simple model of changing observations"


def test_xmp_uses_bibliographic_fields_without_promoting_publisher_to_author():
    xmp = """
    <root xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/">
        <dc:title>A comparison of example outcomes</dc:title>
        <dc:creator>Example Research Institute</dc:creator>
        <prism:publicationName>Example Journal</prism:publicationName>
        <prism:publicationDate>2024-01-07</prism:publicationDate>
        <prism:doi>10.0000/example(1)</prism:doi>
    </root>"""
    fields = paper_identity._metadata("Title: Untitled\nCreationDate: 2026-02-07", xmp)
    assert paper_identity._identity("", fields) == {
        "title": "A comparison of example outcomes", "journal": "Example Journal",
        "date": "2024-01-07", "doi": "10.0000/example(1)", "metadata_source": "native_pdf",
    }


def test_ambiguous_file_properties_and_references_supply_no_identity():
    fields = paper_identity._metadata("Title: Manuscript\nAuthor: A. Example\nCreationDate: 2024", "<malformed")
    text = "Supplementary Material\nData associated with the sample.\nReferences\narXiv:2401.00000\ndoi: 10.0000/other"
    assert paper_identity._identity(text, fields) == {}


def test_wrapped_consortium_is_not_a_partial_person_name():
    paper = (
        "Which techniques work best?\nA. Example1, B. Demo2,\n"
        "C. Testname3 and Example Program\nStudy Alliance\nAbstract\nThe analysis..."
    )
    result = paper_identity._identity(paper, {})
    assert result["title"] == "Which techniques work best?"
    assert result["authors"] == ["A. Example", "B. Demo", "C. Testname"]


def test_missing_and_unreadable_pdf_return_no_identity(tmp_path, monkeypatch):
    path = tmp_path / "absent"
    assert paper_identity.extract_paper_identity(path) == {}
    path.touch()

    def fail(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(paper_identity.shutil, "which", lambda name: name)
    monkeypatch.setattr(paper_identity.subprocess, "run", fail)
    assert paper_identity.extract_paper_identity(path) == {}
