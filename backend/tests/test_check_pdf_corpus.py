import json
from unittest.mock import Mock

import pytest

from scripts import check_pdf_corpus as corpus


def test_globs_deduplicate_by_content_and_refuse_unmatched_patterns(tmp_path):
    first = tmp_path / "a.pdf"
    first.write_bytes(b"synthetic input")
    (tmp_path / "b.pdf").write_bytes(first.read_bytes())
    (tmp_path / "c.pdf").write_bytes(b"distinct input")
    files, skipped = corpus.find_inputs([str(tmp_path / "*.pdf"), str(first)])
    assert len(files) == 2
    assert skipped == 2
    assert all(len(key) == 64 for key in files)
    with pytest.raises(ValueError):
        corpus.find_inputs([str(first), str(tmp_path / "missing*.pdf")])


def test_normalizes_layout_ligatures_signs_and_grouped_numbers():
    a = corpus.normalize("A ﬁrst assess-\nment found − 0.5 % of 7,93,802 cases over 6–12 weeks.")
    b = corpus.normalize("A first assessment found -0.5% of 793802 cases over 6-12 weeks.")
    assert a == b
    assert "-0.5%" in a
    flipped = [x.replace("-", "") for x in b]
    numbers = corpus.compare(a, flipped)["numbers"]
    assert numbers == {"reference": 4, "extracted": 4, "matched": 3}


def test_trigrams_penalize_mixed_columns_and_no_page_can_take_credit_for_another():
    words = corpus.normalize("one two three four five six")
    interleaved = [words[i] for i in (0, 3, 1, 4, 2, 5)]
    result = corpus.combine([corpus.compare(words, interleaved)])
    assert result["tokens"]["f1"] == 1
    assert result["trigrams"]["f1"] == 0
    assert result["numbers"]["f1"] is None
    shifted = corpus.combine([corpus.compare(["2"], ["3"]), corpus.compare(["3"], ["2"])])
    assert shifted["numbers"]["matched"] == 0


def test_sample_selects_prose_near_middle_before_ocr():
    assert corpus.sample_index([["title"] * 900, ["methods"] * 134, ["results"] * 120,
                                ["table"] * 40, ["references"] * 500]) == 2
    assert corpus.sample_index([["cover"], [], []]) is None


def test_image_only_pages_count_as_unscored_and_ocr_errors_are_reviewed_first():
    def row(index, text, ocr):
        reference = corpus.normalize(text)
        return {"page": index, "has_reference": bool(reference),
                "pdfium": corpus.combine([corpus.compare(reference, reference)]),
                "ocr": corpus.combine([corpus.compare(reference, corpus.normalize(ocr))])}

    rows = [row(1, "Score 5", "Score 5"), row(2, "Score 6", "Score 7"),
            row(3, "", "Image only text"), row(4, "Missed", "")]
    rows[3].pop("ocr")
    rows[3]["ocr_error"] = "TimeoutExpired"
    metrics = corpus.summarize(rows)
    assert metrics["ocr_scored"] == 2
    assert metrics["ocr_unscored_tokens"] == 3
    assert metrics["ocr_failed"] == 1
    assert metrics["pooled"]["tesseract"]["tokens"]["extracted"] == 4
    assert metrics["pooled"]["pdfium_paired"]["tokens"]["reference"] == 4
    paper = {"sha256": "0" * 64, "results": rows}
    assert [r["page"] for r in corpus.review_order([paper])] == [4, 3, 2, 1]


def test_page_cache_holds_only_scores_and_refreshes_corrupt_entries(tmp_path, monkeypatch):
    calls = []
    page = Mock()

    def fake_ocr(page):
        calls.append(page)
        return ["synthetic", "content"]

    monkeypatch.setattr(corpus, "sample_ocr", fake_ocr)
    path = tmp_path / "scores.json"

    def read(refresh=False):
        return corpus.ocr_page([page], 0, ["synthetic", "content"], path, refresh)

    assert read()["reused"] is False
    assert read()["reused"] is True
    assert calls == [page]
    assert "synthetic" not in json.dumps(json.loads(path.read_text()))
    assert read(refresh=True)["reused"] is False
    path.write_text("{")
    assert read()["reused"] is False
    assert calls == [page, page, page]


def test_ocr_failure_discloses_no_error_detail_and_is_not_cached(tmp_path, monkeypatch):
    def timeout(page):
        raise TimeoutError("synthetic content")

    monkeypatch.setattr(corpus, "sample_ocr", timeout)
    path = tmp_path / "scores.json"
    result = corpus.ocr_page([Mock()], 0, [], path, False)
    assert result == {"ocr_error": "TimeoutError"}
    assert not path.exists()
