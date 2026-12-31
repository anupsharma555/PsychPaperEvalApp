from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from app.db.models import Asset, Chunk, Document
from app.services import parser, validated_pipeline as validated
from app.services.analysis import ocr
from app.services.analysis.media_cleaning import clean_figure_caption, clean_figure_ocr_text


def _paper_session():
    chunks = []
    return SimpleNamespace(add=chunks.append, commit=lambda: None, chunks=chunks)


def test_doctr_non_square_geometry_maps_both_corner_and_polygon_words_to_cells():
    words = [
        SimpleNamespace(value="Active", geometry=((0.1, 0.1), (0.4, 0.3))),
        SimpleNamespace(value="13.42", geometry=np.array([[0.7, 0.1], [0.8, 0.1], [0.8, 0.3], [0.7, 0.3]])),
        SimpleNamespace(value="Control", geometry=((0.1, 0.6), (0.4, 0.8))),
        SimpleNamespace(value="12.17", geometry=((0.7, 0.6), (0.8, 0.8))),
    ]
    page = SimpleNamespace(dimensions=(200, 1000), blocks=[SimpleNamespace(lines=[SimpleNamespace(words=words)])])
    result = ocr._doctr_page_result(page)
    grid = validated._table_grid(
        result.words,
        rows=[(0, 100, 1000, 200), (0, 0, 1000, 100)],
        cols=[(500, 0, 1000, 200), (0, 0, 500, 200)],
    )
    assert grid.values.tolist() == [["Active", "13.42"], ["Control", "12.17"]]


def test_table_without_structure_uses_same_ocr_pass_and_reports_source(tmp_path, monkeypatch):
    image = tmp_path / "table.png"
    Image.new("RGB", (500, 200), "white").save(image)
    calls = []

    def recognize(path, *, layout, review):
        assert review
        calls.append((path, layout))
        return ocr.OCRResult("tesseract", ["Study 1", "Participants 108"])

    monkeypatch.setattr(validated, "recognize_image", recognize)
    monkeypatch.setattr(validated, "_tatr_rows_cols", lambda image: ([], []))
    frame = validated._table_from_image(image)
    assert calls == [(image, "table")]
    assert frame["table"].tolist() == ["Study 1", "Participants 108"]
    assert frame.attrs["ocr_source"] == "tesseract"


def test_table_retains_adjacent_header_when_detector_returns_only_body_rows():
    words = [
        {"text": "Group", "bbox": (2, 4, 60, 14)},
        {"text": "Mean", "bbox": (120, 4, 160, 14)},
        {"text": "Active", "bbox": (2, 24, 60, 34)},
        {"text": "12.9", "bbox": (120, 24, 160, 34)},
    ]
    grid = validated._table_grid(words, [(0, 20, 200, 40)], [(0, 20, 100, 40), (100, 20, 200, 40)])
    assert grid.to_dict(orient="records") == [{"Group": "Active", "Mean": "12.9"}]


@pytest.mark.parametrize("clean", [clean_figure_ocr_text, clean_figure_caption])
def test_scientific_numbers_are_not_replaced_with_inferred_uncertainty(clean):
    assert clean("Counts 12 4 17 and 13 6 5. Mean 3.2 ± 0.4") == "Counts 12 4 17 and 13 6 5. Mean 3.2 +/- 0.4"


def test_tesseract_reads_decoded_image_and_preserves_lines_and_geometry(tmp_path, monkeypatch):
    path = tmp_path / "asset.png"
    Image.new("RGB", (650, 200), "white").save(path)
    monkeypatch.setattr(ocr.settings, "ocr_engine", "auto")
    monkeypatch.setattr(ocr, "tesseract_path", lambda: "tesseract")
    monkeypatch.setenv("PSYCHPAPER_OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(ocr, "_doctr_predictor", lambda: pytest.fail("must not load a second model"))

    def run(args, **kw):
        assert str(path) not in args
        assert args[1:3] == ["stdin", "stdout"]
        assert kw["input"].startswith(b"\x89PNG")
        assert "PSYCHPAPER_OPENAI_API_KEY" not in kw["env"]
        assert kw["timeout"] > 0
        return SimpleNamespace(
            stdout=(
                b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
                b"5\t1\t1\t1\t1\t1\t10\t20\t45\t30\t97.1\tEffect\n"
                b"5\t1\t1\t1\t1\t2\t110\t20\t40\t30\t97.1\t-1.72\n"
                b"5\t1\t2\t1\t1\t1\t10\t80\t60\t30\t92.1\tControl\n"
            )
        )

    monkeypatch.setattr(ocr.subprocess, "run", run)
    result = ocr.recognize_image(path)
    assert result.lines == ["Effect -1.72", "Control"]
    assert result.words[1]["text"] == "-1.72"
    assert result.words[1]["bbox"] == (110, 20, 150, 50)
    assert result.text(6) == "Effect"


def test_parser_uses_easyocr_on_auto_timeout_and_remembers_actual_engine(tmp_path, monkeypatch):
    path = tmp_path / "asset.png"
    Image.new("RGB", (650, 200), "white").save(path)
    monkeypatch.setattr(ocr.settings, "ocr_engine", "auto")
    monkeypatch.setattr(ocr.settings, "figure_ocr_enabled", True)
    monkeypatch.setattr(ocr, "tesseract_path", lambda: "tesseract")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("tesseract", 20)

    monkeypatch.setattr(ocr, "_tesseract", timeout)
    reader = SimpleNamespace(readtext=lambda _: [([], "Risk ratio 0.83", 0.98)])
    monkeypatch.setattr(ocr, "_easyocr_reader", lambda _: reader)
    session = _paper_session()
    parser._parse_image_file(session, 1, Asset(kind="supp", id=2), path)
    meta = json.loads(session.chunks[0].meta)
    assert meta["ocr_source"] == "easyocr"
    assert meta["ocr_text"] == "Risk ratio 0.83"
    monkeypatch.setattr(ocr.settings, "ocr_engine", "tesseract")
    assert parser._ocr_image(path).source is None
    monkeypatch.setattr(ocr.settings, "figure_ocr_enabled", False)
    monkeypatch.setattr(ocr, "_tesseract", lambda *args: pytest.fail("OCR disabled"))
    assert parser._ocr_image(path).lines == []


def test_auto_keeps_configured_languages_and_changes_parser_cache_key(monkeypatch):
    monkeypatch.setattr(ocr.settings, "ocr_engine", "auto")
    monkeypatch.setattr(ocr.settings, "figure_ocr_langs", "fr,en")
    assert ocr.tesseract_path() is None
    before = parser._parser_settings_signature()
    monkeypatch.setattr(ocr.settings, "ocr_engine", "doctr")
    assert parser._parser_settings_signature() != before


@pytest.mark.parametrize("tei", ["", '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body/></text></TEI>'])
def test_scan_only_paper_retains_ocr_as_page_text_with_provenance(tmp_path, monkeypatch, tei):
    monkeypatch.setattr(validated, "_validate_stack", lambda: None)
    monkeypatch.setattr(validated, "_grobid_fulltext", lambda _: tei)
    monkeypatch.setattr(validated, "_pdffigures2_extract", lambda *_: [])
    monkeypatch.setattr(ocr.settings, "figure_ocr_parse_enabled", True)
    monkeypatch.setattr(ocr.settings, "figure_ocr_enabled", True)
    monkeypatch.setattr(ocr.settings, "data_dir", tmp_path / "data")
    pdf_path = tmp_path / "scan.pdf"
    Image.new("RGB", (300, 240), "white").save(pdf_path, "PDF")
    calls = []

    def recognize(path, *, layout, review):
        assert review
        assert path.exists()
        calls.append(layout)
        return ocr.OCRResult("tesseract", ["Methods: two cohorts.", "Results: 108 participants."])

    monkeypatch.setattr(validated, "recognize_image", recognize)
    session = _paper_session()
    counts = validated.parse_pdf_validated(
        session, 1, Asset(kind="main", id=2), pdf_path, {"text": 0, "figure": 0, "table": 0}
    )
    assert calls == ["page"]
    assert counts["text"] == 2 and counts["figure"] == 1
    methods, results, figure = [chunk for chunk in session.chunks if chunk.modality != "meta"]
    assert methods.anchor == "ocr:2:page:1:0"
    assert results.anchor == "ocr:2:page:1:1"
    assert results.content == "Results: 108 participants."
    assert json.loads(methods.meta)["section_norm"] == "methods"
    assert json.loads(results.meta)["section_norm"] == "results"
    assert json.loads(results.meta)["ocr_source"] == json.loads(figure.meta)["ocr_source"] == "tesseract"
    assert json.loads(methods.meta)["page"] == 1


def test_unreadable_supplement_page_does_not_leave_partial_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(validated, "_validate_stack", lambda: None)
    monkeypatch.setattr(validated, "_grobid_fulltext", lambda _: "")
    monkeypatch.setattr(ocr.settings, "figure_ocr_parse_enabled", True)
    monkeypatch.setattr(ocr.settings, "figure_ocr_enabled", True)
    monkeypatch.setattr(ocr.settings, "parser_engine", "validated")
    monkeypatch.setattr(ocr.settings, "data_dir", tmp_path / "data")
    paper = tmp_path / "paper.txt"
    paper.write_text("Results: The study enrolled 52 adults.")
    scan = tmp_path / "supp.pdf"
    image = Image.new("RGB", (200, 200), "white")
    image.save(scan, "PDF", save_all=True, append_images=[image.copy()])
    pages = iter([ocr.OCRResult("tesseract", ["Methods: 86 participants."]), ocr.OCRResult()])
    monkeypatch.setattr(validated, "recognize_image", lambda *a, **kw: next(pages))
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Document(id=1))
        for kind, path in (("main", paper), ("supp", scan)):
            session.add(Asset(document_id=1, kind=kind, path=str(path), filename=path.name))
        session.commit()
        counts = parser.parse_document_assets(session, 1)
        session.commit()
        assert counts == {"text": 1, "figure": 0, "table": 0, "supp": 1}
        assert session.exec(select(Chunk.content)).all() == [paper.read_text()]
        diagnostics = ocr.settings.data_dir / "doc_1" / "artifacts" / "parser_asset_diagnostics.json"
        skipped = json.loads(diagnostics.read_text())["assets"][1]
        assert skipped["status"] == "skipped" and "page 2" in skipped["error"]


def test_local_tesseract_reads_printed_cells_when_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr.settings, "ocr_engine", "tesseract")
    monkeypatch.setattr(ocr.settings, "figure_ocr_langs", "en")
    if not ocr.tesseract_path():
        pytest.skip("Local Tesseract is optional")
    img = Image.new("RGB", (720, 200), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=32)
    for row, cells in enumerate((("Active", "13.42"), ("Control", "12.17"))):
        for col, value in enumerate(cells):
            draw.text((50 + 385 * col, 15 + 90 * row), value, fill="black", font=font)
    path = tmp_path / "cells.png"
    img.save(path)
    monkeypatch.setattr(validated, "_tatr_rows_cols", lambda _: (
        [(0, 0, 720, 100), (0, 100, 720, 200)],
        [(0, 0, 360, 200), (360, 0, 720, 200)],
    ))
    frame = validated._table_from_image(path)
    assert frame.values.tolist() == [["Active", "13.42"], ["Control", "12.17"]]


def test_ocr_limit_blocks_partial_summary_before_rendering(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr.settings, "ocr_max_pages", 1)
    monkeypatch.setattr(ocr.settings, "data_dir", tmp_path / "data")
    path = tmp_path / "scan.pdf"
    image = Image.new("RGB", (200, 200), "white")
    image.save(path, "PDF", save_all=True, append_images=[image.copy()])
    with pytest.raises(RuntimeError, match="OCR_MAX_PAGES"):
        validated._fallback_page_images(path, 1, 1, for_text=True)


def test_permissions_sheet_is_skipped_only_when_followed_by_article(monkeypatch, tmp_path):
    import pypdfium2 as pdfium

    cover = (
        f"{validated._PERMISSIONS_SHEET_START}.\nThe publisher hereby grants permission "
        "while the COVID-19 resource centre remains active."
    )

    def page(content):
        text = SimpleNamespace(get_text_bounded=lambda: content, count_chars=lambda: len(content), close=lambda: None)
        return SimpleNamespace(get_textpage=lambda: text, close=lambda: None)

    class PDF(list):
        def close(self):
            pass

    pages = PDF([page(cover), page("Journal\na b s t r a c t\nOriginal article.")])
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _: pages)
    path = tmp_path / "paper.pdf"
    assert validated._publisher_cover_page_count(path) == 2
    pages[0] = page(cover + "\nAbstract\nMethods and results.")
    assert validated._publisher_cover_page_count(path) is None
    pages[:] = [page(cover), page("Unidentified image")]
    assert validated._publisher_cover_page_count(path) is None
    pages.pop()
    assert validated._publisher_cover_page_count(path) is None


def test_grobid_start_restores_original_pdf_coordinates_and_disables_lookup(tmp_path, monkeypatch):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"synthetic")
    monkeypatch.setattr(validated, "_publisher_cover_page_count", lambda _: 3)
    monkeypatch.setattr(ocr.settings, "grobid_consolidate_header", False)
    monkeypatch.setattr(ocr.settings, "grobid_consolidate_citations", False)

    def post(url, *, files, timeout):
        fields = {name: data[1] for name, data in files}
        assert fields["start"] == "2"
        assert fields["consolidateHeader"] == fields["consolidateCitations"] == fields["consolidateFunders"] == "0"
        return SimpleNamespace(status_code=200, text="""
            <TEI xmlns="http://www.tei-c.org/ns/1.0">
              <facsimile><surface n="1"/><surface n="2"/></facsimile>
              <teiHeader><abstract><p>Article summary.</p></abstract></teiHeader>
              <text><body><div><p>Final page.</p></div>
                <figure coords="1,3,4,5,6;2,7,8,9,10"/>
              </body></text>
            </TEI>""")

    monkeypatch.setattr(validated.httpx, "post", post)
    tei = validated._grobid_fulltext(pdf)
    root = ET.fromstring(tei)
    assert [n.get("n") for n in root.findall(".//{*}surface")] == ["2", "3"]
    assert root.find(".//{*}figure").get("coords") == "2,3,4,5,6;3,7,8,9,10"
    assert [c["text"] for c in validated._tei_to_text_chunks(tei)] == ["Article summary.", "Final page."]
    assert validated._restore_grobid_pages(tei, 3) == tei


@pytest.mark.parametrize("status", [200, 204, 400])
def test_incomplete_grobid_range_falls_back_to_full_pdf(monkeypatch, tmp_path, status):
    monkeypatch.setattr(validated, "_publisher_cover_page_count", lambda _: 3)
    starts = []

    def request(path, *, start=None):
        starts.append(start)
        if start:
            return SimpleNamespace(status_code=status, text='<TEI><surface n="1"/></TEI>')
        return SimpleNamespace(status_code=200, text="whole document")

    monkeypatch.setattr(validated, "_request_grobid", request)
    assert validated._grobid_fulltext(tmp_path / "article.pdf") == "whole document"
    assert starts == [2, None]


def test_mixed_document_preserves_unverified_labels_skips_duplicates_and_flags_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr.settings, "figure_ocr_enabled", True)
    monkeypatch.setattr(ocr.settings, "figure_ocr_parse_enabled", True)
    monkeypatch.setattr(ocr.settings, "ocr_max_pages", 1)
    monkeypatch.setattr(ocr.settings, "data_dir", tmp_path / "data")
    path = tmp_path / "mixed.pdf"
    image = Image.new("RGB", (240, 100), "white")
    chart = image.copy()
    ImageDraw.Draw(chart).text((10, 20), "Chart 0.31", fill="black", font=ImageFont.load_default(size=22))
    image.save(path, "PDF", save_all=True, append_images=[chart, image, chart, chart])
    figure = tmp_path / "chart.png"
    chart.save(figure)
    tei = '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><div><p>Article text.</p></div></body></text></TEI>'
    monkeypatch.setattr(validated, "_validate_stack", lambda: None)
    monkeypatch.setattr(validated, "_grobid_fulltext", lambda _: tei)
    extracted = validated.FigureAsset(figure, "Figure 1", "figure", 2, {})
    monkeypatch.setattr(validated, "_pdffigures2_extract", lambda *_: [extracted])
    seen = []

    def recognize(path, *, layout, review):
        assert not review
        seen.append(path.name)
        return ocr.OCRResult("tesseract", ["Chart 0.31"])

    monkeypatch.setattr(validated, "recognize_image", recognize)
    session = _paper_session()
    counts = validated.parse_pdf_validated(
        session, 1, Asset(kind="main", id=2), path, {"text": 0, "figure": 0, "table": 0}
    )
    assert counts == {"text": 1, "figure": 2, "table": 0}
    assert seen == ["chart.png", "asset_2_page_4.png"]
    assert [c.content for c in session.chunks if c.modality == "text"] == ["Article text."]
    page = next(c for c in session.chunks if c.anchor == "figure:asset_2_page_4")
    meta = json.loads(page.meta)
    assert meta["page"] == 4 and meta["ocr_text"] == "Chart 0.31"
    assert meta["image_pages_omitted"] == 1
    assert meta["quality_flags"] == ["unverified_image_labels", "incomplete_image_page_ocr"]
    paper = next(c for c in session.chunks if c.modality == "meta")
    assert json.loads(paper.content)["image_pages_omitted"] == 1


def test_second_reading_uses_only_numeric_crops_and_preserves_local_coordinates(tmp_path, monkeypatch):
    from app.services.analysis import llm

    path = tmp_path / "table.png"
    Image.new("RGB", (640, 250), "white").save(path)
    monkeypatch.setattr(ocr.settings, "llm_provider", "openai")
    monkeypatch.setattr(ocr.settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(ocr.settings, "psychpaper_openai_api_key", "test-only")
    monkeypatch.setattr(ocr.settings, "openai_max_ocr_calls_per_run", 2)
    words = [
        {"text": "Observed", "bbox": (0, 10, 75, 20), "confidence": .99},
        {"text": "629", "bbox": (95, 10, 119, 20), "confidence": .94},
        {"text": "-123", "bbox": (150, 10, 178, 20), "confidence": .67},
        {"text": "28", "bbox": (230, 10, 245, 20), "confidence": .45},
    ]
    current = ocr.OCRResult("tesseract", ["Observed 629 -123 28"], words)
    monkeypatch.setattr(ocr, "_recognize_local", lambda *_: current)
    images = []

    def transcribe(sheet, prompt):
        assert sheet != path
        assert "Observed" not in prompt
        with Image.open(sheet) as image:
            assert image.height == 3 * 86
        images.append(sheet)
        return "1: 6.29\n2: 1.23\n3: 29"

    monkeypatch.setattr(llm, "chat_ocr", transcribe)
    result = ocr.recognize_image(path, layout="table", review=True)
    assert result.lines == ["Observed 6.29 -123 28"]
    assert result.words[1]["text"] == "6.29"
    assert result.review["changes"] == [{"bbox": (95, 10, 119, 20), "original": "629", "revised": "6.29"}]
    assert result.review["unresolved"] == 2
    assert result.source == f"tesseract+{ocr.settings.openai_ocr_model}"
    assert len(images) == 1 and not images[0].exists()


@pytest.mark.parametrize("outcome", ["malformed", "error", "local", "disabled", "high_confidence"])
def test_number_review_preserves_original_on_failure_or_disabled(tmp_path, monkeypatch, outcome):
    from app.services.analysis import llm

    path = tmp_path / "figure.png"
    Image.new("RGB", (500, 100), "white").save(path)
    monkeypatch.setattr(ocr.settings, "llm_provider", "local" if outcome == "local" else "openai")
    monkeypatch.setattr(ocr.settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(ocr.settings, "psychpaper_openai_api_key", "test-only")
    monkeypatch.setattr(ocr.settings, "openai_max_ocr_calls_per_run", 0 if outcome == "disabled" else 2)
    confidence = .99 if outcome == "high_confidence" else .25
    word = {"text": "629", "bbox": (10, 10, 70, 50), "confidence": confidence}
    result = ocr.OCRResult("tesseract", ["629"], [word])
    monkeypatch.setattr(ocr, "_recognize_local", lambda *_: result)

    def transcribe(*args):
        if outcome == "malformed":
            return "2: 6.29"
        if outcome == "error":
            raise RuntimeError("budget exhausted")
        pytest.fail("this case must not call hosted OCR")

    monkeypatch.setattr(llm, "chat_ocr", transcribe)
    result = ocr.recognize_image(path, review=True)
    assert result.text() == "629"
    assert result.source == "tesseract"
    if outcome in {"malformed", "error"}:
        assert result.review["status"] == ("unreadable" if outcome == "malformed" else "unavailable")


def test_table_prefix_requires_pixel_and_transcription_agreement(tmp_path, monkeypatch):
    from app.services.analysis import ocr_review

    monkeypatch.setattr(ocr.settings, "llm_provider", "openai")
    monkeypatch.setattr(ocr.settings, "openai_api_calls_enabled", True)
    monkeypatch.setattr(ocr.settings, "psychpaper_openai_api_key", "synthetic-value")
    path = tmp_path / "table.png"
    image = Image.new("L", (300, 50), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 20, 19, 21), fill="black")
    draw.rectangle((80, 27, 82, 29), fill="black")
    draw.rectangle((150, 10, 152, 29), fill="black")
    draw.rectangle((220, 20, 229, 21), fill="black")
    image.save(path)
    values = ["1.23", "42", "9.11", "7.32"]
    words = [
        {"text": v, "bbox": (10+i*70, 10, 65+i*70, 30), "confidence": 0.3 if i == 2 else 0.98}
        for i, v in enumerate(values)
    ]
    result = ocr.OCRResult("tesseract", [" ".join(values)], words)
    monkeypatch.setattr(ocr_review, "_transcribe_crops", lambda *_: "1: −1.23\n2: .42\n3: -9.11\n4: -7.31")
    ocr_review.review_numbers(path, result, "table")
    assert result.lines == ["−1.23 .42 9.11 7.32"]
    assert result.review["unresolved"] == 2
