import json
from types import SimpleNamespace

from PIL import Image
import pypdfium2 as pdfium
import pytest

from app.db.models import Asset
from app.services import native_pdf, validated_pipeline as pipeline


class _Document(list):
    def close(self):
        pass


def _page(paths, rows, *, label=None, crop_marker=None):
    """Small PDFium stand-in using bottom-left PDF point coordinates."""
    def bounded(*box):
        if not box:
            return "TABLE 2   Group comparisons" if label else rows
        if box == label:
            return "TABLE 2"
        if box == crop_marker:
            return "TABLE 2   Group comparisons"
        return rows

    text = SimpleNamespace(
        count_rects=lambda: int(label is not None),
        get_rect=lambda _: label,
        get_text_bounded=bounded,
        close=lambda: None,
    )

    def render(*, scale, crop):
        left, bottom, right, top = crop
        size = round(500 - right - left), round(700 - top - bottom)
        return SimpleNamespace(to_pil=lambda: Image.new("RGB", size, "white"), close=lambda: None)

    return SimpleNamespace(
        get_size=lambda: (500, 700),
        get_rotation=lambda: 0,
        get_objects=lambda **_: [SimpleNamespace(get_pos=lambda box=box: box) for box in paths],
        get_textpage=lambda: text,
        render=render,
        close=lambda: None,
    )


def test_rotated_table_keeps_rows_and_source_image_without_ocr(tmp_path, monkeypatch):
    rows = "Group       Mean   SD\nControl     1.20   0.12\nTreatment   −0.31  0.14"
    page = _page(
        [(100, 40, 116, 660), (132, 40, 161, 660)], rows,
        label=(88, 40, 94, 73), crop_marker=(87, 40, 100, 660),
    )
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _: _Document([page]))
    monkeypatch.setattr(pipeline, "_validate_stack", lambda: None)
    monkeypatch.setattr(pipeline.settings, "data_dir", tmp_path)
    monkeypatch.setattr(pipeline.settings, "parser_engine", "native")
    monkeypatch.setattr(native_pdf, "native_text_blocks", lambda _: [
        {"anchor": "abstract", "text": "Study overview", "meta": '{"paper_title":"Example study"}'},
    ])
    monkeypatch.setattr(pipeline, "_pdffigures2_extract", lambda *_: [])
    monkeypatch.setattr(pipeline, "recognize_image", lambda *a, **kw: pytest.fail("Unexpected OCR"))
    chunks = []
    counts = pipeline.parse_pdf_validated(
        SimpleNamespace(add=chunks.append, commit=lambda: None),
        1, Asset(id=1, kind="main"), tmp_path / "paper.pdf", {"text": 0, "figure": 0, "table": 0},
    )
    assert counts == {"text": 1, "table": 1, "figure": 0}
    table = next(c for c in chunks if c.modality == "table")
    meta = json.loads(table.meta)
    assert table.anchor == "table:2"
    assert meta["pages"] == [1]
    assert meta["caption"] == "TABLE 2 Group comparisons"
    assert json.loads(table.content)["data"] == [[row] for row in rows.splitlines()]
    with Image.open(meta["table_image_path"]) as image:
        assert image.width > image.height
    assert json.loads(next(c.content for c in chunks if c.modality == "meta"))["title"] == "Example study"


def test_repeated_header_extends_crop_and_stops_before_unrelated_table(monkeypatch, tmp_path):
    first = _page(
        [(40, 200, 250, 201), (249, 200, 460, 201), (40, 40, 460, 41)],
        "Group  Sample (N)\nControl   31\nTreatment  29",
        label=(40, 208, 70, 215), crop_marker=(40, 201, 460, 216),
    )
    rules = [(40, 640, 460, 641), (40, 45, 460, 46)]
    second = _page(rules, "Group  Sample\n(N)\nFollow-up  24")
    third = _page(rules, "Unrelated comparison\nGroup 72")
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _: _Document([first, second, third]))
    original = pipeline.FigureAsset(
        tmp_path / "detector.png", "Table 2. Group comparisons", "Table", 1,
        {"regionBoundary": {"x1": 40, "x2": 460, "y1": 499}},
    )
    figures = [original]
    pipeline._recover_native_tables(tmp_path / "paper.pdf", figures, tmp_path)
    assert len(figures) == 1
    recovered = figures[0]
    assert recovered.meta["pages"] == [1, 2]
    assert recovered.meta["native_rows"][-1] == "Follow-up  24"
    with Image.open(recovered.path) as image:
        assert image.height > 700

    original.meta["regionBoundary"]["x2"] = 310
    figures = [original]
    pipeline._recover_native_tables(tmp_path / "paper.pdf", figures, tmp_path)
    assert figures == [original]


def test_single_shaded_band_or_missing_column_does_not_establish_a_table():
    label = (40, 15, 75, 21)
    assert pipeline._table_bounds([(40, 25, 460, 52)], label, 500) is None
    broken = [(40, 25, 150, 26), (245, 25, 460, 26), (40, 99, 460, 100)]
    assert pipeline._table_bounds(broken, label, 500) is None
