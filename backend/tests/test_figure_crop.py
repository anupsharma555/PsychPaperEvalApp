from types import SimpleNamespace

from PIL import Image
import pypdfium2 as pdfium
import pytest

from app.services.validated_pipeline import (
    FigureAsset,
    _numbered_caption_excerpts,
    _recover_missing_figures,
    _repair_figure_crop,
)


@pytest.mark.parametrize(
    "right,bottom,marker,panels,repair",
    [
        (450, 240, "a", 1, True),   # Body column included.
        (300, 201, "a", 1, True),   # Explanatory note omitted.
        (300, 240, "a", 1, False),  # Already complete.
        (450, 240, "b", 1, False),  # Unrelated text, different marker.
        (450, 240, "a", 2, False),  # Possible multi-panel figure.
        (321, 201, "a", 1, False),  # Ambiguous right-hand content.
    ],
)
def test_crop_requires_isolated_panel_and_matching_note(tmp_path, monkeypatch, right, bottom, marker, panels, repair):
    original = tmp_path / "figure.png"
    Image.new("RGB", (100, 100), "white").save(original)
    before = original.read_bytes()
    figure = FigureAsset(
        original, "Figure 1. Outcome by groupa", "Figure", 2,
        {
            "captionBoundary": {"x1": 100, "x2": 300, "y2": 90},
            "regionBoundary": {"x1": 100, "x2": right, "y1": 99, "y2": bottom},
        },
    )
    # PDF coordinates start at the lower left, detector coordinates at the upper left.
    rects = [
        (100, 292, 103, 295),
        (105, 286, 295, 293),
        (105, 277, 295, 284),
        (100, 239, 295, 250),
        *((320, y, 440, y + 9) for y in (330, 344, 358)),
    ]
    text = SimpleNamespace(
        count_rects=lambda: len(rects), get_rect=rects.__getitem__,
        get_text_bounded=lambda *_: marker, close=lambda: None,
    )
    renders = []

    def render(*, scale, crop):
        renders.append(crop)
        return SimpleNamespace(to_pil=lambda: Image.new("RGB", (206, 127)), close=lambda: None)

    page = SimpleNamespace(
        get_size=lambda: (500, 500), get_rotation=lambda: 0,
        get_objects=lambda **_: [SimpleNamespace(get_pos=lambda: (102, 300, 300, 400))] * panels,
        get_textpage=lambda: text, render=render, close=lambda: None,
    )

    class PDF(dict):
        def close(self):
            pass

    monkeypatch.setattr(pdfium, "PdfDocument", lambda _: PDF({1: page}))
    _repair_figure_crop(tmp_path / "paper.pdf", figure, tmp_path)
    assert original.read_bytes() == before
    if repair:
        assert renders == [(98, 274, 198, 99)]
        assert figure.caption == "Figure 1. Outcome by group"
        assert figure.path != original and figure.path.is_file()
        assert figure.meta["repaired_bounds_pdf_points"] == (98, 99, 302, 226)
    else:
        assert not renders
        assert figure.path == original
        assert figure.caption.endswith("groupa")


def test_caption_excerpts_reject_inline_references_and_unrelated_rows():
    text = (
        "Fig. 3 shows a comparison.\nAs shown in Figure 2: values differ.\n"
        "Figure S4. Not a main figure.\nTable 4: Not a figure.\n"
        "Fig. 2. Accuracy of the classifier\nacross four test sites. Additional text.\n"
        "Figure 3: Decision boundaries in the low\x02dimensional model."
    )
    assert list(_numbered_caption_excerpts(text)) == [
        ("2", "Fig. 2. Accuracy of the classifier across four test sites."),
        ("3", "Figure 3: Decision boundaries in the low-dimensional model."),
    ]


def test_missing_figure_recovery_requires_native_marker_and_shares_page_render(tmp_path, monkeypatch):
    lines = [f"Fig. {n}. Sample chart of outcomes." for n in range(1, 5)]
    text = SimpleNamespace(
        get_text_bounded=lambda *args: lines[args[0]] if args else "\n".join(lines),
        count_rects=lambda: 3, get_rect=lambda idx: (idx,), close=lambda: None,
    )
    renders = []

    def render(*, scale):
        renders.append(scale)
        return SimpleNamespace(to_pil=lambda: Image.new("RGB", (200, 300)), close=lambda: None)

    class PDF(list):
        def close(self):
            pass

    page = SimpleNamespace(get_textpage=lambda: text, get_size=lambda: (600, 800), render=render, close=lambda: None)
    monkeypatch.setattr(pdfium, "PdfDocument", lambda _: PDF([page]))
    known = [FigureAsset(None, "Figure 1. First chart.", "Figure", 1, {})]
    extra = _recover_missing_figures(tmp_path / "paper.pdf", known, tmp_path / "pages")
    assert [f.meta["figure_id"] for f in extra] == ["2", "3"]
    assert all(f.page == 1 and f.fig_type == "page" and "Full-page preview" in f.caption for f in extra)
    assert extra[0].path == extra[1].path and extra[0].path.is_file()
    assert len(renders) == 1
