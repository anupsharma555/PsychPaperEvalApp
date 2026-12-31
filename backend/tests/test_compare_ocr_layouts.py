from PIL import Image, ImageChops, ImageDraw
import pytest

from scripts import compare_ocr_layouts
from scripts.compare_ocr_layouts import CASES, partition, prepare, score_case, score_text


def test_tick_scores_count_repetitions_signs_and_extra_values():
    result = score_text("x −0.5 0.5 0.5 1.0", "X - 0.5 0.5 10")["numbers"]
    assert result["matched"] == 2
    assert result["recall"] == 0.5
    assert result["precision"] == 2 / 3
    assert result["missing"] == {"0.5": 1, "1.0": 1}
    assert result["extra"] == {"10": 1}


def test_numbers_preserve_grouped_counts_and_ignore_wrapped_identifiers():
    result = score_text("Study-19 1,234,567 7,93,802 0.42%", "Study-\n19 1234567 793802 0.42")
    assert result["numbers"]["expected"] == 3
    assert result["numbers"]["missing"] == {"0.42%": 1}
    assert result["numbers"]["extra"] == {"0.42": 1}


def test_partition_uses_word_center_and_excludes_caption():
    words = [
        {"text": "axis", "bbox": (1, 0, 5, 4)},
        {"text": "caption", "bbox": (1, 7, 5, 9)},
    ]
    assert partition(words, (3, 2, 8, 8)) == ("caption", "axis")


@pytest.mark.parametrize("case,body_count,figure_count", [("psychiatry", 3, 18), ("forecasting", 29, 92)])
def test_page_crops_recombine_and_external_scoring_keeps_regions_separate(tmp_path, monkeypatch, case, body_count, figure_count):
    # The original PDFs are local. Exercise the same reviewed crop boundaries
    # and scoring against a non-uniform page on every checkout.
    page_image = Image.new("RGB", (1800, 2350), "white")
    drawing = ImageDraw.Draw(page_image)
    drawing.line((0, 0, 1799, 2349), fill="navy", width=4)
    drawing.rectangle(CASES[case]["crop"], outline="black", width=3)
    body_text = "Sample counts " + " ".join(str(i) for i in range(body_count))
    monkeypatch.setattr(compare_ocr_layouts, "render_source", lambda _: (page_image, body_text))
    prepare(case, tmp_path)
    with Image.open(tmp_path / "whole.png") as page, Image.open(tmp_path / "body.png") as body:
        with Image.open(tmp_path / "figure.png") as figure:
            box = CASES[case]["crop"]
            assert figure.getextrema() != ((255, 255),) * 3
            assert figure.size == (box[2] - box[0], box[3] - box[1])
            assert body.crop(box).getextrema() == ((255, 255),) * 3
            body.paste(figure, box)
            assert ImageChops.difference(page, body).getbbox() is None
    engine = tmp_path / "external"
    engine.mkdir()
    for region in ("body", "figure"):
        reference = (tmp_path / f"reference_{region}.txt").read_text()
        (engine / f"{region}.txt").write_text(reference)
        (engine / f"whole_{region}.txt").write_text(reference if region == "body" else "")
    report = score_case(tmp_path, "external")
    assert report["whole"]["body"]["numbers"]["matched"] == body_count
    assert report["whole"]["figure"]["numbers"]["matched"] == 0
    assert report["separate"]["figure"]["numbers"]["matched"] == figure_count
