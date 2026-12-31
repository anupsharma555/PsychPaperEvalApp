#!/usr/bin/env python3
"""Offline paired OCR diagnostic on two reviewed benchmark pages.

Run .venv/bin/python scripts/compare_ocr_layouts.py to render and run Tesseract.
Use --prepare for images and references only. For an independent OCR engine,
save UTF-8 transcripts in output/ocr-layouts/{psychiatry,forecasting}/ENGINE/
as whole_body.txt, whole_figure.txt (both from a single read of whole.png),
body.txt and figure.txt (from the corresponding PNGs). Run --score ENGINE.
Titles and captions count as body. Preserve every repeated panel label and tick.
Scores measure token recovery, not reading order, chart interpretation or the
accuracy of figure detection. Both layouts benefit from known figure boundaries.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "ocr-layouts"
SCALE = 3  # 216 dpi. Coordinates below are top-left pixels, exclusive right/bottom.
CASES = {
    "psychiatry": {
        "source_sha256": "e1147400552eb8f0d0f6ee226fb598452aa3f6a24ae8196f0124fc2129bcd41f",
        "page": 7,
        "crop": (100, 258, 1650, 1850),
        "body_bands": [(165, 258), (1850, 2040), (2040, 2220)],
    },
    "forecasting": {
        "source_sha256": "c281f019539967812efd109a254edec3d78a4b5fb30bb811512355759428d7be",
        "page": 9,
        "crop": (75, 155, 1680, 1320),
        "body_bands": [(1320, 2260)],
    },
}


def figure_reference(case: str) -> str:
    """Transcribed visually, including each occurrence of identical ticks."""
    if case == "psychiatry":
        axes = "Connectivity (z[r]) 1.0 0.5 0.0 −0.5 −1.0 9 12 15 18 BAS Reward Sensitivity Subscale"
        return (
            f"A DMN CON NAc\nB DMN Connectivity {axes} Within Network Between DMN and CON\n"
            f"C\nD NAc Connectivity {axes} Between NAc and CON Between NAc and DMN"
        )
    panels = []
    for label, country, y_max, step, x_max in (
        ("a", "India", 17500, 2500, 140), ("b", "USA", 120000, 20000, 140),
        ("c", "India", 17500, 2500, 140), ("d", "USA", 120000, 20000, 140),
        ("e", "India", 25000, 5000, 120), ("f", "USA", 175000, 25000, 160),
    ):
        y_ticks = " ".join(map(str, range(y_max, -1, -step)))
        x_ticks = " ".join(map(str, range(0, x_max + 1, 20)))
        panels.append(
            f"({label}) {country} Covid-19 Death Cases Prediction Actual Data Predicted Data "
            f"Death Cases {y_ticks} {x_ticks} Number of Days"
        )
    return "\n".join(panels)


def body_reference(page, bands) -> str:
    with closing(page.get_textpage()) as text:
        height = page.get_height()
        body = "\n".join(
            text.get_text_bounded(bottom=height - end / SCALE, top=height - start / SCALE)
            for start, end in bands
        )
    # PDF text-layer defects checked against the rendered columns.
    for old, new in (
        ("Disordersa", "Disorders a"), ("forinternally", "for internally"),
        ("directedmodes", "directed modes"), ("inwhich", "in which"),
        ("anhedoniais", "anhedonia is"), ("Covid\x0219", "Covid-19"),
        ("RT\x02PCR", "RT-PCR"), ("Bio\x02Systems", "Bio-Systems"), ("\x02", ""),
    ):
        body = body.replace(old, new)
    return body.replace("\r\n", "\n")


def render_source(case: str):
    import pypdfium2 as pdfium

    spec = CASES[case]
    sources = (ROOT / "benchmarks" / "gold_standards").glob("*.json")
    records = (json.loads(path.read_text()) for path in sources)
    gold = next((g for g in records if g.get("source_sha256") == spec["source_sha256"]), None)
    if not gold:
        raise ValueError(f"No benchmark source for {case}")
    pdf = ROOT / gold["source_pdf"]
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != spec["source_sha256"]:
        raise ValueError(f"PDF changed for {case}. Recheck page and crop before scoring.")
    with closing(pdfium.PdfDocument(pdf)) as document:
        page = document[spec["page"] - 1]
        image = page.render(scale=SCALE).to_pil().convert("RGB")
        body = body_reference(page, spec["body_bands"])
    return image, body


def prepare(case: str, dest: Path) -> None:
    spec = CASES[case]
    image, body = render_source(case)
    box = spec["crop"]
    top = min(box[1], spec["body_bands"][0][0])
    bottom = spec["body_bands"][-1][1]
    image.paste("white", (0, 0, image.width, top))
    image.paste("white", (0, bottom, image.width, image.height))
    dest.mkdir(parents=True, exist_ok=True)
    image.save(dest / "whole.png")
    image.crop(box).save(dest / "figure.png")
    image.paste("white", box)
    image.save(dest / "body.png")
    (dest / "reference_body.txt").write_text(body + "\n")
    (dest / "reference_figure.txt").write_text(figure_reference(case) + "\n")
    (dest / "page.json").write_text(json.dumps({**spec, "dpi": SCALE * 72}, indent=2) + "\n")


NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)%?")
TOKEN = re.compile(r"[^\W\d_]+-?\d+\b|[^\W\d_]+|" + NUMBER.pattern)


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().translate(str.maketrans("−–‐‑", "----"))
    # Preserve the sign on negative ticks and the hyphen in identifiers like Covid-19.
    text = re.sub(r"(?<=\d),(?=(?:\d{2,3},)*\d{3}\b)", "", text)
    text = re.sub(r"(?<=[a-z])-\s+(?=\d+\b(?!\.\d))", "-", text)
    text = re.sub(r"(?<!\w)([+-])[ \t]+(?=\d)", r"\1", text)
    text = " ".join(text.split())
    return TOKEN.findall(text)


def score_text(reference: str, transcript: str) -> dict:
    expected, observed = Counter(tokens(reference)), Counter(tokens(transcript))
    scores = {}
    for kind in ("tokens", "numbers"):
        if kind == "numbers":
            expected, observed = (Counter({k: n for k, n in c.items() if NUMBER.fullmatch(k)})
                                  for c in (expected, observed))
        hits = sum((expected & observed).values())
        total, found = sum(expected.values()), sum(observed.values())
        scores[kind] = {
            "matched": hits, "expected": total, "observed": found,
            "precision": hits / found if found else 0.0,
            "recall": hits / total if total else None,
            "f1": 2 * hits / (total + found) if total + found else None,
        }
        if kind == "numbers":
            scores[kind].update(missing=dict(expected - observed), extra=dict(observed - expected))
    return scores


def partition(words: list[dict], crop: tuple) -> tuple[str, str]:
    left, top, right, bottom = crop
    body, figure = [], []
    for word in words:
        x0, y0, x1, y1 = word["bbox"]
        inside = left <= (x0 + x1) / 2 < right and top <= (y0 + y1) / 2 < bottom
        (figure if inside else body).append(word["text"])
    return " ".join(body), " ".join(figure)


def run_tesseract(case: str, dest: Path) -> None:
    if str(ROOT / "backend") not in sys.path:
        sys.path.insert(0, str(ROOT / "backend"))
    from app.services.analysis.ocr import _tesseract

    executable = shutil.which("tesseract")
    if not executable:
        raise RuntimeError("Tesseract is required for local OCR")
    out = dest / "tesseract"
    out.mkdir(exist_ok=True)
    timings = {}
    for name, image, layout in (
        ("whole", "whole", "page"), ("body", "body", "page"),
        ("figure", "figure", "figure"), ("figure_page_mode", "figure", "page"),
    ):
        started = time.perf_counter()
        result = _tesseract(dest / f"{image}.png", executable, layout)
        timings[name] = round(time.perf_counter() - started, 4)
        if name == "whole":
            body, figure = partition(result.words, CASES[case]["crop"])
            (out / "whole_body.txt").write_text(body)
            (out / "whole_figure.txt").write_text(figure)
        else:
            (out / f"{name}.txt").write_text(" ".join(w["text"] for w in result.words))
    (out / "seconds.json").write_text(json.dumps(timings, indent=2) + "\n")


def score_case(dest: Path, engine: str) -> dict:
    inputs = dest / engine
    refs = {region: (dest / f"reference_{region}.txt").read_text() for region in ("body", "figure")}
    report = {
        layout: {region: score_text(ref, (inputs / f"{prefix}{region}.txt").read_text())
                 for region, ref in refs.items()}
        for layout, prefix in (("whole", "whole_"), ("separate", ""))
    }
    if engine == "tesseract":
        report["figure_page_mode"] = score_text(refs["figure"], (inputs / "figure_page_mode.txt").read_text())
        report["seconds"] = json.loads((inputs / "seconds.json").read_text())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--score", metavar="ENGINE", help="score existing UTF-8 transcripts only")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.score is not None and not re.fullmatch(r"[\w-]+", args.score):
        parser.error("Use a simple engine name")
    engine = args.score or "tesseract"
    report = {}
    for case in CASES:
        dest = args.output / case
        if not args.score:
            prepare(case, dest)
            if args.prepare:
                continue
            run_tesseract(case, dest)
        report[case] = score_case(dest, engine)
    if report:
        result = args.output / f"{engine}.json"
        result.write_text(json.dumps(report, indent=2) + "\n")
        print(result)


if __name__ == "__main__":
    main()
