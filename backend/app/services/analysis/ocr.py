from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Literal

from PIL import Image

from app.core.config import settings
from app.services.analysis.ocr_review import review_numbers


@dataclass
class OCRResult:
    """Lines and top-left pixel coordinates from the same recognition pass."""

    source: str | None = None
    lines: list[str] = field(default_factory=list)
    words: list[dict[str, Any]] = field(default_factory=list)
    review: dict[str, Any] = field(default_factory=dict)

    def text(self, max_chars: int | None = None) -> str:
        limit = settings.doctr_max_chars if max_chars is None else max_chars
        joined = " ".join(self.lines)
        return joined[:limit] if limit > 0 else joined


def tesseract_path() -> str | None:
    # Only select the English model for English input. Other languages retain
    # their existing reader rather than silently using the wrong trained data.
    if settings.ocr_engine == "doctr" or settings.figure_ocr_langs.strip().lower() not in {"en", "eng"}:
        return None
    executable = shutil.which("tesseract")
    if not executable and sys.platform == "darwin":
        # Finder launches often omit Homebrew from PATH.
        executable = shutil.which("tesseract", path="/opt/homebrew/bin:/usr/local/bin")
    return executable


def _parse_tsv(output: str) -> OCRResult:
    lines: dict[tuple[str, ...], list[str]] = {}
    words = []
    for row in output.splitlines():
        fields = row.split("\t", 11)
        if len(fields) != 12 or fields[0] != "5":
            continue
        value = fields[11].strip()
        try:
            x, y, width, height = map(int, fields[6:10])
            confidence = float(fields[10]) / 100
        except ValueError:
            continue
        if not value or width <= 0 or height <= 0:
            continue
        lines.setdefault(tuple(fields[1:5]), []).append(value)
        words.append({"text": value, "bbox": (x, y, x + width, y + height), "confidence": confidence})
    if not words:
        return OCRResult()
    return OCRResult("tesseract", [" ".join(line) for line in lines.values()], words)


def _tesseract(path: Path, executable: str, layout: str) -> OCRResult:
    mode = {"page": "3", "table": "6", "figure": "11"}[layout]
    # Tesseract also accepts text manifests of filenames. Send only a decoded
    # raster via stdin, never the original user-supplied file or filename.
    with Image.open(path) as image:
        if image.width * image.height > 25_000_000:
            raise Image.DecompressionBombError("Raster exceeds OCR pixel budget")
        bitmap = BytesIO()
        image.convert("RGB").save(bitmap, format="PNG")
    env = {k: os.environ[k] for k in ("PATH", "TESSDATA_PREFIX", "TMPDIR") if k in os.environ}
    result = subprocess.run(
        [executable, "stdin", "stdout", "-l", "eng", "--psm", mode, "tsv"],
        input=bitmap.getvalue(),
        capture_output=True,
        env=env,
        timeout=20,
        check=True,
    )
    return _parse_tsv(result.stdout.decode("utf-8", errors="replace"))


def _doctr_page_result(page: Any) -> OCRResult:
    height, width = page.dimensions
    lines, words = [], []
    for block in page.blocks:
        for line in block.lines:
            line_text = " ".join(word.value for word in line.words if word.value)
            if line_text:
                lines.append(line_text)
            for word in line.words:
                if not word.value:
                    continue
                # docTR outputs either two corners or a four-point NumPy
                # polygon. Invalid geometry should not discard recognized text.
                try:
                    xs, ys = zip(*word.geometry)
                    bbox = (min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height)
                    words.append({
                        "text": word.value,
                        "bbox": tuple(map(float, bbox)),
                        "confidence": float(getattr(word, "confidence", 1.0)),
                    })
                except (AttributeError, TypeError, ValueError):
                    continue
    return OCRResult("doctr" if lines else None, lines, words)


def recognize_image(
    image_path: str | Path,
    *,
    layout: Literal["figure", "page", "table"] = "figure",
    fallback: Literal["doctr", "easyocr"] = "doctr",
    review: bool = False,
) -> OCRResult:
    path = Path(image_path)
    result = _recognize_local(path, layout, fallback)
    if review and result.words:
        review_numbers(path, result, layout)
    return result


def _recognize_local(path: Path, layout: str, fallback: str) -> OCRResult:
    if not path.is_file():
        return OCRResult()
    executable = tesseract_path()
    if executable:
        try:
            result = _tesseract(path, executable, layout)
            if result.lines:
                return result
        except Image.DecompressionBombError:
            return OCRResult()
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if settings.ocr_engine == "tesseract":
        return OCRResult()
    if fallback == "easyocr" and settings.ocr_engine == "auto":
        try:
            reader = _easyocr_reader(settings.figure_ocr_langs)
            lines = [text for _, text, _ in reader.readtext(str(path)) if text]
            return OCRResult("easyocr" if lines else None, lines)
        except Exception:
            return OCRResult()
    if not settings.doctr_enabled:
        return OCRResult()
    predictor = _doctr_predictor()
    if predictor is None:
        return OCRResult()
    try:
        from doctr.io import DocumentFile

        result = predictor(DocumentFile.from_images(str(path)))
        return _doctr_page_result(result.pages[0])
    except Exception:
        return OCRResult()


@lru_cache(maxsize=1)
def _easyocr_reader(languages: str):
    import easyocr

    return easyocr.Reader([lang.strip() for lang in languages.split(",") if lang.strip()], gpu=False)


def ocr_image_lines(image_path: str | Path) -> list[str]:
    return recognize_image(image_path).lines


def ocr_image_text(image_path: str | Path, max_chars: int | None = None) -> str:
    if not settings.figure_ocr_enabled:
        return ""
    return recognize_image(image_path).text(max_chars)


def ocr_image_words(image_path: str | Path) -> list[dict[str, Any]]:
    words = recognize_image(image_path, layout="table").words
    return [{"text": word["text"], "bbox": word["bbox"]} for word in words]


@lru_cache(maxsize=1)
def _doctr_predictor():
    if not settings.doctr_enabled:
        return None
    try:
        from doctr.models import ocr_predictor
    except Exception:
        return None

    try:
        predictor = ocr_predictor(
            det_arch=settings.doctr_det_arch,
            reco_arch=settings.doctr_reco_arch,
            pretrained=True,
            assume_straight_pages=False,
        )
    except Exception:
        return None

    try:
        import torch

        device = _torch_device()
        predictor.det_model.to(device)
        predictor.reco_model.to(device)
    except Exception:
        pass
    return predictor


def _torch_device():
    try:
        import torch
    except Exception:
        return None

    device_name = settings.torch_device.lower()
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_name == "mps" and getattr(torch.backends, "mps", None):
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")
