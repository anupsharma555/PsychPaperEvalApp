#!/usr/bin/env python3
"""Offline extraction agreement diagnostic. Pass PDF paths or quoted glob patterns.

Compare every PDFium page with its corresponding Poppler page. Also render one
interior page per file for Tesseract or use --all-pages. Recheck one page with
--paper HASH_PREFIX --page N. Scores reuse cached page results unless --refresh. The baseline is another text reader, not
ground truth. No document text, filenames, page images or credentials are logged.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from glob import glob
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.compare_ocr_layouts import NUMBER, tokens


def find_inputs(patterns: list[str]) -> tuple[dict[str, Path], int]:
    files = {}
    duplicates = 0
    for pattern in patterns:
        paths = sorted(Path(p) for p in glob(pattern, recursive=True) if Path(p).suffix.lower() == ".pdf")
        if not paths:
            raise ValueError("An input pattern matched no PDFs")
        for path in paths:
            digest = sha256(path.read_bytes()).hexdigest()
            if digest in files:
                duplicates += 1
            else:
                files[digest] = path.resolve()
    return files, duplicates


def normalize(text: str) -> list[str]:
    # PDFium emits U+0002 at some discretionary breaks. Join printed wraps,
    # but preserve comparisons, numeric signs, decimal digits and percentages.
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n")
    text = re.sub(r"[\x02\u00ad]\s*", "", text)
    text = re.sub(r"(?<=[^\W\d_])[-‐][ \t]*\n\s*(?=[^\W\d_])", "", text)
    text = re.sub(r"(?<=\d)\s+%", "%", text)
    text = re.sub(r"(?<=\d)[–-](?=\d)", " ", text)
    return tokens(text)


def measurements(items: list[str]) -> dict[str, Counter]:
    return {
        "tokens": Counter(items),
        "numbers": Counter(item for item in items if NUMBER.fullmatch(item)),
        "trigrams": Counter(zip(items, items[1:], items[2:])),
    }


def compare(reference: list[str], extracted: list[str]) -> dict:
    expected, observed = measurements(reference), measurements(extracted)
    return {
        kind: {
            "reference": sum(values.values()),
            "extracted": sum(observed[kind].values()),
            "matched": sum((values & observed[kind]).values()),
        }
        for kind, values in expected.items()
    }


def combine(rows: list[dict]) -> dict:
    """Pool *matched* counts only after pairing pages to prevent cross-page credit."""
    result = {}
    for kind in ("tokens", "numbers", "trigrams"):
        counts = {name: sum(row[kind][name] for row in rows) for name in ("reference", "extracted", "matched")}
        total, found, hits = counts["reference"], counts["extracted"], counts["matched"]
        result[kind] = {
            **counts,
            "precision": hits / found if found else None,
            "recall": hits / total if total else None,
            "f1": 2 * hits / (total + found) if total + found else None,
        }
    return result


def sample_index(pages: list[list[str]]) -> int | None:
    # Select before inspecting OCR or PDFium. Prefer prose near the middle of
    # the article to avoid front matter and reference-heavy final pages.
    indices = range(1, len(pages) - 1)
    counts = {i: sum(word.isalpha() and len(word) >= 3 for word in pages[i]) for i in indices}
    if max(counts.values(), default=0) < 100:
        return None
    cutoff = max(100, max(counts.values()) * 0.65)
    candidates = [i for i in indices if counts[i] >= cutoff]
    return min(candidates, key=lambda i: abs(i - (len(pages) - 1) / 2))


def run_local(command: list[str], *, data: bytes | None = None) -> str:
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "TESSDATA_PREFIX") if k in os.environ}
    run = subprocess.run(command, input=data, env=env, capture_output=True, timeout=60, check=True)
    return run.stdout.decode("utf-8", errors="replace")


def sample_ocr(page) -> list[str]:
    if page.get_width() * page.get_height() * 9 > 25_000_000:
        raise ValueError("Page exceeds raster size limit")
    with closing(page.render(scale=3)) as bitmap, BytesIO() as image:
        bitmap.to_pil().save(image, format="PNG")
        return normalize(run_local(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "3"],
                                   data=image.getvalue()))


def ocr_page(document, index, reference, cache_path, refresh):
    if not refresh and cache_path.exists():
        try:
            saved = json.loads(cache_path.read_text())
            if saved["ocr"]["tokens"]["reference"] == len(reference):
                return {**saved, "reused": True}
        except (OSError, KeyError, TypeError, ValueError):
            pass
    started = perf_counter()
    try:
        with closing(document[index]) as page:
            result = combine([compare(reference, sample_ocr(page))])
    except Exception as error:
        return {"ocr_error": type(error).__name__}
    record = {"ocr": result, "seconds": round(perf_counter() - started, 4)}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(cache_path)
    return {**record, "reused": False}


def inspect_pdf(digest: str, path: Path, cache: Path, options: argparse.Namespace) -> dict:
    import pypdfium2 as pdfium

    raw = run_local(["pdftotext", "-enc", "UTF-8", str(path), "-"])
    baseline = [normalize(page) for page in raw.removesuffix("\f").split("\f")]
    sample = sample_index(baseline)
    if sample is None:
        sample = len(baseline) // 2  # Image-heavy paper. OCR even without a text baseline.
    rows = []
    with closing(pdfium.PdfDocument(path)) as document:
        if len(document) != len(baseline):
            raise ValueError("Unaligned page counts")
        if options.page and options.page > len(document):
            raise ValueError("Page out of range")
        for i, expected in enumerate(baseline):
            if options.page and options.page != i + 1:
                continue
            with closing(document[i]) as page, closing(page.get_textpage()) as text:
                native = combine([compare(expected, normalize(text.get_text_bounded()))])
            row = {"page": i + 1, "pdfium": native, "has_reference": bool(expected)}
            if options.all_pages or options.page or i == sample:
                target = cache / digest / f"{i+1}.json"
                row.update(ocr_page(document, i, expected, target, options.refresh or options.page))
            rows.append(row)
    return {"sha256": digest, "pages": len(baseline), "sample_page": sample + 1,
            "results": rows, **summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    # Image-only pages can add useful OCR text beyond the reference. Report
    # volume separately and never count those tokens as errors.
    scored = [r for r in rows if r["has_reference"]]
    paired = [r for r in scored if "ocr" in r]
    return {
        "pages_checked": len(rows),
        "no_text_reference": len(rows) - len(scored),
        "ocr_completed": sum("ocr" in r for r in rows),
        "ocr_reused": sum(bool(r.get("reused")) for r in rows),
        "ocr_failed": sum("ocr_error" in r for r in rows),
        "ocr_unscored_tokens": sum(r["ocr"]["tokens"]["extracted"] for r in rows
                                    if not r["has_reference"] and "ocr" in r),
        "ocr_scored": len(paired),
        "pooled": {
            "pdfium": combine([r["pdfium"] for r in scored]),
            "pdfium_paired": combine([r["pdfium"] for r in paired]),
            "tesseract": combine([r["ocr"] for r in paired]),
        },
    }


def review_order(papers: list[dict]) -> list[dict]:
    reviews = []
    for paper in papers:
        for r in paper.get("results", []):
            item = {"sha256": paper["sha256"], "page": r["page"]}
            if "ocr_error" in r:
                reviews.append({**item, "reason": "ocr_error"})
            elif "ocr" in r and not r["has_reference"]:
                reviews.append({**item, "reason": "no_text_reference"})
            elif "ocr" in r:
                scores = {k: v["f1"] for k, v in r["ocr"].items() if v["f1"] is not None}
                reviews.append({**item, "reason": "agreement", "min_f1": min(scores.values()), **scores})
    priority = {"ocr_error": 0, "no_text_reference": 1, "agreement": 2}
    return sorted(reviews, key=lambda item: (priority[item["reason"]], item.get("min_f1", 0)))


def check_one(job):
    try:
        return inspect_pdf(*job)
    except Exception as error:
        return {"sha256": job[0], "error": type(error).__name__}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--refresh", action="store_true", help="ignore and replace existing cached scores")
    parser.add_argument("--paper", help="unique SHA-256 prefix")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-pages", action="store_true")
    mode.add_argument("--page", type=int, help="force an OCR recheck for one 1-based page of a single PDF")
    args = parser.parse_args()
    for tool in ("pdftotext", "tesseract"):
        if not shutil.which(tool):
            parser.error(f"{tool} is required")
    try:
        files, duplicates = find_inputs(args.patterns)
    except (OSError, ValueError):
        parser.error("Every input must match readable PDF files")
    if args.paper:
        files = {digest: path for digest, path in files.items() if digest.startswith(args.paper.lower())}
        if len(files) != 1:
            parser.error("--paper must identify exactly one input")
    if args.page is not None and (len(files) != 1 or args.page < 1):
        parser.error("--page requires a positive page number and one paper")
    name = "recheck" if args.page else "all-pages" if args.all_pages else "corpus"
    output = args.output or ROOT / "output" / "fidelity" / f"{name}.json"
    versions = {
        "pypdfium2": version("pypdfium2"),
        "tesseract": run_local(["tesseract", "--version"]).splitlines()[0],
        "pdftotext": subprocess.run([shutil.which("pdftotext"), "-v"], capture_output=True, env={}, timeout=10,
                                    check=True, text=True).stderr.splitlines()[0],
    }
    signature = sha256(json.dumps(versions).encode() + Path(__file__).read_bytes()
                       + (ROOT / "scripts" / "compare_ocr_layouts.py").read_bytes()).hexdigest()
    cache = output.parent / "cache" / signature
    jobs = [(digest, path, cache, args) for digest, path in files.items()]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        papers = list(pool.map(check_one, jobs))
    results = [row for paper in papers for row in paper.get("results", [])]
    report = {
        "baseline": "Poppler pdftotext default reading order",
        "versions": versions, "cache_signature": signature, "workers": args.workers,
        "elapsed_seconds": round(perf_counter() - started, 3),
        "mode": name, "dpi": 216, "psm": 3,
        "unique_papers": len(files), "duplicates_skipped": duplicates,
        "papers_failed": sum("error" in paper for paper in papers),
        **summarize(results), "papers": papers, "review_order": review_order(papers),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(files)} papers, {len(results)} pages, {report['ocr_completed']} OCR reads, "
          f"{report['ocr_scored']} with reference text")
    return int(bool(report["papers_failed"] or report["ocr_failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
