from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import httpx
import pandas as pd
from PIL import Image
from sqlmodel import Session

from app.core.config import settings
from app.db.models import Asset, Chunk
from app.services.author_utils import normalize_author_name, sanitize_author_list
from app.services.analysis.ocr import OCRResult, ocr_image_text, recognize_image, tesseract_path
from app.services.analysis.media_cleaning import clean_figure_caption, clean_figure_ocr_text
from app.services.analysis.utils import extract_refs_from_text
from app.services.storage import artifacts_dir


@dataclass
class FigureAsset:
    path: Path | None
    caption: str | None
    fig_type: str | None
    page: int | None
    meta: dict[str, Any]


@dataclass
class TableTextAsset:
    table_id: str
    caption: str
    text: str
    page: int | None
    meta: dict[str, Any]


TABLE_TITLE_RE = re.compile(r"\bT\s*A\s*B\s*L\s*E\s*([sS]?\d+[A-Za-z]?)\b", re.IGNORECASE)


STRUCTURED_ABSTRACT_PREFIX_RE = re.compile(
    r"(?i)\b(objective|objectives|background|aim|aims|purpose|hypothesis|method|methods|design|results|conclusion|conclusions|participants|sample|analysis)\s*:"
)


INTRODUCTION_HEURISTIC_TOKENS: tuple[str, ...] = (
    "introduction",
    "background",
    "objective",
    "aim",
    "aims",
    "rationale",
    "hypoth",
    "motivation",
    "purpose",
)
METHODS_HEURISTIC_TOKENS: tuple[str, ...] = (
    "method",
    "methods",
    "material",
    "materials",
    "participant",
    "participants",
    "sample",
    "procedure",
    "protocol",
    "acquisition",
    "processing",
    "preprocess",
    "analysis",
    "network construction",
    "seed-based",
    "mdmr",
    "assessment",
    "connectivity maps",
    "scanner",
    "imag",
    "supplementary",
    "covariate",
    "assay",
    "cell line",
    "cell clone",
    "cell culture",
    "cloning",
    "construct",
    "expression vector",
    "flp-in",
    "mutagenesis",
    "pcr",
    "primer",
    "plasmid",
    "qpcr",
    "sanger",
    "sequencing",
    "selection",
    "transfection",
    "vector",
)
RESULTS_HEURISTIC_TOKENS: tuple[str, ...] = (
    "result",
    "finding",
    "found",
    "identified",
    "identify",
    "revealed",
    "hyperconnectivity",
    "hypoconnectivity",
    "dysconnectivity",
    "association",
    "associated",
    "effect",
    "effects",
    "connectivity",
    "foci",
)
DISCUSSION_HEURISTIC_TOKENS: tuple[str, ...] = (
    "discussion",
    "interpret",
    "implication",
    "limitation",
    "limitations",
    "consider",
    "generalizab",
    "to date",
    "in our study",
    "in contrast",
    "consistent with",
)
CONCLUSION_HEURISTIC_TOKENS: tuple[str, ...] = (
    "conclusion",
    "concluding",
    "overall",
    "future research",
    "longitudinal",
    "summary",
    "in summary",
)


def _contains_token(text: str, token: str) -> bool:
    return token in text


def _contains_any(text: str, tokens: tuple[str, ...]) -> bool:
    lowered = text
    return any(_contains_token(lowered, token) for token in tokens)


def _infer_section_from_text(text: str, *, idx: int, total_chunks: int, prev_section: str | None = None) -> str:
    lowered = (text or "").lower()
    if not lowered:
        return "unknown"

    # Line-level section signals are usually strongest signals.
    match = re.match(r"\s*(objective|objectives|background|aim|aims|purpose|hypothesis|method|methods|design|results|discussion|conclusion|conclusions)\s*:", lowered)
    if match:
        token = match.group(1)
        if token in {"objective", "objectives", "background", "aim", "aims", "purpose", "hypothesis"}:
            return "introduction"
        if token in {"method", "methods", "design"}:
            return "methods"
        if token in {"results", "result"}:
            return "results"
        if token in {"discussion"}:
            return "discussion"
        if token in {"conclusion", "conclusions"}:
            return "conclusion"

    if _contains_any(lowered, CONCLUSION_HEURISTIC_TOKENS):
        return "conclusion"
    if _contains_any(lowered, DISCUSSION_HEURISTIC_TOKENS):
        return "discussion"
    if _contains_any(lowered, RESULTS_HEURISTIC_TOKENS):
        return "results"
    if _contains_any(lowered, METHODS_HEURISTIC_TOKENS):
        return "methods"
    if _contains_any(lowered, INTRODUCTION_HEURISTIC_TOKENS):
        return "introduction"

    # Positional fallback keeps a coherent narrative flow when headings are weak.
    if not total_chunks:
        return "unknown"
    pos = float(idx) / float(max(1, total_chunks - 1))
    if pos <= 0.18:
        return "introduction"
    if pos <= 0.40:
        return "methods"
    if pos <= 0.74:
        return "results"
    if pos <= 0.90:
        return "discussion"

    # Prefer explicit previous section over hard boundary at the document tail.
    if prev_section in {"introduction", "methods", "results", "discussion"}:
        return prev_section
    return "conclusion"


def _normalize_section_title(title: str) -> str:
    text = " ".join(str(title or "").split()).strip().lower()
    if not text:
        return "unknown"
    if _contains_any(text, CONCLUSION_HEURISTIC_TOKENS):
        return "conclusion"
    if _contains_any(text, DISCUSSION_HEURISTIC_TOKENS):
        return "discussion"
    if _contains_any(text, RESULTS_HEURISTIC_TOKENS):
        return "results"
    if _contains_any(text, METHODS_HEURISTIC_TOKENS):
        return "methods"
    if _contains_any(text, INTRODUCTION_HEURISTIC_TOKENS) or text == "introduction" or "abstract" in text:
        return "introduction"
    return "unknown"


def _split_structured_abstract(text: str) -> list[tuple[str, str]]:
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return []
    matches = list(STRUCTURED_ABSTRACT_PREFIX_RE.finditer(clean))
    if not matches:
        return [("abstract", clean)]
    out: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        label = str(match.group(1) or "").strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(clean)
        statement = clean[start:end].strip(" -;,:")
        if statement:
            out.append((label or "abstract", statement))
    return out or [("abstract", clean)]


_OCR_HEADING = re.compile(
    r"^(?:\d+\.?\s+)?(abstract|introduction|background|objective|methods?|materials and methods|"
    r"results?|discussion|conclusions?|limitations)(?:\s*:|\s*$)",
    re.IGNORECASE,
)


def _ocr_page_blocks(lines: list[str], page: int | None) -> Iterable[tuple[str, str]]:
    """Separate explicit headings and keep page text inside analysis prompt bounds."""
    title = f"Page {page}"
    block: list[str] = []
    length = 0
    for line in lines:
        heading = _OCR_HEADING.match(line)
        if block and (heading or length + len(line) > 3000):
            yield title, " ".join(block)
            block = []
            length = 0
        if heading:
            title = heading.group(1)
        block.append(line)
        length += len(line) + 1
    if block:
        yield title, " ".join(block)


def parse_pdf_validated(
    session: Session,
    document_id: int,
    asset: Asset,
    path: Path,
    counts: dict[str, int],
) -> dict[str, int]:
    _validate_stack()
    native = settings.parser_engine == "native"
    if native:
        from app.services.native_pdf import native_text_blocks
        from app.services.paper_identity import extract_paper_identity

        tei_xml = ""
        meta = {"source": "pdftotext"}
        if asset.kind == "main":
            meta.update(extract_paper_identity(path))
        text_blocks = native_text_blocks(path)
        if text_blocks:
            first_meta = json.loads(text_blocks[0].get("meta") or "{}")
            if first_meta.get("paper_title"):
                meta.setdefault("title", first_meta["paper_title"])
    else:
        tei_xml = _grobid_fulltext(path)
        meta = _extract_tei_metadata(tei_xml)
        text_blocks = _tei_to_text_chunks(tei_xml)
    for idx, text_block in enumerate(text_blocks):
        chunk = Chunk(
            document_id=document_id,
            asset_id=asset.id,
            anchor=text_block["anchor"],
            modality="text",
            content=text_block["text"],
            meta=text_block.get("meta"),
        )
        session.add(chunk)
        counts["text"] += 1

    for table_asset in _tei_table_text_extract(tei_xml) if tei_xml else []:
        _store_table_text(session, document_id, asset, table_asset)
        counts["table"] += 1

    figures = _pdffigures2_extract(path, document_id) if tei_xml or text_blocks else []
    if native and text_blocks:
        _recover_native_tables(path, figures, artifacts_dir(document_id) / "native_tables" / f"asset_{asset.id}")
    if not figures:
        if tei_xml:
            figures = _tei_figure_legend_extract(tei_xml, pdf_path=path, document_id=document_id)
        figures = _merge_figure_assets(figures, _figure_assets_from_text_chunks(text_blocks))
    if text_blocks and asset.kind == "main":
        figures.extend(_recover_missing_figures(
            path, figures, artifacts_dir(document_id) / "figure_pages" / f"asset_{asset.id}"
        ))
    parse_ocr = settings.figure_ocr_enabled and settings.figure_ocr_parse_enabled
    # The figure analyzer deliberately skips full-page rasters. Preserve the
    # page as text evidence only when the scholarly parser produced no text.
    needs_page_text = not text_blocks and parse_ocr
    image_pages = _image_only_pages(path) if text_blocks and parse_ocr else []
    omitted = 0
    if image_pages:
        covered = {fig.page for fig in figures if fig.path}
        pending = [n for n in image_pages if n not in covered]
        limit = max(0, settings.ocr_max_pages)
        pages = _fallback_page_images(path, document_id, asset.id, for_text=False, selected=pending[:limit])
        figures.extend(pages)
        omitted = len(pending) - len(pages)
        if omitted:
            meta.update(
                quality_flags=["incomplete_image_page_ocr"],
                image_pages_omitted=omitted,
                ocr_max_pages=limit,
            )
    elif not figures or needs_page_text:
        figures.extend(_fallback_page_images(path, document_id, asset.id, for_text=needs_page_text))
    if meta:
        session.add(Chunk(
            document_id=document_id,
            asset_id=asset.id,
            anchor="meta:native" if native else "meta:tei",
            modality="meta",
            content=json.dumps(meta),
        ))
    for fig in figures:
        if fig.path and fig.fig_type and fig.fig_type.lower() == "table":
            native_rows = fig.meta.get("native_rows")
            if native_rows:
                table_df = pd.DataFrame({"table_text": native_rows})
            else:
                table_df = _table_from_image(fig.path, review=not image_pages)
            if table_df is None:
                continue
            _store_table(
                session,
                document_id,
                asset,
                table_df,
                f"table:{fig.meta['table_id']}" if native_rows else f"table:{fig.path.stem}",
                extra_meta={
                    "caption": fig.caption,
                    "source": fig.meta.get("source") or "pdffigures2",
                    "asset_kind": asset.kind,
                    "table_image_path": str(fig.path.resolve()),
                    "ocr_source": table_df.attrs.get("ocr_source"),
                    "ocr_review": table_df.attrs.get("ocr_review"),
                    "page": fig.page,
                    "figure_id": None if native_rows else _normalize_figure_id(fig.caption or fig.path.stem),
                    "quality_flags": ["text_backed_table"] if native_rows else [],
                    **({"table_id": fig.meta["table_id"], "pages": fig.meta["pages"]} if native_rows else {}),
                },
            )
            counts["table"] += 1
            continue

        source = str(fig.meta.get("source") or "pdffigures2")
        page_image = fig.fig_type == "page"
        caption_page = source == "pdf_caption_page"
        labels_only = page_image and bool(image_pages) and not caption_page
        ocr = OCRResult()
        if fig.path and parse_ocr and not caption_page:
            ocr = recognize_image(
                fig.path,
                layout="page" if page_image else "figure",
                review=not image_pages and (not page_image or needs_page_text),
            )
        ocr_text = ocr.text(settings.figure_ocr_max_chars) if labels_only else clean_figure_ocr_text(ocr.text())
        if page_image and needs_page_text and not ocr.lines:
            raise RuntimeError(
                f"No readable text from page {fig.page} during OCR. "
                "Check the scan or provide a searchable PDF."
            )
        blocks = _ocr_page_blocks(ocr.lines, fig.page) if page_image and needs_page_text else ()
        for index, (title, content) in enumerate(blocks):
            session.add(
                Chunk(
                    document_id=document_id,
                    asset_id=asset.id,
                    anchor=f"ocr:{asset.id}:page:{fig.page}:{index}",
                    modality="text",
                    content=content,
                    meta=json.dumps(
                        {
                            **fig.meta,
                            "ocr_source": ocr.source,
                            "ocr_review": ocr.review,
                            "page": fig.page,
                            "section_raw_title": title,
                            "section_norm": _normalize_section_title(title),
                            "quality_flags": ["ocr_page_text"],
                        }
                    ),
                )
            )
            counts["text"] += 1
        clean_caption = clean_figure_caption(fig.caption)
        refs = set() if labels_only else extract_refs_from_text(f"{clean_caption or ''} {ocr_text or ''}")
        figure_id = (
            _normalize_figure_id(clean_caption or (fig.path.stem if fig.path else ""))
            or str(fig.meta.get("figure_id") or "").strip()
            or None
        )
        meta_obj = {
            "caption": clean_caption,
            "raw_caption": fig.caption,
            "fig_type": fig.fig_type,
            "page": fig.page,
            "source": source,
            "extra": fig.meta,
            "asset_kind": asset.kind,
            "figure_refs": sorted(refs),
            "figure_id": figure_id,
            "quality_flags": ["unverified_image_labels"] if labels_only else [],
            "ocr_source": ocr.source if ocr_text else None,
            "ocr_review": ocr.review,
        }
        if fig.path:
            meta_obj["path"] = str(fig.path.resolve())
        if caption_page:
            meta_obj["quality_flags"].append("full_page_preview")
        if labels_only and not ocr_text:
            meta_obj["quality_flags"].append("no_readable_labels")
        if labels_only and omitted:
            meta_obj["quality_flags"].append("incomplete_image_page_ocr")
            meta_obj["image_pages_omitted"] = omitted
        if ocr_text:
            meta_obj["ocr_text"] = ocr_text
        anchor_suffix = _safe_anchor_suffix(figure_id or (fig.path.stem if fig.path else f"tei_{counts['figure'] + 1}"))
        chunk = Chunk(
            document_id=document_id,
            asset_id=asset.id,
            anchor=f"figure:{anchor_suffix}",
            modality="figure",
            content=clean_caption or "",
            meta=json.dumps(meta_obj),
        )
        session.add(chunk)
        counts["figure"] += 1

    session.commit()
    return counts


def _extract_tei_metadata(tei_xml: str) -> dict[str, Any]:
    import xml.etree.ElementTree as ET

    def _text(node) -> str:
        if node is None:
            return ""
        return " ".join(node.itertext()).strip()

    try:
        root = ET.fromstring(tei_xml)
    except Exception:
        return {}
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}

    title = ""
    title_nodes = root.findall(".//tei:titleStmt/tei:title", ns)
    if title_nodes:
        title = _text(title_nodes[0])
    if not title:
        title_node = root.find(".//tei:title[@type='main']", ns)
        title = _text(title_node)

    authors = []
    metadata_source = "tei_unknown"
    author_nodes = root.findall(
        ".//tei:teiHeader//tei:fileDesc//tei:sourceDesc//tei:biblStruct//tei:analytic//tei:author",
        ns,
    )
    if author_nodes:
        metadata_source = "tei_analytic"
    if not author_nodes:
        author_nodes = root.findall(".//tei:teiHeader//tei:fileDesc//tei:titleStmt//tei:author", ns)
        if author_nodes:
            metadata_source = "tei_title_stmt"
    for author in author_nodes:
        pers = author.find("./tei:persName", ns)
        if pers is None:
            pers = author.find(".//tei:persName", ns)
        if pers is not None:
            forenames = [n.text for n in pers.findall(".//tei:forename", ns) if n.text]
            surname = pers.find(".//tei:surname", ns)
            parts = []
            if forenames:
                parts.append(" ".join(forenames))
            if surname is not None and surname.text:
                parts.append(surname.text)
            name = normalize_author_name(" ".join(parts))
            if name:
                authors.append(name)
                continue
        # Prefer direct text/name children before broader descendant text to avoid
        # affiliation spillover being interpreted as an author.
        direct_name = normalize_author_name(author.text)
        if direct_name:
            authors.append(direct_name)
            continue
        name_node = author.find("./tei:name", ns)
        if name_node is not None:
            nested_name = normalize_author_name(_text(name_node))
            if nested_name:
                authors.append(nested_name)
                continue
        fallback_name = normalize_author_name(_text(author))
        if fallback_name:
            authors.append(fallback_name)

    authors, authors_extracted_count = sanitize_author_list(authors, max_items=24)

    journal = ""
    journal_node = root.find(".//tei:sourceDesc//tei:monogr//tei:title[@level='j']", ns)
    if journal_node is None:
        journal_node = root.find(".//tei:sourceDesc//tei:monogr//tei:title", ns)
    journal = _text(journal_node)

    date = ""
    date_node = root.find(".//tei:sourceDesc//tei:monogr//tei:imprint//tei:date", ns)
    if date_node is None:
        date_node = root.find(".//tei:publicationStmt//tei:date", ns)
    if date_node is not None:
        date = date_node.get("when") or _text(date_node)

    meta = {
        "title": title,
        "authors": authors,
        "authors_extracted_count": authors_extracted_count,
        "authors_display_count": len(authors),
        "metadata_source": metadata_source,
        "journal": journal,
        "date": date,
    }
    return {k: v for k, v in meta.items() if v}


def _image_only_pages(path: Path) -> list[int]:
    """Find nonblank raster pages omitted by a partial scholarly text parse."""
    pages = []
    try:
        import pypdfium2 as pdfium

        with closing(pdfium.PdfDocument(str(path))) as pdf:
            for index in range(len(pdf)):
                with closing(pdf[index]) as page, closing(page.get_textpage()) as text:
                    if text.count_chars() > 64 or text.get_text_bounded().strip():
                        continue
                    if not any(page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE])):
                        continue
                    # An empty scan can still be a full-page white raster.
                    with closing(page.render(scale=128 / max(page.get_size()))) as bitmap:
                        low, high = bitmap.to_pil().convert("L").getextrema()
                        if low != high:
                            pages.append(index + 1)
    except Exception:
        # Do not block existing text extraction for PDFs unsupported by PDFium.
        return pages
    return pages


def _fallback_page_images(
    pdf_path: Path,
    document_id: int,
    asset_id: int | None,
    *,
    for_text: bool,
    selected: list[int] | None = None,
) -> list[FigureAsset]:
    if selected == []:
        return []
    try:
        import pypdfium2 as pdfium
    except ImportError:
        if for_text:
            raise RuntimeError("Page OCR requires pypdfium2.") from None
        return []
    fig_dir = artifacts_dir(document_id) / "figures_fallback"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures: list[FigureAsset] = []
    with closing(pdfium.PdfDocument(str(pdf_path))) as pdf:
        total_pages = len(pdf)
        max_pages = min(settings.ocr_max_pages if for_text else settings.figure_fallback_max_pages, total_pages)
        if for_text and total_pages > max_pages:
            raise RuntimeError(
                f"No extracted text. Page OCR would omit part of this {total_pages}-page file. "
                "Provide a searchable PDF or increase OCR_MAX_PAGES."
            )
        page_numbers = selected if selected is not None else range(1, max_pages + 1)
        for number in page_numbers:
            i = number - 1
            try:
                with closing(pdf.get_page(i)) as page:
                    # Higher resolution helps distinguish small decimals and
                    # superscripts. Bound the raster size for oversized pages.
                    scale = settings.figure_fallback_scale
                    if for_text:
                        scale = max(scale, 3.0)
                    width, height = page.get_size()
                    scale = min(scale, 4800 / max(width, height))
                    image_path = fig_dir / f"asset_{asset_id}_page_{number}.png"
                    with closing(page.render(scale=scale)) as bitmap:
                        bitmap.to_pil().save(image_path, "PNG")
                figures.append(
                    FigureAsset(
                        path=image_path,
                        caption=(
                            f"Page {number} (unverified image labels)"
                            if selected is not None else f"Page {number} raster fallback"
                        ),
                        fig_type="page",
                        page=number,
                        meta={"source": "page_raster_fallback", "total_pages": total_pages},
                    )
                )
            except Exception as exc:
                if for_text:
                    raise RuntimeError(f"Could not render page {number} for OCR.") from exc
    return figures


def _tei_figure_legend_extract(
    tei_xml: str,
    *,
    pdf_path: Path | None = None,
    document_id: int | None = None,
) -> list[FigureAsset]:
    import xml.etree.ElementTree as ET

    def _clean(text: str) -> str:
        return " ".join(str(text or "").split()).strip()

    try:
        root = ET.fromstring(tei_xml)
    except Exception:
        return []

    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    figures: list[FigureAsset] = []
    seen: set[str] = set()
    for idx, node in enumerate(root.findall(".//tei:figure", ns), start=1):
        fig_type = str(node.get("type") or "").strip() or None
        head = _clean(" ".join(head_node.itertext())) if (head_node := node.find("./tei:head", ns)) is not None else ""
        label = _clean(" ".join(label_node.itertext())) if (label_node := node.find("./tei:label", ns)) is not None else ""
        desc = _clean(" ".join(desc_node.itertext())) if (desc_node := node.find("./tei:figDesc", ns)) is not None else ""
        fallback = _clean(" ".join(node.itertext()))

        parts: list[str] = []
        if desc and _normalize_figure_id(desc):
            caption = desc
        else:
            for part in (head, desc):
                if part and part not in parts:
                    parts.append(part)
            if not parts and label and not label.isdigit():
                parts.append(label)
            caption = " ".join(parts).strip()
        if not caption:
            caption = fallback
        if len(caption) < 20:
            continue

        figure_id = _normalize_figure_id(caption)
        key = _safe_anchor_suffix(figure_id or caption[:80])
        if key in seen:
            key = f"{key}_{idx}"
        seen.add(key)

        coords = str(node.get("coords") or "").strip()
        page = _page_from_tei_coords(coords)
        image_path = _crop_tei_figure_image(pdf_path, document_id, coords, figure_id or str(idx))
        figures.append(
            FigureAsset(
                path=image_path,
                caption=caption,
                fig_type=fig_type,
                page=page,
                meta={
                    "source": "grobid_tei_figure",
                    "xml_id": node.get("{http://www.w3.org/XML/1998/namespace}id") or node.get("id"),
                    "coords": coords,
                    "figure_id": figure_id,
                },
            )
        )
    return figures


def _tei_table_text_extract(tei_xml: str) -> list[TableTextAsset]:
    import xml.etree.ElementTree as ET

    def _clean(text: str) -> str:
        return " ".join(str(text or "").split()).strip()

    try:
        root = ET.fromstring(tei_xml)
    except Exception:
        return []

    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    tables: list[TableTextAsset] = []
    seen: set[str] = set()

    def append_table(
        *,
        table_id: str | None,
        caption: str,
        text: str,
        page: int | None,
        meta: dict[str, Any],
    ) -> None:
        normalized_id = _normalize_table_id_value(table_id) or _normalize_table_id(caption or text)
        if not normalized_id:
            return
        clean_text = _clean(text)
        clean_caption = _clean(caption)
        if len(clean_text) < 20 and len(clean_caption) < 20:
            return
        key = _safe_anchor_suffix(normalized_id)
        if key in seen:
            return
        seen.add(key)
        tables.append(
            TableTextAsset(
                table_id=normalized_id,
                caption=clean_caption or f"Table {normalized_id}",
                text=clean_text or clean_caption,
                page=page,
                meta=meta,
            )
        )

    for idx, div in enumerate(root.findall(".//tei:body//tei:div", ns), start=1):
        head_node = div.find("./tei:head", ns)
        head = _clean(" ".join(head_node.itertext())) if head_node is not None else ""
        table_id = _normalize_table_id(head)
        if not table_id:
            continue
        text = _clean(" ".join(div.itertext()))
        append_table(
            table_id=table_id,
            caption=head,
            text=text,
            page=_page_from_first_descendant_coords(div),
            meta={
                "source": "grobid_tei_table_text",
                "xml_id": div.get("{http://www.w3.org/XML/1998/namespace}id") or div.get("id"),
                "tei_node": "div",
                "tei_index": idx,
            },
        )

    for idx, node in enumerate(root.findall(".//tei:figure", ns), start=1):
        fig_type = str(node.get("type") or "").strip().lower()
        head = _clean(" ".join(head_node.itertext())) if (head_node := node.find("./tei:head", ns)) is not None else ""
        label = _clean(" ".join(label_node.itertext())) if (label_node := node.find("./tei:label", ns)) is not None else ""
        desc = _clean(" ".join(desc_node.itertext())) if (desc_node := node.find("./tei:figDesc", ns)) is not None else ""
        text = _clean(" ".join(node.itertext()))
        caption = " ".join(part for part in (head, desc or label) if part).strip() or text
        table_id = _normalize_table_id(caption or text)
        if fig_type != "table" and not table_id:
            continue
        append_table(
            table_id=table_id,
            caption=caption,
            text=text,
            page=_page_from_tei_coords(str(node.get("coords") or "")),
            meta={
                "source": "grobid_tei_table_figure",
                "xml_id": node.get("{http://www.w3.org/XML/1998/namespace}id") or node.get("id"),
                "tei_node": "figure",
                "tei_index": idx,
                "coords": str(node.get("coords") or "").strip(),
            },
        )

    return tables


def _figure_assets_from_text_chunks(text_blocks: list[dict[str, Any]]) -> list[FigureAsset]:
    figures: list[FigureAsset] = []
    for idx, block in enumerate(text_blocks, start=1):
        text = str(block.get("text") or "").strip()
        if not text:
            continue
        meta_raw = block.get("meta")
        try:
            meta_obj = json.loads(meta_raw) if isinstance(meta_raw, str) else {}
        except Exception:
            meta_obj = {}
        raw_title = str(meta_obj.get("section_raw_title") or meta_obj.get("section") or "").strip()
        figure_id = _normalize_figure_id(raw_title) or _normalize_figure_id(text)
        if not figure_id:
            continue
        if not re.match(r"(?i)^\s*(?:fig(?:ure)?\.?\s*)", raw_title) and not re.match(
            r"(?i)^\s*(?:fig(?:ure)?\.?\s*)", text
        ):
            continue
        figures.append(
            FigureAsset(
                path=None,
                caption=f"{raw_title} {text}".strip() if raw_title else text,
                fig_type=None,
                page=None,
                meta={
                    "source": "grobid_text_figure_caption",
                    "figure_id": figure_id,
                    "section_anchor": block.get("anchor"),
                    "section_raw_title": raw_title,
                    "text_chunk_index": idx,
                },
            )
        )
    return figures


def _merge_figure_assets(primary: list[FigureAsset], secondary: list[FigureAsset]) -> list[FigureAsset]:
    merged: list[FigureAsset] = []
    seen: set[str] = set()
    for fig in [*primary, *secondary]:
        figure_id = _normalize_figure_id(fig.caption or "") or str(fig.meta.get("figure_id") or "")
        key = _safe_anchor_suffix(figure_id or fig.caption or str(len(merged) + 1))
        if key in seen:
            continue
        seen.add(key)
        merged.append(fig)
    return merged


def _crop_tei_figure_image(
    pdf_path: Path | None,
    document_id: int | None,
    coords: str,
    figure_id: str,
) -> Path | None:
    if not pdf_path or document_id is None:
        return None
    boxes = _tei_coord_boxes(coords)
    if not boxes:
        return None
    page_num, x, y, width, height = max(boxes, key=lambda item: item[3] * item[4])
    if width < 40 or height < 40:
        return None
    try:
        import pypdfium2 as pdfium
    except Exception:
        return None
    try:
        pdf = pdfium.PdfDocument(str(pdf_path))
        page = pdf.get_page(page_num - 1)
        scale = max(1.0, float(settings.figure_fallback_scale or 1.0))
        pil = page.render(scale=scale).to_pil()
        crop_box = (
            max(0, int(x * scale)),
            max(0, int(y * scale)),
            min(pil.width, int((x + width) * scale)),
            min(pil.height, int((y + height) * scale)),
        )
        if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
            return None
        out_dir = artifacts_dir(document_id) / "figures_tei"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"figure_{_safe_anchor_suffix(figure_id)}_p{page_num}.png"
        pil.crop(crop_box).save(out_path, "PNG")
        return out_path
    except Exception:
        return None


def _tei_coord_boxes(coords: str) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    for part in str(coords or "").split(";"):
        values = [value.strip() for value in part.split(",")]
        if len(values) != 5:
            continue
        try:
            page = int(float(values[0]))
            x = float(values[1])
            y = float(values[2])
            width = float(values[3])
            height = float(values[4])
        except Exception:
            continue
        if page > 0 and width > 0 and height > 0:
            boxes.append((page, x, y, width, height))
    return boxes


def _page_from_tei_coords(coords: str) -> int | None:
    match = re.search(r"(?:^|;)\s*(\d+)\s*,", str(coords or ""))
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def _page_from_first_descendant_coords(node: Any) -> int | None:
    for descendant in node.iter():
        page = _page_from_tei_coords(str(descendant.get("coords") or ""))
        if page is not None:
            return page
    return None


def _validate_stack() -> None:
    if settings.parser_engine != "native":
        _check_grobid()
    _require_pdffigures2()
    # Avoid loading both PyTorch model stacks on every text-only paper.
    # The table detector validates its imports when a raster table is found.
    if not tesseract_path():
        if settings.ocr_engine == "tesseract":
            raise RuntimeError("Tesseract OCR requires the executable and FIGURE_OCR_LANGS=en.")
        _require_doctr()


def _check_grobid() -> None:
    url = settings.grobid_url.rstrip("/") + "/api/isalive"
    try:
        response = httpx.get(url, timeout=10)
    except httpx.RequestError as exc:
        raise RuntimeError(
            f"GROBID is not reachable at {settings.grobid_url}. "
            "Start the Docker container and try again."
        ) from exc
    if response.status_code != 200:
        raise RuntimeError(
            f"GROBID health check failed ({response.status_code}). "
            "Ensure the service is running."
        )


def _require_pdffigures2() -> None:
    if settings.pdffigures2_cmd:
        if shutil.which(settings.pdffigures2_cmd) is None and not Path(
            settings.pdffigures2_cmd
        ).exists():
            raise RuntimeError(
                "PDFFigures2 command not found. Set PDFFIGURES2_CMD or PDFFIGURES2_JAR."
            )
        return
    if settings.pdffigures2_jar:
        if not Path(settings.pdffigures2_jar).exists():
            raise RuntimeError(
                f"PDFFigures2 jar not found at {settings.pdffigures2_jar}."
            )
        return
    raise RuntimeError(
        "PDFFigures2 is not configured. Set PDFFIGURES2_CMD or PDFFIGURES2_JAR."
    )


def _require_doctr() -> None:
    if not settings.doctr_enabled:
        raise RuntimeError("docTR is disabled (DOCTR_ENABLED=false).")
    try:
        from doctr.models import ocr_predictor  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "docTR is required for OCR in the validated pipeline. "
            "Install backend requirements and retry."
        ) from exc


_PERMISSIONS_SHEET_START = "since january 2020 elsevier has created a covid-19 resource centre"


def _publisher_cover_page_count(pdf_path: Path) -> int | None:
    """Return the PDF length only for a standalone publisher permissions sheet."""
    try:
        import pypdfium2 as pdfium

        with closing(pdfium.PdfDocument(str(pdf_path))) as pdf:
            if len(pdf) < 2:
                return None
            with closing(pdf[0]) as page, closing(page.get_textpage()) as text:
                if text.count_chars() > 1200:
                    return None
                cover = " ".join(text.get_text_bounded().lower().split())
            if not (
                cover.startswith(_PERMISSIONS_SHEET_START)
                and "hereby grants permission" in cover
                and cover.endswith("the covid-19 resource centre remains active.")
                and not re.search(r"\b(?:abstract|introduction|doi)\b", cover)
            ):
                return None
            with closing(pdf[1]) as page, closing(page.get_textpage()) as text:
                if "abstract" in "".join(text.get_text_bounded().lower().split()):
                    return len(pdf)
    except Exception:
        # This is an optional preflight. GROBID may still read a PDF that
        # PDFium cannot open or whose text layer is unavailable.
        return None
    return None


def _restore_grobid_pages(tei_xml: str, page_count: int) -> str | None:
    """GROBID 0.8.2 numbers both surfaces and coordinates relative to start."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(tei_xml)
    except ET.ParseError:
        return None
    surfaces = root.findall(".//{*}surface")
    pages = [node.get("n") for node in surfaces]
    if pages == [str(i) for i in range(2, page_count + 1)]:
        return tei_xml
    if pages != [str(i) for i in range(1, page_count)]:
        # Unknown page mapping or incomplete output. Retry the entire PDF.
        return None
    for number, node in enumerate(surfaces, 2):
        node.set("n", str(number))
    for node in root.iterfind(".//*[@coords]"):
        restored = []
        for box in node.get("coords").split(";"):
            page, sep, position = box.partition(",")
            if not sep or not page.isdecimal() or not 1 <= int(page) < page_count:
                return None
            restored.append(f"{int(page) + 1},{position}")
        node.set("coords", ";".join(restored))
    return ET.tostring(root, encoding="unicode")


def _grobid_fulltext(pdf_path: Path) -> str:
    page_count = _publisher_cover_page_count(pdf_path)
    if page_count:
        response = _request_grobid(pdf_path, start=2)
        if response.status_code == 200:
            restored = _restore_grobid_pages(response.text, page_count)
            if restored is not None:
                return restored
        elif response.status_code not in {204, 400, 422}:
            raise RuntimeError(f"GROBID error {response.status_code}: {response.text[:200]}")

    response = _request_grobid(pdf_path)
    if response.status_code == 204 and settings.figure_ocr_enabled and settings.figure_ocr_parse_enabled:
        return ""
    if response.status_code != 200:
        raise RuntimeError(f"GROBID error {response.status_code}: {response.text[:200]}")
    return response.text


def _request_grobid(pdf_path: Path, *, start: int | None = None) -> httpx.Response:
    url = settings.grobid_url.rstrip("/") + "/api/processFulltextDocument"
    # Explicit zeroes avoid a server default enabling external metadata lookup.
    fields = [
        ("consolidateHeader", "1" if settings.grobid_consolidate_header else "0"),
        ("consolidateCitations", "1" if settings.grobid_consolidate_citations else "0"),
        ("consolidateFunders", "0"),
    ]
    if start:
        fields.append(("start", str(start)))
    if settings.grobid_include_coordinates:
        fields.append(("teiCoordinates", "figure"))
        fields.append(("teiCoordinates", "ref"))
        fields.append(("teiCoordinates", "biblStruct"))

    with pdf_path.open("rb") as f:
        files: list[tuple[str, tuple[str | None, str | bytes, str | None]]] = [
            ("input", (pdf_path.name, f, "application/pdf"))
        ]
        for key, value in fields:
            files.append((key, (None, value, None)))
        return httpx.post(
            url,
            files=files,
            timeout=settings.grobid_timeout_sec,
        )


def _tei_to_text_chunks(tei_xml: str) -> list[dict[str, Any]]:
    import xml.etree.ElementTree as ET

    if not tei_xml:
        return []

    def _clean(text: str) -> str:
        return " ".join(text.split()).strip()

    root = ET.fromstring(tei_xml)
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    chunks: list[dict[str, Any]] = []

    abstract_idx = 0
    for abstract in root.findall(".//tei:abstract", ns):
        text = _clean(" ".join(abstract.itertext()))
        if not text:
            continue
        for prefix, statement in _split_structured_abstract(text):
            section_norm = _normalize_section_title(prefix or "abstract")
            chunks.append(
                {
                    "anchor": "abstract" if abstract_idx == 0 else f"abstract:{abstract_idx}",
                    "text": statement,
                    "meta": json.dumps(
                        {
                            "section": "abstract",
                            "section_raw_title": prefix or "abstract",
                            "section_norm": section_norm if section_norm != "unknown" else "introduction",
                            "section_path": f"abstract/{abstract_idx}",
                            "paragraph_index": abstract_idx,
                            "source": "grobid",
                        }
                    ),
                }
            )
            abstract_idx += 1

    body = root.find(".//tei:text/tei:body", ns)
    if body is None:
        return chunks

    para_idx = 0
    body_sections: list[tuple[str, list[Any]]] = []
    for div in body.findall("./tei:div", ns):
        head = div.find("./tei:head", ns)
        section_title = _clean(" ".join(head.itertext())) if head is not None else ""
        paras = list(div.findall(".//tei:p", ns))
        body_sections.append((section_title, paras))

    total_paragraphs = max(1, sum(len(ps) for _, ps in body_sections))
    prev_section: str | None = None

    for section_title, paragraphs in body_sections:
        raw_title = (section_title or "body").strip()
        section_norm = _normalize_section_title(raw_title or "body")
        for p in paragraphs:
            text = _clean(" ".join(p.itertext()))
            if not text:
                continue

            normalized_section = section_norm
            if normalized_section == "unknown":
                normalized_section = _infer_section_from_text(
                    text,
                    idx=para_idx,
                    total_chunks=total_paragraphs,
                    prev_section=prev_section,
                )

            anchor = f"section:{raw_title or 'body'}:{para_idx}"
            chunks.append(
                {
                    "anchor": anchor,
                    "text": text,
                    "meta": json.dumps(
                        {
                            "section": raw_title or "body",
                            "section_raw_title": raw_title or "body",
                            "section_norm": normalized_section,
                            "section_path": f"{raw_title or 'body'}/{para_idx}",
                            "paragraph_index": para_idx,
                            "source": "grobid",
                        }
                    ),
                }
            )
            if normalized_section != "unknown":
                prev_section = normalized_section
            para_idx += 1

    if not chunks:
        # Fallback: grab all paragraph text in body
        for p in body.findall(".//tei:p", ns):
            text = _clean(" ".join(p.itertext()))
            if not text:
                continue
            chunks.append(
                {
                    "anchor": f"para:{para_idx}",
                    "text": text,
                    "meta": json.dumps(
                        {
                            "section": "body",
                            "section_raw_title": "body",
                            "section_norm": "unknown",
                            "section_path": f"body/{para_idx}",
                            "paragraph_index": para_idx,
                            "source": "grobid",
                        }
                    ),
                }
            )
            para_idx += 1

    return chunks


_Box = tuple[float, float, float, float]


def _table_bounds(paths: list[_Box], label: _Box, width: float) -> tuple[_Box, bool] | None:
    """Identify full-width tables with shaded bands or a ruled column header."""
    left, _, _, bottom = label
    nearby = sorted(
        (box for box in paths if abs(box[0] - left) <= 3 and 0 < box[1] - bottom <= 24),
        key=lambda box: box[1],
    )
    for x, top, right, end in nearby:
        if right - x >= width * 0.6 and end - top > 8:
            # A shaded header and a second identically aligned body band.
            bands = [
                b for a, y, c, b in paths
                if end < y <= end + 180 and b - y > 8 and abs(a - x) < 2 and abs(c - right) < 2
            ]
            if len(bands) == 1:
                return (x, top, right, bands[0]), False
        if end - top < 2:
            # Adjacent column rules under the caption, followed by a single
            # closing rule that spans all columns.
            segments = sorted((a, c) for a, y, c, b in paths if abs(y - top) < 1 and b - y < 2)
            if len(segments) < 2 or any(abs(c - a) > 2 for (_, c), (a, _) in zip(segments, segments[1:])):
                continue
            right = segments[-1][1]
            ends = [
                b for a, y, c, b in paths
                if y > top + 20 and b - y < 2 and abs(a - x) < 2 and abs(c - right) < 2
            ]
            if ends and right - x >= width * 0.6:
                return (x, top, right, min(ends)), True
    return None


def _table_note_end(text: Any, left: float, bottom: float) -> float:
    """Include contiguous notes, stopping before the next caption or prose."""
    lines = sorted(
        (b, d, a, c) for a, b, c, d in (text.get_rect(i) for i in range(text.count_rects()))
        if left - 2 <= a <= left + 8 and bottom - 120 < b < d <= bottom
    )
    end = bottom
    for b, d, a, c in reversed(lines):
        if end - d > 8 or d - b > 8:
            break
        if end == bottom and not re.match(r"^(?:[a-z]$|Abbreviations:|Note:)", text.get_text_bounded(a, b, c, d).strip()):
            break
        end = min(end, b)
    return end


def _native_table_parts(
    pdf: Any, index: int, box: _Box, *, rotated: bool, ruled: bool
) -> tuple[list[str], list[Image.Image]]:
    """Read exact printed rows, joining subsequent pages only on identical headers."""
    import pypdfium2 as pdfium

    left, top, right, bottom = box
    rows, parts = [], []
    for number in range(index, min(index + 8, len(pdf))):
        with closing(pdf[number]) as page, closing(page.get_textpage()) as text:
            width, height = page.get_size()
            if number != index:
                lines = sorted(
                    height - d for a, b, c, d in (
                        obj.get_pos() for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_PATH])
                    ) if abs(a - left) < 2 and abs(c - right) < 2 and d - b < 2
                )
                if len(lines) < 2 or lines[0] > height * 0.2:
                    break
                top, bottom = lines[:2]
            x, y, x2, y2 = (top, left, bottom, right) if rotated else (left, height - bottom, right, height - top)
            if not (0 <= x < x2 <= width and 0 <= y < y2 <= height):
                break
            if not rotated:
                y = _table_note_end(text, x, y)
            fragment = [s.strip() for s in text.get_text_bounded(x, y, x2, y2).splitlines() if s.strip()]
            if not fragment:
                break
            if rows and (len(rows[0]) < 12 or rows[0] not in (fragment[0], " ".join(fragment[:2]))):
                break
            if not rows and (len(fragment) < 3 or sum(bool(re.search(r"\d.*\d", row)) for row in fragment) < 2):
                break
            rows.extend(fragment)
            crop = tuple(max(0, margin - 2) for margin in (x, y, width - x2, height - y2))
            scale = min(2.5, 2000 / max(width, height))
            with closing(page.render(scale=scale, crop=crop)) as bitmap:
                part = bitmap.to_pil().convert("RGB")
            parts.append(part.transpose(Image.Transpose.ROTATE_270) if rotated else part)
            if not ruled or rotated or bottom < height * 0.85:
                break
    return rows, parts


def _matching_table_index(figures: list[FigureAsset], page: int, table_id: str) -> int | None:
    for idx, fig in enumerate(figures):
        if (fig.fig_type or "").lower() != "table" or fig.page != page:
            continue
        if _normalize_table_id(fig.caption or "") == table_id:
            return idx
    return None


def _recover_native_tables(pdf_path: Path, figures: list[FigureAsset], output_dir: Path) -> None:
    """Retain the detector for unknown layouts and raster-only tables."""
    try:
        import pypdfium2 as pdfium

        with closing(pdfium.PdfDocument(str(pdf_path))) as pdf:
            for index in range(len(pdf)):
                with closing(pdf[index]) as page, closing(page.get_textpage()) as text:
                    if page.get_rotation() or not re.search(r"(?im)^table\s+\d", text.get_text_bounded()):
                        continue
                    width, height = page.get_size()
                    paths = [obj.get_pos() for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_PATH])]
                    for i in range(text.count_rects()):
                        rect = text.get_rect(i)
                        marker = text.get_text_bounded(*rect).strip().rstrip(".:")
                        if not re.fullmatch(r"Table\s+[1-9]\d{0,2}", marker, re.IGNORECASE):
                            continue
                        table_id = _normalize_table_id(marker)
                        rotated = rect[3] - rect[1] > rect[2] - rect[0]

                        def orient(box):
                            a, b, c, d = box
                            return (b, a, d, c) if rotated else (a, height - d, c, height - b)

                        label = orient(rect)
                        region = _table_bounds([orient(p) for p in paths], label, height if rotated else width)
                        if not region:
                            continue
                        box, ruled = region
                        x, top, right, _ = box
                        match = _matching_table_index(figures, index + 1, table_id)
                        if match is not None:
                            # Only replace an existing image when both independent
                            # detectors agree on the start and width of a ruled table.
                            area = figures[match].meta.get("regionBoundary") or {}
                            if not ruled or rotated or any(
                                abs(area.get(key, -100) - value) > 5
                                for key, value in (("x1", x), ("x2", right), ("y1", top))
                            ):
                                continue
                        caption_box = (
                            (label[1] - 1, x, top, right) if rotated
                            else (x, height - top, right, height - label[1] + 1)
                        )
                        caption = " ".join(text.get_text_bounded(*caption_box).split())
                        if len(caption) < 14 or _normalize_table_id(caption) != table_id:
                            continue
                        rows, parts = _native_table_parts(pdf, index, box, rotated=rotated, ruled=ruled)
                        if not parts:
                            continue
                        image = Image.new("RGB", (max(im.width for im in parts), sum(im.height for im in parts)), "white")
                        offset = 0
                        for part in parts:
                            image.paste(part, (0, offset))
                            offset += part.height
                        output_dir.mkdir(parents=True, exist_ok=True)
                        path = output_dir / f"table_{table_id}_p{index + 1}.png"
                        image.save(path, "PNG")
                        recovered = FigureAsset(path, caption, "Table", index + 1, {
                            "source": "pdf_native_table",
                            "native_rows": rows,
                            "table_id": table_id,
                            "pages": list(range(index + 1, index + 1 + len(parts))),
                        })
                        if match is None:
                            figures.append(recovered)
                        else:
                            figures[match] = recovered
    except Exception:
        # Native geometry is optional. Existing detector images remain usable.
        return


_FIGURE_CAPTION = re.compile(r"^fig(?:ure)?\.?\s+([1-9]\d{0,2})[.:]\s+", re.I)


def _numbered_caption_excerpts(text: str) -> Iterable[tuple[str, str]]:
    """Require a standalone caption header, never a running reference such as Fig. 1 shows."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = _FIGURE_CAPTION.match(line.strip())
        if not match:
            continue
        body = line.strip()[match.end():]
        if len(body) < 12:
            continue
        # Quote the opening sentence only. A subsequent equation or column
        # may be flattened into unrelated prose by PDF text extraction.
        for following in lines[index + 1:index + 4]:
            if re.search(r"[.!?](?:\s|$)", body) or not following.strip() or _FIGURE_CAPTION.match(following.strip()):
                break
            body += " " + following.strip()
        opening = re.split(r"(?<=[.!?])\s+", body, maxsplit=1)[0]
        opening = re.sub(r"\x02\s*", "-", opening)
        if opening[-1] not in ".!?":
            opening += "…"
        yield match[1], f"{match[0]}{opening}"


def _recover_missing_figures(pdf_path: Path, figures: list[FigureAsset], output_dir: Path) -> list[FigureAsset]:
    """Use an original page when a caption is certain but panel bounds are unknown."""
    known = {
        _normalize_figure_id(fig.caption or "") or str(fig.meta.get("figure_id") or "")
        for fig in figures if (fig.fig_type or "").lower() != "table"
    }
    recovered = []
    try:
        import pypdfium2 as pdfium

        with closing(pdfium.PdfDocument(str(pdf_path))) as pdf:
            for index in range(len(pdf)):
                with closing(pdf[index]) as page, closing(page.get_textpage()) as text:
                    candidates = [(n, c) for n, c in _numbered_caption_excerpts(text.get_text_bounded()) if n not in known]
                    if not candidates:
                        continue
                    # A second check in the native text rectangles rejects
                    # matches formed by joining unrelated columns.
                    markers = set()
                    for i in range(text.count_rects()):
                        rect = text.get_rect(i)
                        marker = _FIGURE_CAPTION.match(text.get_text_bounded(*rect).strip())
                        if marker:
                            markers.add(marker[1])
                    if not any(n in markers for n, _ in candidates):
                        continue
                    output_dir.mkdir(parents=True, exist_ok=True)
                    target = output_dir / f"page_{index + 1}.png"
                    with closing(page.render(scale=min(3.0, 3000 / max(page.get_size())))) as bitmap:
                        bitmap.to_pil().save(target, "PNG")
                    for number, caption in candidates:
                        if number not in markers or number in known:
                            continue
                        known.add(number)
                        recovered.append(FigureAsset(
                            path=target,
                            caption=f"{caption} [Full-page preview, p. {index + 1}]",
                            fig_type="page",
                            page=index + 1,
                            meta={"source": "pdf_caption_page", "figure_id": number, "caption_excerpt": caption},
                        ))
    except Exception:
        # Preserve existing detector output on unsupported files.
        return recovered
    return recovered


def _repair_figure_crop(pdf_path: Path, figure: FigureAsset, output_dir: Path) -> None:
    """Keep the detector crop unless an embedded panel and its marked note agree."""
    if not figure.path or (figure.fig_type or "").lower() != "figure" or not figure.page:
        return
    caption = (figure.caption or "").strip()
    if not re.search(r"[a-z]$", caption):
        return
    try:
        import pypdfium2 as pdfium

        cap, region = figure.meta["captionBoundary"], figure.meta["regionBoundary"]
        left, right = cap["x1"], cap["x2"]
        if cap["y2"] > region["y1"] + 2 or right - left < 100:
            return
        with closing(pdfium.PdfDocument(str(pdf_path))) as pdf, closing(pdf[figure.page - 1]) as page:
            width, height = page.get_size()
            if page.get_rotation() or not 0 < left < right < width:
                return
            panels = []
            for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
                x, y, x2, y2 = obj.get_pos()
                if (
                    x2 > region["x1"] and x < region["x2"]
                    and height - y2 < region["y2"] and height - y > region["y1"]
                ):
                    panels.append((x, height - y2, x2, height - y))
            if len(panels) != 1:
                return
            x, top, x2, bottom = panels[0]
            # Allow a narrow space for vertical axis labels on either side.
            if max(abs(x - left), abs(x2 - right), abs(top - region["y1"])) > 12 or bottom - top < 60:
                return
            if not cap["y2"] + 3 <= top <= cap["y2"] + 18:
                return
            with closing(page.get_textpage()) as text:
                lines = []
                adjacent = 0
                marker = False
                for i in range(text.count_rects()):
                    a, b, c, d = text.get_rect(i)
                    start, end = height - d, height - b
                    if top < start < bottom and right < a < region["x2"] and c - a > 30:
                        adjacent += 1
                    if start < bottom or a < left - 2 or c > right + 2:
                        continue
                    if start - bottom <= 10 and abs(a - left) < 2 and c - a < 6 and d - b < 6:
                        marker |= text.get_text_bounded(a, b, c, d).strip() == caption[-1]
                    if c - a >= 20:
                        lines.append((start, end))
            if not marker:
                return
            # Several closely spaced, small-font lines followed by whitespace
            # distinguish a figure note from the next paragraph.
            last, count = bottom, 0
            for start, end in sorted(lines):
                if start - last > (6 if count else 10):
                    break
                if end - start > 8.5 or end - bottom > 120:
                    return
                count += int(start >= last)
                last = max(last, end)
            if count < 2:
                return
            bleed = region["x2"] > right + 30 and adjacent >= 3
            missing_note = region["y2"] <= bottom + 3
            if not (bleed or missing_note) or region["x1"] < left - 5:
                return
            if not bleed and region["x2"] > right + 5:
                return
            bounds = (min(left, x) - 2, top - 1, max(right, x2) + 2, last + 3)
            x0, y0, x1, y1 = bounds
            if min(x0, y0, width - x1, height - y1) < 0:
                return
            scale = min(3.0, 4800 / max(width, height))
            target = output_dir / f"{figure.path.stem}-bounded.png"
            with closing(page.render(scale=scale, crop=(x0, height - y1, width - x1, y0))) as bitmap:
                bitmap.to_pil().save(target, "PNG")
        figure.path = target
        figure.meta["repaired_bounds_pdf_points"] = bounds
        figure.caption = caption[:-1].rstrip()
    except Exception:
        # An optional refinement must never invalidate a usable extraction.
        return


def _pdffigures2_extract(pdf_path: Path, document_id: int) -> list[FigureAsset]:
    if settings.pdffigures2_cmd:
        cmd = [settings.pdffigures2_cmd]
    elif settings.pdffigures2_jar:
        cmd = ["java"]
        if settings.pdffigures2_headless:
            cmd.append("-Djava.awt.headless=true")
        cmd += [
            "-cp",
            str(settings.pdffigures2_jar),
            "org.allenai.pdffigures2.FigureExtractorBatchCli",
        ]
    else:
        raise RuntimeError(
            "PDFFigures2 is not configured. Set PDFFIGURES2_CMD or PDFFIGURES2_JAR."
        )

    output_dir = artifacts_dir(document_id) / "pdffigures2"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_prefix = str(output_dir / "data")
    image_prefix = str(output_dir / "img")
    stats_file = str(output_dir / "stats.json")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        tmp_pdf = tmpdir_path / pdf_path.name
        shutil.copy2(pdf_path, tmp_pdf)
        run_cmd = [
            *cmd,
            str(tmpdir_path),
            "-s",
            stats_file,
            "-m",
            image_prefix,
            "-d",
            data_prefix,
        ]
        env = None
        if settings.pdffigures2_headless:
            env = dict(os.environ)
            current = env.get("JAVA_TOOL_OPTIONS", "")
            env["JAVA_TOOL_OPTIONS"] = (current + " -Djava.awt.headless=true").strip()
        try:
            subprocess.run(
                run_cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=settings.pdffigures2_timeout_sec,
                env=env,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"PDFFigures2 failed: {exc.stderr.strip() or exc.stdout.strip()}"
            ) from exc

    json_files = [
        p
        for p in output_dir.rglob("*.json")
        if p.name not in {"stats.json"}
    ]
    if not json_files:
        json_files = [
            p
            for p in output_dir.glob("data*.json")
            if p.name not in {"stats.json"}
        ]
    if not json_files:
        return []
    json_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    data = json.loads(json_files[0].read_text())

    figures: list[FigureAsset] = []
    if not isinstance(data, list):
        return figures
    for item in data:
        if not isinstance(item, dict):
            continue
        caption = item.get("caption") or item.get("captionText")
        fig_type = (
            item.get("figType")
            or item.get("figureType")
            or item.get("type")
            or item.get("figure_type")
        )
        page = item.get("page")
        render_url = item.get("renderURL") or item.get("renderUrl")
        path = _resolve_render_path(render_url, output_dir)
        if path is None or not path.exists():
            continue
        figure = FigureAsset(
            path=path,
            caption=caption,
            fig_type=fig_type,
            # PDFFigures2 uses zero-based pages. TEI and PDF anchors are one-based.
            page=page + 1 if isinstance(page, int) else page,
            meta=item,
        )
        _repair_figure_crop(pdf_path, figure, output_dir)
        figures.append(figure)
    return figures


def _resolve_render_path(render_url: str | None, output_dir: Path) -> Path | None:
    if not render_url:
        return None
    parsed = urlparse(render_url)
    if parsed.scheme in {"http", "https"}:
        name = Path(parsed.path).name
        candidate = output_dir / name
        if candidate.exists():
            return candidate
        matches = list(output_dir.glob(f"*{name}"))
        return matches[0] if matches else None
    if render_url.startswith("file://"):
        candidate = Path(render_url.replace("file://", ""))
        return candidate if candidate.exists() else None
    candidate = Path(render_url)
    if candidate.exists():
        return candidate
    name = candidate.name
    matches = list(output_dir.glob(f"*{name}"))
    return matches[0] if matches else None


def _store_table(
    session: Session,
    document_id: int,
    asset: Asset,
    df: pd.DataFrame,
    anchor: str,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    content = df.to_json(orient="split")
    meta_obj: dict[str, Any] = {"rows": len(df), "cols": len(df.columns), "source": "validated_pipeline"}
    if extra_meta:
        meta_obj.update(extra_meta)
    chunk = Chunk(
        document_id=document_id,
        asset_id=asset.id,
        anchor=anchor,
        modality="table",
        content=content,
        meta=json.dumps(meta_obj),
    )
    session.add(chunk)


def _store_table_text(
    session: Session,
    document_id: int,
    asset: Asset,
    table_asset: TableTextAsset,
) -> None:
    rows = _table_text_rows(table_asset.text, caption=table_asset.caption)
    content = pd.DataFrame({"table_text": rows}).to_json(orient="split")
    meta_obj: dict[str, Any] = {
        "rows": len(rows),
        "cols": 1,
        "source": table_asset.meta.get("source") or "grobid_tei_table_text",
        "asset_kind": asset.kind,
        "caption": table_asset.caption,
        "table_id": table_asset.table_id,
        "page": table_asset.page,
        "quality_flags": ["text_backed_table"],
        "extra": table_asset.meta,
    }
    chunk = Chunk(
        document_id=document_id,
        asset_id=asset.id,
        anchor=f"table:{_safe_anchor_suffix(table_asset.table_id)}",
        modality="table",
        content=content,
        meta=json.dumps(meta_obj),
    )
    session.add(chunk)


def _table_text_rows(text: str, *, caption: str = "") -> list[str]:
    clean_text = " ".join(str(text or "").split()).strip()
    clean_caption = " ".join(str(caption or "").split()).strip()
    rows: list[str] = []
    if clean_caption:
        rows.append(clean_caption)
    if clean_text:
        if clean_caption and clean_text.startswith(clean_caption):
            clean_text = clean_text[len(clean_caption):].strip()
        tokens = clean_text.split()
        row_tokens: list[str] = []
        for token in tokens:
            row_tokens.append(token)
            if len(row_tokens) >= 18:
                rows.append(" ".join(row_tokens))
                row_tokens = []
        if row_tokens:
            rows.append(" ".join(row_tokens))
    return [row for row in rows if row][:80] or [clean_text or clean_caption]


def _table_from_image(image_path: Path, *, review: bool = True) -> pd.DataFrame | None:
    ocr = recognize_image(image_path, layout="table", review=review)
    if not ocr.lines:
        return None
    with Image.open(image_path) as image:
        rows, cols = _tatr_rows_cols(image.convert("RGB"))
    frame = _table_grid(ocr.words, rows, cols) if rows and cols and ocr.words else None
    if frame is None:
        frame = pd.DataFrame({"table": ocr.lines})
    frame.attrs["ocr_source"] = ocr.source
    frame.attrs["ocr_review"] = ocr.review
    return frame


def _table_grid(
    words: list[dict[str, Any]],
    rows: list[tuple[float, float, float, float]],
    cols: list[tuple[float, float, float, float]],
) -> pd.DataFrame | None:
    rows.sort(key=lambda box: box[1])
    cols.sort(key=lambda box: box[0])

    grid: list[list[str]] = []
    for row_box in rows:
        row_cells: list[str] = []
        for col_box in cols:
            cell_box = _intersect(row_box, col_box)
            if cell_box is None:
                row_cells.append("")
                continue
            cell_words = _words_in_box(words, cell_box)
            row_cells.append(" ".join(cell_words).strip())
        grid.append(row_cells)

    if not any(any(row) for row in grid):
        return None
    # The structure detector sometimes returns only the body rows. Recover
    # an adjacent, fully labeled header without promoting a data row.
    top = rows[0][1]
    header_top = max(0, top - (rows[0][3] - top) * 1.5)
    headings = [
        " ".join(_words_in_box(words, (left, header_top, right, top)))
        for left, _, right, _ in cols
    ]
    if len(set(headings)) == len(cols) and all(re.search(r"[A-Za-z]", name) for name in headings):
        return pd.DataFrame(grid, columns=headings)
    return pd.DataFrame(grid)


def _intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> (
    tuple[float, float, float, float] | None
):
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _words_in_box(words: Iterable[dict[str, Any]], box: tuple[float, float, float, float]) -> list[str]:
    x0, y0, x1, y1 = box
    collected: list[tuple[float, str]] = []
    for word in words:
        wx0, wy0, wx1, wy1 = word["bbox"]
        cx = (wx0 + wx1) / 2.0
        cy = (wy0 + wy1) / 2.0
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            collected.append((cx, word["text"]))
    collected.sort(key=lambda item: item[0])
    return [text for _cx, text in collected if text]


def _tatr_rows_cols(image: Image.Image) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    try:
        import torch
        from transformers import AutoImageProcessor, TableTransformerForObjectDetection
    except Exception as exc:
        raise RuntimeError("transformers + torch are required for Table Transformer.") from exc

    processor, model, device = _tatr_model()
    encoding = processor(images=image, return_tensors="pt")
    encoding = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**encoding)

    target_sizes = torch.tensor([image.size[::-1]], device=device)
    results = processor.post_process_object_detection(
        outputs, threshold=settings.tatr_threshold, target_sizes=target_sizes
    )[0]

    rows: list[tuple[float, float, float, float]] = []
    cols: list[tuple[float, float, float, float]] = []
    id2label = model.config.id2label
    for score, label_id, box in zip(
        results["scores"], results["labels"], results["boxes"]
    ):
        label = id2label[int(label_id)]
        if label == "table row":
            rows.append(tuple(map(float, box.tolist())))
        elif label == "table column":
            cols.append(tuple(map(float, box.tolist())))

    return rows, cols


@lru_cache(maxsize=1)
def _tatr_model():
    try:
        import torch
        from transformers import AutoImageProcessor, TableTransformerForObjectDetection
    except Exception as exc:
        raise RuntimeError("transformers + torch are required for Table Transformer.") from exc

    processor = AutoImageProcessor.from_pretrained(settings.tatr_struct_model)
    model = TableTransformerForObjectDetection.from_pretrained(settings.tatr_struct_model)
    device = _torch_device()
    model.to(device)
    model.eval()
    return processor, model, device


def _torch_device():
    import torch

    device_name = settings.torch_device.lower()
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_name == "mps" and getattr(torch.backends, "mps", None):
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def _ocr_text_doctr(image_path: Path) -> str:
    """Compatibility entry point for scripts/validate_pipeline.py."""
    return ocr_image_text(image_path, max_chars=settings.doctr_max_chars)


def _normalize_figure_id(text: str) -> str | None:
    explicit = re.search(r"(?i)\bfig(?:ure)?\.?\s*([sS]?\d+[A-Za-z]?)\b", str(text or ""))
    if explicit:
        value = explicit.group(1).upper()
        return value if value.startswith("S") else value.lstrip("0") or value
    refs = extract_refs_from_text(text or "")
    if not refs:
        return None
    return sorted(refs)[0]


def _normalize_table_id(text: str) -> str | None:
    match = TABLE_TITLE_RE.search(str(text or ""))
    if not match:
        return None
    return _normalize_table_id_value(match.group(1))


def _normalize_table_id_value(value: Any) -> str | None:
    value = str(value or "").strip().upper()
    if not re.fullmatch(r"S?\d+[A-Z]?", value):
        return None
    if not value:
        return None
    return value if value.startswith("S") else value.lstrip("0") or value


def _safe_anchor_suffix(text: str) -> str:
    value = str(text or "").strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = value.strip("_")
    return value[:80] or "unknown"
