"""Fill gaps in a report citation without changing the saved analysis."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from urllib.parse import urlparse

from sqlmodel import Session, select

from app.db.models import Asset, Document
from app.services.paper_identity import extract_paper_identity
from app.services.storage import assets_dir


@lru_cache(maxsize=128)
def _cached_identity(path: Path, modified_ns: int, size: int) -> dict:
    # Repeated reader opens and exports should not repeatedly parse a PDF.
    return extract_paper_identity(path)


def _saved_identity(session: Session, document_id: int) -> dict:
    asset = session.exec(select(Asset).where(
        Asset.document_id == document_id, Asset.kind == "main",
    )).first()
    if not asset:
        return {}
    try:
        path = Path(asset.path).resolve()
        if not path.is_relative_to(assets_dir(document_id).resolve()) or not path.is_file():
            return {}
        info = path.stat()
        return _cached_identity(path, info.st_mtime_ns, info.st_size)
    except (OSError, ValueError, RuntimeError):
        # A missing, moved or unreadable original must not block an old report.
        return {}


def add_source_identity(meta: dict, document: Document) -> None:
    """Keep any printed version and date. Only recognize explicit source hosts."""
    if document.title and not meta.get("title"):
        meta["title"] = document.title
    if document.doi and not meta.get("doi"):
        meta["doi"] = document.doi
    try:
        source = urlparse(document.source_url or "")
        host = (source.hostname or "").removeprefix("www.")
    except ValueError:
        return
    if host == "arxiv.org":
        match = re.fullmatch(r"/(?:pdf|abs)/(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?/?", source.path)
        if match:
            meta.setdefault("preprint_server", "arXiv")
            meta.setdefault("arxiv_id", match[1])
    elif host in {"medrxiv.org", "biorxiv.org"} and source.path.startswith("/content/"):
        meta.setdefault("preprint_server", "medRxiv" if host == "medrxiv.org" else "bioRxiv")


def complete_citation(session: Session, document: Document, summary: dict | None) -> None:
    if not isinstance(summary, dict) or document.id is None:
        return
    meta = summary.get("paper_meta") or summary.get("paper_metadata") or {}
    if not isinstance(meta, dict):
        return
    meta = dict(meta)
    if meta.get("metadata_source") != "native_pdf" and (
        not meta.get("title") or not meta.get("authors") or
        not (meta.get("journal") or meta.get("preprint_server"))
    ):
        for key, value in _saved_identity(session, document.id).items():
            if not meta.get(key):
                meta[key] = value
    add_source_identity(meta, document)
    if meta:
        summary["paper_meta"] = meta


def publication_line(meta: dict) -> str:
    server = meta.get("preprint_server")
    venue = f"{server} preprint" if server else meta.get("journal")
    doi = meta.get("doi")
    identifier = meta.get("arxiv_id") or (f"DOI {doi}" if doi else "")
    return " · ".join(str(value) for value in (venue, meta.get("date") or meta.get("year"), identifier) if value)
