from __future__ import annotations

import json

from sqlmodel import Session, SQLModel, create_engine

from app.api.routes import export_report, get_report
from app.core.config import settings
from app.db.models import Asset, Document, Report
from app.services import report_citation
from app.services.report_retention import save_report_export


def test_old_report_recovers_byline_without_resubmission_or_rewriting(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    original = tmp_path / "doc_1/assets/source"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"version one")
    calls = []

    def extract(path):
        calls.append(path)
        return {"title": "An alternative title", "authors": ["Sam Example", "Alex Example"],
                "date": "2025-01-01", "arxiv_id": "2501.00000v2"}

    monkeypatch.setattr(report_citation, "extract_paper_identity", extract)
    raw = json.dumps({"paper_meta": {"title": "A saved title"}, "executive_summary": "A visible finding."})
    with Session(engine) as session:
        session.add(Document(id=1, source_url="https://arxiv.org/pdf/2501.00000"))
        session.add(Asset(document_id=1, kind="supp", filename="supp.pdf", path=str(tmp_path / "supp.pdf")))
        session.add(Asset(document_id=1, kind="main", filename="source", path=str(original)))
        session.add(Report(id=1, document_id=1, payload=raw))
        session.commit()
        for operation in (get_report, export_report):
            view = operation(1, session)
            assert view["summary"] == raw
            meta = view["summary_json"]["paper_meta"]
            assert meta["title"] == "A saved title"
            assert meta["authors"] == ["Sam Example", "Alex Example"]
            assert meta["preprint_server"] == "arXiv"
            assert meta["arxiv_id"] == "2501.00000v2"
        path = save_report_export(session, 1)
        assert json.loads(path.read_text())["summary_json"]["paper_meta"] == meta
        for suffix in [".html", ".md"]:
            text = path.with_suffix(suffix).read_text()
            assert "Sam Example, Alex Example" in text
            assert "arXiv preprint · 2025-01-01 · 2501.00000v2" in text
            assert text.index("A saved title") < text.index("Sam Example") < text.index("Executive Summary")
        assert calls == [original.resolve()]
        original.write_bytes(b"changed version")
        get_report(1, session)
        assert len(calls) == 2
        assert session.get(Report, 1).payload == raw


def test_no_guessed_server_or_off_directory_read(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    other = tmp_path / "other.pdf"
    other.write_bytes(b"unrelated")
    monkeypatch.setattr(report_citation, "extract_paper_identity", lambda _: 1 / 0)
    with Session(engine) as session:
        document = Document(id=2, source_url="https://arxiv.org.example.invalid/abs/2501.00000")
        session.add(document)
        session.add(Asset(document_id=2, kind="main", filename="book.pdf", path=str(other)))
        session.commit()
        report = {"paper_meta": {"journal": "Example journal"}}
        report_citation.complete_citation(session, document, report)
        assert report == {"paper_meta": {"journal": "Example journal"}}


def test_preprint_source_requires_a_paper_path():
    for host, label in (("www.medrxiv.org", "medRxiv"), ("biorxiv.org", "bioRxiv")):
        meta = {}
        report_citation.add_source_identity(meta, Document(source_url=f"https://{host}/content/10.0000/example"))
        assert meta == {"preprint_server": label}
        assert report_citation.publication_line(meta) == f"{label} preprint"
    assert report_citation.publication_line({"journal": "Study Journal", "year": 2025}) == "Study Journal · 2025"
