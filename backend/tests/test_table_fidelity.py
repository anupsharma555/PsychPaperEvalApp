import json

import pytest
from sqlmodel import SQLModel, Session, create_engine

from app.api import routes
from app.db.models import Chunk, Document
from app.services.analysis import table_analysis as tables


def _native(anchor, rows):
    return {
        "anchor": anchor,
        "content": json.dumps({"columns": ["table_text"], "data": [[line] for line in rows]}),
        "meta": json.dumps({"source": "pdf_native_table", "page": 4, "pages": [4, 5]}),
    }


def test_table_media_preserves_known_page_numbers_without_fabricating_ranges(monkeypatch, tmp_path):
    monkeypatch.setattr(routes.settings, "data_dir", tmp_path)
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Document(id=1))
        for i, pages in enumerate(([4, 5], [4], None, [], [4, "5"], [4, 3], [3, 4], [4, True]), 1):
            info = {"page": 4, "table_id": str(i)}
            if pages is not None:
                info["pages"] = pages
            session.add(Chunk(
                document_id=1, anchor=f"table:{i}", modality="table",
                content='{"columns":["Group"], "data":[["Control"]]}', meta=json.dumps(info),
            ))
        session.commit()
        result = routes.get_document_media(1, session)
    assert all(item["page"] == 4 for item in result["tables"])
    assert [item.get("pages") for item in result["tables"]] == [[4, 5], [4], None, None, None, None, None, None]


def test_one_request_keeps_full_native_rows_and_late_denominator_note(monkeypatch):
    prompts = []
    rows = ["Measure  Group A  Group B"] + [f"Assessment {i}   results: 55 vs 61" for i in range(60)]
    rows.extend(["Final response  17.4%  28.1%", "aPercentages use only available responses (n=432)."])

    def respond(prompt, system):
        prompts.append(prompt)
        return json.dumps({"evidence_packets": [{
            "anchor": "table:1", "statement": "Final response was 17.4% vs 28.1% (n=432).",
        }]})

    monkeypatch.setattr(tables, "chat_text_fast", respond)
    monkeypatch.setattr(tables.settings, "llm_provider", "openai")
    monkeypatch.setattr(tables.settings, "openai_api_calls_enabled", True)
    result = tables.analyze_tables([_native("table:1", rows)])
    assert len(prompts) == 1
    assert "\n".join(rows) in prompts[0]
    excerpt = result["evidence_packets"][0]["source_excerpt"]
    assert rows[-2] in excerpt and rows[-1] in excerpt
    assert len(excerpt) <= 900


def test_oversized_native_tables_share_budget_without_displacing_later_tables(monkeypatch):
    monkeypatch.setattr(tables.settings, "analysis_local_evidence_first_enabled", False)
    prompts = []
    monkeypatch.setattr(tables, "chat_text_fast", lambda prompt, **_: prompts.append(prompt) or "{}")
    chunks = [
        _native(f"table:{i}", ["Header  Group A  Group B"] + [
            f"Subgroup {j}  9.81  6.25" for j in range(400)
        ] + [f"Note {i}. Values shown are percentages."])
        for i in range(1, 4)
    ]
    baseline = tables._table_analysis_prompt([
        f"[TABLE {chunk['anchor']}]\n{tables._table_preview(chunk['content'])}" for chunk in chunks
    ], max_chars=10000)
    result = tables.analyze_tables(chunks)
    assert not result["findings"]
    assert len(prompts) == 1
    assert len(prompts[0]) <= len(baseline) + 3500
    assert prompts[0].count("Header  Group A  Group B") == 3
    assert prompts[0].count("[rows omitted]") == 3
    for i in range(1, 4):
        assert f"Note {i}. Values shown are percentages." in prompts[0]


@pytest.mark.parametrize("local", [False, True])
def test_unverified_ocr_fragments_never_become_extractive_findings(monkeypatch, local):
    monkeypatch.setattr(tables.settings, "analysis_local_evidence_first_enabled", local)
    prompts = []
    monkeypatch.setattr(tables, "chat_text_fast", lambda prompt, **_: prompts.append(prompt) or "{}")
    chunks = [
        {"anchor": f"table:{i}", "meta": {"ocr_source": "tesseract"},
         "content": json.dumps({"columns": ["table"], "data": [[row]]})}
        for i, row in enumerate(["00 --- 56 78 ?! 01", "Outcome | O.1l. f?? 62 *"], 1)
    ]
    result = tables.analyze_tables(chunks)
    assert result["evidence_packets"] == result["findings"] == result["results"] == []
    assert not any("00 --- 56" in prompt for prompt in prompts)
    if local:
        assert not prompts


def test_ocr_grid_preserves_interpretable_result_without_promoting_verbatim_noise(monkeypatch):
    monkeypatch.setattr(tables.settings, "analysis_local_evidence_first_enabled", False)
    noise = "Outcome | O.1l. f?? 62 *"
    result = "The treatment arm had 62% response."
    response = {"evidence_packets": [
        {"anchor": "table:1", "statement": noise},
        {"anchor": "table:1", "statement": result},
    ]}
    monkeypatch.setattr(tables, "chat_text_fast", lambda *a, **kw: json.dumps(response))
    report = tables.analyze_tables([{
        "anchor": "table:1", "meta": {"ocr_source": "tesseract"},
        "content": json.dumps({
            "columns": ["Arm", "Response"], "data": [["Treatment", "62%"], [noise, ""]],
        }),
    }])
    assert [item["summary"] for item in report["findings"]] == [result]


def test_tei_word_wrapping_does_not_turn_fragments_into_fallback_findings(monkeypatch):
    monkeypatch.setattr(tables.settings, "analysis_local_evidence_first_enabled", False)
    monkeypatch.setattr(tables, "chat_text_fast", lambda *a, **kw: "{}")
    report = tables.analyze_tables([
        {"anchor": "table:tei", "meta": {"source": "grobid_tei_table_figure"},
         "content": json.dumps({"columns": ["table_text"], "data": [["0.2 n=50 Mean SD original Group"]]})},
        {"anchor": "table:grid",
         "content": json.dumps({"columns": ["Arm", "Dose"], "data": [["Treatment", "20 mg"]]})},
    ])
    assert {packet["anchor"] for packet in report["evidence_packets"]} == {"table:grid"}
