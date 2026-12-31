from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import batch_upstream_ab as batch_ab  # noqa: E402
import compare_upstream_ab as upstream_ab  # noqa: E402


def _chunk(modality: str, content: str, meta: dict[str, object], anchor: str = "") -> dict[str, object]:
    return {
        "anchor": anchor,
        "modality": modality,
        "content": content,
        "meta": json.dumps(meta),
    }


def _synthetic_batch(rates: tuple[float, float] = (0.08, 0.40)) -> dict:
    """Exercise the production aggregator at both inclusive section limits."""
    documents = [
        {
            "document_id": index,
            "variants": {
                "baseline": {"parsed_chunks": {"wrong_section_rate": 0.50}},
                "section_boundary_ledger": {"parsed_chunks": {"wrong_section_rate": rate}},
            },
            "media_variants": {
                "clean_caption_first": {
                    "figure_ref_recall": 1.0,
                    "table_ref_recall": 0.5,
                    "supplementary_figure_ref_recall": 1.0,
                    "supplementary_table_ref_recall": 0.0,
                    "artifact_text_rate": 0.25,
                },
            },
        }
        for index, rate in enumerate(rates, start=1)
    ]
    return {"document_count": len(documents), "documents": documents, "aggregate": batch_ab._aggregate(documents)}


def test_section_boundary_ledger_synthetic_batch_stays_within_wrong_section_budget() -> None:
    payload = _synthetic_batch()
    ledger = payload["aggregate"]["section_variants"]["section_boundary_ledger"]
    threshold = upstream_ab.UPSTREAM_AB_REGRESSION_THRESHOLDS[
        "section_boundary_ledger_mean_wrong_section_rate_max"
    ]
    per_document_threshold = upstream_ab.UPSTREAM_AB_REGRESSION_THRESHOLDS[
        "section_boundary_ledger_document_wrong_section_rate_max"
    ]

    assert ledger["mean_wrong_section_rate"] == 0.24 <= threshold
    assert ledger["wrong_section_wins"] == payload["document_count"]
    assert all(
        row["variants"]["section_boundary_ledger"]["parsed_chunks"]["wrong_section_rate"] <= per_document_threshold
        for row in payload["documents"]
    )


def test_upstream_ab_regression_thresholds_require_explicit_media_recall() -> None:
    payload = _synthetic_batch()
    assert upstream_ab.evaluate_regression_thresholds(payload) == []
    del payload["aggregate"]["media_variants"]["clean_caption_first"]["mean_supplementary_table_ref_recall"]
    failures = upstream_ab.evaluate_regression_thresholds(payload)
    assert len(failures) == 1 and "mean_supplementary_table_ref_recall" in failures[0]


def test_mean_and_per_document_section_limits_are_enforced_independently() -> None:
    high_mean = upstream_ab.evaluate_regression_thresholds(_synthetic_batch((0.25, 0.25)))
    outlier = upstream_ab.evaluate_regression_thresholds(_synthetic_batch((0.01, 0.41)))
    assert len(high_mean) == 1 and high_mean[0].startswith("section_boundary_ledger wrong_section_rate")
    assert len(outlier) == 1 and outlier[0].startswith("document 2 section_boundary_ledger wrong_section_rate")


def test_media_metrics_report_table_and_supplement_recall_explicitly() -> None:
    chunks = [
        _chunk(
            "text",
            "Results referenced Figure 1, Figure S1, Table 1, and Table S1.",
            {"section_norm": "results"},
        ),
        _chunk("figure", "Figure 1. Main result.", {"figure_id": "1", "caption": "Figure 1. Main result."}),
        _chunk("figure", "Figure S1. Supplement result.", {"figure_id": "S1", "caption": "Figure S1. Supplement result."}),
        _chunk("table", "Table 1. Main table.", {"table_id": "1"}),
    ]

    metrics = upstream_ab._media_metrics(chunks, mode="clean_caption_first")

    assert metrics["figure_ref_recall"] == 1.0
    assert metrics["table_ref_recall"] == 0.5
    assert metrics["supplementary_figure_ref_recall"] == 1.0
    assert metrics["supplementary_table_ref_recall"] == 0.0
    assert "missing_table_refs" in metrics


def test_artifact_text_rate_threshold_flags_noisy_figure_processing() -> None:
    noisy_metrics = upstream_ab._media_metrics(
        [
            _chunk("text", "The noisy extraction was attached to Figure 1.", {"section_norm": "results"}),
            _chunk(
                "figure",
                "Figure 1",
                {
                    "figure_id": "1",
                    "caption": "Figure 1",
                    "ocr_text": "123 4 567 aaaaaaaaaaaaaaaa",
                },
            ),
        ],
        mode="caption_plus_ocr",
    )
    payload = _synthetic_batch()
    media = payload["aggregate"]["media_variants"]["clean_caption_first"]
    media["mean_artifact_text_rate"] = noisy_metrics["artifact_text_rate"]

    failures = upstream_ab.evaluate_regression_thresholds(payload)

    assert noisy_metrics["artifact_text_rate"] == 1.0
    assert any("clean_caption_first artifact_text_rate" in failure for failure in failures)
