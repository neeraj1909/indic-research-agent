"""Human review import must preserve uncertainty and link to source occurrences."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from evaluate_scholarly_judgments import evaluate  # noqa: E402
from import_paper_reviews import import_reviews  # noqa: E402

pytestmark = pytest.mark.unit


def inputs():
    provenance = {
        "cases": [
            {
                "review_id": "r",
                "case_id": "q",
                "sources": [
                    {
                        "paper_id": "p1",
                        "identity": "pubmed:1",
                        "occurrences": [{"attempt_id": "a", "rank": 1}],
                    },
                    {
                        "paper_id": "p2",
                        "identity": "pubmed:2",
                        "occurrences": [{"attempt_id": "a", "rank": 2}],
                    },
                ],
            }
        ]
    }
    records = [
        {
            "attempt_id": "a",
            "case_id": "q",
            "status": "completed",
            "retrieved_sources_status": "observed",
            "provider": "pubmed",
            "retrieved_sources": [
                {"url": "https://pubmed.ncbi.nlm.nih.gov/1/"},
                {"url": "https://pubmed.ncbi.nlm.nih.gov/2/"},
            ],
        }
    ]
    return provenance, records


def row(paper, label):
    return {
        "review_id": "r",
        "paper_id": paper,
        "relevance": label,
        "reviewer": "reviewer",
        "review_date": "2026-12-03",
        "source_scope_reviewed": "abstract",
        "evidence_location_or_reason": "abstract",
    }


def test_scoring_retains_unjudged_partial_results_and_evidence():
    provenance, records = inputs()
    imported = import_reviews(
        [row("p1", "relevant"), row("p2", "partially_relevant")], provenance, records
    )
    score = evaluate(imported)["aggregate"]["retrieval"]
    assert (score["judged"], score["relevant"], score["unjudged"]) == (1, 1, 1)
    assert (
        imported["cases"][0]["review_evidence"]["p2"]["label"] == "partially_relevant"
    )
    assert imported["cases"][0]["review_evidence"]["p1"]["reviewer"] == "reviewer"
    blank = import_reviews([], provenance, records)
    assert blank["missing_review_rows"] == 2
    assert evaluate(blank)["aggregate"]["retrieval"]["judged_precision_at_k"] is None


def test_rejects_misattributed_or_unsubstantiated_reviews():
    provenance, records = inputs()
    with pytest.raises(ValueError, match="duplicate review"):
        import_reviews(
            [row("p1", "relevant"), row("p1", "relevant")], provenance, records
        )
    with pytest.raises(ValueError, match="require reviewer"):
        import_reviews([{**row("p1", "relevant"), "reviewer": ""}], provenance, records)
    with pytest.raises(ValueError, match="unknown relevance"):
        import_reviews([row("p1", "excellent")], provenance, records)
    records[0]["retrieved_sources"][0]["url"] = "https://pubmed.ncbi.nlm.nih.gov/3/"
    with pytest.raises(ValueError, match="provenance"):
        import_reviews([], provenance, records)


def test_unavailable_source_cannot_produce_a_relevance_score():
    provenance, records = inputs()
    unavailable = {**row("p1", "relevant"), "source_scope_reviewed": "unavailable"}
    with pytest.raises(ValueError, match="source scope"):
        import_reviews([unavailable], provenance, records)
    uncertain = {**unavailable, "relevance": "uncertain"}
    score = evaluate(import_reviews([uncertain], provenance, records))["aggregate"]
    assert score["retrieval"]["judged_precision_at_k"] is None
    with pytest.raises(ValueError, match="source scope"):
        import_reviews(
            [{**uncertain, "source_scope_reviewed": "typo"}], provenance, records
        )
