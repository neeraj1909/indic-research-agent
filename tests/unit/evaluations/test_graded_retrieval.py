"""Graded ranking metrics must not assume unknown relevance or invent recall."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from evaluate_graded_retrieval import evaluate  # noqa: E402

pytestmark = pytest.mark.unit


def case(ranking, labels):
    return {
        "id": "attempt",
        "retrieved": ranking,
        "review_evidence": {key: {"label": value} for key, value in labels.items()},
    }


def test_graded_order_and_duplicate_slots_affect_ndcg():
    labels = {"a": "relevant", "b": "partially_relevant", "c": "not_relevant"}
    ideal = evaluate({"cases": [case(["a", "b", "c"], labels)]})["cases"][0]
    reversed_rank = evaluate({"cases": [case(["b", "a", "c"], labels)]})["cases"][0]
    duplicate = evaluate({"cases": [case(["a", "a", "b"], labels)]})["cases"][0]
    assert ideal["ndcg_at_k"] == pytest.approx(1.0)
    assert 0 < reversed_rank["ndcg_at_k"] < 1
    assert 0 < duplicate["ndcg_at_k"] < 1
    assert duplicate["duplicates"] == 1


def test_unjudged_and_zero_ideal_are_unscored():
    missing = evaluate(
        {"cases": [case(["a", "b"], {"a": "relevant", "b": "uncertain"})]}
    )
    assert missing["cases"][0]["unscored_reason"] == "unjudged_results"
    assert missing["mean_ndcg_at_k"] is None
    no_relevance = evaluate({"cases": [case(["a"], {"a": "not_relevant"})]})
    assert no_relevance["cases"][0]["unscored_reason"] == "zero_ideal_gain"
    with pytest.raises(ValueError, match="positive integer"):
        evaluate({"cases": []}, 0)
    with pytest.raises(ValueError, match="unknown relevance"):
        evaluate({"cases": [case(["a"], {"a": "great"})]})
