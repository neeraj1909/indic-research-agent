"""Judge calibration cannot count absent, mismatched, or fabricated reviews."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from evaluate_claim_calibration import evaluate  # noqa: E402

pytestmark = pytest.mark.unit


def data():
    cases = [
        {"case_id": "q", "split": "development", "question": "Question"},
        {"case_id": "t", "split": "test", "question": "Held out"},
    ]
    questions = [
        {
            **cases[0],
            "existing_answer": "A finding was observed [S1].",
            "existing_sources": json.dumps(
                [{"citation_id": "S1", "url": "https://example.test/a"}]
            ),
        },
        {**cases[1], "existing_answer": "", "existing_sources": ""},
    ]
    review = {
        "case_id": "q",
        "claim_id": "c1",
        "claim_text": "A finding was observed",
        "citation_id": "S1",
        "source_url": "https://example.test/a",
        "support": "contradicted",
        "source_scope": "abstract",
        "source_text_sha256": "a" * 64,
        "evidence_location_or_reason": "Abstract results",
        "reviewer": "expert",
        "review_date": "2026-12-03",
    }
    judgment = {
        "case_id": "q",
        "source_id": "S1",
        "claim_sha256": hashlib.sha256(review["claim_text"].encode()).hexdigest(),
        "label": "supported",
        "model": "model",
        "rubric_version": "1",
        "reason": None,
        "source_text_sha256": "a" * 64,
    }
    return cases, questions, review, judgment


def test_confusion_and_false_support_use_only_matched_reviewed_claims():
    cases, questions, review, judgment = data()
    result = evaluate(cases, questions, [review, {"case_id": "q"}], [judgment])
    assert result["human_development_annotations"] == 1
    assert result["blank_placeholder_rows"] == 1
    assert result["matched_scored"] == 1
    assert result["exact_agreement"] == 0
    assert result["false_support_count"] == 1
    assert result["false_support_eligible"] == 1
    assert result["false_support_rate"] == 1
    assert result["confusion_human_by_model"]["contradicted"]["supported"] == 1


def test_missing_or_unscored_judgments_do_not_produce_agreement():
    cases, questions, review, judgment = data()
    missing = evaluate(cases, questions, [review], [])
    assert missing["missing_judgments"] == 1 and missing["exact_agreement"] is None
    assert missing["false_support_rate"] is None
    failed = evaluate(cases, questions, [review], [{**judgment, "label": "unjudged"}])
    assert failed["unscored_judgments"] == 1 and failed["exact_agreement"] is None


def test_different_or_unverified_evidence_is_never_scored_as_agreement():
    cases, questions, review, judgment = data()
    different = evaluate(
        cases, questions, [review], [{**judgment, "source_text_sha256": "b" * 64}]
    )
    assert (
        different["mismatched_evidence"] == 1 and different["exact_agreement"] is None
    )
    unknown = evaluate(
        cases, questions, [{**review, "source_text_sha256": ""}], [judgment]
    )
    assert (
        unknown["unverified_evidence_alignment"] == 1 and unknown["matched_scored"] == 0
    )


def test_rejects_bad_evidence_or_duplicate_judgments_and_excludes_test():
    cases, questions, review, judgment = data()
    with pytest.raises(ValueError, match="copied"):
        evaluate(cases, questions, [{**review, "claim_text": "invented"}], [])
    with pytest.raises(ValueError, match="recorded answer source"):
        evaluate(cases, questions, [{**review, "source_url": "https://wrong.test"}], [])
    with pytest.raises(ValueError, match="abstract or full-text"):
        evaluate(cases, questions, [{**review, "source_scope": "metadata"}], [])
    with pytest.raises(ValueError, match="unique case"):
        evaluate(cases, questions, [review], [judgment, judgment])
    result = evaluate(cases, questions, [{**review, "case_id": "t"}], [])
    assert result["excluded_test_annotations"] == 1 and result["matched_scored"] == 0


def test_one_claim_can_be_reviewed_against_multiple_citations():
    cases, questions, review, _ = data()
    questions[0]["existing_sources"] = json.dumps(
        [
            {"citation_id": "S1", "url": "https://example.test/a"},
            {"citation_id": "S2", "url": "https://example.test/b"},
        ]
    )
    second = {**review, "citation_id": "S2", "source_url": "https://example.test/b"}
    result = evaluate(cases, questions, [review, second], [])
    assert result["human_development_annotations"] == 2
    with pytest.raises(ValueError, match="different text"):
        evaluate(cases, questions, [review, {**second, "claim_text": "A finding"}], [])
