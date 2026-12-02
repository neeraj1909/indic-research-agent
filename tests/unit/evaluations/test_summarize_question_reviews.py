"""Review progress must not silently count missing or incomplete work as complete."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from summarize_question_reviews import summarize  # noqa: E402

pytestmark = pytest.mark.unit


def test_counts_complete_partial_blank_and_missing_independently():
    cases = [
        {"case_id": str(i), "split": "development", "question": f"Q{i}"}
        for i in range(4)
    ]
    row = {
        "case_id": "0",
        "split": "development",
        "question": "Q0",
        "decision": "accept",
        "domain_fit": "ai_ml_nlp_rag",
        "clarity": "clear",
        "answerability": "answerable",
        "expected_search_review": "agree",
        "reviewer": "reviewer",
        "review_date": "2026-12-03",
    }
    result = summarize(
        cases,
        [
            row,
            {**row, "case_id": "1", "question": "Q1", "clarity": ""},
            {"case_id": "2", "question": "Q2", "split": "development"},
        ],
    )
    assert result["splits"]["development"] == {
        "all_fields_filled": 1,
        "in_progress": 1,
        "unreviewed": 1,
        "missing_rows": 1,
    }
    assert result["missing_case_ids"] == ["3"]


def test_rejects_changed_questions_unattributed_or_invented_decisions():
    cases = [{"case_id": "q", "split": "test", "question": "Q"}]
    row = {"case_id": "q", "split": "test", "question": "Q", "decision": "accept"}
    with pytest.raises(ValueError, match="reviewer"):
        summarize(cases, [row])
    with pytest.raises(ValueError, match="changed"):
        summarize(cases, [{**row, "question": "Different"}])
    with pytest.raises(ValueError, match="invalid decision"):
        summarize(cases, [{**row, "decision": "perfect"}])


def test_answer_fields_do_not_count_as_completed_question_review():
    cases = [{"case_id": "q", "split": "development", "question": "Q"}]
    row = {
        "case_id": "q",
        "split": "development",
        "question": "Q",
        "existing_answer": "an answer",
        "answer_assessment": "Needs checking",
        "reviewer": "reviewer",
        "review_date": "2026-12-03",
    }
    result = summarize(cases, [row])
    assert result["splits"]["development"] == {"unreviewed": 1}
    assert result["answer_review"] == {"one_field_filled": 1}
