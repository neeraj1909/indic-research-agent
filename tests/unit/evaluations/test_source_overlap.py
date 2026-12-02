"""Prevent a shared retrieved paper from silently crossing dataset splits."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from evaluate_source_overlap import audit_source_overlap  # noqa: E402

pytestmark = pytest.mark.unit


def test_reports_overlaps_unknowns_and_missing_attempts():
    cases = [
        {"case_id": "dev", "split": "development"},
        {"case_id": "test", "split": "test"},
        {"case_id": "unrun", "split": "test"},
    ]
    records = [
        {
            "case_id": "dev",
            "status": "completed",
            "retrieved_sources_status": "observed",
            "retrieved_sources": [
                {"url": "https://arxiv.org/abs/2301.12345v1"},
                {"title": "unknown"},
            ],
        },
        {
            "case_id": "test",
            "status": "completed",
            "retrieved_sources_status": "observed",
            "retrieved_sources": [{"url": "https://arxiv.org/abs/2301.12345v2"}],
        },
    ]
    result = audit_source_overlap(cases, records)
    assert result["overlaps"] == [
        {"identity": "arxiv:2301.12345", "development": ["dev"], "test": ["test"]}
    ]
    assert result["unknown_source_occurrences"] == 1
    assert result["unrun_cases"] == ["unrun"]
    assert result["coverage_complete"] is False


def test_failed_attempt_cannot_prove_source_coverage():
    cases = [{"case_id": "q", "split": "development"}]
    records = [
        {
            "case_id": "q",
            "status": "failed",
            "retrieved_sources_status": "observed",
            "retrieved_sources": [],
        }
    ]
    result = audit_source_overlap(cases, records)
    assert result["incomplete_attempts"] == 1
    assert result["coverage_complete"] is False


def test_rejects_unrecognized_cases_and_does_not_claim_missing_context_is_clear():
    cases = [{"case_id": "q", "split": "development"}]
    with pytest.raises(ValueError, match="unknown case"):
        audit_source_overlap(cases, [{"case_id": "other"}])
    result = audit_source_overlap(cases, [{"case_id": "q", "citations": []}])
    assert result["overlaps"] == []
    assert result["incomplete_attempts"] == 1
    assert result["coverage_complete"] is False


def test_rejects_malformed_case_or_attempt():
    with pytest.raises(ValueError, match="case"):
        audit_source_overlap(["not a case"], [])
    with pytest.raises(ValueError, match="attempt"):
        audit_source_overlap([{"case_id": "q", "split": "development"}], ["bad"])


def test_observed_case_does_not_prove_all_planned_attempts_were_captured():
    cases = [{"case_id": "q", "split": "development"}]
    records = [
        {
            "case_id": "q",
            "status": "completed",
            "retrieved_sources_status": "observed",
            "retrieved_sources": [],
        }
    ]
    result = audit_source_overlap(cases, records)
    assert result["observed_case_coverage_complete"] is True
    assert result["planned_attempt_coverage"] == "unknown"
    assert result["coverage_complete"] is False


def test_planned_attempts_must_all_be_observed_once_for_coverage():
    cases = [{"case_id": "q", "split": "development"}]
    plan = [
        {"attempt_id": "one", "case_id": "q"},
        {"attempt_id": "two", "case_id": "q"},
    ]
    record = {
        "attempt_id": "one",
        "case_id": "q",
        "status": "completed",
        "retrieved_sources_status": "observed",
        "retrieved_sources": [],
    }
    result = audit_source_overlap(cases, [record], plan)
    assert result["missing_planned_attempts"] == ["two"]
    assert result["planned_attempt_coverage"] == "incomplete"
    assert not result["coverage_complete"]
    result = audit_source_overlap(
        cases, [record, {**record, "attempt_id": "two"}], plan
    )
    assert result["coverage_complete"]
    with pytest.raises(ValueError, match="duplicate"):
        audit_source_overlap(cases, [record, record], plan)
    with pytest.raises(ValueError, match="planned"):
        audit_source_overlap(cases, [{**record, "attempt_id": "other"}], plan)
