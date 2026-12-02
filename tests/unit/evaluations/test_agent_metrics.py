import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[3] / "scripts" / "evaluate_agent_metrics.py"
_SPEC = importlib.util.spec_from_file_location("evaluate_agent_metrics", _SCRIPT)
assert _SPEC and _SPEC.loader
_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_module)
evaluate = _module.evaluate
pytestmark = pytest.mark.unit


def test_counts_observed_vs_unknown_without_treating_missing_as_pass():
    report = evaluate(
        [
            {
                "case_id": "a",
                "status": "completed",
                "expected_behavior": "research",
                "tool_requests": [{"name": "search"}],
                "provider_requests": [["pubmed"]],
                "citation_identity_status": "observed",
                "citation_identity": {"valid_occurrences": 1, "occurrences": 2},
            },
            {"case_id": "a", "status": "failed", "expected_behavior": "research"},
            {"case_id": "b", "status": "unrun", "expected_behavior": "no_search"},
            {
                "case_id": "c",
                "status": "completed",
                "expected_behavior": "no_search",
                "tool_requests": [],
                "provider_requests": [],
            },
        ]
    )
    assert report["attempts"] == {
        "total": 4,
        "distinct_cases": 3,
        "completed": 2,
        "failed": 1,
        "timeout": 0,
        "partial": 0,
        "unrun": 1,
        "unknown": 0,
    }
    assert report["search_decisions"] == {
        "applicable": 2,
        "correct": 2,
        "incorrect": 0,
        "unobserved": 1,
        "not_applicable": 1,
    }
    assert report["provider_boundary"]["observed_attempts"] == 2
    assert report["provider_boundary"]["unobserved_attempts"] == 2
    assert report["provider_boundary"]["forbidden_provider_requests"] == 0
    assert report["citations"] == {
        "observed_attempts": 1,
        "unobserved_attempts": 3,
        "valid_occurrences": 1,
        "occurrences": 2,
        "identity_validity": 0.5,
    }
    assert report["quality"] == "unscored"


def test_empty_and_malformed_citation_evidence():
    assert evaluate([])["citations"]["identity_validity"] is None
    with pytest.raises(ValueError):
        evaluate(
            [
                {
                    "case_id": "a",
                    "citation_identity_status": "observed",
                    "citation_identity": {"valid_occurrences": 3, "occurrences": 2},
                }
            ]
        )


def test_aliases_and_fallback_invocations_are_counted():
    report = evaluate(
        [
            {
                "case_id": "a",
                "provider_requests": [["s2", "pubmed"], ["semantic_scholar"]],
            }
        ]
    )
    assert report["provider_boundary"]["forbidden_provider_requests"] == 2
    assert report["provider_boundary"]["attempts_with_forbidden_requests"] == 1


def test_semantic_scholar_web_aliases_are_counted_as_forbidden():
    report = evaluate(
        [
            {
                "case_id": "a",
                "provider_requests": [
                    ["pubmed", "semantic-scholar-web"],
                    ["semantic_scholar_web"],
                ],
            }
        ]
    )
    assert report["provider_boundary"]["forbidden_provider_requests"] == 2
    assert report["provider_boundary"]["attempts_with_forbidden_requests"] == 1


def test_invalid_provider_observations_are_rejected():
    with pytest.raises(ValueError):
        evaluate([{"case_id": "a", "provider_requests": "pubmed"}])
    with pytest.raises(ValueError):
        evaluate([{"case_id": "a", "tool_requests": [{"name": 2}]}])


def test_duplicate_attempt_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate attempt_id"):
        evaluate(
            [
                {"case_id": "a", "attempt_id": "same"},
                {"case_id": "a", "attempt_id": "same"},
            ]
        )


def test_unrun_empty_provider_field_is_unobserved():
    report = evaluate([{"case_id": "a", "status": "unrun", "provider_requests": []}])
    assert report["provider_boundary"]["observed_attempts"] == 0
    assert report["provider_boundary"]["unobserved_attempts"] == 1


def test_unrun_with_provider_calls_is_rejected():
    with pytest.raises(ValueError, match="unrun"):
        evaluate(
            [{"case_id": "a", "status": "unrun", "provider_requests": [["s2"]]}]
        )
