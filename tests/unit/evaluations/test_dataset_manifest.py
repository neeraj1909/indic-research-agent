"""Protect the evaluation split and prevent labels entering agent input."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "scripts" / "evaluate_dataset_manifest.py"
SPEC = importlib.util.spec_from_file_location("evaluate_dataset_manifest", SCRIPT)
assert SPEC and SPEC.loader
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)
pytestmark = pytest.mark.unit


@pytest.fixture
def dataset():
    cases = []
    for i in range(80):
        cases.append(
            {
                "case_id": f"q{i}",
                "family_id": f"need{i}",
                "source_family": None,
                "split": "development" if i < 60 else "test",
                "question": f"Research question {i}",
                "language": "en",
                "category": "discovery_synthesis",
                "difficulty": "unknown",
                "expected_search": "required",
                "allowed_providers": ["pubmed", "arxiv-web"],
                "forbidden_providers": ["semantic-scholar"],
                "review_status": "unreviewed",
                "rubric_version": "1",
                "provenance": {
                    "source": "authored",
                    "rights": "project-authored",
                    "author": "test",
                    "created_at": "2026-12-02",
                    "modifications": "none",
                },
            }
        )
    return {
        "schema_version": "1",
        "dataset_version": "1",
        "created_at": "2026-12-02",
        "test_access": "public",
        "grouping_method": "manual",
        "seed": 1,
        "cases": cases,
    }


def test_valid_dataset_reports_counts(dataset):
    result = module.validate_dataset(dataset)
    assert result["cases"] == 80
    assert result["splits"] == {"development": 60, "test": 20}
    assert result["unknown_source_family"] == {"development": 60, "test": 20}
    assert result["review_status"] == {"unreviewed": 80}
    assert result["source_family_isolation"] == "unverified"


def test_source_family_coverage_is_not_hidden(dataset):
    dataset["cases"][0]["source_family"] = "known-family"
    dataset["cases"][0]["review_status"] = "reviewed"
    result = module.validate_dataset(dataset)
    assert result["unknown_source_family"] == {"development": 59, "test": 20}
    assert result["review_status"] == {"reviewed": 1, "unreviewed": 79}


def test_related_questions_can_share_a_family_within_one_split(dataset):
    dataset["cases"][1]["family_id"] = dataset["cases"][0]["family_id"]
    assert module.validate_dataset(dataset)["cases"] == 80


def test_information_need_family_cannot_cross_splits(dataset):
    dataset["cases"][-1]["family_id"] = dataset["cases"][0]["family_id"].upper()
    with pytest.raises(ValueError, match="information.need family leaks"):
        module.validate_dataset(dataset)


@pytest.mark.parametrize(
    "mutation",
    ["id", "question", "family", "source_family", "label", "provider", "split"],
)
def test_reject_invalid_or_leaking_dataset(dataset, mutation):
    data = copy.deepcopy(dataset)
    a, b = data["cases"][0], data["cases"][-1]
    if mutation == "id":
        b["case_id"] = a["case_id"]
    elif mutation == "question":
        b["question"] = "  RESEARCH   QUESTION 0  "
    elif mutation == "family":
        b["family_id"] = a["family_id"]
    elif mutation == "source_family":
        a["source_family"] = b["source_family"] = "shared-source"
    elif mutation == "label":
        b["expected_answer"] = "secret gold"
    elif mutation == "provider":
        b["allowed_providers"] = ["semantic-scholar"]
    elif mutation == "split":
        b["split"] = "development"
    with pytest.raises(ValueError):
        module.validate_dataset(data)


def test_allocation_is_optional_and_explicit(dataset):
    with pytest.raises(ValueError, match="allocation"):
        module.validate_dataset(dataset, require_allocation=True)
