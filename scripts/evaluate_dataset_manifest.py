#!/usr/bin/env python3
"""Validate the frozen question set; this does not verify its scientific quality.

Case inputs exclude gold answers and evidence targets. Group metadata prevents
known cross-split leakage; detecting semantic paraphrases and unknown shared
sources still requires human review.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

NonEmpty = Annotated[str, Field(min_length=1, pattern=r"\S")]
Category = Literal[
    "discovery_synthesis",
    "claim_verification",
    "indic_research",
    "no_search",
    "adversarial_insufficient",
]
ALLOCATION = {
    "development": {
        "discovery_synthesis": 27,
        "claim_verification": 12,
        "indic_research": 9,
        "no_search": 6,
        "adversarial_insufficient": 6,
    },
    "test": {
        "discovery_synthesis": 9,
        "claim_verification": 4,
        "indic_research": 3,
        "no_search": 2,
        "adversarial_insufficient": 2,
    },
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Provenance(StrictModel):
    source: NonEmpty
    rights: NonEmpty
    author: NonEmpty
    created_at: date
    modifications: NonEmpty


class Case(StrictModel):
    case_id: NonEmpty
    family_id: NonEmpty
    source_family: NonEmpty | None
    split: Literal["development", "test"]
    question: NonEmpty
    language: Literal["en", "hi", "hinglish"]
    category: Category
    difficulty: Literal["easy", "medium", "hard", "unknown"]
    expected_search: Literal["required", "not_required", "conditional"]
    allowed_providers: list[Literal["pubmed", "arxiv-web"]]
    forbidden_providers: list[Literal["semantic-scholar"]]
    review_status: Literal["unreviewed", "reviewed"]
    rubric_version: NonEmpty
    provenance: Provenance


class Dataset(StrictModel):
    schema_version: Literal["1"]
    dataset_version: NonEmpty
    created_at: date
    test_access: Literal["public", "restricted"]
    grouping_method: NonEmpty
    seed: int = Field(strict=True)
    cases: list[Case]


def validate_dataset(data: object, *, require_allocation: bool = False) -> dict:
    """Validate shape and known split invariants; return transparent counts."""
    try:
        dataset = Dataset.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"invalid dataset: {exc}") from exc
    ids, questions = set(), set()
    families: dict[str, set[str]] = defaultdict(set)
    sources: dict[str, set[str]] = defaultdict(set)
    splits = Counter()
    unknown_sources = Counter({"development": 0, "test": 0})
    review_status = Counter()
    categories: dict[str, Counter] = defaultdict(Counter)
    for case in dataset.cases:
        question = " ".join(case.question.casefold().split())
        if case.case_id in ids or question in questions:
            raise ValueError("duplicate case ID or normalized question")
        ids.add(case.case_id)
        questions.add(question)
        families[case.family_id.casefold()].add(case.split)
        if case.source_family:
            sources[case.source_family.casefold()].add(case.split)
        else:
            unknown_sources[case.split] += 1
        review_status[case.review_status] += 1
        if not case.allowed_providers or len(set(case.allowed_providers)) != len(
            case.allowed_providers
        ):
            raise ValueError("allowed providers must be nonempty and unique")
        if case.forbidden_providers != ["semantic-scholar"]:
            raise ValueError("semantic-scholar must be forbidden")
        splits[case.split] += 1
        categories[case.split][case.category] += 1
    if any(len(group_splits) > 1 for group_splits in families.values()):
        raise ValueError("information-need family leaks across development and test")
    if any(len(group_splits) > 1 for group_splits in sources.values()):
        raise ValueError("source family leaks across development and test")
    if splits != Counter({"development": 60, "test": 20}):
        raise ValueError("dataset must contain 60 development and 20 test cases")
    if require_allocation and any(
        categories[s] != Counter(counts) for s, counts in ALLOCATION.items()
    ):
        raise ValueError("category allocation differs from preregistered allocation")
    return {
        "cases": len(dataset.cases),
        "splits": dict(splits),
        "categories": {s: dict(counts) for s, counts in categories.items()},
        "unknown_source_family": dict(unknown_sources),
        "review_status": dict(review_status),
        "source_family_isolation": (
            "unverified" if sum(unknown_sources.values()) else "known_families_disjoint"
        ),
        "test_access": dataset.test_access,
        "limitations": [
            "Exact normalized question matching cannot detect all paraphrases.",
            "Unknown shared sources and scientific quality require review.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--require-allocation", action="store_true")
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    try:
        result = validate_dataset(
            json.loads(raw), require_allocation=args.require_allocation
        )
    except (ValueError, UnicodeDecodeError) as exc:
        parser.error(str(exc))
    result["sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
