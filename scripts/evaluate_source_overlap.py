#!/usr/bin/env python3
"""Audit observed source identity overlap across evaluation splits.

This detects only recognized identities in captured records. Missing attempts,
provider results, and ambiguous or absent identities cannot prove independence.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from prepare_evaluation_review import _identity


def audit_source_overlap(cases: list[dict], records: list[dict]) -> dict:
    splits = {}
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each case must be an object")
        case_id, split = case.get("case_id"), case.get("split")
        if not isinstance(case_id, str) or not case_id or case_id in splits:
            raise ValueError("cases need unique nonempty case_id values")
        if split not in {"development", "test"}:
            raise ValueError("case split must be development or test")
        splits[case_id] = split
    identities = defaultdict(lambda: {"development": set(), "test": set()})
    seen_cases = set()
    unknown = incomplete = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each attempt must be an object")
        case_id = record.get("case_id")
        if case_id not in splits:
            raise ValueError(f"unknown case: {case_id!r}")
        seen_cases.add(case_id)
        sources = record.get("retrieved_sources")
        if (
            record.get("status") != "completed"
            or record.get("retrieved_sources_status") != "observed"
            or not isinstance(sources, list)
        ):
            incomplete += 1
            sources = (
                sources if isinstance(sources, list) else record.get("citations", [])
            )
        if not isinstance(sources, list):
            sources = []
        for source in sources:
            identity = _identity(source) if isinstance(source, dict) else None
            if identity is None:
                unknown += 1
            else:
                identities[identity][splits[case_id]].add(case_id)
    overlaps = [
        {
            "identity": identity,
            "development": sorted(groups["development"]),
            "test": sorted(groups["test"]),
        }
        for identity, groups in sorted(identities.items())
        if groups["development"] and groups["test"]
    ]
    unrun = sorted(set(splits) - seen_cases)
    return {
        "overlaps": overlaps,
        "known_unique_sources": len(identities),
        "unknown_source_occurrences": unknown,
        "incomplete_attempts": incomplete,
        "unrun_cases": unrun,
        "coverage_complete": not (unknown or incomplete or unrun),
        "limitation": (
            "The absence of detected overlap does not prove independence "
            "when sources are uncaptured or have synonymous identifiers."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("records", type=Path, help="attempts in JSONL format")
    args = parser.parse_args()
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        cases = dataset["cases"]
        records = [
            json.loads(line)
            for line in args.records.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result = audit_source_overlap(cases, records)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
