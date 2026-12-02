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


def audit_source_overlap(
    cases: list[dict], records: list[dict], planned_attempts: list[dict] | None = None
) -> dict:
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
    plan = None
    if planned_attempts is not None:
        plan = {}
        for item in planned_attempts:
            if not isinstance(item, dict):
                raise ValueError("planned attempt must be an object")
            attempt_id, case_id = item.get("attempt_id"), item.get("case_id")
            if not isinstance(attempt_id, str) or not attempt_id or attempt_id in plan:
                raise ValueError("planned attempts need unique nonempty IDs")
            if case_id not in splits:
                raise ValueError(f"unknown planned case: {case_id!r}")
            plan[attempt_id] = case_id
    identities = defaultdict(lambda: {"development": set(), "test": set()})
    seen_cases = set()
    seen_attempts = set()
    unknown = incomplete = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each attempt must be an object")
        case_id = record.get("case_id")
        if case_id not in splits:
            raise ValueError(f"unknown case: {case_id!r}")
        if plan is not None:
            attempt_id = record.get("attempt_id")
            if not isinstance(attempt_id, str) or plan.get(attempt_id) != case_id:
                raise ValueError("record does not match a planned attempt")
            if attempt_id in seen_attempts:
                raise ValueError(f"duplicate attempt: {attempt_id}")
            seen_attempts.add(attempt_id)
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
    missing_attempts = sorted(set(plan) - seen_attempts) if plan is not None else None
    observed_complete = not (unknown or incomplete or unrun)
    plan_coverage = (
        "unknown" if plan is None else "incomplete" if missing_attempts else "complete"
    )
    return {
        "overlaps": overlaps,
        "known_unique_sources": len(identities),
        "unknown_source_occurrences": unknown,
        "incomplete_attempts": incomplete,
        "unrun_cases": unrun,
        "observed_case_coverage_complete": observed_complete,
        "planned_attempt_coverage": plan_coverage,
        "missing_planned_attempts": missing_attempts,
        "coverage_complete": observed_complete and plan_coverage == "complete",
        "limitation": (
            "The absence of detected overlap does not prove independence "
            "when sources are uncaptured or have synonymous identifiers."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("records", type=Path, help="attempts in JSONL format")
    parser.add_argument(
        "--plan", type=Path, help="JSON list of planned attempt IDs and case IDs"
    )
    args = parser.parse_args()
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        cases = dataset["cases"]
        records = [
            json.loads(line)
            for line in args.records.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        plan = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else None
        if plan is not None and not isinstance(plan, list):
            raise ValueError("planned attempts must be a JSON list")
        result = audit_source_overlap(cases, records, plan)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
