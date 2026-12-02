#!/usr/bin/env python3
"""Summarize observed behavior in saved agent-comparison JSONL records.

Counts describe recorded observations and caller-supplied expectations, not
research quality or independently verified ground truth.
Provider factory request evidence does not establish that a network request ran.
Missing observations remain unknown. Repetitions are attempts, not new cases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

_FORBIDDEN = {"semanticscholar", "semanticscholarweb", "s2"}
_STATUSES = {"completed", "failed", "timeout", "partial", "unrun"}


def _forbidden(provider: str) -> bool:
    normalized = "".join(c for c in provider.lower() if c.isalnum())
    return normalized in _FORBIDDEN


def _count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def evaluate(records: list[dict]) -> dict:
    if not isinstance(records, list):
        raise ValueError("records must be a list")
    attempts = dict(
        total=0,
        distinct_cases=0,
        completed=0,
        failed=0,
        timeout=0,
        partial=0,
        unrun=0,
        unknown=0,
    )
    decisions = dict(
        applicable=0, correct=0, incorrect=0, unobserved=0, not_applicable=0
    )
    providers = dict(
        observed_attempts=0,
        unobserved_attempts=0,
        forbidden_provider_requests=0,
        attempts_with_forbidden_requests=0,
    )
    citations = dict(
        observed_attempts=0,
        unobserved_attempts=0,
        valid_occurrences=0,
        occurrences=0,
        identity_validity=None,
    )
    case_ids: set[str] = set()
    attempt_ids: set[str] = set()
    for record in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("case_id"), str)
            or not record["case_id"].strip()
        ):
            raise ValueError("each attempt requires a nonempty case_id")
        case_ids.add(record["case_id"])
        attempt_id = record.get("attempt_id")
        if attempt_id is not None:
            if not isinstance(attempt_id, str) or not attempt_id.strip():
                raise ValueError("attempt_id must be a nonempty string")
            if attempt_id in attempt_ids:
                raise ValueError("duplicate attempt_id")
            attempt_ids.add(attempt_id)
        attempts["total"] += 1
        status = record.get("status")
        attempts[status if status in _STATUSES else "unknown"] += 1

        expected = record.get("expected_behavior", record.get("expected_search"))
        requests = record.get("tool_requests")
        if requests is not None and (
            not isinstance(requests, list)
            or any(
                not isinstance(call, dict) or not isinstance(call.get("name"), str)
                for call in requests
            )
        ):
            raise ValueError("tool_requests must be a list of named calls or null")
        if status == "unrun" or expected not in {
            "research",
            "required",
            "no_search",
            "not_required",
        }:
            decisions["not_applicable"] += 1
        elif requests is None or (status != "completed" and not requests):
            decisions["unobserved"] += 1
        else:
            decisions["applicable"] += 1
            did_search = any(call["name"] == "search" for call in requests)
            should_search = expected in {"research", "required"}
            decisions["correct" if did_search == should_search else "incorrect"] += 1

        observations = record.get("provider_requests")
        if status == "unrun" and observations:
            raise ValueError("unrun attempt cannot contain provider requests")
        if status == "unrun" and observations == []:
            observations = None
        if observations is None:
            providers["unobserved_attempts"] += 1
        else:
            if not isinstance(observations, list) or any(
                not isinstance(batch, list)
                or any(not isinstance(p, str) or not p.strip() for p in batch)
                for batch in observations
            ):
                raise ValueError(
                    "provider_requests must be a list of provider lists or null"
                )
            providers["observed_attempts"] += 1
            hits = sum(_forbidden(p) for batch in observations for p in batch)
            providers["forbidden_provider_requests"] += hits
            providers["attempts_with_forbidden_requests"] += hits > 0

        if record.get("citation_identity_status") != "observed":
            citations["unobserved_attempts"] += 1
        else:
            identity = record.get("citation_identity")
            if not isinstance(identity, dict):
                raise ValueError("observed citation identity requires counts")
            valid = _count(identity.get("valid_occurrences"), "valid_occurrences")
            total = _count(identity.get("occurrences"), "occurrences")
            if valid > total:
                raise ValueError("valid citation occurrences exceed total")
            citations["observed_attempts"] += 1
            citations["valid_occurrences"] += valid
            citations["occurrences"] += total
    attempts["distinct_cases"] = len(case_ids)
    if citations["occurrences"]:
        citations["identity_validity"] = (
            citations["valid_occurrences"] / citations["occurrences"]
        )
    return {
        "attempts": attempts,
        "search_decisions": decisions,
        "provider_boundary": providers,
        "citations": citations,
        "quality": "unscored",
        "interpretation": (
            "Provider requests are recorded factory observations, not proof of network "
            "behavior. Missing observations are unknown; citation identity "
            "does not measure source relevance or claim support. "
            "Search correctness compares supplied expectations, not independent gold. "
            "Repeated attempts are not independent cases."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "records", type=Path, help="saved comparison records in JSONL format"
    )
    parser.add_argument(
        "--output", type=Path, help="write report JSON instead of stdout"
    )
    args = parser.parse_args()
    try:
        records = [
            json.loads(line)
            for line in args.records.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report = evaluate(records)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
