#!/usr/bin/env python3
"""Convert completed paper-review CSV rows into scored per-attempt input.

This preserves the reviewer's original judgments and excludes partial or
uncertain relevance from the binary scorer. It does not verify reviewer identity
or establish that a provider ranking is an agent trajectory.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import date
from pathlib import Path

from prepare_evaluation_review import _identity

LABELS = {"relevant", "partially_relevant", "not_relevant", "uncertain"}
BINARY = {"relevant": "relevant", "not_relevant": "irrelevant"}
SCOPES = {"title", "abstract", "full_text", "unavailable"}


def import_reviews(rows: list[dict], provenance: dict, records: list[dict]) -> dict:
    papers = {}
    positions = {}
    case_ids = set()
    review_ids = set()
    for case in provenance["cases"]:
        review_id = case["review_id"]
        case_id = case["case_id"]
        if (
            not review_id
            or not case_id
            or review_id in review_ids
            or case_id in case_ids
        ):
            raise ValueError(
                "provenance case and review IDs must be unique and nonempty"
            )
        review_ids.add(review_id)
        case_ids.add(case_id)
        for source in case["sources"]:
            key = (review_id, source["paper_id"])
            if key in papers:
                raise ValueError("duplicate paper in provenance")
            papers[key] = (case["case_id"], source["paper_id"])
            for occurrence in source["occurrences"]:
                position = (occurrence.get("attempt_id"), occurrence.get("rank"))
                if (
                    not position[0]
                    or not isinstance(position[1], int)
                    or position in positions
                ):
                    raise ValueError("invalid or duplicate provenance occurrence")
                positions[position] = (
                    case["case_id"],
                    source["paper_id"],
                    source.get("identity"),
                )

    reviews = {}
    for row in rows:
        key = (row.get("review_id"), row.get("paper_id"))
        if key not in papers or key in reviews:
            raise ValueError("unknown or duplicate review row")
        label = (row.get("relevance") or "").strip()
        if label and label not in LABELS:
            raise ValueError(f"unknown relevance label: {label!r}")
        evidence = (row.get("evidence_location_or_reason") or "").strip()
        reviewer = (row.get("reviewer") or "").strip()
        reviewed_date = (row.get("review_date") or "").strip()
        scope = (row.get("source_scope_reviewed") or "").strip()
        if label:
            if not all((evidence, reviewer, reviewed_date, scope)):
                raise ValueError(
                    "labeled rows require reviewer, date, scope, and evidence"
                )
            if scope not in SCOPES or (scope == "unavailable" and label != "uncertain"):
                raise ValueError("invalid source scope for relevance label")
            try:
                date.fromisoformat(reviewed_date)
            except ValueError as exc:
                raise ValueError("review dates must use YYYY-MM-DD") from exc
        reviews[key] = {
            "label": label or None,
            "reviewer": reviewer or None,
            "review_date": reviewed_date or None,
            "source_scope_reviewed": scope or None,
            "evidence": evidence or None,
        }

    by_case = {}
    for key, (case_id, paper_id) in papers.items():
        by_case.setdefault(case_id, {})[paper_id] = reviews.get(key, {"label": None})
    seen_attempts, used_positions, cases, excluded = set(), set(), [], []
    for record in records:
        attempt_id, case_id = record.get("attempt_id"), record.get("case_id")
        if (
            not isinstance(attempt_id, str)
            or not attempt_id
            or attempt_id in seen_attempts
        ):
            raise ValueError("attempt IDs must be unique nonempty strings")
        if case_id not in case_ids:
            raise ValueError("record case is absent from provenance")
        seen_attempts.add(attempt_id)
        if (
            record.get("status") != "completed"
            or record.get("retrieved_sources_status") != "observed"
        ):
            excluded.append(attempt_id)
            continue
        sources = record.get("retrieved_sources")
        if not isinstance(sources, list):
            raise ValueError("completed attempt needs retrieved_sources")
        retrieved = []
        for rank, source in enumerate(sources, 1):
            position = (attempt_id, rank)
            if (
                not isinstance(source, dict)
                or position not in positions
                or positions[position][0] != case_id
                or _identity(source) != positions[position][2]
            ):
                raise ValueError("record does not match provenance occurrences")
            used_positions.add(position)
            retrieved.append(positions[position][1])
        judgments = by_case.get(case_id, {})
        cases.append(
            {
                "id": attempt_id,
                "case_id": case_id,
                "provider": record.get("provider"),
                "retrieved": retrieved,
                "relevance": {
                    paper_id: {
                        "reviewed": item["label"] in BINARY,
                        "label": BINARY.get(item["label"]),
                    }
                    for paper_id, item in judgments.items()
                },
                "review_evidence": judgments,
            }
        )
    if used_positions != set(positions):
        raise ValueError(
            "provenance contains occurrences missing from completed records"
        )
    return {
        "label_provenance": (
            "Reviewer-entered CSV; reviewer identity and independence are not verified."
        ),
        "interpretation": (
            "Provider pooling only; partial and uncertain judgments remain unscored."
        ),
        "missing_review_rows": len(set(papers) - set(reviews)),
        "excluded_attempts": excluded,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("provenance", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path, help="new output JSON file")
    args = parser.parse_args()
    try:
        with args.reviews.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {
                "review_id",
                "paper_id",
                "relevance",
                "reviewer",
                "review_date",
                "source_scope_reviewed",
                "evidence_location_or_reason",
            }
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError("review CSV is missing required columns")
            rows = list(reader)
        provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
        records = [
            json.loads(line)
            for line in args.records.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result = import_reviews(rows, provenance, records)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
