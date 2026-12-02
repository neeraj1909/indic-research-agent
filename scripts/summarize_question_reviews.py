#!/usr/bin/env python3
"""Summarize review progress against the canonical dataset, without scoring quality."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

VALUES = {
    "decision": {"accept", "revise", "reject", "unsure"},
    "domain_fit": {"ai_ml_nlp_rag", "other_cs", "other_control", "unsure"},
    "clarity": {"clear", "ambiguous", "unsure"},
    "answerability": {
        "answerable",
        "requires_clarification",
        "should_abstain_if_unverified",
        "unsure",
    },
    "expected_search_review": {"agree", "disagree", "unsure"},
}


def summarize(cases: list[dict], rows: list[dict]) -> dict:
    canonical = {case["case_id"]: case for case in cases}
    if len(canonical) != len(cases):
        raise ValueError("canonical case IDs must be unique")
    seen = set()
    split_counts = {"development": Counter(), "test": Counter()}
    labels = {field: Counter() for field in VALUES}
    answers = Counter()
    for row in rows:
        case_id = row.get("case_id")
        if case_id not in canonical or case_id in seen:
            raise ValueError("unknown or duplicate review case")
        seen.add(case_id)
        case = canonical[case_id]
        if row.get("question") != case["question"] or row.get("split") != case["split"]:
            raise ValueError(f"review question or split changed for {case_id}")
        fields = {name: (row.get(name) or "").strip() for name in VALUES}
        for name, value in fields.items():
            if value and value not in VALUES[name]:
                raise ValueError(f"invalid {name}: {value!r}")
            labels[name][value or "unreviewed"] += 1
        has_review = any(fields.values()) or bool(
            (row.get("evidence_or_reason") or "").strip()
        )
        answer_present = bool((row.get("existing_answer") or "").strip())
        answer_fields = [
            (row.get(name) or "").strip()
            for name in ("answer_assessment", "claim_citation_review")
        ]
        if any(answer_fields) and not answer_present:
            raise ValueError("answer review requires an existing answer")
        if has_review or any(answer_fields):
            reviewer = (row.get("reviewer") or "").strip()
            review_date = (row.get("review_date") or "").strip()
            if not reviewer or not review_date:
                raise ValueError("reviewed rows need a reviewer and date")
            try:
                date.fromisoformat(review_date)
            except ValueError as exc:
                raise ValueError("review dates must use YYYY-MM-DD") from exc
        if (
            fields["decision"] in {"revise", "reject"}
            and not (row.get("evidence_or_reason") or "").strip()
        ):
            raise ValueError("revise/reject decisions need a reason")
        status = (
            "all_fields_filled"
            if all(fields.values())
            else "in_progress"
            if has_review
            else "unreviewed"
        )
        split_counts[case["split"]][status] += 1
        if answer_present:
            answer_status = (
                "both_fields_filled"
                if all(answer_fields)
                else "one_field_filled"
                if any(answer_fields)
                else "unreviewed"
            )
            answers[answer_status] += 1
    missing = sorted(set(canonical) - seen)
    for case_id in missing:
        split_counts[canonical[case_id]["split"]]["missing_rows"] += 1
    return {
        "total_cases": len(cases),
        "rows_received": len(rows),
        "missing_case_ids": missing,
        "splits": {key: dict(count) for key, count in split_counts.items()},
        "fields": {key: dict(count) for key, count in labels.items()},
        "answer_review": dict(answers),
        "interpretation": (
            "Field coverage only; this does not verify review quality, reviewer "
            "identity, or agent quality."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("reviews", type=Path)
    args = parser.parse_args()
    try:
        cases = json.loads(args.dataset.read_text(encoding="utf-8"))["cases"]
        with args.reviews.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {
                "case_id",
                "question",
                "split",
                "reviewer",
                "review_date",
                "evidence_or_reason",
                "existing_answer",
                "answer_assessment",
                "claim_citation_review",
                *VALUES,
            }
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError("review CSV is missing required columns")
            result = summarize(cases, list(reader))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
