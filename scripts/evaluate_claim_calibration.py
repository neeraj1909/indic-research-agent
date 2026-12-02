#!/usr/bin/env python3
"""Compare a claim judge with reviewer annotations from the development split.

This scorer does not create labels or verify reviewer independence. Each model
judgment must match the case, citation ID and exact claim-text SHA-256. Test
cases are excluded from calibration. Small, related samples are not independent
population estimates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path

LABELS = ("supported", "qualified", "contradicted", "insufficient", "unavailable")
SCOPES = {"metadata", "abstract", "full_text", "unavailable"}


def evaluate(
    cases: list[dict], questions: list[dict], reviews: list[dict], judgments: list[dict]
) -> dict:
    canonical = {case["case_id"]: case for case in cases}
    question_rows = {row["case_id"]: row for row in questions}
    if (
        len(canonical) != len(cases)
        or len(question_rows) != len(questions)
        or set(canonical) != set(question_rows)
    ):
        raise ValueError("question rows must match unique canonical case IDs")
    for case_id, row in question_rows.items():
        if (
            row.get("question") != canonical[case_id]["question"]
            or row.get("split") != canonical[case_id]["split"]
        ):
            raise ValueError("question sheet does not match canonical dataset")
    human = {}
    claim_ids = {}
    placeholders = excluded_test = 0
    for row in reviews:
        case_id = row.get("case_id")
        if case_id not in canonical:
            raise ValueError("unknown review case")
        content_fields = [
            "claim_id",
            "claim_text",
            "citation_id",
            "source_url",
            "support",
            "source_scope",
            "evidence_location_or_reason",
            "reviewer",
            "review_date",
        ]
        if not any(
            (row.get(field) or "").strip()
            for field in [*content_fields, "source_text_sha256"]
        ):
            placeholders += 1
            continue
        if canonical[case_id]["split"] == "test":
            excluded_test += 1
            continue
        values = {field: (row.get(field) or "").strip() for field in content_fields}
        evidence_hash = (row.get("source_text_sha256") or "").strip()
        if evidence_hash and not re.fullmatch(r"[0-9a-f]{64}", evidence_hash):
            raise ValueError("source_text_sha256 must be a lowercase SHA-256")
        values["source_text_sha256"] = evidence_hash
        if not all(values[field] for field in content_fields):
            raise ValueError("a claim annotation must fill all fields")
        if values["support"] not in LABELS or values["source_scope"] not in SCOPES:
            raise ValueError("invalid support label or source scope")
        if values["support"] in {"supported", "qualified", "contradicted"} and values[
            "source_scope"
        ] not in {"abstract", "full_text"}:
            raise ValueError(
                "substantive labels require abstract or full-text evidence"
            )
        if (
            values["support"] == "unavailable"
            and values["source_scope"] != "unavailable"
        ):
            raise ValueError("unavailable labels require unavailable source scope")
        try:
            date.fromisoformat(values["review_date"])
        except ValueError as exc:
            raise ValueError("review dates must use YYYY-MM-DD") from exc
        claim_key = (case_id, values["claim_id"])
        if claim_key in claim_ids and claim_ids[claim_key] != values["claim_text"]:
            raise ValueError("one claim ID cannot refer to different text")
        claim_ids[claim_key] = values["claim_text"]
        question = question_rows[case_id]
        if " ".join(values["claim_text"].split()) not in " ".join(
            (question.get("existing_answer") or "").split()
        ):
            raise ValueError("claim must be copied from the recorded answer")
        sources = json.loads(question.get("existing_sources") or "[]")
        if not isinstance(sources, list) or not all(
            isinstance(s, dict) for s in sources
        ):
            raise ValueError("existing sources must be a list of objects")
        if not any(
            source.get("citation_id") == values["citation_id"]
            and source.get("url") == values["source_url"]
            for source in sources
        ):
            raise ValueError("claim citation does not match the recorded answer source")
        key = (
            case_id,
            values["citation_id"],
            hashlib.sha256(values["claim_text"].encode()).hexdigest(),
        )
        if key in human:
            raise ValueError("duplicate claim and citation annotation")
        human[key] = values
    model_results = {}
    models, rubrics = set(), set()
    for item in judgments:
        if not isinstance(item, dict):
            raise ValueError("model judgment must be an object")
        key = (item.get("case_id"), item.get("source_id"), item.get("claim_sha256"))
        if (
            not all(isinstance(value, str) and value for value in key)
            or key in model_results
        ):
            raise ValueError("model judgments need unique case, source and claim hash")
        label = item.get("label")
        if label not in {*LABELS, "unjudged"}:
            raise ValueError("invalid model judgment label")
        model_results[key] = item
        if key in human:
            if (
                not isinstance(item.get("model"), str)
                or not item["model"]
                or not isinstance(item.get("rubric_version"), str)
                or not item["rubric_version"]
            ):
                raise ValueError("matched judgments need model and rubric version")
            models.add(item["model"])
            rubrics.add(item["rubric_version"])
    if len(models) > 1 or len(rubrics) > 1:
        raise ValueError("compare one model and rubric version per report")
    matrix = {label: {predicted: 0 for predicted in LABELS} for label in LABELS}
    missing = unscored = matched = unverified_evidence = mismatched_evidence = 0
    for key, review in human.items():
        item = model_results.get(key)
        if item is None:
            missing += 1
        elif item["label"] == "unjudged" or item.get("reason"):
            unscored += 1
        elif not review["source_text_sha256"] or not item.get("source_text_sha256"):
            unverified_evidence += 1
        elif review["source_text_sha256"] != item["source_text_sha256"]:
            mismatched_evidence += 1
        else:
            matrix[review["support"]][item["label"]] += 1
            matched += 1
    agreement = sum(matrix[label][label] for label in LABELS)
    false_support = sum(
        matrix[human_label]["supported"]
        for human_label in ("contradicted", "insufficient")
    )
    false_support_eligible = sum(
        sum(matrix[human_label].values())
        for human_label in ("contradicted", "insufficient")
    )
    return {
        "human_development_annotations": len(human),
        "blank_placeholder_rows": placeholders,
        "excluded_test_annotations": excluded_test,
        "matched_scored": matched,
        "missing_judgments": missing,
        "unscored_judgments": unscored,
        "unverified_evidence_alignment": unverified_evidence,
        "mismatched_evidence": mismatched_evidence,
        "unmatched_model_judgments": len(set(model_results) - set(human)),
        "exact_agreement": agreement / matched if matched else None,
        "false_support_count": false_support,
        "false_support_eligible": false_support_eligible,
        "false_support_rate": (
            false_support / false_support_eligible if false_support_eligible else None
        ),
        "confusion_human_by_model": matrix,
        "model": next(iter(models), None),
        "rubric_version": next(iter(rubrics), None),
        "limitations": (
            "Reviewer identity, independence, evidence quality and claim extraction "
            "are not verified; small clustered samples do not establish population "
            "performance. Test annotations are excluded."
        ),
    }


def read_csv(path: Path, required: set[str]) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"missing required columns in {path.name}")
        return list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument(
        "--judgments", type=Path, help="JSONL model outputs from one model/rubric"
    )
    args = parser.parse_args()
    try:
        cases = json.loads(args.dataset.read_text(encoding="utf-8"))["cases"]
        judgments = (
            [
                json.loads(line)
                for line in args.judgments.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if args.judgments
            else []
        )
        result = evaluate(
            cases,
            read_csv(
                args.questions,
                {"case_id", "question", "split", "existing_answer", "existing_sources"},
            ),
            read_csv(
                args.annotations,
                {
                    "case_id",
                    "claim_id",
                    "claim_text",
                    "citation_id",
                    "source_url",
                    "support",
                    "source_scope",
                    "source_text_sha256",
                    "evidence_location_or_reason",
                    "reviewer",
                    "review_date",
                },
            ),
            judgments,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
