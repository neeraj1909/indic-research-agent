#!/usr/bin/env python3
"""Re-score captured agent records offline; this does not replay the agent or providers.

Judgments and source content unavailable in records remain unscored. The summary
uses the comparison runner's metrics, so citation identity is not claim support.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from evaluate_agent_comparison import summarize_records


def replay(
    records: list[dict[str, Any]], requested_attempts: int | None = None
) -> dict:
    if requested_attempts is not None and (
        not isinstance(requested_attempts, int)
        or isinstance(requested_attempts, bool)
        or requested_attempts < len(records)
    ):
        raise ValueError("requested attempts must be an integer >= recorded attempts")
    seen: set[tuple[str, str, int]] = set()
    canonical: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    for record in records:
        case, arm, repetition, status = (
            record.get(k) for k in ("case_id", "arm", "repetition", "status")
        )
        if not isinstance(case, str) or not case or not isinstance(arm, str) or not arm:
            raise ValueError("each attempt requires a case_id and arm")
        if (
            not isinstance(repetition, int)
            or isinstance(repetition, bool)
            or repetition < 1
        ):
            raise ValueError("each attempt requires a positive integer repetition")
        if status not in {"completed", "failed", "timeout", "partial", "unrun"}:
            raise ValueError("unknown attempt status")
        key = (case, arm, repetition)
        if key in seen:
            raise ValueError("duplicate attempt")
        seen.add(key)
        # Do not let missing evidence become a negative or valid citation result.
        if status == "completed" and not {
            "citations",
            "citations_present",
            "citation_identity",
            "citation_identity_status",
            "retrieved_context_status",
            "source_records_present",
        }.issubset(record):
            raise ValueError(
                "completed attempt lacks recorded citation or context evidence"
            )
        normalized = dict(record)
        normalized["pair_id"] = json.dumps([case, repetition], ensure_ascii=False)
        canonical.append(normalized)
        outcomes.append(
            {
                "case_id": case,
                "arm": arm,
                "repetition": repetition,
                "status": status,
                "failure_class": record.get("failure_class"),
            }
        )
    return {
        "mode": "recorded-observation-rescore",
        "interpretation": (
            "Offline rescoring only; no agent, provider, relevance or "
            "claim-support evaluation was run."
        ),
        "attempts": {
            "requested": requested_attempts,
            "recorded": len(records),
            "unrun": (
                requested_attempts
                - len(records)
                + sum(record["status"] == "unrun" for record in outcomes)
                if requested_attempts is not None
                else None
            ),
        },
        "records": outcomes,
        "summary": summarize_records(canonical),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="captured records JSONL")
    parser.add_argument(
        "--manifest", type=Path, help="original manifest with requested_attempts"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        source = args.records.read_bytes()
        records = [
            json.loads(line)
            for line in source.decode("utf-8").splitlines()
            if line.strip()
        ]
        if any(not isinstance(record, dict) for record in records):
            raise ValueError("each JSONL record must be an object")
        manifest = json.loads(args.manifest.read_text()) if args.manifest else {}
        report = replay(records, manifest.get("requested_attempts"))
        report["records_sha256"] = hashlib.sha256(source).hexdigest()
        if args.manifest:
            report["manifest_sha256"] = hashlib.sha256(
                args.manifest.read_bytes()
            ).hexdigest()
        output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
