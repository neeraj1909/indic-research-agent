#!/usr/bin/env python3
"""Export a blinded paper packet as an editable review CSV without overwriting."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

FIELDS = [
    "review_id",
    "question",
    "paper_id",
    "title",
    "url",
    "relevance",
    "source_scope_reviewed",
    "evidence_location_or_reason",
    "reviewer",
    "review_date",
]


def _spreadsheet_text(value: object) -> str:
    text = "" if value is None else str(value)
    unsafe = text.startswith(("\t", "\r", "\n")) or text.lstrip().startswith(
        ("=", "+", "-", "@")
    )
    return "'" + text if unsafe else text


def paper_rows(packets: list[dict]) -> list[dict]:
    rows = []
    seen = set()
    for packet in packets:
        review_id, question = packet["review_id"], packet["question"]
        if (
            not isinstance(review_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", review_id)
            or not isinstance(question, str)
            or not question.strip()
        ):
            raise ValueError("packet requires a review ID and question")
        for source in packet["sources"]:
            paper_id = source["paper_id"]
            key = (review_id, paper_id)
            if (
                not isinstance(paper_id, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]+", paper_id)
                or key in seen
            ):
                raise ValueError("paper IDs must be unique within a question")
            seen.add(key)
            rows.append(
                {
                    "review_id": review_id,
                    "question": _spreadsheet_text(question),
                    "paper_id": paper_id,
                    "title": _spreadsheet_text(source.get("title")),
                    "url": _spreadsheet_text(source.get("url")),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path, help="new private CSV file")
    args = parser.parse_args()
    try:
        packets = [
            json.loads(line)
            for line in args.packet.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows = paper_rows(packets)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(
        f"Prepared {len(rows)} paper rows; questions without sources have no CSV row."
    )


if __name__ == "__main__":
    main()
