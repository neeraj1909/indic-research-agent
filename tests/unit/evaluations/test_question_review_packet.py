"""The review sheet must represent the canonical dataset and recorded answers."""

import csv
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).parents[3] / "data/evaluations/scholarly"


def test_single_review_sheet_matches_dataset_and_prior_actual_answers():
    root = ROOT / "agent-eval-v1"
    cases = json.loads((root / "dataset.json").read_text(encoding="utf-8"))["cases"]
    with (root / "review/questions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    prior = [
        json.loads(line)
        for line in (ROOT / "indic-live-2026-12-02/human-review/cases.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    by_id = {c["case_id"]: c for c in prior}
    records = [
        json.loads(line)
        for line in (ROOT / "indic-live-2026-12-02/records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    recorded_answers = {item["case_id"]: item["answer"] for item in records}
    assert len(rows) == len(cases) == 80
    assert [r["case_id"] for r in rows] == [c["case_id"] for c in cases]
    assert [r["question"] for r in rows] == [c["question"] for c in cases]
    answer_rows = [r for r in rows if r["existing_answer_case_id"]]
    assert len(answer_rows) == 10
    for row in answer_rows:
        original = by_id[row["existing_answer_case_id"]]
        assert original["answer"] == recorded_answers[original["case_id"]]
        assert row["split"] == "development"
        assert row["question"] == original["question"]
        assert row["existing_answer"] == "\n".join(
            line.rstrip() for line in original["answer"].split("\n")
        )
        assert json.loads(row["existing_sources"]) == original["sources"]
    assert all(not row["existing_answer"] for row in rows if row not in answer_rows)
