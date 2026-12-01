import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "scripts/evaluate_scholarly_heldout.py"
spec = importlib.util.spec_from_file_location("evaluate_scholarly_heldout", SCRIPT)
assert spec and spec.loader
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
prepare, score = evaluator.prepare, evaluator.score
pytestmark = pytest.mark.unit


def test_prepare_keeps_gold_out_of_questions_and_respects_selection(tmp_path: Path):
    source = tmp_path / "test.json"
    source.write_text(
        json.dumps(
            {
                "1": {"QUESTION": "Is intervention A useful?", "final_decision": "yes"},
                "2": {"QUESTION": "Is intervention B useful?", "final_decision": "no"},
                "3": {
                    "QUESTION": "Is intervention C useful?",
                    "final_decision": "maybe",
                },
            }
        )
    )
    cases, gold = prepare(source, 1, "seed", ["3", "1"])
    assert [case["id"] for case in cases] == ["pubmedqa:3", "pubmedqa:1"]
    assert gold["labels"] == {"pubmedqa:3": "maybe", "pubmedqa:1": "yes"}
    assert all(
        "final_decision" not in case and "reference_answer" not in case
        for case in cases
    )
    with pytest.raises(ValueError, match="unique known"):
        prepare(source, 1, "seed", ["1", "1"])


def test_score_separates_failures_missing_abstentions_and_target_evidence():
    gold = {"labels": {"pubmedqa:1": "yes", "pubmedqa:2": "no", "pubmedqa:3": "maybe"}}
    records = [
        {
            "case_id": "pubmedqa:1",
            "arm": "x",
            "repetition": 1,
            "status": "completed",
            "answer": "**Answer: Yes**. [S1]",
            "retrieved_context_status": "observed",
            "citations": [{"citation_id": "S1", "identity": "pubmed:1"}],
            "cited_ids": ["S1"],
        },
        {
            "case_id": "pubmedqa:2",
            "arm": "x",
            "repetition": 1,
            "status": "completed",
            "answer": "No retrieved sources were available.",
            "retrieved_context_status": "observed",
            "citations": [],
            "cited_ids": [],
        },
        {"case_id": "pubmedqa:3", "arm": "x", "repetition": 1, "status": "failed"},
    ]
    summary = score(gold, records, ["x"], 2)["arms"]["x"]
    assert (summary["expected"], summary["attempted"], summary["missing"]) == (6, 3, 3)
    assert (summary["failed"], summary["completed"], summary["classified"]) == (1, 2, 1)
    assert summary["unscored_format_or_abstention"] == 1
    assert (
        summary["correct"]
        == summary["target_retrieved_at_k"]
        == summary["target_cited_at_k"]
        == 1
    )
    assert summary["accuracy_among_classified"] == 1.0
    assert summary["correct_over_expected"] == pytest.approx(1 / 6)
    assert summary["target_retrieval_unknown"] == 0


@pytest.mark.parametrize(
    "answer", ["Answer: no evidence available", "No evidence", "Maybe it works", ""]
)
def test_unclear_answers_do_not_become_a_label(answer: str):
    result = score(
        {"labels": {"pubmedqa:1": "no"}},
        [
            {
                "case_id": "pubmedqa:1",
                "arm": "x",
                "repetition": 1,
                "status": "completed",
                "answer": answer,
            },
        ],
        ["x"],
        1,
    )["arms"]["x"]
    assert result["classified"] == 0
    assert result["target_retrieval_unknown"] == 1


def test_duplicate_run_is_rejected():
    row = {"case_id": "pubmedqa:1", "arm": "x", "repetition": 1, "status": "failed"}
    with pytest.raises(ValueError, match="duplicate"):
        score({"labels": {"pubmedqa:1": "yes"}}, [row, row], ["x"], 1)


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        ("Answer: no. No evidence is available.", "unscored"),
        ("Answer: yes. I cannot determine this.", "unscored"),
        ("Answer: maybe. No sources were retrieved.", "unscored"),
        ("Answer: maybe. The results are inconclusive.", "citation_abstention"),
    ],
)
def test_explicit_abstention_remains_unscored(answer, outcome):
    row = {
        "case_id": "pubmedqa:1",
        "arm": "x",
        "repetition": 1,
        "status": "completed",
        "answer": answer,
        "answer_outcome": outcome,
    }
    result = score({"labels": {"pubmedqa:1": "no"}}, [row], ["x"], 1)
    assert result["arms"]["x"]["classified"] == 0
    assert result["review_required"][0]["answer"] == answer


def test_valid_maybe_uncertainty_remains_classifiable():
    row = {
        "case_id": "pubmedqa:1",
        "arm": "x",
        "repetition": 1,
        "status": "completed",
        "answer": "Answer: maybe. I cannot determine whether it works.",
    }
    result = score({"labels": {"pubmedqa:1": "maybe"}}, [row], ["x"], 1)
    assert result["arms"]["x"]["correct"] == 1


def test_missing_citation_identifiers_are_unknown_not_valid():
    row = {
        "case_id": "pubmedqa:1",
        "arm": "x",
        "repetition": 1,
        "status": "completed",
        "answer": "Answer: yes.",
        "retrieved_context_status": "observed",
        "citations": [{"identity": "pubmed:1", "citation_id": None}],
        "cited_ids": [None],
    }
    result = score({"labels": {"pubmedqa:1": "yes"}}, [row], ["x"], 1)["arms"]["x"]
    assert result["target_retrieved_at_k"] == 1
    assert result["target_cited_at_k"] == 0
    assert result["target_citation_unknown"] == 1


def test_negative_evidence_statement_is_not_automatically_an_abstention():
    row = {
        "case_id": "pubmedqa:1",
        "arm": "x",
        "repetition": 1,
        "status": "completed",
        "answer": (
            "Answer: no. No evidence was found that the intervention "
            "improved mortality."
        ),
    }
    result = score({"labels": {"pubmedqa:1": "no"}}, [row], ["x"], 1)
    assert result["arms"]["x"]["correct"] == 1


@pytest.mark.parametrize(
    "answer",
    [
        "Answer: yes. There is insufficient information to answer this question.",
        "Answer: no. The evidence is insufficient to draw a conclusion.",
    ],
)
def test_conflicting_insufficient_evidence_is_unscored(answer):
    row = {
        "case_id": "pubmedqa:1",
        "arm": "x",
        "repetition": 1,
        "status": "completed",
        "answer": answer,
    }
    result = score({"labels": {"pubmedqa:1": "no"}}, [row], ["x"], 1)
    assert result["arms"]["x"]["classified"] == 0
    assert result["review_required"][0]["answer"] == answer


def test_maybe_insufficient_evidence_is_valid_benchmark_label():
    row = {
        "case_id": "pubmedqa:1",
        "arm": "x",
        "repetition": 1,
        "status": "completed",
        "answer": "Answer: maybe. The evidence is insufficient to draw a conclusion.",
    }
    result = score({"labels": {"pubmedqa:1": "maybe"}}, [row], ["x"], 1)
    assert result["arms"]["x"]["correct"] == 1
