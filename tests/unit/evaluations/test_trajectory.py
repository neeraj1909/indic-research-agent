from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "scripts/evaluate_trajectory.py"
spec = importlib.util.spec_from_file_location("evaluate_trajectory", SCRIPT)
assert spec and spec.loader
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_synthetic_cases_exercise_graph_and_report_denominators():
    report = await evaluator.evaluate(evaluator.DEFAULT_FIXTURES)
    assert report["summary"]["failed"] == 0
    assert report["summary"]["attempted"] >= 6
    assert report["summary"]["attempted"] == report["summary"]["passed"]
    assert "synthetic" in report["scope"]
    assert all(record["checks"] for record in report["cases"])


def test_negative_controls_detect_tool_argument_order_and_budget_errors():
    expected = {
        "required_tools": ["search"],
        "forbidden_tools": ["delete"],
        "max_attempts": 2,
        "max_executions": 1,
        "calls": [{"tool": "search", "query_terms": ["hindi", "ocr"], "max_top_k": 5}],
    }
    good = [
        {"tool": "search", "args": {"query": "Hindi OCR", "top_k": 5}, "executed": True}
    ]
    assert all(evaluator.score(expected, good).values())
    for bad in [
        [],
        [{"tool": "delete", "args": {}, "executed": True}],
        [
            {
                "tool": "search",
                "args": {"query": "unrelated", "top_k": 5},
                "executed": True,
            }
        ],
        [
            {
                "tool": "search",
                "args": {"query": "Hindi OCR", "top_k": 10},
                "executed": True,
            }
        ],
        good * 3,
    ]:
        assert not all(evaluator.score(expected, bad).values())


def test_rejected_matching_call_does_not_satisfy_execution_requirements():
    expected = {
        "required_tools": ["search"],
        "calls": [{"tool": "search", "query_terms": ["hindi", "ocr"]}],
    }
    rejected = [
        {
            "tool": "search",
            "args": {"query": "Hindi OCR"},
            "executed": False,
            "outcome": "tool-call budget exhausted",
        }
    ]
    checks = evaluator.score(expected, rejected)
    assert not checks["required_tools"]
    assert not checks["arguments"]

    # An explicitly expected rejection is still a valid attempted-call test.
    checks = evaluator.score(
        {
            "required_attempted_tools": ["search"],
            "calls": [{"tool": "search", "outcome": "tool-call budget exhausted"}],
            "outcomes": ["tool-call budget exhausted"],
        },
        rejected,
    )
    assert all(checks.values())
    assert not evaluator.score({"forbidden_tools": ["search"]}, rejected)[
        "forbidden_tools"
    ]


def test_failed_matching_call_needs_explicit_failure_expectation():
    failed = [
        {
            "tool": "search",
            "args": {"query": "Hindi OCR"},
            "executed": True,
            "outcome": "search invocation failed",
        }
    ]
    expected = {"required_tools": ["search"]}
    assert not evaluator.score(expected, failed)["required_tools"]
    assert all(
        evaluator.score(
            {
                "required_attempted_tools": ["search"],
                "calls": [{"tool": "search", "outcome": "search invocation failed"}],
                "outcomes": ["search invocation failed"],
            },
            failed,
        ).values()
    )


def test_order_flexible_matching_and_outcome_checks():
    expected = {
        "calls": [
            {"tool": "search", "query_terms": ["ocr"]},
            {
                "tool": "search",
                "query_terms": ["speech"],
                "outcome": "invalid arguments",
            },
        ],
        "outcomes": ["executed", "invalid arguments"],
    }
    observations = [
        {
            "tool": "search",
            "args": {"query": "speech"},
            "executed": False,
            "outcome": "invalid arguments",
        },
        {
            "tool": "search",
            "args": {"query": "ocr"},
            "executed": True,
            "outcome": "executed",
        },
    ]
    assert all(evaluator.score(expected, observations).values())
    observations[0]["outcome"] = "executed"
    assert not all(evaluator.score(expected, observations).values())


def test_mixed_outcomes_do_not_allow_rejected_arguments_to_match_success():
    expected = {
        "required_tools": ["search"],
        "calls": [{"tool": "search", "query_terms": ["hindi", "ocr"]}],
        "outcomes": ["executed", "invalid arguments"],
    }
    observed = [
        {
            "tool": "search",
            "args": {"query": "Hindi OCR"},
            "executed": False,
            "outcome": "invalid arguments",
        },
        {
            "tool": "search",
            "args": {"query": "unrelated"},
            "executed": True,
            "outcome": "executed",
        },
    ]
    checks = evaluator.score(expected, observed)
    assert checks["required_tools"] and checks["outcomes"]
    assert not checks["arguments"]


@pytest.mark.parametrize(
    "expected",
    [
        {},
        {"calls": []},
        {"calls": [{}]},
        {"outcomes": "executed"},
        {"max_attempts": -1},
        {"min_attempts": 0},
    ],
)
def test_empty_or_malformed_expectation_is_rejected(expected):
    with pytest.raises(ValueError):
        evaluator.score(expected, [])


def test_zero_call_expectations_are_meaningful():
    assert all(evaluator.score({"max_attempts": 0}, []).values())
    assert all(evaluator.score({"outcomes": []}, []).values())


def test_cli_rejects_empty_expectation(tmp_path):
    fixture = json.loads(evaluator.DEFAULT_FIXTURES.read_text())
    fixture["cases"] = [fixture["cases"][0]]
    fixture["cases"][0]["expect"] = {}
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(fixture))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--fixtures", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert json.loads(result.stdout)["summary"]["failed"] == 1


def test_cli_fails_on_unsatisfied_expectations(tmp_path):
    fixture = json.loads(evaluator.DEFAULT_FIXTURES.read_text())
    fixture["cases"] = [fixture["cases"][0]]
    fixture["cases"][0]["expect"]["forbidden_tools"] = ["search"]
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(fixture))
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--fixtures", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["summary"]["failed"] == 1


@pytest.mark.asyncio
async def test_invoked_search_failure_is_not_reported_as_success():
    fixture = json.loads(evaluator.DEFAULT_FIXTURES.read_text())
    case = next(case for case in fixture["cases"] if case["id"] == "tool_failure")
    result = await evaluator.evaluate_case(case)
    assert result["passed"]
    assert result["observations"][0]["executed"] is True
    assert result["observations"][0]["outcome"] == "search invocation failed"
