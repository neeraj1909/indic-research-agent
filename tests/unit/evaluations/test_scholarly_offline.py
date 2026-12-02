from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from indic_research_agent.agent import graph as graph_module

_SCRIPT = Path(__file__).parents[3] / "scripts" / "evaluate_scholarly_offline.py"
_SPEC = importlib.util.spec_from_file_location("evaluate_scholarly_offline", _SCRIPT)
assert _SPEC and _SPEC.loader
evaluator = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = evaluator
_SPEC.loader.exec_module(evaluator)

pytestmark = pytest.mark.unit


def _cases():
    return {
        case["id"]: case
        for case in json.loads(evaluator.DEFAULT_FIXTURES.read_text())["cases"]
    }


@pytest.mark.asyncio
async def test_offline_suite_runs_real_graph_and_marks_semantics_unscored():
    report = await evaluator.evaluate(evaluator.DEFAULT_FIXTURES)
    assert report["summary"] == {
        "attempted": 15,
        "passed": 15,
        "failed": 0,
        "claim_support_unscored": 15,
    }
    assert all(case["claim_support"] == "unscored" for case in report["cases"])
    by_id = {case["case_id"]: case for case in report["cases"]}
    assert by_id["english_valid"]["retrieved"] != by_id["hindi_reordered"]["retrieved"]
    assert by_id["mixed_substitution"]["passed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_id", ["unknown_citation", "empty_retrieval", "grouped_citations_unknown"]
)
async def test_negative_controls_detect_broken_output_guard(monkeypatch, case_id):
    monkeypatch.setattr(
        graph_module, "_guard_research_answer", lambda answer, context: answer
    )
    record = await evaluator.evaluate_case(_cases()[case_id])
    assert not record["passed"]
    assert not record["checks"]["expected_outcome"]


@pytest.mark.asyncio
async def test_negative_control_detects_missing_verified_source_footer(monkeypatch):
    monkeypatch.setattr(
        graph_module, "_guard_research_answer", lambda answer, context: answer
    )
    record = await evaluator.evaluate_case(_cases()["english_valid"])
    assert not record["checks"]["expected_outcome"]


@pytest.mark.asyncio
async def test_failed_graph_is_a_failed_case(monkeypatch):
    async def fail(*args, **kwargs):
        raise RuntimeError("synthetic failure, do not record details")

    monkeypatch.setattr(evaluator.ControlledModel, "ainvoke", fail)
    record = await evaluator.evaluate_case(_cases()["english_valid"])
    assert record["status"] == "failed"
    assert record["failure_class"] == "RuntimeError"
    assert not record["passed"]
    assert "do not record" not in json.dumps(record)


@pytest.mark.asyncio
async def test_budget_negative_control_detects_excess_calls(monkeypatch):
    real_builder = evaluator.build_agent_graph

    def dishonest_builder(*args, **kwargs):
        real_graph = real_builder(*args, **kwargs)

        class OverBudgetGraph:
            async def ainvoke(self, input_value):
                result = await real_graph.ainvoke(input_value)
                result["tool_call_count"] = kwargs["max_tool_calls"] + 1
                return result

        return OverBudgetGraph()

    monkeypatch.setattr(evaluator, "build_agent_graph", dishonest_builder)
    record = await evaluator.evaluate_case(_cases()["tool_budget"])
    assert not record["checks"]["tool_budget"]
    assert not record["passed"]


def test_cli_fails_for_unsatisfied_expectation(tmp_path):
    case = copy.deepcopy(_cases()["english_valid"])
    case["expected_search_calls"] = 0
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps({"schema_version": 1, "cases": [case]}))
    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_scholarly_offline.py",
            "--fixtures",
            str(fixtures),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["summary"]["failed"] == 1
