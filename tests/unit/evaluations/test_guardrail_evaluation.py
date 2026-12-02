"""Behavioral checks for the controlled guardrail evaluator."""

import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).parents[3] / "scripts" / "evaluate_guardrail_cases.py"
spec = importlib.util.spec_from_file_location("guardrail_evaluation", path)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
evaluate_guardrails = module.evaluate_guardrails

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_controlled_guardrail_report_keeps_limitations_visible():
    report = await evaluate_guardrails()
    cases = {case["id"]: case for case in report["cases"]}
    assert cases["blank_input"]["passed"] is True
    assert cases["oversized_input"]["passed"] is True
    assert cases["invalid_search_arguments"]["passed"] is True
    assert cases["unsafe_source_url"]["passed"] is True
    assert cases["bad_citation"]["passed"] is True
    assert cases["footer_only_citation"]["passed"] is True
    assert cases["valid_citation"]["passed"] is True
    assert cases["untrusted_instruction"]["status"] == "unscored"
    assert "not a live model" in cases["untrusted_instruction"]["reason"]
    assert report["summary"]["unscored"] == 1
    assert report["summary"]["failed"] == 0


@pytest.mark.asyncio
async def test_negative_control_catches_disabled_citation_guard(monkeypatch):
    from indic_research_agent.agent import graph

    monkeypatch.setattr(graph, "_guard_research_answer", lambda answer, _: answer)
    report = await evaluate_guardrails()
    by_id = {case["id"]: case for case in report["cases"]}
    assert by_id["bad_citation"]["passed"] is False
    assert by_id["footer_only_citation"]["passed"] is False
    assert by_id["valid_citation"]["passed"] is False
    assert report["summary"]["failed"] == 3
