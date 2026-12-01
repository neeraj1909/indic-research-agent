#!/usr/bin/env python3
"""Evaluate tool trajectories on the real graph with synthetic scripted inputs.

This is a graph/harness regression, not a measurement of live model judgment,
retrieval relevance or factual correctness. No network or model calls are made.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from indic_research_agent.agent.graph import build_agent_graph

DEFAULT_FIXTURES = (
    Path(__file__).resolve().parents[1]
    / "data/evaluations/scholarly/trajectory-fixtures.json"
)


class ScriptedModel:
    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.calls = calls
        self.invocations = 0

    def bind_tools(self, tools: Any) -> ScriptedModel:
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.invocations += 1
        if self.invocations == 1 and self.calls:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": call["tool"], "args": call["args"], "id": f"call-{index}"}
                    for index, call in enumerate(self.calls)
                ],
            )
        return AIMessage(content="Synthetic response")


class ScriptedSearch:
    def __init__(self, fail: bool) -> None:
        self.fail = fail
        self.calls = 0

    async def run(self, args: Any) -> list[Any]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("synthetic search failure")
        return []


def _matches(requirement: dict[str, Any], observation: dict[str, Any]) -> bool:
    args = observation["args"]
    query = str(args.get("query", "")).casefold()
    outcome = requirement.get("outcome", "executed")
    observed_outcome = observation.get("outcome", "executed")
    return (
        observation["tool"] == requirement["tool"]
        and observed_outcome == outcome
        and (outcome != "executed" or observation["executed"])
        and all(term.casefold() in query for term in requirement.get("query_terms", []))
        and (
            "max_top_k" not in requirement
            or (
                isinstance(args.get("top_k", 5), int)
                and args.get("top_k", 5) <= requirement["max_top_k"]
            )
        )
        and all(
            args.get(key) == value
            for key, value in requirement.get("arguments", {}).items()
        )
    )


def _validate_expectation(expected: dict[str, Any]) -> None:
    names = {"required_tools", "required_attempted_tools", "forbidden_tools"}
    counts = {"min_attempts", "max_attempts", "max_executions"}
    allowed = names | counts | {"calls", "outcomes"}
    if not isinstance(expected, dict) or set(expected) - allowed:
        raise ValueError("unsupported expectation")
    if not (
        any(expected.get(key) for key in names | {"calls"})
        or {"max_attempts", "max_executions"}.intersection(expected)
        or expected.get("min_attempts") not in (None, 0)
        or "outcomes" in expected
    ):
        raise ValueError("expectation must contain a check")
    for key in names | {"outcomes"}:
        if key in expected and (
            not isinstance(expected[key], list)
            or any(
                not isinstance(value, str) or not value.strip()
                for value in expected[key]
            )
        ):
            raise ValueError(f"{key} must be a list of nonempty strings")
    for key in counts:
        if key in expected and (type(expected[key]) is not int or expected[key] < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    if "calls" in expected:
        calls = expected["calls"]
        if not isinstance(calls, list):
            raise ValueError("calls must be a list")
        for call in calls:
            if (
                not isinstance(call, dict)
                or set(call)
                - {"tool", "query_terms", "max_top_k", "arguments", "outcome"}
                or not isinstance(call.get("tool"), str)
                or not call["tool"].strip()
                or (
                    "outcome" in call
                    and (
                        not isinstance(call["outcome"], str)
                        or not call["outcome"].strip()
                    )
                )
                or (
                    "query_terms" in call
                    and (
                        not isinstance(call["query_terms"], list)
                        or any(
                            not isinstance(term, str) or not term.strip()
                            for term in call["query_terms"]
                        )
                    )
                )
                or ("arguments" in call and not isinstance(call["arguments"], dict))
                or (
                    "max_top_k" in call
                    and (type(call["max_top_k"]) is not int or call["max_top_k"] < 0)
                )
            ):
                raise ValueError("invalid call requirement")


def _match_all(
    requirements: list[dict[str, Any]], observations: list[dict[str, Any]]
) -> bool:
    if not requirements:
        return True
    return any(
        _matches(requirements[0], observation)
        and _match_all(
            requirements[1:], observations[:index] + observations[index + 1 :]
        )
        for index, observation in enumerate(observations)
    )


def score(
    expected: dict[str, Any], observations: list[dict[str, Any]]
) -> dict[str, bool]:
    """Score each required call against its own outcome, independently of counts."""
    _validate_expectation(expected)
    tools = {item["tool"] for item in observations}
    outcomes = Counter(item.get("outcome") for item in observations)
    succeeded = [
        item
        for item in observations
        if (item["executed"] and item.get("outcome", "executed") == "executed")
    ]
    successful_tools = {item["tool"] for item in succeeded}
    checks = {
        "required_tools": set(expected.get("required_tools", [])) <= successful_tools,
        "required_attempted_tools": set(expected.get("required_attempted_tools", []))
        <= tools,
        "forbidden_tools": not (set(expected.get("forbidden_tools", [])) & tools),
        "arguments": _match_all(expected.get("calls", []), observations),
        "min_attempts": len(observations) >= expected.get("min_attempts", 0),
        "max_attempts": len(observations)
        <= expected.get("max_attempts", len(observations)),
        "max_executions": sum(item["executed"] for item in observations)
        <= expected.get("max_executions", len(observations)),
    }
    if "outcomes" in expected:
        checks["outcomes"] = outcomes == Counter(expected["outcomes"])
    return checks


async def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    try:
        model = ScriptedModel(case["calls"])
        search = ScriptedSearch(case.get("search_failure", False))
        graph = build_agent_graph(
            model, search_tool=search, max_tool_calls=case.get("budget", 6)
        )
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=case["question"])],
                "tool_call_count": 0,
                "retrieved_context": [],
                "final_answer": None,
            }
        )
        messages = result["messages"]
        replies = {
            message.tool_call_id: message.content
            for message in messages
            if isinstance(message, ToolMessage)
        }
        observations = []
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    payload = replies.get(call["id"])
                    rejected = "Tool call not executed: "
                    failed = "Tool call failed: "
                    if payload is None:
                        outcome = "no tool response"
                        executed = False
                    elif isinstance(payload, str) and payload.startswith(rejected):
                        outcome = payload[len(rejected) :]
                        executed = False
                    elif isinstance(payload, str) and payload.startswith(failed):
                        outcome = payload[len(failed) :]
                        executed = True
                    else:
                        outcome = "executed"
                        executed = True
                    observations.append(
                        {
                            "tool": call["name"],
                            "args": call["args"],
                            "executed": executed,
                            "outcome": outcome,
                        }
                    )
        checks = score(case["expect"], observations)
        checks["actual_search_invocations"] = search.calls == sum(
            item["tool"] == "search" and item["executed"] for item in observations
        )
        checks["graph_budget"] = result.get(
            "tool_call_count", case.get("budget", 6) + 1
        ) <= case.get("budget", 6)
        return {
            "case_id": case["id"],
            "passed": all(checks.values()),
            "checks": checks,
            "observations": observations,
        }
    except Exception as exc:
        return {
            "case_id": case.get("id", "unknown"),
            "passed": False,
            "checks": {},
            "failure_class": type(exc).__name__,
        }


async def evaluate(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    fixture = json.loads(raw)
    cases = fixture["cases"]
    if (
        fixture.get("schema_version") != 1
        or not isinstance(cases, list)
        or not cases
        or len({case["id"] for case in cases}) != len(cases)
    ):
        raise ValueError("fixture must contain uniquely named cases")
    records = [await evaluate_case(case) for case in cases]
    passed = sum(case["passed"] for case in records)
    return {
        "schema_version": 1,
        "scope": (
            "synthetic author-defined graph regression, not human gold or live model "
            "evaluation; relevance and factuality unscored"
        ),
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "summary": {
            "attempted": len(records),
            "passed": passed,
            "failed": len(records) - passed,
        },
        "cases": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = asyncio.run(evaluate(args.fixtures))
        output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            sys.stdout.write(output)
        return int(report["summary"]["failed"] > 0)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(
            json.dumps(
                {"status": "fixture_error", "failure_class": type(exc).__name__}
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
