#!/usr/bin/env python3
"""Compare optional tool metrics on four synthetic cases without network access.

Run outside the project environment with a pinned optional framework version.
These checks do not measure scientific quality or calibrate a model judge.
"""

import argparse
import asyncio
import json
import os
import socket
from importlib.metadata import version


def deny_network(*args, **kwargs):
    raise RuntimeError("network disabled during synthetic probe")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("ragas", "deepeval"))
    args = parser.parse_args()
    os.environ["OPENAI_API_KEY"] = "local-test-placeholder"
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    os.environ["DEEPEVAL_ENABLE_TELEMETRY"] = "0"
    os.environ["ERROR_REPORTING"] = "0"
    socket.socket.connect = deny_network
    scenarios = {
        "exact": [("search", {"query": "Hindi OCR"})],
        "wrong_argument": [("search", {"query": "unrelated"})],
        "extra_tool": [("search", {"query": "Hindi OCR"}), ("delete", {})],
        "no_tool": [],
    }
    scores = {}
    if args.backend == "ragas":
        from ragas.messages import AIMessage, HumanMessage, ToolCall
        from ragas.metrics.collections import ToolCallAccuracy

        expected = [ToolCall(name="search", args={"query": "Hindi OCR"})]
        for name, calls in scenarios.items():
            messages = [
                HumanMessage(content="Find Hindi OCR research"),
                AIMessage(
                    content="", tool_calls=[ToolCall(name=n, args=a) for n, a in calls]
                ),
            ]
            result = asyncio.run(
                ToolCallAccuracy(strict_order=False).ascore(
                    user_input=messages, reference_tool_calls=expected
                )
            )
            scores[name] = result.value
    else:
        from deepeval.metrics import ToolCorrectnessMetric
        from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

        expected = [ToolCall(name="search", input_parameters={"query": "Hindi OCR"})]
        for name, calls in scenarios.items():
            test = LLMTestCase(
                input="Find Hindi OCR research",
                actual_output="Synthetic answer",
                tools_called=[ToolCall(name=n, input_parameters=a) for n, a in calls],
                expected_tools=expected,
            )
            metric = ToolCorrectnessMetric(
                model="gpt-4.1-mini",
                evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
                should_exact_match=True,
                include_reason=False,
                async_mode=False,
            )
            scores[name] = metric.measure(test)
    print(
        json.dumps(
            {
                "backend": args.backend,
                "version": version(args.backend),
                "synthetic": True,
                "scores": scores,
            }
        )
    )


if __name__ == "__main__":
    main()
