# Preliminary evaluation-framework probes

These probes are development checks, not a held-out evaluation or a selection
of a best framework. The four reference cases and expected outcomes were
written alongside the test. They do not measure paper relevance, scientific
correctness, claim support, or general agent quality.

## Tool-call metrics

On 2026-12-03, Ragas 0.4.4 `ToolCallAccuracy(strict_order=False)` and DeepEval
4.3.7 `ToolCorrectnessMetric` with exact matching and input parameters each
produced the following scores on the same simple search example:

| Scenario | Ragas | DeepEval |
| --- | ---: | ---: |
| Expected tool and argument | 1 | 1 |
| Wrong query argument | 0 | 0 |
| Additional `delete` tool | 0 | 0 |
| No tool call | 0 | 0 |

DeepEval exact matching and Ragas flexible-order matching are not equivalent in
general. With one expected call, these four cases do not expose order-related
or duplicate-call differences. Ragas emitted length-mismatch and no-tool
warnings. The probe disables socket `connect` during scoring, uses a dummy
OpenAI credential and does not request a model or embedding judgment. Package
installation may access the package index. Optional framework packages were
run in isolated `uv` environments and were not added to project dependencies.

Reproduce from the project root (installing the optional packages if needed):

```bash
project_dir="$PWD"
(cd /tmp && uv run --no-project --python 3.12 --with 'ragas==0.4.4' python "$project_dir/scripts/probe_tool_metrics.py" ragas)
(cd /tmp && DEEPEVAL_HOME=/tmp/indic-deepeval-home uv run --no-project --python 3.12 --with 'deepeval==4.3.7' python "$project_dir/scripts/probe_tool_metrics.py" deepeval)
```

Each package has transitive dependencies; isolation does not establish a
permanent compatibility commitment. See the [Ragas tool metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/agents/)
and [DeepEval tool correctness](https://deepeval.com/docs/metrics-tool-correctness)
for their definitions and current versions.

## Direct OpenAI claim judge

A separate live synthetic probe used the project's direct OpenAI configuration
and received HTTP 200 from `gpt-4.1-mini`. Four tiny author-written examples
returned `supported`, `contradicted`, `insufficient`, and `contradicted` for
an absolute claim about an outcome that applied only to some participants.
This is a connectivity and output-format check, not an estimate of medical or
scientific claim-support accuracy. Exact evidence-quote matching only proves
that a string occurs in supplied text, not that it entails a claim. The output
is model-generated and uncalibrated against independent human reviewers.

Human-reviewed development judgments are still required before comparing
claim-support graders or selecting one. The final test questions must not be
used for that selection.
