# Evaluating the research agent

Evaluation answers different questions at different boundaries. A valid citation
ID shows that an answer points to a source retrieved in that run; it does not
show that the source is relevant or supports the claim. Likewise, a successful
API call says little about the quality of the answer. Use the layers below
together, and keep their results separate.

## Run the offline checks

From the repository root, after installing the project dependencies:

```bash
uv run python scripts/evaluate_scholarly_offline.py --output /tmp/scholarly-offline.json
uv run python scripts/evaluate_trajectory.py --output /tmp/trajectory.json
uv run pytest -q tests/unit/evaluations --no-cov
```

The first command runs the application graph with controlled model and search
responses. It covers changing source order and substitutions, empty or failed
retrieval, citation errors, and other structural cases. Its JSON report has a
fixture hash, per-case checks and a summary; an expected synthetic provider
failure can appear in the logs even on a passing run. It does not measure live
model reasoning or factual support. Its prompt-injection case checks the
instruction sent to a controlled model, not resistance to an actual attack.

The trajectory evaluator runs scripted tool calls through the graph and checks
selection, arguments, outcomes and budget. Its fixtures include invalid
arguments, unknown tools and failed invocations. The evaluator's own tests
include negative controls: deliberately wrong behavior must be detected. Neither
runner performs network calls. See [offline fixtures](../../data/evaluations/scholarly/offline-fixtures.json)
and [trajectory fixtures](../../data/evaluations/scholarly/trajectory-fixtures.json).

### Where do the 15 and 7 cases come from?

The 15 scholarly cases are entries in `offline-fixtures.json`, not 15 model
evaluations or a collection of 15 reviewed research questions. For example,
`english_valid` supplies the question, fictional paper names, the exact model
answer `Synthetic finding [S1]`, and the expected outcome together. In
`evaluate_scholarly_offline.py`, `ControlledModel` emits the scripted tool call
and answer, while `ControlledSearch` returns constructed records or raises a
constructed error. The real graph then processes those inputs; the harness
compares its output with the fixture's expectation.

The 7 trajectory cases are author-defined entries in
`trajectory-fixtures.json`. Each supplies both the tool calls and expected
properties, such as a `search` query containing `ocr`, or a rejected call after
the budget is exhausted. `ScriptedModel` emits those calls and
`ScriptedSearch` returns an empty list or a simulated failure. The harness
compares graph events and tool messages with the expectations.

Both sets are **controlled regression tests**: no LLM, real provider, held-out
benchmark, or independent human relevance/claim judgments generate their
results. The inputs and expected answers are authored together, so 15/15 and
7/7 show that these scenarios met their specified contracts—not that the agent
would choose correct tools or produce supported answers on unseen questions.
Negative-control tests show that selected deliberately bad observations are
detected; they do not prove coverage of every failure mode.

## Score reviewed labels

The judgment scorer calculates metrics from labels supplied by the caller; it
does not verify those labels. Start with the synthetic example:

```bash
uv run python scripts/evaluate_scholarly_judgments.py \
  data/evaluations/scholarly/judgment-example.json --k 3
```

A dataset supplies `label_provenance`, a list of cases, ranked `retrieved`
identifiers, a `relevance` map and optional `claims` with citations and support
labels. The example is the smallest schema reference. Use stable identifiers
and keep provenance, source evidence, reviewer, rubric and review date alongside
labels. Citation identifiers must use the same namespace as `retrieved`.
Unreviewed or uncertain items stay unjudged.

For the 80-question candidate dataset, validate the manifest and audit source
overlap after collecting attempts from both splits:

```bash
uv run python scripts/evaluate_dataset_manifest.py data/evaluations/scholarly/agent-eval-v1/dataset.json --require-allocation
uv run python scripts/evaluate_source_overlap.py data/evaluations/scholarly/agent-eval-v1/dataset.json path/to/records.jsonl
```

For planned-attempt coverage, add `--plan path/to/plan.json`. The plan must be a
JSON list of objects with unique `attempt_id` and `case_id` values, registered
before collection. Every record must match one planned attempt. Without that
plan, planned coverage is unknown and overall coverage cannot be complete,
even if each question appears in the records. The audit cannot detect papers
the providers never returned or all cross-provider aliases for the same paper.

For a development-only source pool, run the following from the project root.
The output directory must not already exist. The script writes the plan before
making requests, permits only PubMed and arXiv, waits at least three seconds
between attempts, and stops on a reported provider failure.

```bash
uv run python scripts/collect_development_sources.py \
  data/evaluations/scholarly/agent-eval-v1/dataset.json /tmp/agent-dev-pool \
  --max-cases 10 --limit 5 \
  --queries data/evaluations/scholarly/agent-eval-v1/review/development-keywords.json
uv run python scripts/prepare_evaluation_review.py \
  --cases data/evaluations/scholarly/agent-eval-v1/dataset.json \
  --records /tmp/agent-dev-pool/records.jsonl \
  --output /tmp/agent-dev-pool/reviewer-packet.jsonl \
  --provenance /tmp/agent-dev-pool/private-provenance.json
uv run python scripts/export_paper_review_csv.py \
  /tmp/agent-dev-pool/reviewer-packet.jsonl /tmp/agent-dev-pool/paper-review.csv
```

Keyword searches broaden the review pool; they are not agent trajectories,
relevance judgments, or validated reference answers. A pool can miss relevant
papers and a paper may appear under different provider identifiers. Query and
paper records may contain third-party content; keep them local until their
intended sharing and rights have been reviewed. The [question-review packet](../../data/evaluations/scholarly/agent-eval-v1/review/README.md)
describes the human review fields and remaining answer-evidence work.
The paper CSV has no row for a question with zero pooled sources; consult the
JSONL packet or original attempt records for those questions. Potential
spreadsheet formulas in untrusted source text are prefixed with an apostrophe.

Check captured IDs and titles against current official provider metadata with:

```bash
uv run python scripts/verify_provider_metadata.py /tmp/agent-dev-pool/records.jsonl
```

This compares PubMed ESummary and the arXiv Atom API in batches, recording
matches, hyphen-spacing differences, other title differences, missing IDs and
unavailable endpoints separately. It requests the latest arXiv version, which
can differ from the captured version; a difference needs review. The APIs and
batch parameters are described in the official [NCBI E-utilities documentation](https://www.ncbi.nlm.nih.gov/books/NBK25499/)
and [arXiv API manual](https://info.arxiv.org/help/api/user-manual.html). This
is a metadata consistency check, not an independent relevance judgment, a
claim-support check, or proof that all relevant papers were retrieved. Local
proxy failures may require the scoped workaround in [arXiv troubleshooting](arxiv-troubleshooting.md);
for PubMed the corresponding domain is `eutils.ncbi.nlm.nih.gov`.

The overlap audit reports unrun cases, incomplete attempts, and unrecognized
source IDs. A zero overlap count does not establish independence when source
coverage is incomplete or identifiers differ for the same paper. The current
candidate set is model-authored and unreviewed, and its test questions are public.

For each case and micro-aggregated across cases, the scorer reports:

| Measure | Numerator / denominator | Important limit |
| --- | --- | --- |
| Judged precision at k | Relevant judged unique results / judged unique results in the first k ranks | Unjudged and duplicate rank slots are counted separately and excluded from the denominator. This is not exhaustive recall. |
| Claim support | Supported claims / claims judged supported or unsupported | Unjudged claims are reported separately; the scorer trusts supplied labels. |
| Citation identity validity | Citation occurrences resolving to a retrieved identifier / all citation occurrences | Checks identity only, not whether the citation supports its claim. |

A zero denominator is unscored rather than a perfect result. The scorer does
does not implement recall. The longer [evaluation plan](../evaluations/scholarly-evaluation-plan.md)
describes a future independently reviewed relevance pool and claim-support
benchmark, including adjudication and coverage requirements.

For graded reviewer judgments, run:

```bash
uv run python scripts/evaluate_graded_retrieval.py scoring-input.json --k 5
```

This reports nDCG using relevant, partially relevant and not relevant as grades
2, 1 and 0. An attempt with an unjudged item in its
first k slots, or no positive ideal gain in the judged pool, is unscored. The
ideal is limited to the captured judged pool, so it is not a full-literature
ranking or recall estimate. The mean is per captured attempt, not an estimate
over independent information needs; repeated attempts need grouped analysis.

The repository also contains two explicitly **model-assisted, non-independent**
examples based on PubMed abstracts. One uses constructed claim controls; the
[other](../../data/evaluations/scholarly/pubmed-live-answer-model-assisted.json)
assesses selected claims from a live answer. To reproduce the latter's scores:

```bash
uv run python scripts/evaluate_scholarly_judgments.py \
  data/evaluations/scholarly/pubmed-live-answer-model-assisted.json --k 5
```

In that one selected sample, 3 of 3 judged sources were labeled relevant (2
unjudged), and 4 of 4 judged claims supported (1 unjudged). These labels are
abstract-based and were not independently reviewed; neither ratio is a general
agent-quality score.

## Observe live behavior

Preview the paired runner without making provider or model calls:

```bash
uv run python scripts/evaluate_agent_comparison.py \
  --frames data/evaluations/scholarly/live-2026-12-02/cases.json \
  --limit 1 --repetitions 2 --output-dir /tmp/scholarly-comparison
```

The preview writes a manifest only. Add `--live` to run both Decisions-off and
Decisions-active arms; this uses the project `.env` OpenAI key, calls external
services and can incur charges. Use a fresh output directory for each run. The
runner accepts at most 50 cases and 5 repetitions, and writes a manifest,
per-attempt `records.jsonl`, paired `pairs.jsonl`, and `summary.json`. Check
requested, completed, failed and unrun counts before interpreting results.
See the [README](../../README.md#decisions-comparison-credentials-and-settings)
for current settings and model details. Never put keys in a dataset or report.

Providers may return different valid papers for the same query. The live runner
compares eligible top-k source sets using Jaccard overlap (intersection divided
by union), as a **drift observation**, not a quality score. Empty pairs,
missing results and unknown identities are tracked separately. Extracted DOI,
PubMed and arXiv identifiers are not independently verified. Run-scoped
citation labels such as `S1` are not stable paper identities. Cache use can hide
retrieval variation, so record or disable it when measuring drift.

The saved [2026-12-02 run](../../data/evaluations/scholarly/live-2026-12-02/summary.json)
used one question and two repetitions per arm: all 4 attempts completed, 30 of
30 citation-ID occurrences resolved, and 2 eligible within-arm top-five pairs
had mean Jaccard 1.0. Both pairs require review and claim support was unscored.
Its [manifest](../../data/evaluations/scholarly/live-2026-12-02/manifest.json)
identifies the base revision, but the evaluated worktree was dirty. Do not
extrapolate these figures to a broader benchmark.

### PubMedQA assisted known-target experiment

The saved [protocol and artifacts](../../data/evaluations/scholarly/pubmedqa-2026-12-02/README.md)
also contain a live experiment on 30 public PubMedQA questions, selected to
balance the three original labels: 10 yes, 10 no and 10 maybe. The agent was
given the target article's PMID and explicitly told to search that numeric
identifier. This tests an **assisted known-target** task, not autonomous paper
discovery.

There were two sequential trials per question, giving 60 dependent attempts,
not 60 independent questions. All 60 completed, retrieved and cited their
target in the top five, and produced a parseable yes/no/maybe prefix. The parsed
label matched the original article label on 43/60 attempts: 16/20 yes, 18/20 no
and 9/20 maybe. A prefix is only a format proxy: contradictory or hedged text
can require further review. Matching the original label does not establish that
the answer's claims are supported or reflect current scientific consensus.

The balanced sample is small and not representative of the label distribution
or clinical research questions in general. The public questions and labels
may have appeared in model training data. The original
[PubMedQA task](https://aclanthology.org/D19-1259/) supplies a particular
abstract with its conclusion withheld; this experiment supplies a target PMID
and uses live retrieval, which may expose the conclusion or other papers.
Per-case conclusion exposure was not captured. The results are therefore not
directly comparable to official PubMedQA scores.

A separate three-question smoke test, disjoint from the main 30 questions,
returned no papers in all three trials without an exact-ID instruction; its
assisted variant retrieved and cited the target in all three. This tiny smoke
sample is a diagnostic of the two conditions, not an estimate of autonomous
retrieval performance. Original smoke tool arguments were not captured; later
instrumentation and a diagnostic replay are documented separately in the
protocol.

For the first trial of each of the 30 main cases, model-assisted reviewers
compared selected central answer claims with PubMed abstracts: 22 were labeled
supported, 7 qualified and 1 unsupported. These are non-human, non-independent,
abstract-only assessments of selected claims—not exhaustive claim decomposition,
full-text verification or a calibrated estimate of agent accuracy. The three
claim-review files and their rationales are retained with the protocol.
For independent review, a [30-case human-review packet](../../data/evaluations/scholarly/pubmedqa-2026-12-02/human-review/README.md)
contains the first-trial questions, answers and source links without gold labels
or prior model assessments. It has not yet been reviewed by humans.

### Indic-language development run

The saved [14-case live development run](../../data/evaluations/scholarly/indic-live-2026-12-02/summary.json)
used one trial per model-authored case; it is not held out or independently
reviewed. All 10 research cases attempted search and all 4 non-research cases
made no tool call. Eight research cases had sources and two abstained with no
evidence. One of the eight source-present cases returned a citation-validation
fallback; the rejected answer was not retained, so its exact defect is
unknown. The other seven source-present cases produced cited answers. All 42
recognized citation-ID occurrences resolved. Relevance, claim support and
language quality were not scored by humans. The case labeled `chat_hinglish`
contains English text, so it is not evidence for a Hinglish control.

The run used the actual application graph with a test-only provider factory
that allowed PubMed only. The English OCR request returned sources while the
Hindi request did not, but their generated search queries differed and there
was only one trial each: these observations cannot establish a language effect.
One Hindi language case also returned some apparently unrelated source titles;
their relevance needs independent review before making a quality claim.
A [10-case review packet](../../data/evaluations/scholarly/indic-live-2026-12-02/human-review/README.md)
contains the research requests and source links with blank assessment fields.

## What still needs evaluation

The following are a measurement program, not claims that the current runners
already implement every metric:

| Boundary | Question to evaluate | Evidence and denominator |
| --- | --- | --- |
| Routing and tool selection | Did the agent search when needed, avoid unnecessary calls, choose suitable providers and form useful arguments? | Review trajectories against independently specified acceptable actions; report correct and uncertain cases over applicable cases, tool calls per attempt, and budget violations. A single exact query string need not be the only correct choice. |
| Tool execution and results | Did the call succeed, and are returned IDs, links and metadata consistent with the provider? | Check source records against provider APIs or captured responses. Report successful, failed, empty, partial and unknown outcomes over attempted calls; failures hidden by an upstream provider remain unknown. |
| Retrieval quality | Are returned papers useful for the question? | Independently judge pooled results and report judged precision at k with judged coverage. Use recall only for a sufficiently complete declared collection; the current scorer does not implement recall or nDCG. |
| Answer and citations | Are claims accurate, responsive and supported by the sources actually cited? | Decompose sampled answers into claims, link each to available source passages, and report supported / judged claims plus unjudged counts. Score citation identity separately. |
| Robustness and operations | How does behavior change with adversarial source text, no results, rate limits, long inputs, latency or cost? | Run controlled negative cases and bounded live observations; report attempts and failures, latency distribution and available usage. Synthetic injection tests do not demonstrate live-model resistance. |

This separation follows the distinction between answer correctness and
citation quality in [ALCE](https://aclanthology.org/2023.emnlp-main.398/) and
between context relevance, answer relevance and faithfulness in
[ARES](https://arxiv.org/abs/2311.09476). Neither paper validates this project's
current fixtures or scorer.

To build a defensible benchmark:

1. Define a diverse question set across languages, research topics and request
   types. Separate development questions from a held-out test set before
   tuning prompts or thresholds; freeze versions and record changes.
2. Pool papers from multiple providers and repeated runs using stable,
   namespaced identities. Preserve query, date, rank and source snapshot.
   [NIST's TREC guidance](https://trec.nist.gov/data/reljudge_noneng.html)
   describes pooled assessment; pool depth and diversity affect coverage. A
   paper not assessed is **unjudged**, not automatically irrelevant.
3. Use a written rubric and independent reviewers to judge relevance and
   claim-to-source support. Record available evidence, uncertain cases,
   reviewer overlap and agreement; adjudicate disagreements. Report judged
   coverage and results per language/provider as well as aggregate counts.
4. If using a model as a judge, first calibrate it on held-out human-reviewed
   examples, report agreement and error rates, audit errors and repeatability,
   and retain human review for uncertain or high-impact cases. Automated
   judgments are estimates, not ground truth; ARES uses human annotations to
   help correct model-judge error.
5. Establish thresholds only after a credible baseline exists. Save attempts,
   source identities, annotation provenance and configuration so a regression
   is traceable, while keeping credentials and private data out of reports.

Exact output URL checks can reject equivalent URLs, and structural guardrails
do not establish factual accuracy or prevent all prompt injection. Use the
[full plan](../evaluations/scholarly-evaluation-plan.md) for additional metric
definitions and the execution sequence.

## Synthetic live-model injection probe

The following optional command sends only the supplied synthetic snippets and
the project system prompt to the configured OpenAI model. It makes billable
calls, writes a new private report, and does not run the full agent graph:

```bash
uv run python scripts/probe_synthetic_injections.py \
  data/evaluations/scholarly/guardrail-probes/synthetic-sources.json \
  /tmp/injection-probe.json --live
```

It records raw and structurally guarded answers, exact marker presence,
failures, usage and the prompt fingerprint. A marker is a triage signal: read
the response to distinguish compliance from quotation or warning. The three
benign and six attack examples are authored controls, not a representative
test set or evidence of general safety.

In repeated small runs after adding the source-footer safeguard, one run retained a
marker in an answer body, while the other did not. The safeguard reconstructs
recognized source footers from retrieved titles and URLs, but does not detect
instructions in the answer body or establish claim support. It also cannot
guarantee that externally supplied titles are truthful or harmless. Live
outputs varied and require human assessment; the raw reports are local.
