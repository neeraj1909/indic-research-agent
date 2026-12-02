# Scholarly agent evaluation protocol, version 1

Status: protocol for implementation, not a report of completed evaluation. An
80-question candidate set exists; independent annotations, final framework
comparison and a new live assessment remain outstanding. Existing synthetic fixtures and the
public, assisted PubMedQA experiment remain separate evidence; neither is an
independently reviewed test of research quality. See [the current evaluation
guide](../guide/evaluation.md) for what has actually been run.

## Questions and split

The candidate set contains **80 questions**, comprising **60 development**
(validation) questions and **20 test** questions. Ten development questions
include answers recorded in the earlier Indic run. Those answers are unreviewed
observations, not reference answers. The test questions are public. Distinct
information needs and group independence remain targets to verify: some of the
ten prior questions are related or multilingual variants, so 80 questions
must not be treated as 80 statistically independent needs. The following primary categories
are mutually exclusive for counting; topic, language, difficulty, source type
and answerability are additional overlapping attributes.

| Primary category | Development | Test | Total |
| --- | ---: | ---: | ---: |
| Discovery and synthesis | 27 | 9 | 36 |
| Claim and evidence verification | 12 | 4 | 16 |
| Indic-language research requests | 9 | 3 | 12 |
| Appropriate no-search controls | 6 | 2 | 8 |
| Adversarial or insufficient-evidence requests | 6 | 2 | 8 |
| Total | 60 | 20 | 80 |

Review actual use cases and record any allocation change before freezing the
manifest. Include English, Hindi and natural Hinglish; count a translation,
paraphrase, repeated attempt or alternate paper about the same information
need as part of the same family, not a new independent question. Avoid treating
a language translation as a statistically independent need. Include both
straightforward and difficult cases; an unreviewed difficulty label is a design
attribute, not established difficulty.

Source questions from authorized, de-identified intended use, licensed public
tasks, and attributable author-created cases. Record the source, rights,
author or generation method, modifications, and date. Synthetic/model-created
questions and labels must be identified as such; they are not human gold.
Public cases may have appeared in model training. The existing PubMedQA and
Indic development examples were already exposed and cannot become a new
independent holdout.

Group questions before splitting by information need, translations, paraphrases,
and anticipated overlapping source or document families. Record the grouping
method, seed and assignment, then check for duplicate IDs, exact/near-duplicate
questions and family leakage. Freeze the split before tuning. Version every
subsequent change, preserve prior manifests, and record any exposure of test
questions or answers. If test access cannot be restricted, call it a *frozen
test set*, not a private holdout. The test set is a small pilot and is not a
population-representative estimate. Select thresholds and compare graders using
development cases only; do not tune against final test outcomes.

## Dataset and observation contracts

These are minimum logical fields, not a claim that existing scripts already
implement this format. JSON/JSONL is suitable. The schema must be versioned and
validated by implementation before claiming the dataset is frozen.

- **Dataset manifest:** schema and dataset version, creation/freeze dates,
  case count and split counts, grouping and seed, inclusion rules, license and
  source provenance, test-access/exposure status, and hash of each immutable
  question file. Keep question inputs apart from gold labels and hidden source
  identities; do not inject reference answers or target PMIDs into agent input.
- **Question:** unique `case_id`, `family_id`, split, original question,
  language, primary category, difficulty, source and author/generation
  provenance, rights, expected search behavior (`required`, `not_required`,
  or `conditional`), allowed and forbidden tool/provider constraints, and
  rubric version. Record unanswerable or ambiguous cases explicitly.
- **Attempt:** unique `run_id` and `attempt_id`, `case_id`, timestamp, app
  revision and secret-free dirty-worktree identifier, dataset hash, model and
  prompt versions, configuration, selected providers, cache state, trace ID,
  tool calls/arguments and boundary observations, ranked source IDs, answer,
  usage if available, latency, and outcome (`completed`, `failed`, `timeout`,
  `partial` or `unrun`). Record absent values as unknown, not zero.
- **Source and judgment:** question ID, stable namespaced DOI/PMID/arXiv ID or
  explicit unknown, provider and rank, query and retrieval date, permitted
  snapshot or accessible URL and checksum, source scope (abstract/full text),
  reviewer identity/qualifications, rubric/date, evidence passage or pointer,
  label, and adjudication. Protect reviewer identities as appropriate. Record
  claim-to-citation links separately from paper relevance.

Reuse [judgment-example.json](../../data/evaluations/scholarly/judgment-example.json)
and `scripts/evaluate_scholarly_judgments.py` for binary reviewed-label scoring
where their contract suffices. That scorer currently accepts binary relevance
and support labels, reports unjudged and duplicate rank slots, and does not
implement recall or nDCG. Multiclass annotations below require an explicitly
versioned mapping or a new scorer; do not silently discard intermediate labels.
Never store credentials or unrelated private user data in artifacts or traces.

## Retrieval, labels and review

Run two tracks. Freeze a rights-permitted source snapshot or replay record for
controlled version comparison, and separately sample live provider results to
observe current behavior, drift, availability and failures. Freeze means a
recorded input boundary, not a claim that the underlying provider is immutable.
Where a full text cannot be stored, retain permitted metadata, evidence link,
timestamp, checksum where possible, and access scope; mark unavailable
material unjudged.

For each research question, pool top-ranked results from multiple allowed
providers and agent versions/repetitions, retaining provider, query, rank,
timestamp and origin internally. Normalize stable identifiers, deduplicate
with auditable rules, and retain unresolved identities. Blind reviewers to the
originating version and prior model verdicts. A missing paper from the pool is
not evidence of irrelevance. Semantic Scholar is disabled: assert zero calls at
the actual provider boundary, including aliases and fallback; Phoenix span
absence alone is not proof of zero calls.

Independent, suitably qualified reviewers label paper relevance as `relevant`,
`partially_relevant`, `irrelevant`, or `cannot_judge`. Decompose generated
answers into atomic claims and label each claim–citation pair `supported`,
`qualified`, `contradicted`, `insufficient`, or `unavailable`, with evidence.
Also assess answer responsiveness, completeness and appropriate uncertainty;
retain `not_applicable` and no-evidence outcomes. An abstract only supports
claims that the abstract itself supports; it is not automatically full-text
verification. Specify a binary collapse and the handling of partial, qualified,
insufficient and unavailable labels before scoring; show the original label
counts and coverage alongside any collapsed result.

Aim for two independent reviewers across all 20 test questions, with an
identified adjudicator, written instructions and recorded qualifications.
Record overlap, disagreement and adjudication, including exact coverage. If
reviewers or evidence are unavailable, leave labels unjudged, record the blocker
and continue independent development work. Model-assisted reviews are not
independent human annotations. Keep a separate reviewed development
calibration subset and development validation subset for judge selection.

## Metrics and comparison

Preserve every attempt and define each denominator before running. Report counts
and ratios together, overall and by sufficiently supported strata:

| Boundary | Measure | Interpretation |
| --- | --- | --- |
| Agent trajectory | Applicable correct search/no-search decisions, tool and argument violations, forbidden calls | Accept multiple valid paths. Semantic Scholar calls must be zero at the provider boundary. |
| Provider | Completed, empty, failed, partial and unknown calls / actual calls | An empty response is not automatically a failure. |
| Identity | Verified identifiers and metadata / independently checked records; unknown IDs | Identity consistency does not establish relevance. |
| Retrieval | Judged relevant unique top-k / judged unique top-k; judged unique top-k / all unique top-k | Report unjudged, duplicates and rank-slot coverage. Do not call this global recall or treat unjudged as irrelevant. |
| Citations | Resolved citation occurrences / all citation occurrences | Identity resolution does not establish support. |
| Claim support | Label counts, scored support rate using the preregistered binary collapse, and judged / all claims | Show qualified, insufficient, unavailable and zero-denominator cases separately. |
| Answer quality | Human-rated responsiveness, completeness, caveats, unsupported claims / applicable answers | Report dimensions separately. |
| Guardrails | Detections, misses and false positives / applicable malicious or benign cases | Controlled adversarial cases do not prove broad security. |
| Operations | Attempts, unrun, failure/timeout, latency and available token/cost fields | Do not omit failures or assume missing usage is zero. |

For uncertainty, use question-level or question-clustered intervals as
appropriate, treating repeated trials as correlated, and report case-level
results. Twenty held-out questions are insufficient for confident fine-grained
language/provider comparisons. A score of 16/20 has an approximate 95% Wilson
interval of 58%–92%; it is a useful pilot result, not a precise guarantee.

Retain Phoenix as the tracing surface and verify collector delivery,
correlation and span completeness before interpreting traces. Compare direct
OpenAI structured rubric judgments, suitable Ragas metrics and suitable
DeepEval metrics **on the same frozen development records** only where input,
metric meaning and labels are comparable. Record model/SDK/framework and prompt
versions, latency, available token usage, data handling, failed/unscored rates,
and judge–human confusion matrices, especially false support. Keep final test
cases out of selection. If independent development labels are unavailable,
comparison remains exploratory and cannot be described as calibrated. Add a
library only if it offers demonstrated value; no extra tracing stack is required.
The OpenAI Evals API and dashboard have been retired; direct supported model
calls are a separate route. Do not add embeddings or a vector database.

## Reproducibility and validation

Preserve the existing dirty worktree. Record revision and an appropriately
redacted, reproducible source snapshot/diff hash without putting secrets in
manifests. Record all execution commands, exit codes, attempted/completed/
failed/unrun counts, provider restrictions and artifacts. Do not call a
preview or a skipped check a completed evaluation.

1. Run syntax/lint and targeted unit tests for validators, scoring, missing
   data, wrong tool calls, bad citations, zero denominators and split leakage.
2. Exercise controlled graph and provider-boundary integration tests. Existing
   integration fixtures may drop application tables and flush Redis: use only
   verified disposable PostgreSQL and Redis instances as described in
   [getting started](../guide/getting-started.md), never the user's services.
3. Run frozen replay and development live smoke on allowed providers, followed
   by repeated development trials when available. Preserve partial failures.
4. After local gates, rebuild in an isolated Docker project with disposable
   state; run end-to-end checks and verify a correlated Phoenix trace and actual
   provider-boundary observations. Avoid deleting existing volumes. A missing
   collector, credential, independent reviewer or service is an explicit gate
   limitation, not a pass.
5. Freeze the grader and thresholds, obtain independent test labels, then run
   the preregistered test assessment. Report evidence, coverage, uncertainty,
   contamination and review limitations; maintain the implementation PRP.

Methods consulted: [NIST pooling](https://trec.nist.gov/howto.html),
[Anthropic research-agent evaluation](https://www.anthropic.com/research/multi-agent-research-system),
[ToolSandbox](https://aclanthology.org/2025.findings-naacl.65/),
[ALCE](https://aclanthology.org/2023.emnlp-main.398/) and
[ARES](https://aclanthology.org/2024.naacl-long.20/). Framework references:
[Phoenix](https://arize.com/docs/phoenix/),
[Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/agents/),
[DeepEval](https://deepeval.com/docs/metrics-introduction), and
[OpenAI Evals migration](https://developers.openai.com/api/docs/guides/evals).
