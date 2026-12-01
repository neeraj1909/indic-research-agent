# Scholarly research evaluation plan

## Purpose and current evidence

Measure whether the research agent retrieves useful evidence and gives traceable,
supported answers, while allowing different valid papers to appear on repeated
searches. Evaluate reliability, retrieval relevance, citation integrity, and
claim support separately; no single structural check proves answer quality.

The existing offline Decisions evaluation is a controlled routing diagnostic.
The paired FRAMES evaluator uses a small English Wikipedia-based dataset, not a
representative Indic scholarly benchmark. Schema v1's `citations_present` meant
retrieved source records existed; in schema v2 it means recognized bracketed
source IDs appeared in the answer, and `source_records_present` separately
records retrieval. Interpret saved v1 results using their original meaning.
Neither Decisions replay nor the FRAMES comparison establishes scholarly answer
quality.

## Observed run on 2026-12-02

An isolated live PubMed question was run twice with Decisions off and twice
with Decisions active. All four attempts completed, all 30 cited ID
occurrences resolved, and the two eligible within-arm top-five source-set pairs
had Jaccard overlap 1.0. Both pairs still require review; claim support was not
scored in this paired run. The [manifest](../../data/evaluations/scholarly/live-2026-12-02/manifest.json),
[records](../../data/evaluations/scholarly/live-2026-12-02/records.jsonl), and
[summary](../../data/evaluations/scholarly/live-2026-12-02/summary.json) retain
the observations. This is one question, not a representative benchmark; the
manifest's Git revision identifies the base commit and the worktree was dirty.

The offline implementation currently has 15 synthetic structural cases and
uses the application graph with controlled search and model responses. These
cases are regression checks, not reviewed relevance or claim-support labels.
The dated live observation above is a small operational sample. A representative
reviewed corpus, human judgments, and quality thresholds remain outstanding.

After a search, the output boundary checks recognized citation IDs and requires
URLs in the answer to match retrieved source URLs exactly. This conservative
rule can reject equivalent URLs or useful background links; it does not verify
claim entailment, bibliographic accuracy, or every malformed citation. Retrieved
text is treated as untrusted, but this is not a guarantee against prompt
injection. Provider failures are distinguished from empty results only when the
underlying provider reports the failure.

Run the network-free regression suite and write a JSON report:

```bash
uv run python scripts/evaluate_scholarly_offline.py --output /tmp/scholarly-offline.json
```

The report includes fixture hash, case outcomes, and counts; failed cases exit
1 and invalid fixtures exit 2. A zero exit establishes the expectations for
the synthetic inputs only. The `untrusted_source` case checks that the
instruction appears in the prompt with a controlled model response; it does
not test a real model's resistance to prompt injection.

Run the controlled tool-trajectory cases and their negative controls:

```bash
uv run python scripts/evaluate_trajectory.py --output /tmp/trajectory-evaluation.json
uv run pytest -q tests/unit/evaluations/test_trajectory.py --no-cov
```

These exercise the graph with scripted model and tool responses. They check
tool selection, arguments and limits; they do not establish that a live model
chooses the right tool or that the returned papers are relevant.

The reviewed-label scorer accepts a collection of per-query result lists and
explicit relevance, citation identity and claim-support judgments. Its bundled
example is synthetic, not a measured scholarly benchmark:

```bash
uv run python scripts/evaluate_scholarly_judgments.py data/evaluations/scholarly/judgment-example.json --k 3
```

The scorer reports micro-aggregated counts and ratios with unjudged counts.
It excludes unjudged results and duplicate ranked identities from the judged
precision denominator, and separately reports unjudged claims. Actual quality
results require independently reviewed labels with documented provenance.
An additional `data/evaluations/scholarly/pubmed-model-assisted-example.json`
contains a dated live PubMed result list and model-assisted, abstract-only
labels. Its constructed claim controls are not agent answers, and its scores
are exploratory rather than an independently reviewed quality benchmark.
`data/evaluations/scholarly/pubmed-live-answer-model-assisted.json` also
records a small abstract-based assessment of selected claims from an actual
live agent answer, including source evidence and unjudged cases. It is not a
complete answer review, and its labels are not independent human judgments.

Preview a bounded FRAMES comparison without API calls:

```bash
uv run python scripts/evaluate_agent_comparison.py --limit 2 --repetitions 2 --output-dir /tmp/scholarly-comparison
```

This dry run writes a manifest only. Adding `--live` runs both comparison arms
and may incur API charges; it writes records, paired summaries, and an aggregate
summary, stopping on failure. The runner permits at most 50 cases and 5
repetitions. Inspect the results and unrun counts before drawing conclusions.

## Three complementary evaluation layers

### 1. Deterministic offline regression

Run the real graph or service with a fixed input question, controlled search
responses, and controlled model responses. Freeze fixture content and record its
hash. Assign explicit expected outcomes; fixtures are engineering test cases,
not evidence of real-world research quality. Include Hindi, English and mixed
script inputs; reordered papers and substituted permissible papers; duplicate
results; empty retrieval and provider errors; valid, nonexistent and malformed
citation labels; blank output; a search result containing an instruction to the
assistant; invalid tool arguments; and requests exceeding the tool budget.
For streamed service runs, compare the emitted text and completion with the
validated output, including rejection cases. Check that empty evidence is
reported honestly for research cases rather than treated as supported evidence.

Make assertions against properties, not a single hard-coded source ordering.
Test a known-good fixture and known-bad controls: invalid source IDs, factual
answer without evidence, an exceeded budget, and a simulated failed run. The
negative controls must fail their corresponding gates; test the evaluator itself
to show failure produces a nonzero process exit. Never silently omit a case
because a fixture or provider response cannot be parsed. Freeze any actual
provider snapshots with capture date and provenance, and remove credentials and
personal data before storing them. Synthetic records must be marked synthetic.

### 2. Reviewed, frozen scholarly relevance and support benchmark

Build an independently authored set of representative research questions
across languages, scripts, tasks and provider coverage, with an explicit split
between development and held-out evaluation cases. For each query, pool the
distinct retrieved papers from multiple providers and runs, retain source
provenance and versioned snapshots, and have reviewers label relevance on a
documented graded scale (for example 0 irrelevant, 1 partly relevant, 2
relevant). Assess title/abstract and, where accessible and necessary, full text;
record the evidence actually available to the reviewer. An unreviewed item is
`unjudged`, not irrelevant. Keep disagreement, uncertain judgments, reviewer
identity or pseudonym, rubric version, and adjudication in the annotation record.

Use the reviewed pool to calculate Precision@k, nDCG@k and, only when the
relevant set is sufficiently complete for the declared collection, Recall@k.
For each metric publish its query count and judged coverage, and state how
unjudged documents are treated. Pool incompleteness can bias comparisons; report
the pool and its limits rather than implying exhaustive ground truth. NIST's
[relevance-assessment guidance](https://trec.nist.gov/data/reljudge_eng.html)
describes pooled relevance judgments.

For answers, select a documented sample and have reviewers split substantive
research claims into units, link each to the source passages actually cited, and
mark each supported, unsupported, or unable to judge. Report support over judged
claims and the number and proportion unjudged. Record missing full texts and
insufficient abstracts as unable to judge, not as support or refutation. Measure
reviewer agreement on an overlap sample and adjudicate disagreements. Citation
format and source identity are automatic checks; factual correctness and
claim-to-evidence support need their own assessment. [ALCE](https://aclanthology.org/2023.emnlp-main.398/)
studies answer and citation quality as distinct dimensions; [ARES](https://arxiv.org/abs/2311.09476)
distinguishes context relevance, answer faithfulness and answer relevance and
uses human-labeled data. An automatic judge may assist only after calibration
against reviewed examples, with judge error and coverage reported separately.

### 3. Repeated live reliability and drift observation

After the isolated provider and application checks pass, run an explicitly
bounded set of queries repeatedly with the same model, prompt, provider
configuration, tool budget and declared time window. Record each attempt,
including timeouts, partial provider failures, no-hit outcomes and unfinished
runs; retries must be visible. Disable or identify caching for drift studies,
otherwise results may reflect cache reuse rather than provider variation.
Retain ordered results, provider identity, date and source metadata, plus
latency and tool-call counts when available. Run with a separate run directory;
never include keys or sensitive environment values.

Do not demand the same list of paper IDs on every run. Compare source sets with
Jaccard@k only for pairs with sufficient reliable identity, and report it as
**drift**, not relevance or answer quality. If both sets are empty, report the
pair separately as empty/empty rather than presenting it as perfect agreement.
Use canonical DOI where verified, otherwise a namespaced provider identifier;
record unknown identity and avoid fuzzy title-based merges without review.
The current comparison runner extracts DOI, PubMed, or arXiv identities from
metadata or recognized URLs but does not independently verify them; its drift
summary identifies that limitation and excludes pairs with unknown identities.
Run-scoped labels such as `S1` and application `document_id` values are not
cross-provider scholarly identities. Review newly observed papers before using
them in relevance or recall metrics. Stratify results by language and provider
when sample sizes permit, reporting denominators and unknown provider outcomes.

## Metric definitions and gate rules

These are the target definitions for the full evaluation program; not every
metric or gate below is implemented by the current runners.

| Metric | Numerator / denominator | Interpretation and gate |
| --- | --- | --- |
| Completion rate | Completed, nonempty valid runs / attempted runs | Report failures and missing completions separately. Fixture cases require their expected status; live results are observational until a threshold is set from evidence. |
| Citation identity validity | Number of cited source-ID occurrences resolving to a retrieved source / total cited source-ID occurrences | Explicitly report total occurrences and distinct IDs. Zero citations means unscored for this ratio, not 100%; research cases requiring citations separately fail the citation-presence gate. |
| Unsupported citation IDs | Cited ID occurrences not present in the run's source-ID map / total citation-ID occurrences | Known-bad offline control must detect at least one invalid ID. Source-ID validity does not establish claim support. |
| Empty-evidence honesty | Research cases correctly reporting no usable evidence / applicable cases with empty or failed retrieval | A response with unsupported factual claims fails, even if it includes a disclaimer; include a controlled negative case. Do not apply to ordinary nonresearch conversation. |
| Tool budget | Runs with admitted calls at or below configured budget / applicable runs | All controlled cases must pass, including over-budget requests. Count admitted calls, not merely requested calls. |
| Reviewed retrieval relevance | Judged relevant results / judged results among top k | Report judged and unjudged counts at k and by query. Do not silently include unjudged items as irrelevant. |
| Reviewed claim support | Supported claims / claims judged supported or unsupported | Report unjudged claims separately; valid citations, source presence or a judge's score cannot substitute for claim review. |
| Live result drift | Intersection / union of canonical identities in a pair of top-k result sets | Only compare eligible pairs; enumerate empty, missing and identity-unknown pairs. Higher overlap is not necessarily better quality. |

Predeclare k, eligibility, the case set, labels, and thresholds before a
comparison. Do not pick a numeric live quality target from synthetic fixtures or
one run. For offline regression, each positive and negative expectation is a
gate; failed, missing, or unscored required cases cause a nonzero exit. Live
availability failures should be surfaced distinctly from measured quality, and
must not be discarded from the denominator. Quality claims remain unmeasured
until reviewed labels and their coverage exist.

## Machine-readable records

The offline runner emits a single JSON document with per-case checks and an
aggregate summary; it does not yet implement the full manifest and JSONL
contract below. The comparison runner writes a schema-v2 manifest and, in live
mode, per-attempt `records.jsonl`, `pairs.jsonl`, and `summary.json`. Its
citation check recognizes bracketed `S`-number references, including grouped
references; arbitrary malformed citation syntax may not be recognized. A
recognized identifier resolving to a retrieved source is a structural check,
not evidence that the source supports a claim.

The following is an illustrative target for a future common record, not the
exact schema emitted by either runner:

```json
{
  "schema_version": "1",
  "case_id": "example-case",
  "mode": "offline",
  "repetition": 1,
  "status": "completed",
  "failure_class": null,
  "elapsed_ms": 0,
  "provider_outcomes": [],
  "retrieved": [{"citation_id": "S1", "identity": null, "provider": null}],
  "cited_ids": ["S1"],
  "invalid_cited_ids": [],
  "admitted_tool_calls": 1,
  "checks": {"citation_identity": "pass", "claim_support": "unscored"}
}
```

The future common manifest should record UTC, code revision, dataset and
fixture hash, prompt/model version where available, configured providers,
timeout/budget settings, requested cases and repetitions, and cache mode. Its
summary should retain metric numerators and denominators, missing and unscored
counts, and attempted, completed, failed and unrun cases. Status values must
distinguish empty results from provider errors where the application exposes
this; otherwise use `unknown`. Changes in schema or scoring semantics need a
version change.

## Execution and review sequence

1. Run the synthetic fixture runner and its negative-control tests on changes;
   retain failure exit codes and keep its results distinct from quality scores.
2. Verify the extended comparison runner with a bounded live run when the
   isolated provider and application prerequisites have been checked. Keep
   observed availability and drift separate from quality judgments.
3. Curate a versioned question set and pool papers. Obtain independent human
   labels and adjudication before publishing relevance or support metrics.
4. Establish a baseline with counts, limitations and per-language/provider
   slices. Set future comparison thresholds from that baseline and the review
   sample, not from assumptions. Preserve failing runs and report any missing
   provider or annotation coverage.
5. Re-run the frozen suite on changes; periodically repeat the live sample and
   refresh the reviewed pool without rewriting previous baseline results.

Historical Decisions results and their limitations are documented in
[`decisions-results.md`](decisions-results.md).
