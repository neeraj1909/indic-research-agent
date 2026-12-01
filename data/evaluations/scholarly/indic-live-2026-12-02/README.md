# Indic research-agent development observations

This is a small, **model-authored development exercise**, not a human-reviewed,
independently selected, representative, or hidden benchmark. The 14 prompts and
expected broad behaviors were written and frozen before the two disjoint smoke
cases and before the main run. They comprise ten research requests and four
no-search controls in English, Hindi, or Hinglish. There is one attempt per
question; changes in language, phrasing, timing, provider results and model
sampling cannot be separated from one another. No relevance, factuality, claim
support, or language-quality judgments were made.

The live test used `gpt-4.1-mini`, temperature 0.2, Decisions off, no search
cache, and a 30-second query-kit timeout. It used the real `AgentService`, model,
LangGraph, search tool, and query-kit, but injected a **test-only PubMed-only
provider factory**. This factory rejects other providers before provider
instantiation, so the result is not a measurement of unrestricted provider
selection. The existing app also disables both Semantic Scholar variants.
The model never received the expected-behavior labels.

On 2026-12-02 all 14 attempts completed. All ten research prompts made at least
one tool attempt and all four no-search controls made none. Eight research
prompts returned source records; two produced the no-evidence fallback and one
returned source records but produced the citation-validation fallback. All 42
recognized source-ID occurrences in emitted answers resolved to sources from
their runs. Structural identity does not establish claim support, and the
fallback does not retain the rejected answer or identify its precise defect.
All ten provider-factory requests were PubMed-only. These observations measure
only these cases, not agent accuracy or rates for other tasks.

For example, the English Devanagari OCR request returned three sources, whereas
a Hindi request on that topic returned none. The model chose different search
queries, and a single observation per prompt cannot establish that the
language itself caused the difference. See the [per-case summary](summary.json)
and [records](records.jsonl) for exact arguments and observed outcomes.

`manifest.json` records prompt, runner, record and summary hashes, the base Git
revision, and the dirty-worktree caveat. `smoke-cases.json` and
`smoke-records.jsonl` are separate from the main run. The raw records contain
user prompts, model-generated answers, cited links and tool arguments; treat
similar outputs as potentially sensitive in other datasets.

To repeat the collection, after configuring the project `.env` key privately:

```bash
RUN_DIR=data/evaluations/scholarly/indic-live-2026-12-02
cp "$RUN_DIR/runner.py.txt" /tmp/indic_eval_runner.py
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  PYTHONPATH=. QUERY_KIT_PROVIDERS=pubmed PHOENIX_ENABLED=false DECISIONS_MODE=off \
  uv run python /tmp/indic_eval_runner.py \
  --cases "$RUN_DIR/cases.json" --records /tmp/indic-eval-new-records.jsonl
```

This invokes live OpenAI and PubMed services and may incur costs. Use a fresh
output path; the runner resumes case IDs already present. The process-local
proxy removal is appropriate only where direct access is permitted. Preserve
all failures and unrun cases; do not score unreviewed sources as irrelevant.
