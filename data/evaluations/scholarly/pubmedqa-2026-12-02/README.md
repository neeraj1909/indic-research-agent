# Public PubMedQA assisted known-target evaluation

This is an exploratory evaluation of the research agent, not the original
PubMedQA task or a private held-out benchmark. The public test questions and
labels come from the pinned official repository and author-generated test
split in `manifest.json`; the repository is MIT-licensed while underlying
abstracts may have separate rights. The agent receives a target PMID and an
explicit instruction to search the numeric identifier. It is not being tested
on autonomous article discovery. Live PubMed retrieval may expose the original
conclusion and other papers; original PubMedQA instead supplies a particular
abstract with its conclusion withheld. Original labels describe the study,
not current consensus. Do not compare these numbers with official PubMedQA.

`selection.json` preregisters a fixed-seed, label-balanced selection of 30 test
questions and three disjoint smoke questions. `cases.json` contains exact
prompts and no gold labels; `gold.json` is separate and is opened only for
scoring. `records.jsonl` captures each live attempt, answer, observed source
identities, provider outcomes, and model tool-call arguments. There are two
sequential trials per selected case, with no runner-level retries. The runner
checkpoints each completed attempt and resumes completed case/trial pairs.
Unfinished attempts require reconciliation if interrupted during an API call.

The `pubmedqa-smoke-*` files retain two earlier smoke conditions run on the
same three questions, which are disjoint from the main 30-case sample. The
first, without an exact-ID instruction, returned no papers in all three trials;
the assisted condition returned and cited the target in all three. The original
collector did not capture those tool arguments, so an instrumentation replay
(`pubmedqa-smoke-instrument-*`) captures one numeric search query separately. A separate unguided diagnostic
replay and its PubMed/query-kit isolation findings are recorded in
`unguided-diagnostic-replay.json`; its query is not represented as an original
smoke-trial query.
Neither smoke score is a quality estimate. Prefix-based yes/no/maybe extraction
is a format proxy; contradictory, hedged or abstaining answers require review.

Reproduce the live collector using isolated, proxy-cleaned process settings:

```bash
RUN_DIR=data/evaluations/scholarly/pubmedqa-2026-12-02
cp "$RUN_DIR/indic_pubmedqa_live_run.py.txt" /tmp/indic_pubmedqa_live_run.py
# Choose a new output file. Existing records are resumed; do not overwrite evidence.
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  PYTHONPATH=. QUERY_KIT_PROVIDERS=pubmed PHOENIX_ENABLED=false DECISIONS_MODE=off \
  uv run python /tmp/indic_pubmedqa_live_run.py \
  --cases "$RUN_DIR/cases.json" --records /tmp/pubmedqa-new-records.jsonl --repetitions 2
uv run python scripts/evaluate_scholarly_heldout.py score \
  --gold "$RUN_DIR/gold.json" --records /tmp/pubmedqa-new-records.jsonl \
  --arms no_decisions --repetitions 2 --output /tmp/pubmedqa-new-score.json
```

Live collection uses the privately configured project `.env` key and incurs
OpenAI API calls. Do not publish keys or private service configuration. The
manifest records configuration and dataset digests, not credentials.

The captured tool arguments were exactly the numeric target PMID in all 60
trials. Actual source-conclusion exposure was not captured per case; PubMed
abstracts can include conclusions, unlike the official task input.

## Observed results

All 60 trials completed and were classified; the target PMID was retrieved and
cited in all 60. The label matched in 43/60 trials: 16/20 for `yes`, 18/20 for
`no`, and 9/20 for `maybe`. Macro-F1 among classified trials was 0.714; see
`score.json` and `supplemental-metrics.json` for counts and per-class scores.
The trials are paired within 30 questions and are not 60 independent cases.
Class balance was selected artificially, so these numbers do not estimate
population accuracy. They are not comparable to official PubMedQA results.

A separate agent reviewed all 60 outputs blind to benchmark gold labels for
answer format, numeric tool query, and target citation. It found no explicit
contradictions or no-evidence abstentions. This was a structural review, not
human adjudication or a medical correctness assessment; heuristic parsing
remains fallible.

`claim-review-a.json`, `claim-review-b.json`, and `claim-review-c.json`
contain model-assisted abstract-level reviews of selected first-trial claims.
They are not independent human judgments, do not assess every claim, and can
be wrong. Missing or insufficient abstract evidence remains unjudged.
