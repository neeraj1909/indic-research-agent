# Project status and known limitations

This is a snapshot of the workspace inspected on **2026-12-02**, not a promise
that external services remain available. It describes the research agent, not
its separate `query-kit` dependency. For how to run the evaluations, see the
[scholarly evaluation plan](../evaluations/scholarly-evaluation-plan.md).

## What was addressed

| Area | Current behavior | Evidence |
| --- | --- | --- |
| OpenAI credentials | Generation and Decisions use the direct OpenAI route. Application settings ignore an inherited `OPENAI_API_KEY` and read the project `.env` key, preventing the previously observed stale shell value from taking precedence. | [Settings](../../src/indic_research_agent/config.py), [README configuration](../../README.md#configuration) |
| Scholarly providers | The default is PubMed and arXiv Web. Semantic Scholar and Semantic Scholar Web are excluded from application provider selection, including aliases and `all`. The application still imports the independent `query-kit` package as `query_cli`. | [Provider normalization](../../src/indic_research_agent/services/querykit_service.py), [provider tests](../../tests/unit/services/test_querykit_service.py) |
| Input and tool calls | The app bounds user input and history; the graph validates the search schema and limits tool calls. | [Agent service](../../src/indic_research_agent/services/agent_service.py), [search schema](../../src/indic_research_agent/tools/schemas.py), [graph](../../src/indic_research_agent/agent/graph.py) |
| Search results and failures | Live and cached search results are normalized and bounded before reaching the model; unsafe URLs and invalid records are filtered. A surfaced provider failure is distinguished from a successful empty search and is not cached as an empty result. | [Search tool](../../src/indic_research_agent/tools/search.py), [provider adapter](../../src/indic_research_agent/services/querykit_service.py), [tool tests](../../tests/unit/tools/test_search_tool.py) |
| Answer checks | After retrieval, the graph checks recognized citation IDs and URLs against retrieved sources and substitutes a fallback for invalid citations or unavailable evidence. The service buffers the answer until validation; progress events can still be emitted during the run. | [Graph guard](../../src/indic_research_agent/agent/graph.py), [streaming service](../../src/indic_research_agent/services/agent_service.py), [citation parser](../../src/indic_research_agent/agent/citations.py) |
| Docker registry access | A build that failed at the GHCR token request succeeded when inherited proxy variables were removed for the build process. This was an environment-specific diagnosis, not a change to the Docker daemon or a general guarantee of connectivity. | [Docker troubleshooting](../../README.md#2-start-the-full-stack-with-docker) |

## Validation recorded on 2026-12-02

These are historical observations from the preceding implementation session,
not checks rerun by simply reading this page. The tested worktree contained
uncommitted changes. The paired evaluation's manifest records the base commit
and explicitly marks its worktree dirty; the commit alone cannot reproduce the
exact code tested.

- Local checks recorded 246 passing unit tests, with 43 targeted tests passing
  after a later malformed-cache fix. Ruff, formatting, compilation and the diff
  check passed.
- Four integration tests and three end-to-end tests passed against an isolated
  Docker deployment, including disposable PostgreSQL and Redis test databases.
  A headed browser logged in, submitted a live question, and received five
  PubMed sources. A different live query returned no results and the agent
  abstained. These observations do not guarantee future provider availability.
- Controlled graph evaluations passed 15 of 15 answer/evidence cases and 7 of 7
  trajectory cases. They use scripted inputs and responses and are regression
  checks, not a measurement of live scholarly quality.
- One PubMed question was run twice with Decisions off and twice with Decisions
  active. All four attempts completed, and 30 of 30 cited ID occurrences
  resolved. Two eligible within-arm top-five comparisons had Jaccard overlap
  1.0; this is an observation about source-set drift, not quality. Claim support
  was unscored in that paired run. See its [manifest](../../data/evaluations/scholarly/live-2026-12-02/manifest.json),
  [records](../../data/evaluations/scholarly/live-2026-12-02/records.jsonl), and
  [summary](../../data/evaluations/scholarly/live-2026-12-02/summary.json).
- A separate [model-assisted abstract review](../../data/evaluations/scholarly/pubmed-live-answer-model-assisted.json)
  assessed five selected excerpts from one actual answer: four supported and one
  unjudged. Three of five sources were assessed relevant and two unjudged. This
  sample was not independently reviewed and is not a representative benchmark.
- A later [PubMedQA exploratory evaluation](../../data/evaluations/scholarly/pubmedqa-2026-12-02/README.md)
  used 30 public, label-balanced questions in a modified known-target task,
  repeated twice per question. With an explicit numeric-PMID search instruction,
  the target was retrieved and cited in 60/60 attempts and the answer prefix
  matched the original label in 43/60. In a separate three-question smoke test
  without that instruction, 0/3 returned papers; the original tool arguments
  were not captured. The samples are small, repeated attempts are dependent,
  and these results are neither representative nor comparable to official
  PubMedQA scores. Model-assisted abstract reviews of selected first-trial
  claims found one apparent unsupported statement and seven qualified ones;
  independent human review remains outstanding.
- A separate [Indic-language development run](../../data/evaluations/scholarly/indic-live-2026-12-02/summary.json)
  used 14 model-authored cases with one trial each and a test-only provider
  factory permitting PubMed only. Of 10 research cases, seven produced cited
  answers, two abstained with no evidence, and one returned a citation fallback
  despite five retrieved records. The rejected draft was not retained, so the
  fallback's exact cause is unknown. A Hindi-language health-information answer
  included some apparently off-topic paper titles; independent relevance and
  claim review is needed. Different queries and single trials do not establish
  a language effect.

## What remains and why it matters

1. **Independent evaluation of research quality.** Create a representative,
   versioned scholarly question set, pool papers across queries and runs, and
   obtain independently reviewed relevance and claim-support labels. Record
   unjudged items, review coverage, disagreements and adjudication. The
   existing scorer and examples help exercise this workflow; they are not a
   substitute for a reviewed benchmark. See the [evaluation plan](../evaluations/scholarly-evaluation-plan.md).
2. **Structural guardrail limits.** A valid source ID or matching URL does not
   establish that a paper supports a statement, that the title or authors are
   correct, or that the source is relevant. The malformed-citation parser does
   not recognize every possible form. Exact URL matching may reject equivalent
   source links or legitimate background links. Treating retrieved text as
   untrusted reduces risk but does not guarantee prompt-injection resistance.
3. **Provider visibility and query quality.** When a provider suppresses its
   own failure, an empty result may still look like a valid no-hit search.
   Query wording and live indexes affect returned papers; one successful query
   or stable source list does not prove broad coverage. Evaluate across queries,
   languages, provider conditions and time rather than requiring identical
   paper lists. The small PubMedQA smoke contrast above also makes search-query
   formulation an actionable area to investigate; it does not isolate a cause
   or estimate general retrieval performance.
4. **Semantic Scholar repair is separate work.** Both variants remain disabled
   in this app. A prior direct call was rate-limited without an API key; that
   evidence does not establish a current adapter defect or current rate-limit
   status. The sibling query-kit repository has its own uncommitted changes;
   validate and review it independently before considering re-enabling a
   provider here.
5. **Working-tree and reproducibility hygiene.** The workspace contained
   existing tracked and untracked changes at this snapshot; none of the
   preceding results should be represented as belonging solely to the base
   commit. Review the current diff and preserve user-owned work. For a future
   benchmark, record an exact code revision, dataset and prompt versions,
   model/provider settings, run date and cache mode.
6. **Per-instance provider settings are not propagated.**
   [`create_default_graph(settings)`](../../src/indic_research_agent/services/agent_service.py)
   passes its settings to the chat model but constructs `QueryKitService()`
   without them. The service therefore uses cached global `get_settings()`
   values rather than that instance's provider or timeout overrides. Global
   environment and `.env` configuration are used when those global settings are
   loaded; refresh or restart as appropriate when configuration changes. This
   can affect experiments that expect per-instance provider settings. It is an
   identified limitation, not a completed fix.
7. **Chainlit maintenance risk.** As checked on 2026-12-02,
   [Chainlit's project-status page](https://docs.chainlit.io/get-started/project-status)
   says the project is archived and no longer receives active maintenance,
   security updates or support. Anyone deploying this UI needs a maintenance
   and security plan and should assess maintained alternatives. This does not
   mean the existing app stopped working.
