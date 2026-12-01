# Contributing to the research agent

This guide explains where a change belongs and how to verify it. For installation
and the first run, start with [Getting started](getting-started.md); for the
request path, read [Architecture](architecture.md). Read the repository's
[AGENTS.md](../../AGENTS.md) before changing architecture or debugging a
provider. Keep credentials and unrelated local changes out of your diff.

## Find the right boundary

| Change | Start here | Related tests |
| --- | --- | --- |
| Chat interaction or rendering | [ui/](../../src/indic_research_agent/ui/) and [controllers/](../../src/indic_research_agent/controllers/) | [tests/unit/ui/](../../tests/unit/ui/) and [tests/unit/controllers/](../../tests/unit/controllers/) |
| Graph routing, tool budget or answer checks | [agent/graph.py](../../src/indic_research_agent/agent/graph.py), [citations.py](../../src/indic_research_agent/agent/citations.py), [prompts.py](../../src/indic_research_agent/agent/prompts.py) | [tests/unit/agent/](../../tests/unit/agent/) |
| Search argument or provider-result validation | [tools/schemas.py](../../src/indic_research_agent/tools/schemas.py), [tools/search.py](../../src/indic_research_agent/tools/search.py) | [test_search_tool.py](../../tests/unit/tools/test_search_tool.py) |
| Provider selection, timeout, or adapter behavior | [services/querykit_service.py](../../src/indic_research_agent/services/querykit_service.py) | [test_querykit_service.py](../../tests/unit/services/test_querykit_service.py) |
| Streaming, history, persistence or cache | [services/](../../src/indic_research_agent/services/), [models/](../../src/indic_research_agent/models/), [repositories/](../../src/indic_research_agent/repositories/) | [tests/unit/services/](../../tests/unit/services/) and [tests/integration/](../../tests/integration/) |
| Evaluation cases and scoring | [scripts/](../../scripts/) and [data/evaluations/](../../data/evaluations/) | [tests/unit/evaluations/](../../tests/unit/evaluations/) |
| Database schema | [models/](../../src/indic_research_agent/models/) and [migrations/](../../migrations/) | [tests/integration/](../../tests/integration/) |

Chainlit is a UI adapter; put orchestration in services and graph modules. The
app imports query-kit as `query_cli`; query-kit is a separate repository. The
project currently uses direct OpenAI calls and keyword-based retrieval. Do not
introduce a LiteLLM route, embedding calls, or a vector database without the
decision and evidence required by `AGENTS.md`.

## A change from start to finish

1. Inspect `git status --short`, the relevant implementation, and its tests.
   Preserve changes already present in your working tree.
2. Define the observable behavior, including failure and empty-result cases.
   Use the existing service or boundary instead of adding a second path.
3. Add a focused regression test for behavior that could break. Prefer
   controlled search/model responses for unit tests; do not make a passing
   test depend on a changing live paper list.
4. Implement the change and run the focused test. Then run the applicable
   checks below, including a real boundary when a mock cannot establish the
   behavior. Explain skipped tests and external-service failures in your review.
5. Review the diff, update the relevant guide or evaluation contract if
   behavior changed, and describe how the change was tested.

## Local checks

After installing the development dependencies, run the fast, network-free
checks from the repository root:

```bash
uv run python -m compileall -q src tests
uv run ruff format --check .
uv run ruff check .
timeout 60 uv run pytest -m unit --no-cov
```

Use a focused test while iterating, for example:

```bash
uv run pytest -q tests/unit/services/test_querykit_service.py --no-cov
uv run pytest -q tests/unit/agent/test_graph_tools.py --no-cov
```

`uv run ruff format .` formats files and `uv run ruff check --fix .` can change
files. Review those changes, especially in a pre-existing dirty working tree.

### Integration and end-to-end checks

**Use disposable services.** Repository and UI persistence fixtures call
`Base.metadata.drop_all`, and the Redis integration fixture calls `flushdb`.
Never point these tests at an application or shared database. The migration
test also changes the schema in the database it receives. See
[test_repository_roundtrip.py](../../tests/integration/test_repository_roundtrip.py),
[test_ui_query_persistence.py](../../tests/integration/test_ui_query_persistence.py),
and [test_redis_cache.py](../../tests/integration/test_redis_cache.py).

One way to create dedicated disposable services, if the chosen ports and names
are free, is:

```bash
docker run -d --name ira-test-postgres -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=ira_test -p 127.0.0.1:25432:5432 postgres:18-alpine
docker run -d --name ira-test-redis -p 127.0.0.1:26379:6379 redis:7-alpine
```

Wait for `docker exec ira-test-postgres pg_isready -U postgres -d ira_test`
to succeed, then run:

```bash
APP_DATABASE_URL='postgresql+asyncpg://postgres:postgres@127.0.0.1:25432/ira_test' \
REDIS_URL='redis://127.0.0.1:26379/9' \
uv run pytest -m integration
```

Use those same disposable database settings for `uv run pytest -m e2e`. Set
`CHAINLIT_BASE_URL` to a **disposable running app** when testing HTTP login and
persistence; that test uses the development `test` / `test1234` credentials.
If the app is unreachable the HTTP test skips, so check the skip count rather
than treating a green run as proof of browser or HTTP behavior. The graph-stack
smoke uses a controlled model and provider. A live browser query and a live
provider check are separate evidence and may make billable API calls. Stop and
remove only the test containers you created when finished; inspect their names
before removing them.

## Extending search or guardrails

Semantic Scholar and Semantic Scholar Web are deliberately disabled in this
application, including aliases and `all`. A request to change that decision
needs its own evidence and tests. When debugging a provider, follow the
isolation order in `AGENTS.md`: its direct API contract, standalone query-kit,
this app's adapter, and finally Docker/UI. A provider returning no hits is not
the same as a surfaced provider failure.

For a search or guardrail change, check these boundaries together:

- `SearchToolInput` validates model-provided arguments; the graph enforces tool
  names and the call budget.
- `QueryKitService` resolves permitted providers and handles provider results.
  `SearchTool` normalizes live and cached records before passing them on.
- Citation IDs are assigned for a run. Output validation checks citation and URL
  structure before the service emits the final answer. Update streaming tests
  if the point at which answer text becomes visible changes.
- Test real empty results, surfaced failures, malformed tool data, and a
  negative control for the changed guard. A valid citation ID does not prove
  the cited source supports a claim.

Do not put real API keys, session cookies, or confidential text in fixtures,
logs, or evaluation artifacts. Optional traces can contain query and result
content; review tracing settings and recorded data before sharing evidence.

## Changing evaluations

Run the controlled graph and trajectory evaluations after changing routing,
tools, result handling or answer checks:

```bash
uv run python scripts/evaluate_scholarly_offline.py --output /tmp/scholarly-offline.json
uv run python scripts/evaluate_trajectory.py --output /tmp/trajectory.json
uv run pytest -q tests/unit/evaluations/ --no-cov
```

Add a case that checks the behavior and a negative control that the evaluator
must reject. Mark synthetic fixtures and model-assisted judgments explicitly;
keep unjudged papers and claims separate from irrelevant or unsupported ones.
The [scholarly evaluation plan](../evaluations/scholarly-evaluation-plan.md)
documents the scorer, repeated-live protocol, denominators, and current review
limits. A repeated search may legitimately return different papers; compare
properties and source identity rather than demanding one frozen live list.
