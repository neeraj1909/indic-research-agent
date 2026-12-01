# How the research agent works

This guide follows one message through the application. For setup and commands,
start with the [repository README](../../README.md); for evaluation methodology,
see the [scholarly evaluation plan](../evaluations/scholarly-evaluation-plan.md).
The descriptions below reflect the current implementation, not a proposed design.

## The pieces

| Piece | Responsibility | Start reading |
| --- | --- | --- |
| Chainlit UI | Authentication, session and thread handling, and rendering progress and the final answer. | [`ui/chainlit_app.py`](../../src/indic_research_agent/ui/chainlit_app.py), [`ui/chainlit_stream_renderer.py`](../../src/indic_research_agent/ui/chainlit_stream_renderer.py) |
| Controller | Passes the message and chat history to the service; appends completed exchanges to history. | [`controllers/chat_controller.py`](../../src/indic_research_agent/controllers/chat_controller.py) |
| Agent service | Validates the request, optionally evaluates a routing decision, runs the graph, emits events and optionally persists audit records. | [`services/agent_service.py`](../../src/indic_research_agent/services/agent_service.py), [`services/agent_events.py`](../../src/indic_research_agent/services/agent_events.py) |
| LangGraph agent | Runs the LLM/tool loop and checks the final research answer. | [`agent/graph.py`](../../src/indic_research_agent/agent/graph.py), [`agent/state.py`](../../src/indic_research_agent/agent/state.py), [`agent/prompts.py`](../../src/indic_research_agent/agent/prompts.py) |
| Search adapter | Validates tool arguments and results, calls query-kit, and assigns source IDs. | [`tools/schemas.py`](../../src/indic_research_agent/tools/schemas.py), [`tools/search.py`](../../src/indic_research_agent/tools/search.py), [`services/querykit_service.py`](../../src/indic_research_agent/services/querykit_service.py) |
| Storage and tracing | PostgreSQL holds Chainlit history and, when enabled, app query/tool/response records; Redis supports injectable caches; Phoenix/OpenTelemetry provides optional traces. | [`services/query_service.py`](../../src/indic_research_agent/services/query_service.py), [`services/chainlit_data_layer.py`](../../src/indic_research_agent/services/chainlit_data_layer.py), [`services/cache_service.py`](../../src/indic_research_agent/services/cache_service.py), [`services/phoenix_tracing.py`](../../src/indic_research_agent/services/phoenix_tracing.py) |

## Follow a question

1. Chainlit's `on_message` creates a renderer and passes the message to
   `ChatController.stream_message`. The controller supplies the session ID,
   user identifier and normalized history. History is capped by turn count and
   character count in [`chat_history.py`](../../src/indic_research_agent/services/chat_history.py).
2. `AgentService.stream_answer` rejects blank questions and questions over
   16,000 characters, then emits typed progress events. With persistence
   enabled it records a query, tool calls and the response. Persistence is
   best-effort: failures are logged and do not necessarily fail an answer.
3. An optional Decisions evaluation can route the request before the graph.
   In `off` mode it is skipped; `shadow` evaluates without changing the route;
   `active` may choose research, clarification, supplied-text transformation,
   or a message that local documents are unsupported. Invalid or failed
   decisions fall back to the existing graph route. See
   [`agent/decision.py`](../../src/indic_research_agent/agent/decision.py) and
   [`agent/decisions_provider.py`](../../src/indic_research_agent/agent/decisions_provider.py).
4. On the research route, the service creates an initial graph state with the
   conversation messages, zero tool calls and empty retrieved context. The
   default model is the direct OpenAI adapter created by
   [`agent/llm.py`](../../src/indic_research_agent/agent/llm.py).
5. The graph starts at `llm`. The model can ask for `search`; the `tools` node
   validates and runs admitted calls, returns a `ToolMessage` correlated with
   each call ID, and adds successful result payloads to the context. Control
   returns to `llm`. When it produces a final response or the tool budget is
   exhausted, the graph ends. The default budget is six admitted calls.
6. The service turns graph events into framework-neutral events. Progress can
   appear while work is ongoing, but the research answer is released as one
   `AgentToken` only after graph finalization and validation. The renderer
   displays it; the controller saves a completed exchange in session history.

The graph has two nodes, not one node per provider. Multiple providers may run
concurrently *inside* the search adapter. The prompt asks the model to search
for factual research, but this is an instruction, not a deterministic guarantee
that every factual response triggers search. The citation guard described below
runs after a tool call; ordinary no-tool conversation takes a different path.
For framework concepts, see the official [LangGraph graph API guide](https://docs.langchain.com/oss/python/langgraph/graph-api/)
and [Chainlit Step reference](https://docs.chainlit.io/api-reference/step-class).
The lockfile pins LangGraph 1.1.10 and Chainlit 2.11.1; those online documents
may describe newer releases.

## Search and sources

`SearchToolInput` accepts a nonblank query of at most 2,000 characters, `top_k`
from 1 through 20, optional provider IDs and an optional positive `since_year`.
The adapter normalizes provider names and supplies them to the independent
[query-kit](https://github.com/neeraj1909/query-kit) package (`query_cli`).
The default configured providers are PubMed and arXiv Web. Semantic Scholar and
Semantic Scholar Web are deliberately excluded, including from aliases and
`all`; `all` expands to the app's enabled provider set rather than being passed
through to query-kit. See
[`querykit_service.py`](../../src/indic_research_agent/services/querykit_service.py)
for the current list and normalization rules. Availability and provider results
can change independently of this app.

For multiple providers the adapter searches concurrently within an overall
deadline, merges available results in provider order, and de-duplicates them.
If a combined search fails, it can retry providers individually within the
remaining budget. Partial results may still be returned. Surfaced failures with
no results propagate as failures; a successful search with no hits is empty.
A provider that suppresses its own failure can still appear empty. The search
tool can try shorter provider-friendly queries after a successful empty search.

The tool bounds and validates returned text and metadata, discards malformed
records, removes unsafe source URLs, and assigns citation IDs such as `S1`.
[`citations.py`](../../src/indic_research_agent/agent/citations.py) maintains
IDs across searches within a run. Those IDs are **run-scoped labels**, not
stable paper identifiers. The application document ID is derived from source,
title and URL; use a verified DOI, PMID or arXiv ID where cross-run identity is
needed. Query-kit and SearchTool accept optional caches, but the default graph
constructs them without a cache; do not assume normal requests are cached.
Also, `create_default_graph(settings)` currently constructs
`QueryKitService()` without passing those settings: its provider configuration
comes from the cached global `get_settings()`. Per-instance provider and timeout
overrides therefore do not necessarily reach query-kit. See
[`agent_service.py`](../../src/indic_research_agent/services/agent_service.py).

This app searches public providers using keyword queries. The project's
BM25/keyword-first rule is an architecture constraint; this version does not
implement a local BM25 index. It does not ingest or search local documents and
does not implement vector or embedding retrieval.

## Guardrails and their limits

| Boundary | Enforced behavior | Limit |
| --- | --- | --- |
| Request and history | Question and history sizes are bounded; search query schema forbids extra fields and invalid limits. | A valid request can still be ambiguous or outside provider coverage. |
| Tool invocation | Only `search` can execute; invalid arguments, unknown tools and calls over budget receive error messages. Admitted invalid or unknown requests still count toward the budget. | The prompt's tool-use instructions do not force the model to call a tool. |
| Tool result | Both cached lists and live results pass result validation, bounds and URL checks; failure details returned to the graph are sanitized. | A plausible title or abstract can still be false, irrelevant or adversarial. The prompt labels retrieved content as untrusted, which is not a complete injection defense. |
| Research answer | After an admitted tool call, no usable source IDs leads to an abstention. Recognized citation IDs must refer to retrieved results; detected malformed references and URLs not exactly matching retrieved source URLs cause a fallback. | These are structural checks. They do not prove a claim is supported, verify title/author accuracy, or detect every malformed label. Exact URL matching can reject equivalent links or background resources. The check is not applied to no-tool chat or the supplied-text transformation route. |

Do not treat a citation, a completed request, or an exact source match as a
claim-support score. The evaluation plan explains which checks are automatic,
which require reviewed labels, and how to handle changing live results.

## Persistence, caching and observability

Chainlit's data layer and the app's audit records are distinct persistence paths.
The Chainlit data layer stores thread/message history; the app can separately
persist queries, tool-call summaries and responses through repositories. The UI
constructs its controller with app query persistence enabled; direct service
callers can leave it disabled. Cache implementations use Redis when injected;
cache metadata can be recorded through the application repository. Search
failures are not cached by `SearchTool`.

When enabled, tracing records agent, model, tool and provider spans. Traces can
contain questions, prompts, retrieved material and answers; configure access
and retention accordingly. Tracing is diagnostic evidence, not a replacement
for tests or human relevance and claim-support review.
