# Architecture

`indic-research-agent` uses keyword-first public-provider search. BM25 is an
allowed retrieval policy, not a local index implemented by this application.
See the [architecture guide](guide/architecture.md) for the current request
flow, configuration boundaries, and limitations.

## Runtime Flow

```text
Chainlit UI
  -> authenticated Chainlit user session
  -> Chainlit SQLAlchemy data layer (Postgres schema: chainlit)
  -> ChatController
  -> AgentService stream events
  -> LangGraph graph
  -> direct OpenAI chat model
  -> SearchTool / QueryKitService
  -> query-kit public providers
  -> Phoenix/OpenTelemetry traces for agent, LLM, tool, and query-kit spans
```

## Module Map

| Path | Responsibility |
| --- | --- |
| `src/indic_research_agent/config.py` | Environment-backed settings. |
| `src/indic_research_agent/ui/` | Chainlit adapter only. |
| `src/indic_research_agent/controllers/` | UI-facing workflow controllers. |
| `src/indic_research_agent/services/` | Application orchestration, Phoenix tracing, and external service adapters. |
| `src/indic_research_agent/agent/` | LangGraph state, prompts, model factory, graph construction. |
| `src/indic_research_agent/tools/` | Typed public research search tool. |
| `src/indic_research_agent/models/` | SQLAlchemy models, added in Phase 3. |
| `src/indic_research_agent/repositories/` | Persistence repositories, added in Phase 3. |

## Prompt and Retrieval Policy

The main system prompt lives in `src/indic_research_agent/agent/prompts.py` and
is prepended by `build_agent_graph()`. It specializes the assistant for
Indic-language and India-focused research, asks the model to use search before
factual research answers, cites source identifiers, and logs only a prompt
version/hash for verification.

The project must not use embeddings or vector databases in the initial
implementation. Retrieval quality should be improved with:

- Keyword-first provider selection and query formulation.
- Query rewriting or expansion when logged and testable.
- Cache-aware search.

The direct dependency guard in `tests/unit/test_no_vector_dependencies.py`
prevents common vector and embedding packages from being added directly.

## Current Limits

- Local document ingestion and local document search are not implemented.
- Query-kit public provider calls have an overall timeout budget and UI/Phoenix progress events; provider-specific retries are best-effort.
- Live generation calls require `OPENAI_API_KEY` and use the direct OpenAI API.
- Chainlit SQLAlchemy persistence stores text messages, steps, and thread
  metadata/history in the `chainlit` Postgres schema. Binary elements/uploads
  need a storage provider and are not durable in this app yet.
- Redis is used for app/tool caching only. Chainlit serves browser traffic over
  `/ws/socket.io`, but Chainlit 2.11.1 initializes Socket.IO with
  `socketio.AsyncServer(..., async_mode="asgi")` and no `AsyncRedisManager`.
  Keep the Compose app as a single replica unless a later architecture change
  adds sticky sessions, WebSocket-only transport, or an upstream-supported Redis
  Socket.IO manager.

## Commands

```bash
uv sync
uv run python -m indic_research_agent.agent.llm --smoke
uv run ruff format . && uv run ruff check --fix .
timeout 60 uv run pytest -m unit --no-cov
uv run chainlit run src/indic_research_agent/ui/chainlit_app.py -w
```

