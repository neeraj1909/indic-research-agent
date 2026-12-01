# Configuration and operations

For installation and the first run, start with [Getting started](getting-started.md). This page explains the settings that affect operation. The authoritative defaults and validation are in [`config.py`](../../src/indic_research_agent/config.py); [`.env.example`](../../.env.example) is a starting point for local configuration. Never commit `.env`, API keys, passwords, browser cookies, or private traces.

## Where settings come from

`AppSettings` reads explicit constructor arguments first, then the process environment, then the `.env` file in the process working directory, then file secrets and defaults. **`OPENAI_API_KEY` is an exception:** the process environment value is deliberately ignored; supply the key privately in the project's `.env` or as an explicit `AppSettings` constructor value. A stale exported shell value therefore cannot override the project's key. Settings are cached per process; restart the application after changing configuration.

Docker Compose has a separate interpolation step: it reads the shell and project `.env` to construct its container environment. The Compose file also mounts the project `.env` read-only at `/app/.env`, which supplies the OpenAI key to the application. Do not print the rendered Compose configuration if it contains secrets.

## Model and retrieval

| Setting | Application default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | unset | Key read from `.env` for direct OpenAI generation and, by default, Decisions. |
| `OPENAI_MODEL` | `gpt-4.1-mini` | Generation model. |
| `OPENAI_TEMPERATURE`, `OPENAI_TIMEOUT_SECONDS`, `OPENAI_MAX_TOKENS`, `OPENAI_STREAMING` | `0.2`, `30`, `1200`, `true` | Generation controls; answers are checked before being shown to the user. |
| `DECISIONS_MODE` | `off` | `off`, `shadow`, or `active`; the optional route has its own live API calls. |
| `DECISIONS_MODEL` | `gpt-6-luna` | Model used for Decisions, where available to the configured account. |
| `DECISIONS_TIMEOUT_SECONDS`, `DECISIONS_MAX_CONCURRENCY` | `5`, `1` | Decision limits; allowed ranges are `(0, 10]` seconds and `1..8` calls. |
| `INDIC_DECISIONS_API_KEY` | unset | Optional separate Decisions credential; otherwise the configured OpenAI key is used. |
| `QUERY_KIT_PROVIDERS` | `pubmed,arxiv-web` | Comma-separated provider selection. `all` expands to the app's enabled provider set. |
| `QUERY_KIT_TIMEOUT_SECONDS` | `30` | Overall query-kit search time budget. |
| `QUERY_CLI_USER_AGENT` | see `.env.example` | Passed to query-kit through the process environment; identify your deployment responsibly. |

The app calls the direct `api.openai.com` endpoints for generation and Decisions. The transport does not inherit proxy or base-URL settings. Live requests may incur charges, and model or Decisions endpoint availability depends on the account.

The app permits PubMed, arXiv Web (`arxiv` is an alias), OpenReview, and ACL. Both Semantic Scholar variants are excluded from provider calls, even if old configuration, an alias, or `all` requests them. A provider can return no papers or fail independently; use the [evaluation guide](evaluation.md) to interpret results rather than expecting identical papers for every query.

## Database, cache, and login

`APP_DATABASE_URL` (or its fallback alias `DATABASE_URL`) selects the app's PostgreSQL database; the Python default uses local port 5432 and the `indic_research_agent` database. `REDIS_URL` defaults to `redis://localhost:6379/0`. `CHAINLIT_DATABASE_URL` independently configures Chainlit history and `CHAINLIT_DATABASE_SCHEMA` defaults to `chainlit`. Both use PostgreSQL async URLs (`postgresql+asyncpg://...`). The startup script applies Alembic migrations before starting Chainlit.

When Compose runs the app, `localhost` inside the app container refers to that container, not the host. Compose sets its app database and Redis URLs to service names `postgres` and `redis`; its default Chainlit URL also uses `postgres`. However, copying `.env.example` sets `CHAINLIT_DATABASE_URL` to a host-local URL, and Compose will interpolate that value. For a containerized app, set this value in `.env` to the corresponding `postgres` service URL, or supply an equivalent Compose override. For an app running on the host, use a reachable host URL instead. Do not point integration tests at either database or Redis containing data you need: their fixtures drop tables and flush the selected Redis database. See [Contributing](contributing.md) for isolated test instructions.

`CHAINLIT_AUTH_ENABLED` defaults to `true`, and `CHAINLIT_AUTH_SECRET`, `CHAINLIT_AUTH_USERNAME`, and `CHAINLIT_AUTH_PASSWORD` configure the local password login. The example secret and credentials are for local testing only. Replace them before any non-local deployment and use an appropriate identity solution for your environment. Setting `CHAINLIT_AUTH_ENABLED=false` makes this password callback reject credentials; it should not be assumed to provide anonymous login. Chainlit message and thread history and application audit data have separate persistence paths; binary uploads need separate storage to be durable.

## Optional services

- **Phoenix tracing:** `PHOENIX_ENABLED` defaults to `false` in Python, but `.env.example` and Compose enable it. Set it explicitly for your environment. `PHOENIX_COLLECTOR_ENDPOINT` defaults to `http://10.20.30.1:16006`, and the default protocol is `http/protobuf`. Traces can include queries, prompts, retrieved material and outputs; send them only to a collector you trust and manage retention/access accordingly. A failed tracing setup is logged and does not by itself stop the app.
- **Browser cookie sync:** `BROWSER_COOKIE_JAR_ENABLED` defaults to `true`; Compose's startup script starts a watcher. It uses an already-running browser at `BROWSER_CDP_ENDPOINT` (alias `CDP_ENDPOINT`) and does not launch one. With no configured endpoint, there is no browser to synchronize. The local jar path defaults to `tmp/browser-cookie-jar/cookies.local.json`; Compose uses a named volume at `/data/browser-cookies/cookies.json`. Cookie files contain credentials: restrict access and do not share or commit them. Disable the watcher when it is not needed. See the [README cookie synchronization section](../../README.md#authorized-browser-cookie-synchronization).

## Troubleshooting

- **OpenAI 401:** verify the privately configured project `.env` key and account access without printing it; exporting another `OPENAI_API_KEY` does not replace that setting. Check model and Decisions access separately.
- **No search results:** inspect the submitted search terms, provider progress and timeout; an empty search is not proof the topic has no literature. Try a concise keyword query. A surfaced provider failure is distinct from a successful empty search, but a provider that hides its own failure can still look empty.
- **Compose database connection error:** check whether a host-local `CHAINLIT_DATABASE_URL` was passed into the app container, and confirm the PostgreSQL service is healthy. Do not print credential-bearing URLs in shared logs.
- **GHCR build fails behind a broken inherited proxy:** when direct registry access is allowed, remove proxy variables for that build process only; the [README Docker section](../../README.md#2-start-the-full-stack-with-docker) gives the command. Do not change global proxy configuration as a troubleshooting shortcut.
- **Missing traces:** verify `PHOENIX_ENABLED`, collector reachability and application logs. Tracing is disabled under pytest.
