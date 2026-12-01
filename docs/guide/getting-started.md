# Getting started

This guide starts a local copy of the research agent and shows how to verify it
without putting an existing database or Redis cache at risk. Commands are run
from the repository root unless stated otherwise.

## What you need

- Python 3.12, Git, and [`uv`](https://docs.astral.sh/uv/).
- Docker with Compose to run PostgreSQL, Redis, and the containerized app.
- Network access to install the locked dependencies, including query-kit from
  GitHub. Live research also needs provider access and an OpenAI API key with
  access to the configured model. Live OpenAI calls can incur charges.

A live key and Docker are not needed for the offline unit and evaluation checks.

## Install and configure

```bash
git clone https://github.com/neeraj1909/indic-research-agent.git
cd indic-research-agent
uv sync
```

If you do not already have `.env`, copy the template and edit it privately:

```bash
cp .env.example .env
```

Do not run that copy command over an existing `.env`: it would overwrite local
configuration. Set `OPENAI_API_KEY` in the project `.env` for live generation.
The application intentionally ignores an inherited environment variable with the
same name, so changing only the shell variable will not replace the project
key. Do not paste keys into commands, logs, issue reports, or chat. `.env` is
gitignored, but you should still check changes before committing.

The template uses `pubmed,arxiv-web`; the application filters out both Semantic
Scholar variants even if an old configuration or `all` requests them. The
optional Decisions route is off in the template. The template also enables
Phoenix and browser-cookie synchronization; set `PHOENIX_ENABLED=false` and
`BROWSER_COOKIE_JAR_ENABLED=false` if you do not need those integrations.
Cookie jars can contain credentials and should never be committed or shared.
See [`.env.example`](../../.env.example) for settings and the
[README configuration section](../../README.md#configuration) for details.

The template's `test` / `test1234` login and development signing secret are for
local use only. Set private credentials and a strong `CHAINLIT_AUTH_SECRET`
before exposing the service. Compose publishes ports 8000, 5432, and 6379 on
the host, so check that they are free and appropriate for your network first.

## Run the application

### Entire stack in Docker

```bash
CHAINLIT_DATABASE_URL=postgresql+asyncpg://postgres:postgres@postgres:5432/indic_research_agent \
  docker compose up --build
```

Open <http://localhost:8000> and sign in with the credentials configured in
`.env`. The container runs Alembic migrations before starting Chainlit. Compose
mounts the project `.env` read-only. Stop the foreground stack with Ctrl+C;
PostgreSQL data persists in the Compose volume. `docker compose down -v`
removes named volumes and their data, so use it only when that is intended.
The command supplies the Compose service hostname for Chainlit persistence:
the template's `localhost` URL is for an app running on the host. If you use
an external database, supply its container-reachable URL instead. This setting
is process-local and does not change `.env`.

If the build cannot fetch its GHCR base image because of a broken inherited
proxy, and direct registry access is allowed, retry with proxy settings removed
for that command only:

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy docker compose build app
CHAINLIT_DATABASE_URL=postgresql+asyncpg://postgres:postgres@postgres:5432/indic_research_agent \
  docker compose up
```

Do not remove proxy settings globally. A registry error can have other causes;
inspect the actual error before applying this workaround.

### App on the host

For development with hot reload, start only the supporting services and run
migrations against the local URLs from `.env`:

```bash
docker compose up -d postgres redis
uv run alembic upgrade head
uv run chainlit run src/indic_research_agent/ui/chainlit_app.py -w
```

The default local URLs point to PostgreSQL on `localhost:5432` and Redis on
`localhost:6379`; adapt them if your services run elsewhere. Migrations change
the target database, so verify `APP_DATABASE_URL` before running them. The
container uses service hostnames (`postgres`, `redis`) instead of `localhost`.

## Verify changes

First run the checks that do not require external services:

```bash
uv run ruff format --check .
uv run ruff check .
timeout 60 uv run pytest -m unit --no-cov
uv run python scripts/evaluate_scholarly_offline.py --output /tmp/scholarly-offline.json
uv run python scripts/evaluate_trajectory.py --output /tmp/trajectory-evaluation.json
```

The evaluation scripts exercise the actual graph using controlled inputs and
responses. They test behavior, not real-world relevance or claim support; see
the [evaluation plan](../evaluations/scholarly-evaluation-plan.md).

### Integration and end-to-end tests use disposable data stores

**The integration fixtures drop application tables and flush the selected Redis
database.** Never point them at a database or Redis DB containing data you need.
For example, the following starts new, disposable containers with distinct
names, ports and no persistent volumes. The commands fail rather than reuse an
existing container if either name is already taken; choose other free ports if
15432 or 16379 is already in use.

```bash
docker run -d --rm --name indic-docs-test-postgres \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=indic_test \
  -p 127.0.0.1:15432:5432 postgres:18-alpine
docker run -d --rm --name indic-docs-test-redis \
  -p 127.0.0.1:16379:6379 redis:7-alpine
```

Wait until `docker exec indic-docs-test-postgres pg_isready -U postgres -d indic_test`
succeeds, then run:

```bash
env APP_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:15432/indic_test \
  REDIS_URL=redis://localhost:16379/0 \
  uv run pytest -m integration

env APP_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:15432/indic_test \
  REDIS_URL=redis://localhost:16379/0 \
  uv run pytest -m e2e --ignore=tests/e2e/test_chainlit_auth_persistence.py
```

This command excludes the HTTP authentication test so it cannot contact an
unrelated app at its default `http://localhost:8000`. To include that test,
run the full E2E suite with `CHAINLIT_BASE_URL` explicitly set to an isolated
running app configured with the test login. It skips when no app is reachable;
a skip does not verify the UI. Inspect pytest's pass/skip counts. The
separate graph-stack smoke uses controlled model and provider responses, not a
live OpenAI call. Live checks should be labeled separately.

When finished, stop only these disposable containers:

```bash
docker stop indic-docs-test-postgres indic-docs-test-redis
```

## Troubleshooting

- **OpenAI 401:** check the project `.env` key and whether it is valid for the
  intended account and model. The inherited `OPENAI_API_KEY` is ignored. Never
  print the key while diagnosing it.
- **No papers or a provider error:** check configured providers and network
  access. Different queries and repeated searches can return different papers.
  The agent can abstain when no usable sources are returned. Isolate provider
  problems in the order in [AGENTS.md](../../AGENTS.md): provider contract,
  standalone query-kit, application adapter, then Docker/UI.
  For arXiv proxy timeouts, see [arXiv troubleshooting](arxiv-troubleshooting.md).
- **Connection refused on PostgreSQL or Redis:** confirm the target URLs, port
  bindings, and service health. Host processes use `localhost`; app containers
  use Compose service names.
- **Tests report skips:** inspect the pytest summary. Missing service variables
  or an unreachable app can skip integration or E2E checks rather than prove
  that those paths work.
- **Auth or tracing configuration:** compare local values with `.env.example`.
  Do not include authentication values or private trace data in reports.
