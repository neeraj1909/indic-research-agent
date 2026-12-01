# Troubleshoot arXiv search timeouts

On 2026-12-03, the `arxiv-web` request timed out through this machine's
inherited proxy, while the same direct HTTPS request returned HTTP 200. With an
arXiv-only, process-local proxy exclusion, query-kit's `arxiv-web` CLI and this
app's `QueryKitService` each returned three results for `Hindi OCR`. The
query-kit suite passed 85 tests. This is a diagnosis for that environment,
not proof that every arXiv timeout is caused by a proxy.

## Check the provider

Query-kit is a separate checkout. The following preserves the shell's current
uppercase and lowercase exclusions while adding `arxiv.org` to the two
variables used by common HTTP clients. It applies only to this command:

```bash
cd ~/Code/query-kit
arxiv_no_proxy="${NO_PROXY:+${NO_PROXY},}${no_proxy:+${no_proxy},}arxiv.org"
env NO_PROXY="$arxiv_no_proxy" no_proxy="$arxiv_no_proxy" \
  uv run query-cli search 'Hindi OCR' --provider arxiv-web --limit 3 --format json
```

To check the research-agent adapter separately, run from its checkout:

```bash
cd ~/Code/indic-research-agent
arxiv_no_proxy="${NO_PROXY:+${NO_PROXY},}${no_proxy:+${no_proxy},}arxiv.org"
env NO_PROXY="$arxiv_no_proxy" no_proxy="$arxiv_no_proxy" uv run python - <<'PY'
import asyncio
from indic_research_agent.services.querykit_service import QueryKitService

async def main():
    results = await QueryKitService().search(
        'Hindi OCR', providers=['arxiv-web'], limit=3
    )
    print(f'arxiv-web results: {len(results)}')

asyncio.run(main())
PY
```

For a host-run app, apply the same scoped environment to the launch command:

```bash
cd ~/Code/indic-research-agent
arxiv_no_proxy="${NO_PROXY:+${NO_PROXY},}${no_proxy:+${no_proxy},}arxiv.org"
env NO_PROXY="$arxiv_no_proxy" no_proxy="$arxiv_no_proxy" \
  uv run chainlit run src/indic_research_agent/ui/chainlit_app.py -w
```

Host startup and database prerequisites are in [getting started](getting-started.md).
This does not edit shell settings, the app's `.env`, or query-kit's transport.
`arxiv.org` also covers its subdomains in the tested HTTP client's proxy
matching. Configure only domains that are actually intended to connect
directly.

**Proxy policy:** A direct connection sends the search query to arXiv outside
the proxy. Use this workaround only when that direct route is permitted by your
network policy; an organization may require a functioning proxy instead. Never
print proxy URLs or credentials when collecting diagnostics. If the direct
request also fails, inspect DNS, network access, and arXiv's response separately
before changing code.

Container networking can differ from host networking, and Compose does not
currently declare these proxy variables. The host checks above do not establish
container behavior. Docker rebuild, container configuration and end-to-end
validation are outstanding and should be checked in the planned session.
