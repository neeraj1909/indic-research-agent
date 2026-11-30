from __future__ import annotations

import pytest
from pydantic import ValidationError

from indic_research_agent.services.search_results import SearchResult
from indic_research_agent.tools.schemas import SearchToolInput
from indic_research_agent.tools.search import SearchTool

pytestmark = pytest.mark.unit


class FakeQueryKitService:
    def __init__(self) -> None:
        self.calls = []

    async def search(self, query, *, providers=None, limit=5, since_year=None):
        self.calls.append(query)
        return [
            SearchResult(
                document_id="query-kit:1",
                chunk_id="abstract",
                score=1.0,
                title=f"Research result for {query}",
                source="https://example.test/research",
                snippet="External research abstract.",
                metadata={"providers": providers, "since_year": since_year},
            )
        ][:limit]


class EmptyThenFallbackQueryKitService:
    def __init__(self) -> None:
        self.calls = []

    async def search(self, query, *, providers=None, limit=5, since_year=None):
        self.calls.append(query)
        if query == "Hindi OCR":
            return [
                SearchResult(
                    document_id="query-kit:fallback",
                    chunk_id="abstract",
                    score=1.0,
                    title="Hindi OCR fallback source",
                    source="https://example.test/hindi-ocr",
                    snippet="A full public abstract for a Hindi OCR source.",
                    metadata={"provider": "PubMed"},
                )
            ]
        return []


class FailingQueryKitService:
    async def search(self, query, *, providers=None, limit=5, since_year=None):
        raise TimeoutError("public providers timed out")


def test_search_tool_input_rejects_removed_local_source_mode() -> None:
    assert "source" not in SearchToolInput.model_fields

    with pytest.raises(ValidationError):
        SearchToolInput(query="keyword retrieval", **{"source": "local"})


@pytest.mark.asyncio
async def test_search_tool_returns_querykit_results() -> None:
    querykit_service = FakeQueryKitService()
    tool = SearchTool(querykit_service)

    results = await tool.run(
        SearchToolInput(
            query="xai nlp",
            providers=["arxiv"],
            since_year=2024,
        )
    )

    assert results[0].document_id == "query-kit:1"
    assert results[0].citation_id == "S1"
    assert results[0].metadata["citation_id"] == "S1"
    assert results[0].metadata["providers"] == ["arxiv"]
    assert querykit_service.calls == ["xai nlp"]


@pytest.mark.asyncio
async def test_search_tool_retries_public_search_with_provider_friendly_query() -> None:
    querykit_service = EmptyThenFallbackQueryKitService()
    tool = SearchTool(querykit_service)

    results = await tool.run(
        SearchToolInput(
            query=(
                "Find one recent source on Hindi OCR datasets and answer in two bullets"
            ),
            providers=[
                "semantic-scholar",
                "semantic-scholar-web",
                "pubmed",
                "arxiv-web",
            ],
            since_year=2020,
        )
    )

    assert results[0].document_id == "query-kit:fallback"
    assert querykit_service.calls == [
        "Find one recent source on Hindi OCR datasets and answer in two bullets",
        "Hindi OCR",
    ]


@pytest.mark.asyncio
async def test_search_tool_reports_failure_when_querykit_fails() -> None:
    tool = SearchTool(FailingQueryKitService())

    with pytest.raises(RuntimeError, match="public-provider search failed"):
        await tool.run(SearchToolInput(query="Hindi OCR"))


def test_search_query_boundaries_preserve_multilingual_input() -> None:
    assert SearchToolInput(query="  हिंदी OCR  ").query == "हिंदी OCR"
    for query in ("  ", "x" * 2001):
        with pytest.raises(ValidationError):
            SearchToolInput(query=query)


@pytest.mark.asyncio
async def test_search_sanitizes_provider_results_and_skips_malformed_items() -> None:
    class UntrustedService:
        async def search(self, *args, **kwargs):
            return [
                SearchResult(
                    document_id="bad", chunk_id="x", score=float("nan"), snippet="bad"
                ),
                SearchResult(
                    document_id="safe",
                    chunk_id="abstract",
                    score=1.0,
                    title="t" * 1000,
                    source="javascript:alert(1)",
                    snippet="s" * 20000,
                    metadata={
                        "url": "javascript:alert(1)",
                        "provider": "arxiv",
                        "secret": "do not expose",
                        "authors": ["a" * 1000] * 100,
                    },
                ),
            ]

    results = await SearchTool(UntrustedService()).run(
        SearchToolInput(query="research")
    )

    assert len(results) == 1
    assert results[0].source is None
    assert "url" not in results[0].metadata
    assert "secret" not in results[0].metadata
    assert len(results[0].title) <= 500
    assert len(results[0].snippet) <= 8000
    assert len(results[0].metadata["authors"]) <= 30
    assert len(results[0].metadata["authors"][0]) <= 200
    assert results[0].citation_id == "S1"


@pytest.mark.asyncio
async def test_failed_search_is_not_cached() -> None:
    class Cache:
        def __init__(self):
            self.values = []

        async def get_json(self, *args):
            return None

        async def set_json(self, *args, **kwargs):
            self.values.append(args)

    cache = Cache()
    with pytest.raises(RuntimeError, match="public-provider search failed"):
        await SearchTool(FailingQueryKitService(), cache).run(
            SearchToolInput(query="research")
        )
    assert cache.values == []


@pytest.mark.asyncio
async def test_cached_results_also_obey_result_guards() -> None:
    class Cache:
        async def get_json(self, *args):
            return [
                {"document_id": "invalid"},
                {
                    "document_id": "cached",
                    "chunk_id": "abstract",
                    "score": 1,
                    "title": "Cached",
                    "source": "https://user:password@example.test/paper",
                    "snippet": "Abstract",
                    "metadata": {"url": "javascript:alert(1)"},
                },
            ]

    service = FakeQueryKitService()
    results = await SearchTool(service, Cache()).run(SearchToolInput(query="research"))
    assert service.calls == []
    assert len(results) == 1
    assert results[0].source is None
    assert "url" not in results[0].metadata
    assert results[0].citation_id == "S1"


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [42, True, "invalid", {"bad": "data"}])
async def test_malformed_cache_payload_is_ignored(cached) -> None:
    class Cache:
        async def get_json(self, *args):
            return cached

        async def set_json(self, *args, **kwargs):
            pass

    service = FakeQueryKitService()
    results = await SearchTool(service, Cache()).run(SearchToolInput(query="research"))
    assert service.calls == ["research"]
    assert results[0].document_id == "query-kit:1"
