"""Public research search tool."""

from __future__ import annotations

import logging
import math
import time
from urllib.parse import urlsplit

from pydantic import ValidationError

from indic_research_agent.services.cache_service import CacheService
from indic_research_agent.services.phoenix_tracing import set_span_output, trace_span
from indic_research_agent.services.progress_events import emit_agent_progress
from indic_research_agent.services.querykit_service import QueryKitService
from indic_research_agent.services.search_results import SearchResult
from indic_research_agent.tools.schemas import SearchToolInput, ToolSearchResult

logger = logging.getLogger(__name__)


class SearchTool:
    """Search public research providers through query-kit."""

    def __init__(
        self,
        querykit_service: QueryKitService | None = None,
        cache_service: CacheService | None = None,
        cache_ttl_seconds: int = 300,
    ) -> None:
        self._querykit_service = querykit_service or QueryKitService()
        self._cache_service = cache_service
        self._cache_ttl_seconds = cache_ttl_seconds

    async def run(self, input_data: SearchToolInput) -> list[ToolSearchResult]:
        cache_payload = input_data.model_dump(mode="json")
        search_summary = _search_summary(input_data)
        if self._cache_service is not None:
            cached = await self._cache_service.get_json("tool.search", cache_payload)
            if isinstance(cached, list):
                results = _normalize_results(cached, input_data.top_k)
                emit_agent_progress(
                    label="Search cache hit",
                    detail=(
                        f"{search_summary}; returned {len(results)} cached result(s)."
                    ),
                    step_type="retrieval",
                )
                return results

        logger.info("search.tool.start %s", search_summary)
        emit_agent_progress(
            label="Search started",
            detail=search_summary,
            step_type="retrieval",
        )
        start = time.perf_counter()
        provider_detail = (
            ",".join(input_data.providers)
            if input_data.providers
            else "configured providers"
        )
        emit_agent_progress(
            label="Search: public research",
            detail=(
                f"Running query-kit for {_quote(input_data.query)} "
                f"against {provider_detail}."
            ),
            step_type="retrieval",
        )
        try:
            with trace_span(
                "search.query_kit",
                kind="RETRIEVER",
                input_value={
                    "query": input_data.query,
                    "providers": input_data.providers,
                    "limit": input_data.top_k,
                    "since_year": input_data.since_year,
                },
                attributes={"retrieval.source": "query-kit"},
            ) as research_span:
                results = await self._querykit_service.search(
                    input_data.query,
                    providers=input_data.providers,
                    limit=input_data.top_k,
                    since_year=input_data.since_year,
                )
                if not results:
                    for fallback_query in _provider_friendly_queries(input_data.query):
                        emit_agent_progress(
                            label="Search: public research retry",
                            detail=(
                                "No public-provider results for "
                                f"{_quote(input_data.query)}; retrying "
                                f"with {_quote(fallback_query)}."
                            ),
                            step_type="retrieval",
                        )
                        results = await self._querykit_service.search(
                            fallback_query,
                            providers=input_data.providers,
                            limit=input_data.top_k,
                            since_year=input_data.since_year,
                        )
                        if results:
                            logger.info(
                                (
                                    "search.query_kit.retry_success "
                                    "original_query=%r retry_query=%r results=%s"
                                ),
                                input_data.query,
                                fallback_query,
                                len(results),
                            )
                            break
                tool_results = _normalize_results(results, input_data.top_k)
                set_span_output(research_span, [r.model_dump() for r in tool_results])
        except Exception as exc:
            logger.warning("search.querykit_failed error_type=%s", type(exc).__name__)
            emit_agent_progress(
                label="Search: public research failed",
                detail=(
                    f"{type(exc).__name__}. Unable to complete public-provider search."
                ),
                step_type="retrieval",
            )
            raise RuntimeError("public-provider search failed") from None

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "search.query_kit.end query=%r results=%s elapsed_ms=%.0f",
            input_data.query,
            len(results),
            elapsed_ms,
        )
        emit_agent_progress(
            label="Search: public research complete",
            detail=f"{len(results)} result(s) in {elapsed_ms:.0f} ms.",
            step_type="retrieval",
        )
        logger.info("search.tool.end results=%s %s", len(tool_results), search_summary)
        emit_agent_progress(
            label="Search complete",
            detail=f"Returning {len(tool_results)} result(s) for {search_summary}.",
            step_type="retrieval",
        )
        if self._cache_service is not None:
            await self._cache_service.set_json(
                "tool.search",
                cache_payload,
                [result.model_dump(mode="json") for result in tool_results],
                ttl_seconds=self._cache_ttl_seconds,
            )
        return tool_results


def _normalize_results(results: list, limit: int) -> list[ToolSearchResult]:
    normalized: list[ToolSearchResult] = []
    for raw in results[:100]:
        try:
            item = ToolSearchResult.model_validate(
                vars(raw) if isinstance(raw, SearchResult) else raw
            )
            if (
                not math.isfinite(item.score)
                or not item.document_id.strip()
                or not item.chunk_id.strip()
                or len(item.document_id) > 500
                or len(item.chunk_id) > 500
            ):
                continue
            source = _safe_url(item.source)
            metadata = {}
            for key in ("result_type", "provider", "venue"):
                value = item.metadata.get(key)
                if isinstance(value, str):
                    metadata[key] = _safe_text(value, 200)
            for key in ("authors", "providers"):
                value = item.metadata.get(key)
                if isinstance(value, list):
                    metadata[key] = [
                        _safe_text(v, 200) for v in value[:30] if isinstance(v, str)
                    ]
            for key in ("year", "since_year"):
                value = item.metadata.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    metadata[key] = value
            if source:
                metadata["url"] = source
            citation_id = f"S{len(normalized) + 1}"
            metadata["citation_id"] = citation_id
            normalized.append(
                item.model_copy(
                    update={
                        "title": _safe_text(item.title, 500) if item.title else None,
                        "source": source,
                        "snippet": _safe_text(item.snippet, 8000),
                        "citation_id": citation_id,
                        "metadata": metadata,
                    }
                )
            )
            if len(normalized) == limit:
                break
        except (ValidationError, TypeError, ValueError):
            logger.warning("search.invalid_result")
    return normalized


def _safe_text(value: str, limit: int) -> str:
    return "".join(c for c in value[:limit] if ord(c) >= 32 or c in "\n\t")


def _safe_url(value: str | None) -> str | None:
    if (
        not value
        or len(value) > 2048
        or any(c.isspace() or ord(c) < 32 or c == "\\" for c in value)
    ):
        return None
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme.lower() in {"http", "https"}
            and parsed.hostname
            and not parsed.username
            and not parsed.password
        ):
            return value
    except ValueError:
        pass
    return None


def _search_summary(input_data: SearchToolInput) -> str:
    providers = ",".join(input_data.providers or []) or "configured"
    since = f", since_year={input_data.since_year}" if input_data.since_year else ""
    return (
        f"query={_quote(input_data.query)}, top_k={input_data.top_k}, "
        f"providers={providers}{since}"
    )


def _provider_friendly_queries(query: str) -> list[str]:
    lower_query = query.casefold()
    fallbacks: list[str] = []

    def add(candidate: str) -> None:
        normalized_candidate = " ".join(candidate.split())
        if not normalized_candidate:
            return
        if normalized_candidate.casefold() == " ".join(query.split()).casefold():
            return
        if normalized_candidate not in fallbacks:
            fallbacks.append(normalized_candidate)

    if "hindi" in lower_query and "ocr" in lower_query:
        add("Hindi OCR")
    if "devanagari" in lower_query and "ocr" in lower_query:
        add("Devanagari OCR")
    if "indic" in lower_query and "ocr" in lower_query:
        add("Indic OCR")
    if "dataset" in lower_query:
        if "hindi" in lower_query and "ocr" in lower_query:
            add("Hindi OCR dataset")
        if "devanagari" in lower_query and "ocr" in lower_query:
            add("Devanagari OCR dataset")
    return fallbacks[:3]


def _quote(value: str) -> str:
    return f'"{_truncate(value, 160)}"'


def _truncate(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return f"{value[: max_chars - 3]}..."
