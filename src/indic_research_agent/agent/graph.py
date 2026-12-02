"""LangGraph agent construction."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import time
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from indic_research_agent.agent.citations import (
    assign_run_citations,
    citation_ids_from_answer,
    has_malformed_citation,
)
from indic_research_agent.agent.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    prompt_fingerprint,
)
from indic_research_agent.agent.state import AgentState
from indic_research_agent.services.phoenix_tracing import (
    llm_attributes,
    set_span_attributes,
    set_span_output,
    tool_attributes,
    trace_span,
)
from indic_research_agent.tools.schemas import SearchToolInput
from indic_research_agent.tools.search import SearchTool

logger = logging.getLogger(__name__)

_NO_EVIDENCE_ANSWER = (
    "No retrieved sources were available for this answer. "
    "The search may have returned no results or encountered an error; "
    "try a different query or check provider availability.\n\n"
    "Sources: none retrieved"
)
_INVALID_CITATIONS_ANSWER = (
    "I could not produce an answer with verifiable source identifiers and links from "
    "the retrieved results. Please retry the search or inspect the sources."
)


def _source_footer_offset(answer: str) -> int | None:
    """Find a source heading outside fenced Markdown code blocks."""
    offset = 0
    fence: tuple[str, int] | None = None
    for line in answer.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            run = marker.group(1)
            if fence is None:
                fence = (run[0], len(run))
            elif run[0] == fence[0] and len(run) >= fence[1]:
                fence = None
        elif fence is None and re.match(
            r"(?i)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?(?:sources?|स्रोत)[ \t]*"
            r"(?::[ \t]*(?:\*\*)?|\*\*[ \t]*:|(?:\*\*)?[ \t]*(?:\n|$))",
            line,
        ):
            return offset
        offset += len(line)
    return None


def _guard_research_answer(answer: str, retrieved_context: list[str]) -> str:
    """Check IDs and URLs structurally; this cannot establish claim support."""
    allowed: set[str] = set()
    allowed_urls: set[str] = set()
    source_entries: dict[str, tuple[str, str | None]] = {}
    for payload in retrieved_context:
        try:
            items = json.loads(payload)
        except (TypeError, ValueError):
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                citation_id = item.get("citation_id")
                if isinstance(citation_id, str) and re.fullmatch(
                    r"S[1-9][0-9]*", citation_id
                ):
                    allowed.add(citation_id)
                    source = item.get("source")
                    if isinstance(source, str) and source.startswith(
                        ("http://", "https://")
                    ):
                        allowed_urls.add(source)
                    else:
                        source = None
                    title = item.get("title")
                    title = " ".join(title.split()) if isinstance(title, str) else ""
                    source_entries[citation_id] = (title[:500] or "Source", source)
    if not allowed:
        return _NO_EVIDENCE_ANSWER
    footer = _source_footer_offset(answer)
    body = answer[:footer].rstrip() if footer is not None else answer.rstrip()
    references = set(citation_ids_from_answer(body))
    all_references = set(citation_ids_from_answer(answer))
    urls = {
        match.rstrip(".,;:!?")
        for match in re.findall(r'https?://[^\s<>\[\](){\}"\']+', answer)
    }
    if (
        not references
        or not all_references.issubset(allowed)
        or has_malformed_citation(answer)
        or not urls.issubset(allowed_urls)
    ):
        return _INVALID_CITATIONS_ANSWER
    # Model-written footers can invent source metadata or repeat instructions
    # from retrieved text. Reconstruct the footer from cited tool metadata.
    lines = []
    for citation_id in sorted(references, key=lambda value: int(value[1:])):
        title, source = source_entries[citation_id]
        title = re.sub(r"([\\`*_\[\]()!#|])", r"\\\1", html.escape(title, quote=False))
        lines.append(
            f"[{citation_id}] {title}" + (f" — {html.escape(source)}" if source else "")
        )
    return f"{body}\n\nSources:\n" + "\n".join(lines)


def build_agent_graph(
    model: Any,
    *,
    search_tool: SearchTool,
    max_tool_calls: int = 6,
    system_prompt: str = SYSTEM_PROMPT,
):
    """Build the LangGraph tool-calling loop."""

    if max_tool_calls < 0:
        raise ValueError("max_tool_calls must be non-negative")

    langchain_tools = _create_langchain_tools(search_tool)
    system_prompt_version = (
        PROMPT_VERSION if system_prompt == SYSTEM_PROMPT else "custom"
    )
    system_prompt_hash = prompt_fingerprint(system_prompt)
    bound_model = (
        model.bind_tools(langchain_tools) if hasattr(model, "bind_tools") else model
    )

    async def call_model(state: AgentState) -> dict[str, Any]:
        tool_call_count = state.get("tool_call_count", 0)
        tool_budget_exhausted = tool_call_count >= max_tool_calls
        messages = _with_system_prompt(
            state.get("messages", []),
            system_prompt=system_prompt,
        )
        if tool_budget_exhausted:
            messages = _with_final_synthesis_instruction(messages)
        active_model = model if tool_budget_exhausted else bound_model
        start = time.perf_counter()
        logger.info(
            (
                "agent.llm.start messages=%s tool_calls=%s tools_enabled=%s "
                "system_prompt_version=%s system_prompt_hash=%s"
            ),
            len(messages),
            tool_call_count,
            not tool_budget_exhausted,
            system_prompt_version,
            system_prompt_hash,
        )
        _emit_custom(
            {
                "event": "agent.llm.start",
                "messages": len(messages),
                "tool_call_count": tool_call_count,
                "label": "Final synthesis"
                if tool_budget_exhausted or tool_call_count
                else "LLM call",
            }
        )
        with trace_span(
            "agent.llm",
            kind="LLM",
            input_value=_messages_to_trace_payload(messages),
            attributes={
                **llm_attributes(
                    model_name=_model_name(active_model),
                    invocation_parameters={
                        "streaming": getattr(active_model, "streaming", None),
                        "temperature": getattr(active_model, "temperature", None),
                        "max_tokens": getattr(active_model, "max_tokens", None),
                    },
                ),
                "agent.system_prompt_version": system_prompt_version,
                "agent.system_prompt_hash": system_prompt_hash,
                "agent.tool_call_count": tool_call_count,
                "agent.tools_enabled": not tool_budget_exhausted,
                "agent.tool_budget_exhausted": tool_budget_exhausted,
            },
        ) as llm_span:
            response = await _ainvoke(active_model, messages)
            if tool_budget_exhausted and _tool_calls(response):
                response = AIMessage(
                    content=_message_content(response).strip()
                    or _fallback_answer(state.get("retrieved_context", []))
                )
            set_span_output(llm_span, _message_to_trace_payload(response))
        elapsed = time.perf_counter() - start
        requested_tool_calls = len(_tool_calls(response))
        logger.info(
            "agent.llm.end elapsed_seconds=%.2f requested_tool_calls=%s",
            elapsed,
            requested_tool_calls,
        )
        _emit_custom(
            {
                "event": "agent.llm.end",
                "latency_ms": elapsed * 1000,
                "requested_tool_calls": requested_tool_calls,
            }
        )
        update: dict[str, Any] = {"messages": [response]}
        if not _tool_calls(response):
            final_answer = _message_content(response).strip()
            if not final_answer:
                final_answer = _fallback_answer(state.get("retrieved_context", []))
            if tool_call_count:
                final_answer = _guard_research_answer(
                    final_answer, state.get("retrieved_context", [])
                )
            if final_answer != _message_content(response):
                response = AIMessage(content=final_answer)
                update["messages"] = [response]
            update["final_answer"] = final_answer
            _emit_custom(
                {
                    "event": "agent.answer.finalized",
                    "answer_chars": len(final_answer),
                }
            )
        return update

    async def call_tools(state: AgentState) -> dict[str, Any]:
        last_message = state["messages"][-1]
        tool_messages: list[ToolMessage] = []
        retrieved_context = list(state.get("retrieved_context", []))
        requested_calls = _tool_calls(last_message)
        remaining_admissions = max(0, max_tool_calls - state.get("tool_call_count", 0))
        admitted_calls = 0
        for tool_call in requested_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})
            result: Any = None
            error: str | None = None
            start = time.perf_counter()
            logger.info("agent.tool.start name=%s args=%s", tool_name, tool_args)
            _emit_custom(
                {
                    "event": "agent.tool.start",
                    "name": tool_name,
                    "tool_call_id": tool_call.get("id"),
                    "args": tool_args,
                    "args_summary": _summarize_mapping(tool_args),
                }
            )
            with trace_span(
                f"tool.{tool_name}",
                kind="RETRIEVER" if tool_name == "search" else "TOOL",
                input_value=tool_args,
                attributes=tool_attributes(name=tool_name, parameters=tool_args),
            ) as tool_span:
                if admitted_calls >= remaining_admissions:
                    error = "tool-call budget exhausted"
                    payload = _tool_error_payload(error)
                    set_span_output(tool_span, {"error": error})
                else:
                    admitted_calls += 1
                    if tool_name != "search":
                        error = "unknown tool"
                        payload = _tool_error_payload(error)
                        set_span_output(tool_span, {"error": error})
                    else:
                        try:
                            validated_args = SearchToolInput.model_validate(tool_args)
                        except ValidationError:
                            error = "invalid arguments"
                            payload = _tool_error_payload(error)
                            set_span_output(tool_span, {"error": error})
                        else:
                            try:
                                result = await search_tool.run(validated_args)
                            except Exception:
                                error = "search invocation failed"
                                payload = f"Tool call failed: {error}"
                                set_span_output(tool_span, {"error": error})
                            else:
                                result = assign_run_citations(result, retrieved_context)
                                tool_result_metadata = _tool_result_metadata(result)
                                set_span_attributes(
                                    tool_span, _tool_result_attributes(result)
                                )
                                set_span_output(
                                    tool_span,
                                    {
                                        "summary": _summarize_tool_result(result),
                                        "metadata": tool_result_metadata,
                                        "results": _tool_result_trace_payload(result),
                                    },
                                )
                                payload = _dump_tool_payload(result)
            elapsed = time.perf_counter() - start
            logger.info(
                "agent.tool.end name=%s elapsed_seconds=%.2f",
                tool_name,
                elapsed,
            )

            _emit_custom(
                {
                    "event": "agent.tool.end",
                    "name": tool_name,
                    "tool_call_id": tool_call.get("id"),
                    "args": tool_args,
                    "latency_ms": elapsed * 1000,
                    "result_summary": (
                        _summarize_tool_result(result) if error is None else payload
                    ),
                    "result_metadata": (
                        _tool_result_metadata(result) if error is None else {}
                    ),
                }
            )
            if tool_name == "search" and error is None:
                retrieved_context.append(payload)
            tool_messages.append(
                ToolMessage(
                    content=payload,
                    tool_call_id=tool_call["id"],
                    name=tool_name,
                )
            )

        return {
            "messages": tool_messages,
            "tool_call_count": min(
                max_tool_calls,
                state.get("tool_call_count", 0) + admitted_calls,
            ),
            "retrieved_context": retrieved_context,
        }

    def route_after_model(state: AgentState) -> str:
        if state.get("tool_call_count", 0) >= max_tool_calls:
            return END
        last_message = state["messages"][-1]
        return "tools" if _tool_calls(last_message) else END

    graph = StateGraph(AgentState)
    graph.add_node("llm", call_model)
    graph.add_node("tools", call_tools)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route_after_model, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")
    return graph.compile()


def _create_langchain_tools(search_tool: SearchTool):
    async def search(
        query: str,
        top_k: int = 5,
        providers: list[str] | None = None,
        since_year: int | None = None,
    ) -> list[dict[str, object]]:
        """Search public research providers through query-kit."""

        results = await search_tool.run(
            SearchToolInput(
                query=query,
                top_k=top_k,
                providers=providers,
                since_year=since_year,
            )
        )
        return [result.model_dump() for result in results]

    return [
        StructuredTool.from_function(
            coroutine=search,
            name="search",
            description=search.__doc__ or "",
            args_schema=SearchToolInput,
        )
    ]


async def _ainvoke(model: Any, messages: list[BaseMessage]) -> BaseMessage:
    if hasattr(model, "ainvoke"):
        return await model.ainvoke(messages)
    return await asyncio.to_thread(model.invoke, messages)


def _with_system_prompt(
    messages: list[BaseMessage],
    *,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[BaseMessage]:
    non_system_messages = [
        message for message in messages if not isinstance(message, SystemMessage)
    ]
    return [SystemMessage(content=system_prompt), *non_system_messages]


def _with_final_synthesis_instruction(messages: list[BaseMessage]) -> list[BaseMessage]:
    return [
        *messages,
        HumanMessage(
            content=(
                "The tool-call budget is exhausted. Do not call any tools. "
                "Write the best possible final answer now using only the retrieved "
                "tool results already present in this conversation. If the tool "
                "results are empty or all providers failed, still answer with a "
                "clear limitation message: `No retrieved sources were available "
                "for this answer`, briefly explain that retrieval returned no "
                "usable evidence, and finish with `Sources: none retrieved`."
            )
        ),
    ]


def _fallback_answer(retrieved_context: list[str] | None) -> str:
    if _has_any_retrieved_items(retrieved_context or []):
        return (
            "I retrieved evidence, but the final synthesis model returned an empty "
            "answer. Please retry the question; the retrieved sources are available "
            "in the request trace for debugging."
        )
    return (
        "No retrieved sources were available for this answer. The search tools "
        "returned no usable evidence before the response was finalized. Try a "
        "shorter provider-friendly query or check public-provider availability.\n\n"
        "Sources: none retrieved"
    )


def _has_any_retrieved_items(retrieved_context: list[str]) -> bool:
    for payload in retrieved_context:
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            if payload.strip() and payload.strip() != "[]":
                return True
            continue
        if isinstance(parsed, list) and parsed:
            return True
        if isinstance(parsed, dict) and parsed:
            return True
    return False


def _tool_calls(message: BaseMessage) -> list[dict[str, Any]]:
    if isinstance(message, AIMessage):
        return list(message.tool_calls)
    return list(getattr(message, "tool_calls", []) or [])


def _message_content(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return json.dumps(content)


def _messages_to_trace_payload(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    return [_message_to_trace_payload(message) for message in messages]


def _message_to_trace_payload(message: BaseMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": getattr(message, "type", message.__class__.__name__),
        "content": _message_content(message),
    }
    tool_calls = _tool_calls(message)
    if tool_calls:
        payload["tool_calls"] = tool_calls
    if isinstance(message, ToolMessage):
        payload["tool_call_id"] = message.tool_call_id
        payload["name"] = message.name
    return payload


def _model_name(model: Any) -> str:
    for attr in ("model", "model_name", "model_id"):
        value = getattr(model, attr, None)
        if value:
            return str(value)
    return model.__class__.__name__


def _dump_tool_payload(result: Any) -> str:
    if isinstance(result, list):
        return json.dumps([item.model_dump() for item in result], sort_keys=True)
    return json.dumps(result.model_dump(), sort_keys=True)


def _tool_error_payload(error: str) -> str:
    return f"Tool call not executed: {error}"


def _emit_custom(payload: dict[str, Any]) -> None:
    try:
        get_stream_writer()(payload)
    except Exception:
        # LangGraph custom writers only exist during stream-mode execution.
        return


def _summarize_mapping(mapping: dict[str, Any]) -> str:
    if not mapping:
        return "{}"
    parts: list[str] = []
    for key, value in mapping.items():
        text = str(value)
        if len(text) > 120:
            text = f"{text[:117]}..."
        parts.append(f"{key}={text}")
    return ", ".join(parts)


def _summarize_tool_result(result: Any) -> str:
    if isinstance(result, list):
        if not result:
            return "0 results"
        titles = [str(getattr(item, "title", "untitled")) for item in result[:3]]
        return f"{len(result)} result(s): " + "; ".join(titles)
    return "tool completed"


def _tool_result_metadata(result: Any) -> dict[str, Any]:
    if isinstance(result, list):
        return {
            "result_count": len(result),
            "document_ids": [str(getattr(item, "document_id", "")) for item in result],
            "citation_ids": [
                str(getattr(item, "citation_id", ""))
                for item in result
                if getattr(item, "citation_id", None)
            ],
        }
    metadata: dict[str, Any] = {}
    for key in ("document_id", "chunk_id", "citation_id"):
        value = getattr(result, key, None)
        if value is not None:
            metadata[key] = str(value)
    return metadata


def _tool_result_attributes(result: Any) -> dict[str, Any]:
    metadata = _tool_result_metadata(result)
    attrs: dict[str, Any] = {}
    if "result_count" in metadata:
        attrs["tool.result_count"] = metadata["result_count"]
    if "document_ids" in metadata:
        attrs["tool.document_ids"] = metadata["document_ids"]
    if "citation_ids" in metadata:
        attrs["tool.citation_ids"] = metadata["citation_ids"]
    if "document_id" in metadata:
        attrs["tool.document_id"] = metadata["document_id"]
    if "chunk_id" in metadata:
        attrs["tool.chunk_id"] = metadata["chunk_id"]
    return attrs


def _tool_result_trace_payload(result: Any) -> Any:
    if isinstance(result, list):
        return [item.model_dump(mode="json") for item in result]
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    return result
