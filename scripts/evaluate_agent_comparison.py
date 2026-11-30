"""Paired OFF versus Decisions-active research-agent evaluation.

This runner is intentionally live-only for generation.  Without ``--live`` it
only validates the published FRAMES input and writes a reproducible manifest;
it never calls OpenAI, LiteLLM, query-kit, or the application service.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import time
import unicodedata
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from indic_research_agent.agent.citations import (
    citation_ids_from_answer as _citation_ids,
)
from indic_research_agent.agent.decisions_live import (
    DEFAULT_MODEL,
    LiveDecisionError,
    post_decision,
)
from indic_research_agent.config import AppSettings, get_settings
from indic_research_agent.services.agent_events import (
    AgentCompleted,
    AgentFailed,
    AgentProgress,
    AgentToolFinished,
)
from indic_research_agent.services.agent_service import AgentService

FRAMES_PATH = Path("data/evaluations/frames")
MAX_CASES = 50
MAX_REPETITIONS = 5
ARMS = ("no_decisions", "with_decisions")
DecisionCall = Callable[[str], Awaitable[Mapping[str, Any]]]
ServiceFactory = Callable[[str], AgentService]


@dataclass(frozen=True)
class Frame:
    index: int
    raw: Mapping[str, Any]

    @property
    def case_id(self) -> str:
        return str(
            self.raw.get("case_id") or self.raw.get("id") or f"row-{self.index + 1}"
        )

    @property
    def question(self) -> str | None:
        for key in ("question", "request", "prompt", "input"):
            value = self.raw.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return None

    @property
    def reference_answer(self) -> str | None:
        value = self.raw.get("reference_answer")
        return value if isinstance(value, str) and value.strip() else None


def load_frames(path: Path = FRAMES_PATH) -> list[Frame]:
    """Load published JSON/JSONL FRAMES without reading environment files."""
    if not path.exists():
        raise FileNotFoundError(
            f"published FRAMES subset is missing: {path}; no cases were invented"
        )
    files = (
        [path]
        if path.is_file()
        else sorted(path.glob("*.jsonl")) + sorted(path.glob("*.json"))
    )
    rows: list[Mapping[str, Any]] = []
    for file in files:
        if file.suffix == ".jsonl":
            values = [
                json.loads(line)
                for line in file.read_text().splitlines()
                if line.strip()
            ]
        else:
            parsed = json.loads(file.read_text())
            if isinstance(parsed, list):
                values = parsed
            elif isinstance(parsed, Mapping):
                values = parsed.get("cases", parsed.get("frames", []))
            else:
                raise ValueError(f"invalid evaluation cases in {file}: expected a list")
        if not isinstance(values, list) or any(
            not isinstance(value, Mapping) for value in values
        ):
            raise ValueError(f"invalid evaluation cases in {file}: expected objects")
        rows.extend(values)
    frames = [Frame(index, row) for index, row in enumerate(rows)]
    if not frames:
        raise ValueError("evaluation input contains no cases")
    seen: set[str] = set()
    for frame in frames:
        if frame.case_id in seen:
            raise ValueError(f"duplicate evaluation case ID: {frame.case_id}")
        if frame.question is None:
            raise ValueError(f"evaluation case {frame.case_id} has no question")
        seen.add(frame.case_id)
    return frames


def normalized_answer(value: str | None) -> str | None:
    """Conservative lower-bound normalization: NFKC, casefold, whitespace only."""
    if not isinstance(value, str) or not value.strip():
        return None
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def normalized_em(left: str | None, right: str | None) -> bool | None:
    left_normalized = normalized_answer(left)
    right_normalized = normalized_answer(right)
    if left_normalized is None or right_normalized is None:
        return None
    return left_normalized == right_normalized


def normalized_reference_contains(
    answer: str | None, reference: str | None
) -> bool | None:
    """Return a bounded, conservative reference-contained-in-answer proxy."""
    answer_normalized = normalized_answer(answer)
    reference_normalized = normalized_answer(reference)
    if answer_normalized is None or reference_normalized is None:
        return None
    # Avoid treating short/common fragments (for example "a" or "in") as a hit.
    if len(reference_normalized) < 4:
        return False
    return bool(
        re.search(rf"(?<!\w){re.escape(reference_normalized)}(?!\w)", answer_normalized)
    )


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_identity(item: Mapping[str, Any]) -> str | None:
    """Use explicit DOI or identifiers from recognized canonical provider URLs only."""
    metadata = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
    doi = item.get("doi") or metadata.get("doi")
    url = item.get("url") or metadata.get("url") or item.get("source")
    if isinstance(url, str):
        parsed = urlsplit(url)
        host, path = (parsed.hostname or "").casefold(), parsed.path
        if host in {"doi.org", "dx.doi.org"}:
            doi = path.lstrip("/")
        elif host in {"pubmed.ncbi.nlm.nih.gov", "www.pubmed.ncbi.nlm.nih.gov"}:
            match = re.fullmatch(r"/(\d+)/?", path)
            if match:
                return "pubmed:" + match.group(1)
        elif host in {"arxiv.org", "www.arxiv.org"}:
            match = re.fullmatch(r"/abs/([0-9]{4}\.[0-9]{4,5})(?:v[0-9]+)?/?", path)
            if match:
                return "arxiv:" + match.group(1)
    if isinstance(doi, str):
        doi = doi.strip().casefold()
        if re.fullmatch(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", doi):
            return "doi:" + doi
    return None


def _citation_records(context: Iterable[str]) -> list[dict[str, Any]]:
    return _parse_citation_records(context)[0]


def _parse_citation_records(context: Iterable[str]) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    malformed = 0
    for retrieval_index, payload in enumerate(context, start=1):
        try:
            parsed = json.loads(payload)
        except (TypeError, json.JSONDecodeError):
            malformed += 1
            continue
        items = (
            parsed
            if isinstance(parsed, list)
            else parsed.get("results")
            if isinstance(parsed, Mapping)
            else None
        )
        if not isinstance(items, list):
            malformed += 1
            continue
        for rank, item in enumerate(items, start=1):
            if not isinstance(item, Mapping):
                malformed += 1
                continue
            record = {
                key: item[key]
                for key in (
                    "citation_id",
                    "document_id",
                    "title",
                    "snippet",
                    "url",
                    "source",
                    "provider",
                )
                if key in item and isinstance(item[key], (str, int, float))
            }
            metadata = item.get("metadata")
            if isinstance(metadata, Mapping):
                for key in ("citation_id", "provider", "url"):
                    if key not in record and isinstance(metadata.get(key), str):
                        record[key] = metadata[key]
            # Discard URL query strings/fragments, which may contain secrets.
            for key in ("url", "source"):
                if isinstance(record.get(key), str) and "://" in record[key]:
                    parsed = urlsplit(record[key])
                    record[key] = (
                        f"{parsed.scheme}://{parsed.hostname or ''}{parsed.path}"
                    )
            record["identity"] = _source_identity(item)
            if any(value is not None for value in record.values()):
                record["retrieval_index"] = retrieval_index
                record["rank"] = rank
                records.append(record)
            else:
                malformed += 1
    return records, malformed


def _numeric_usage(value: Mapping[str, Any] | None) -> dict[str, int | float] | None:
    if not isinstance(value, Mapping):
        return None
    usage = {
        str(key): item
        for key, item in value.items()
        if isinstance(item, (int, float)) and not isinstance(item, bool)
    }
    return usage or None


def _manifest(
    frames: Sequence[Frame],
    *,
    model: str,
    repetitions: int,
    limit: int,
    generation_model: str | None = None,
) -> dict[str, Any]:
    payload = [frame.raw for frame in frames[:limit]]
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return {
        "schema_version": "2",
        "citation_semantics": (
            "citations_present means bracketed source IDs in answer; "
            "source_records_present means retrieved records"
        ),
        "created_at": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(),
        "requested_model": model,
        "generation_model": generation_model,
        "generation_endpoint": "https://api.openai.com/v1",
        "prompt_revision": "application-default",
        "retrieval": {
            "mode": "application-configured-query-kit",
            "frozen_evidence": False,
            "warning": "query-kit results may vary in live comparison",
        },
        "tool_budget": "application-default",
        "repetitions": repetitions,
        "limit": limit,
        "case_count": len(payload),
        "frames_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "paid_work": "live inference and retrieval may incur provider charges",
    }


async def _collect(service: AgentService, question: str) -> dict[str, Any]:
    started = time.perf_counter()
    answer: str | None = None
    context: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    failure: str | None = None
    decision_progress: dict[str, str] | None = None
    provider_outcomes: list[dict[str, Any]] = []
    observed_llm_starts = 0
    tool_call_count: int | None = None
    completed = False
    try:
        async for event in service.stream_answer(question, persist=False):
            if isinstance(event, AgentProgress) and event.label in {
                "Query-kit provider complete",
                "Query-kit provider timed out",
                "Query-kit provider failed",
            }:
                match = re.search(r"(?:^|\s)provider=([a-zA-Z0-9_-]+)", event.detail)
                if match:
                    provider_outcomes.append(
                        {
                            "provider": match.group(1),
                            "status": {
                                "Query-kit provider complete": "completed",
                                "Query-kit provider timed out": "timeout",
                                "Query-kit provider failed": "failed",
                            }[event.label],
                        }
                    )
            if isinstance(event, AgentProgress) and event.label == "Decision":
                decision_progress = {
                    key: value
                    for key, value in (
                        part.split("=", 1)
                        for part in event.detail.split()
                        if "=" in part
                    )
                }
            elif (
                isinstance(event, AgentProgress)
                and event.step_type == "llm"
                and (event.label in {"LLM call", "Final synthesis"})
            ):
                observed_llm_starts += 1
            elif isinstance(event, AgentCompleted):
                answer = event.answer
                context = list(event.retrieved_context)
                tool_call_count = event.tool_call_count
                completed = True
            elif isinstance(event, AgentFailed):
                failure = "agent_failed"
            elif isinstance(event, AgentToolFinished):
                tool_calls.append(
                    {
                        "name": event.name,
                        "tool_call_id": event.tool_call_id,
                        "latency_ms": event.latency_ms,
                        "arguments": {
                            key: event.arguments[key]
                            for key in ("query", "top_k", "providers", "since_year")
                            if key in event.arguments
                        },
                        "result_metadata": dict(event.result_metadata),
                    }
                )
    except Exception:
        failure = "agent_exception"
    if not failure and not completed:
        failure = "missing_completion"
    elif not failure and not (isinstance(answer, str) and answer.strip()):
        failure = "empty_answer"
    citations, malformed_context = _parse_citation_records(context)
    cited_ids = _citation_ids(answer or "")
    known_ids = {record.get("citation_id") for record in citations}
    valid_citation_count = sum(citation in known_ids for citation in cited_ids)
    return {
        "route": "application_graph",
        "status": "failed" if failure else "completed",
        "failure_class": failure,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "answer": answer,
        "citations": citations,
        # These are all records delivered in completed tool context, not merely
        # the sources referenced by the answer. Failed runs may lack context.
        "retrieved_sources": citations,
        "retrieved_sources_status": (
            "incomplete"
            if malformed_context
            else "observed"
            if completed
            else "unknown"
        ),
        "source_records_present": (
            True if citations else None if malformed_context or not completed else False
        ),
        "retrieved_context_status": (
            "incomplete"
            if malformed_context
            else "observed"
            if completed
            else "unknown"
        ),
        "malformed_context_entries": malformed_context,
        "citations_present": bool(cited_ids),
        "cited_ids": cited_ids,
        "invalid_cited_ids": None
        if malformed_context or not completed
        else [citation for citation in cited_ids if citation not in known_ids],
        "citation_identity": {
            "valid_occurrences": valid_citation_count,
            "occurrences": len(cited_ids),
        },
        "citation_identity_status": (
            "incomplete" if malformed_context or not completed else "observed"
        ),
        "claim_support": "unscored",
        "answer_outcome": (
            "unknown"
            if failure
            else "no_evidence_abstention"
            if answer.startswith("No retrieved sources were available for this answer")
            else "citation_abstention"
            if answer.startswith(
                "I could not produce an answer with verifiable source identifiers"
            )
            else "unscored"
        ),
        "provider_outcomes": provider_outcomes,
        "provider_outcomes_status": "observed" if provider_outcomes else "unknown",
        "provider_failure_observed": any(
            outcome["status"] in {"failed", "timeout"} for outcome in provider_outcomes
        )
        if provider_outcomes
        else None,
        "admitted_tool_calls": tool_call_count,
        "tool_calls": tool_calls,
        "usage": None,
        "cost_status": "usage_unavailable",
        "generation_invocations": None,
        "generation_invocations_status": "unavailable_from_service_contract",
        "observed_graph_llm_starts": observed_llm_starts,
        "billing_evidence": "unknown",
        "decision_progress": decision_progress,
    }


async def run_comparison(
    frames: Sequence[Frame],
    *,
    service_factory: ServiceFactory,
    decision_call: DecisionCall | None = None,
    model: str,
    repetitions: int,
    limit: int,
    checkpoint: Callable[[Sequence[Mapping[str, Any]]], None] | None = None,
    stop_on_failure: bool = False,
    generation_model: str | None = None,
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    run_id = run_id or uuid4().hex
    for frame in frames[:limit]:
        for repetition in range(repetitions):
            pair_id = f"{frame.case_id}:{repetition + 1}"
            order = (
                ARMS
                if int(hashlib.sha256(pair_id.encode()).hexdigest(), 16) % 2 == 0
                else ARMS[::-1]
            )
            arms: dict[str, dict[str, Any]] = {}
            for arm in order:
                base = {
                    "schema_version": "2",
                    "started_at": datetime.now(UTC).isoformat(),
                    "run_id": run_id,
                    "attempt_id": hashlib.sha256(
                        json.dumps(
                            [run_id, frame.case_id, repetition + 1, arm]
                        ).encode()
                    ).hexdigest(),
                    "pair_id": pair_id,
                    "case_id": frame.case_id,
                    "arm": arm,
                    "repetition": repetition + 1,
                    "requested_model": model,
                    "generation_model": generation_model,
                    "resolved_model": None,
                    "decision_status": "not_run",
                    "decision_route": None,
                    "decision_usage": None,
                    "reference_answer": frame.reference_answer,
                }
                if frame.question is None:
                    base.update(status="invalid_case", failure_class="missing_question")
                    arms[arm] = base
                    continue
                try:
                    service = service_factory(arm)
                except Exception:
                    base.update(
                        status="failed", failure_class="service_initialization_failed"
                    )
                    arms[arm] = base
                    continue
                recorder = getattr(service, "_comparison_decision_recorder", None)
                if arm == "with_decisions" and recorder is None:
                    base.update(
                        status="failed", failure_class="active_provider_missing"
                    )
                    arms[arm] = base
                    continue
                result = await _collect(service, frame.question)
                base.update(result)
                if recorder is not None and recorder.last is not None:
                    base.update(
                        route=recorder.last.get("route"),
                        decision_status=recorder.last.get("status", "ok"),
                        decision_route=recorder.last.get("route"),
                        resolved_model=recorder.last.get("resolved_model"),
                        decision_usage=_numeric_usage(recorder.last.get("usage")),
                    )
                    base["decision_request_count"] = recorder.call_count
                    base["decision_attempted"] = recorder.attempted
                    base["decision_fallback_reason"] = recorder.last.get(
                        "fallback_reason"
                    )
                    base["decision_call_count_valid"] = recorder.call_count == 1
                else:
                    base["decision_request_count"] = 0
                    base["decision_attempted"] = False
                    base["decision_call_count_valid"] = arm == "no_decisions"
                if arm == "with_decisions" and not base["decision_call_count_valid"]:
                    base.update(
                        status="failed", failure_class="decision_call_count_violation"
                    )
                arms[arm] = base
            off, active = arms[ARMS[0]], arms[ARMS[1]]
            equivalence = normalized_em(off.get("answer"), active.get("answer"))
            for record in arms.values():
                record["normalized_arm_equivalence_em"] = equivalence
                record["normalized_reference_exact_match"] = normalized_em(
                    record.get("answer"), frame.reference_answer
                )
                record["normalized_reference_contained_in_answer"] = (
                    normalized_reference_contains(
                        record.get("answer"), frame.reference_answer
                    )
                )
                exact = record["normalized_reference_exact_match"]
                contained = record["normalized_reference_contained_in_answer"]
                record["gold_match_label"] = (
                    "exact_proxy"
                    if exact is True
                    else "contained_proxy"
                    if contained is True
                    else "non_match_proxy"
                    if contained is False
                    else "uncertain"
                )
                # Reference text can occur in an incorrect or unsupported answer.
                record["needs_human_review"] = True
                records.append(record)
            if checkpoint is not None:
                checkpoint(records)
            if stop_on_failure and any(
                record.get("status") == "failed" for record in arms.values()
            ):
                return records
    return records


def _live_decision_call(
    model: str, *, timeout_seconds: float | None = None
) -> DecisionCall:
    configured_key = get_settings().decisions_api_key
    api_key = configured_key.get_secret_value() if configured_key is not None else None
    if not api_key:
        raise SystemExit("--live requires the configured Decisions API key")

    timeout_seconds = (
        get_settings().decisions_timeout_seconds
        if timeout_seconds is None
        else timeout_seconds
    )

    async def call(question: str) -> Mapping[str, Any]:
        try:
            result, elapsed_ms, _ = await post_decision(
                question, model, api_key=api_key, timeout_seconds=timeout_seconds
            )
        except LiveDecisionError as exc:
            raise RuntimeError(exc.reason) from None
        return {
            "status": "ok",
            "route": result.route.value,
            "resolved_model": result.resolved_model,
            "elapsed_ms": elapsed_ms,
            "usage": dict(result.usage) if result.usage is not None else None,
        }

    return call


class _RecordingDecisionProvider:
    def __init__(self, call: DecisionCall) -> None:
        self.call = call
        self.last: Mapping[str, Any] | None = None
        self.call_count = 0
        self.attempted = False

    async def __call__(self, request: Any) -> Mapping[str, Any]:
        self.call_count += 1
        self.attempted = True
        try:
            result = dict(await self.call(request.text))
        except Exception as exc:
            self.last = {
                "status": "fallback",
                "route": "legacy",
                "fallback_reason": type(exc).__name__,
            }
            raise
        self.last = result
        return {
            "model": result.get("resolved_model"),
            "answers": [
                {
                    "type": "choice",
                    "name": "route",
                    "choice": result.get("route"),
                    "probabilities": [],
                }
            ],
            "usage": result.get("usage") or {},
        }


def _build_service_factory(
    model: str,
    *,
    generation_model: str,
) -> ServiceFactory:
    configured = get_settings()
    if not configured.openai_api_key:
        raise SystemExit("--live requires the project .env OpenAI API key")
    decision_call = _live_decision_call(
        model, timeout_seconds=configured.decisions_timeout_seconds
    )

    def factory(mode: str) -> AgentService:
        updates: dict[str, Any] = {
            "decisions_mode": "active" if mode == "with_decisions" else "off",
            "decisions_model": model,
            "openai_model": generation_model,
        }
        settings: AppSettings = configured.model_copy(update=updates)
        recorder = (
            _RecordingDecisionProvider(decision_call)
            if mode == "with_decisions"
            else None
        )
        service = AgentService(settings=settings, decisions_provider=recorder)
        if recorder is not None:
            service._comparison_decision_recorder = recorder
        return service

    return factory


def pair_summaries(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    pairs: dict[str, dict[str, Any]] = {}
    for record in records:
        pair = pairs.setdefault(str(record["pair_id"]), {"pair_id": record["pair_id"]})
        pair[str(record["arm"])] = dict(record)
    return list(pairs.values())


def _drift_summary(
    records: Sequence[Mapping[str, Any]], *, k: int = 5
) -> dict[str, Any]:
    """Compare repeated results within each case and arm; overlap is not quality."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(
            (str(record.get("case_id")), str(record.get("arm"))), []
        ).append(record)
    observed: list[float] = []
    unknown_identity = empty_empty = one_empty = missing = 0
    for group in groups.values():
        for left_index, left in enumerate(group):
            for right in group[left_index + 1 :]:
                if (
                    left.get("status") != "completed"
                    or right.get("status") != "completed"
                    or left.get("retrieved_context_status") in {"incomplete", "unknown"}
                    or right.get("retrieved_context_status")
                    in {"incomplete", "unknown"}
                ):
                    missing += 1
                    continue
                left_sources, right_sources = (
                    left.get("citations", [])[:k],
                    right.get("citations", [])[:k],
                )
                if not left_sources and not right_sources:
                    empty_empty += 1
                    continue
                if not left_sources or not right_sources:
                    one_empty += 1
                    continue
                if any(
                    not source.get("identity")
                    for source in left_sources + right_sources
                ):
                    unknown_identity += 1
                    continue
                a = {source["identity"] for source in left_sources}
                b = {source["identity"] for source in right_sources}
                observed.append(len(a & b) / len(a | b))
    return {
        "k": k,
        "eligible_pairs": len(observed),
        "mean_jaccard": sum(observed) / len(observed) if observed else None,
        "empty_empty_pairs": empty_empty,
        "one_empty_pairs": one_empty,
        "unknown_identity_pairs": unknown_identity,
        "missing_or_failed_pairs": missing,
        "interpretation": (
            "source-set drift only; not retrieval or answer quality; "
            "identifiers are extracted from metadata or canonical URLs and "
            "are not independently verified"
        ),
    }


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pairs = pair_summaries(records)
    em_pairs = [
        pair
        for pair in pairs
        if pair.get("no_decisions", {}).get("normalized_arm_equivalence_em") is not None
    ]
    by_arm = {
        arm: {
            "records": sum(record.get("arm") == arm for record in records),
            "completed_records": sum(
                record.get("arm") == arm and record.get("status") == "completed"
                for record in records
            ),
            "reference_exact_match": sum(
                record.get("arm") == arm
                and record.get("normalized_reference_exact_match") is True
                for record in records
            ),
            "reference_exact_match_denominator": sum(
                record.get("arm") == arm
                and record.get("normalized_reference_exact_match") is not None
                for record in records
            ),
            "reference_contained_proxy": sum(
                record.get("arm") == arm
                and record.get("normalized_reference_contained_in_answer") is True
                for record in records
            ),
            "decision_request_count": sum(
                record.get("decision_request_count", 0)
                for record in records
                if record.get("arm") == arm
            ),
        }
        for arm in ARMS
    }
    return {
        "pairs": len(pairs),
        "records": len(records),
        "completed_records": sum(
            record.get("status") == "completed" for record in records
        ),
        "citation_absent_records": sum(
            record.get("status") == "completed" and not record.get("citations_present")
            for record in records
        ),
        "citation_presence_denominator": sum(
            record.get("status") == "completed" for record in records
        ),
        "citation_presence_unknown_records": sum(
            record.get("status") != "completed" for record in records
        ),
        "source_records_present": sum(
            bool(record.get("source_records_present")) for record in records
        ),
        "source_records_unknown": sum(
            record.get("source_records_present") is None for record in records
        ),
        "incomplete_context_records": sum(
            record.get("retrieved_context_status") == "incomplete" for record in records
        ),
        "provider_failure_observed_records": sum(
            record.get("provider_failure_observed") is True for record in records
        ),
        "provider_outcomes_unknown_records": sum(
            record.get("provider_failure_observed") is None for record in records
        ),
        "abstention_records": sum(
            record.get("answer_outcome")
            in {"no_evidence_abstention", "citation_abstention"}
            for record in records
        ),
        "citation_identity_valid_occurrences": sum(
            record.get("citation_identity", {}).get("valid_occurrences", 0)
            for record in records
            if record.get("citation_identity_status") != "incomplete"
        ),
        "citation_identity_occurrences": sum(
            record.get("citation_identity", {}).get("occurrences", 0)
            for record in records
            if record.get("citation_identity_status") != "incomplete"
        ),
        "citation_identity_unscored_records": sum(
            not record.get("citation_identity", {}).get("occurrences", 0)
            or record.get("citation_identity_status") == "incomplete"
            for record in records
        ),
        "claim_support": "unscored",
        "drift": _drift_summary(records),
        "normalized_arm_equivalence_em_pairs": sum(
            pair.get("no_decisions", {}).get("normalized_arm_equivalence_em") is True
            for pair in em_pairs
        ),
        "normalized_arm_equivalence_em_denominator": len(em_pairs),
        "by_arm": by_arm,
        "needs_human_review_pairs": sum(
            pair.get("no_decisions", {}).get("needs_human_review", True)
            or pair.get("with_decisions", {}).get("needs_human_review", True)
            for pair in pairs
        ),
        "warning": (
            "reference metrics are strict automatic proxies only; all cases require "
            "human review. Arm equivalence is not correctness."
        ),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=FRAMES_PATH)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument(
        "--model", default=os.environ.get("INDIC_EVAL_MODEL", DEFAULT_MODEL)
    )
    parser.add_argument(
        "--generation-model",
        default="gpt-4.1-mini",
        help="Exact direct OpenAI generation model",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--live", action="store_true", help="run billable Decisions and agent inference"
    )
    return parser


async def _main_async(args: argparse.Namespace) -> int:
    if not 1 <= args.limit <= MAX_CASES or not 1 <= args.repetitions <= MAX_REPETITIONS:
        raise SystemExit(
            f"--limit must be 1..{MAX_CASES}; "
            f"--repetitions must be 1..{MAX_REPETITIONS}"
        )
    frames = load_frames(args.frames)
    output_dir = args.output_dir or Path("tmp/decisions-live") / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(
        frames,
        model=args.model,
        repetitions=args.repetitions,
        limit=args.limit,
        generation_model=args.generation_model,
    )
    manifest["run_id"] = uuid4().hex
    settings = get_settings()
    manifest["retrieval"].update(
        configured_providers=settings.query_kit_provider_ids,
        timeout_seconds=settings.query_kit_timeout_seconds,
        cache_mode="disabled by default graph SearchTool",
    )
    manifest["openai_timeout_seconds"] = settings.openai_timeout_seconds
    manifest["decisions_timeout_seconds"] = settings.decisions_timeout_seconds
    manifest["requested_attempts"] = (
        len(frames[: args.limit]) * args.repetitions * len(ARMS)
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not args.live:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "manifest": str(output_dir / "manifest.json"),
                    "warning": "no live calls made",
                }
            )
        )
        return 0

    def checkpoint(records: Sequence[Mapping[str, Any]]) -> None:
        temporary = output_dir / "records.jsonl.partial"
        temporary.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        )
        temporary.replace(output_dir / "records.jsonl")

    records = await run_comparison(
        frames,
        service_factory=_build_service_factory(
            args.model,
            generation_model=args.generation_model,
        ),
        decision_call=None,
        model=args.model,
        repetitions=args.repetitions,
        limit=args.limit,
        checkpoint=checkpoint,
        stop_on_failure=True,
        generation_model=args.generation_model,
        run_id=manifest["run_id"],
    )
    (output_dir / "records.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    )
    (output_dir / "pairs.jsonl").write_text(
        "".join(
            json.dumps(pair, ensure_ascii=False) + "\n"
            for pair in pair_summaries(records)
        )
    )
    summary = summarize_records(records)
    summary["requested_attempts"] = manifest["requested_attempts"]
    summary["unrun_attempts"] = max(0, manifest["requested_attempts"] - len(records))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"output_dir": str(output_dir), **summary}))
    return 1 if any(record.get("status") != "completed" for record in records) else 0


def main() -> int:
    try:
        return asyncio.run(_main_async(_parser().parse_args()))
    except (FileNotFoundError, ValueError) as exc:
        print(json.dumps({"error": str(exc), "live_calls": False}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
