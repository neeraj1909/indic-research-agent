#!/usr/bin/env python3
"""Collect a predeclared development-only source pool, one provider at a time.

This queries providers directly through the application adapter. It does not run
an agent, assess relevance, or establish that a provider returned every match.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from indic_research_agent.services.querykit_service import QueryKitService

ALLOWED_PROVIDERS = frozenset({"pubmed", "arxiv-web"})


def make_plan(
    cases: list[dict], *, max_cases: int, repetitions: int, queries: dict | None = None
) -> list[dict]:
    if max_cases < 1 or repetitions < 1:
        raise ValueError("max-cases and repetitions must be positive")
    eligible = [
        c
        for c in cases
        if c.get("split") == "development" and c.get("expected_search") == "required"
    ][:max_cases]
    plan = []
    for case in eligible:
        providers = case.get("allowed_providers")
        if (
            not isinstance(providers, list)
            or not providers
            or len(providers) != len(set(providers))
        ):
            raise ValueError("each case needs a unique list of allowed providers")
        if not set(providers) <= ALLOWED_PROVIDERS:
            raise ValueError("only pubmed and arxiv-web may be collected")
        if not isinstance(case.get("question"), str) or not case["question"].strip():
            raise ValueError("each case needs a question")
        query = (
            queries.get(case["case_id"]) if queries is not None else case["question"]
        )
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"missing query for {case['case_id']}")
        for repetition in range(1, repetitions + 1):
            for provider in providers:
                plan.append(
                    {
                        "attempt_id": uuid4().hex,
                        "case_id": case["case_id"],
                        "provider": provider,
                        "repetition": repetition,
                        "query": query,
                        "query_origin": "query_file"
                        if queries is not None
                        else "verbatim_question_for_pooling",
                    }
                )
    if not plan:
        raise ValueError("no eligible development cases")
    return plan


async def collect_one(service, case: dict, attempt: dict, limit: int) -> dict:
    provider = attempt["provider"]
    if provider not in ALLOWED_PROVIDERS or provider not in case["allowed_providers"]:
        raise ValueError("provider is not allowed for this case")
    started_at = datetime.now(UTC).isoformat()
    started = time.monotonic()
    record = {
        **attempt,
        "started_at": started_at,
        "limit": limit,
    }
    try:
        results = await service.search(
            attempt["query"], providers=[provider], limit=limit
        )
    except Exception as exc:
        record.update(
            status="failed",
            retrieved_sources_status="unknown",
            retrieved_sources=None,
            error_type=type(exc).__name__,
        )
    else:
        record.update(
            status="completed",
            retrieved_sources_status="observed",
            retrieved_sources=[
                {
                    "rank": rank,
                    "title": result.title,
                    "url": result.source,
                    "provider": provider,
                    "snippet": result.snippet,
                    "metadata": dict(result.metadata),
                }
                for rank, result in enumerate(results, 1)
            ],
        )
    record["completed_at"] = datetime.now(UTC).isoformat()
    record["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
    return record


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


async def run(args: argparse.Namespace) -> bool:
    if args.limit < 1 or args.interval < 3:
        raise ValueError(
            "limit must be positive and interval must be at least 3 seconds"
        )
    raw = args.dataset.read_bytes()
    cases = json.loads(raw)["cases"]
    queries = (
        json.loads(args.queries.read_text(encoding="utf-8")) if args.queries else None
    )
    if queries is not None and not isinstance(queries, dict):
        raise ValueError("queries must be an object mapping case IDs to query text")
    plan = make_plan(
        cases, max_cases=args.max_cases, repetitions=args.repetitions, queries=queries
    )
    by_id = {c["case_id"]: c for c in cases}
    if len(by_id) != len(cases):
        raise ValueError("case IDs must be unique")
    args.output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    write_private(args.output_dir / "plan.json", json.dumps(plan, indent=2) + "\n")
    try:
        query_kit_version = version("query-kit")
    except PackageNotFoundError:
        query_kit_version = "unknown"
    write_private(
        args.output_dir / "manifest.json",
        json.dumps(
            {
                "dataset_sha256": hashlib.sha256(raw).hexdigest(),
                "created_at": datetime.now(UTC).isoformat(),
                "query_kit_version": query_kit_version,
                "planned_attempts": len(plan),
                "limit": args.limit,
                "minimum_interval_seconds": args.interval,
                "scope": "development only; provider pooling, not agent evaluation",
            },
            indent=2,
        )
        + "\n",
    )
    fd = os.open(
        args.output_dir / "records.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    service = QueryKitService()
    with os.fdopen(fd, "w", encoding="utf-8") as records:
        for index, attempt in enumerate(plan):
            if index:
                await asyncio.sleep(args.interval)
            result = await collect_one(
                service, by_id[attempt["case_id"]], attempt, args.limit
            )
            records.write(json.dumps(result, ensure_ascii=False) + "\n")
            records.flush()
            if result["status"] == "failed":
                print(f"Stopped after provider failure; see {args.output_dir}")
                return False
    print(f"Collected {len(plan)} planned attempts in {args.output_dir}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output_dir", type=Path, help="new private directory")
    parser.add_argument("--max-cases", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--interval", type=float, default=3)
    parser.add_argument(
        "--queries", type=Path, help="JSON mapping case IDs to recorded keyword queries"
    )
    args = parser.parse_args()
    try:
        if not asyncio.run(run(args)):
            raise SystemExit(1)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
