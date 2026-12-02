"""Prepare blind review packets from saved scholarly evaluation records.

Input files are local JSON cases and JSONL attempt records. The review packet
and separate provenance map must be kept apart during annotation. Random IDs
hide origin mappings but question, answer or source content may reveal them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
from pathlib import Path
from typing import Any


def _identity(citation: dict[str, Any]) -> str | None:
    """Use only explicitly recognizable persistent IDs; unknowns stay distinct."""
    identity = str(citation.get("identity") or "").strip().lower()
    if re.fullmatch(r"(?:pubmed:\d+|doi:10\.\S+|arxiv:[a-z0-9.\-/]+)", identity):
        return (
            re.sub(r"v\d+$", "", identity.rstrip("/"))
            if identity.startswith("arxiv:")
            else identity
        )
    url = str(citation.get("url") or citation.get("source") or "").strip()
    if match := re.fullmatch(
        r"https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?", url, re.I
    ):
        return f"pubmed:{match.group(1)}"
    if match := re.fullmatch(r"https?://(?:dx\.)?doi\.org/(10\.\S+)", url, re.I):
        return f"doi:{match.group(1).lower()}"
    if match := re.fullmatch(r"https?://arxiv\.org/abs/([a-z0-9.\-/]+)", url, re.I):
        paper_id = re.sub(r"v\d+$", "", match.group(1).lower().rstrip("/"))
        return f"arxiv:{paper_id}"
    return None


def _blind_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(16)}"


def build_packets(
    cases: list[dict[str, Any]], records: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pool per question; never conflate unresolved identities or expose origins."""
    questions: dict[str, str] = {}
    for case in cases:
        case_id = case.get("case_id") or case.get("id")
        question = case.get("question")
        if (
            not isinstance(case_id, str)
            or not case_id
            or not isinstance(question, str)
            or not question.strip()
            or case_id in questions
        ):
            raise ValueError("Each case needs a unique ID and a nonempty question")
        questions[case_id] = question

    grouped: dict[str, list[dict[str, Any]]] = {case_id: [] for case_id in questions}
    for record in records:
        case_id = record.get("case_id")
        if case_id not in grouped:
            raise ValueError(f"Record refers to unknown case ID: {case_id!r}")
        grouped[case_id].append(record)

    packets = []
    provenance: dict[str, Any] = {"schema_version": "1", "cases": []}
    for case_id, question in questions.items():
        if not grouped[case_id]:
            continue
        review_id = _blind_id("review")
        source_by_identity: dict[str, str] = {}
        review_sources: list[dict[str, Any]] = []
        source_origins: list[dict[str, Any]] = []
        answers: list[dict[str, Any]] = []
        answer_origins: list[dict[str, Any]] = []
        pool_statuses: list[str] = []
        for attempt_index, record in enumerate(grouped[case_id], 1):
            answer_id = _blind_id("answer")
            answer_links = []
            citations = record.get("citations") or []
            retrieved = record.get("retrieved_sources")
            has_retrieved = isinstance(retrieved, list)
            pool_statuses.append(
                record.get("retrieved_sources_status", "unknown")
                if has_retrieved
                else "unknown"
            )
            sources = retrieved if has_retrieved else citations
            citation_ids: dict[str, list[str]] = {}
            source_ids: list[str] = []
            for rank, citation in enumerate(sources, 1):
                identity = _identity(citation)
                source_id = source_by_identity.get(identity) if identity else None
                if source_id is None:
                    source_id = _blind_id("paper")
                    if identity:
                        source_by_identity[identity] = source_id
                    review_sources.append(
                        {
                            "paper_id": source_id,
                            "title": citation.get("title"),
                            "url": citation.get("url") or citation.get("source"),
                            "source_scope": "metadata_only",
                            "identity_status": "resolved" if identity else "unknown",
                        }
                    )
                    source_origins.append(
                        {"paper_id": source_id, "identity": identity, "occurrences": []}
                    )
                origin = next(
                    item for item in source_origins if item["paper_id"] == source_id
                )
                origin["occurrences"].append(
                    {
                        "attempt": attempt_index,
                        "attempt_id": record.get("attempt_id"),
                        "rank": citation.get("rank", rank),
                        "retrieval_index": citation.get("retrieval_index"),
                        "citation_id": citation.get("citation_id"),
                        "provider": citation.get("provider"),
                        "retrieved_at": record.get("completed_at"),
                        "query": record.get("query"),
                    }
                )
                citation_id = citation.get("citation_id")
                if citation_id:
                    citation_ids.setdefault(citation_id, []).append(source_id)
                source_ids.append(source_id)
            for citation_index, citation in enumerate(citations):
                citation_id = citation.get("citation_id")
                identity = _identity(citation)
                source_id = source_by_identity.get(identity) if identity else None
                matching_ids = citation_ids.get(citation_id, [])
                if not has_retrieved:
                    source_id = source_ids[citation_index]
                if source_id is None and len(set(matching_ids)) == 1:
                    source_id = matching_ids[0]
                if source_id is None:
                    source_id = _blind_id("paper")
                    if identity:
                        source_by_identity[identity] = source_id
                    review_sources.append(
                        {
                            "paper_id": source_id,
                            "title": citation.get("title"),
                            "url": citation.get("url") or citation.get("source"),
                            "source_scope": "metadata_only",
                            "identity_status": "resolved" if identity else "unknown",
                        }
                    )
                    source_origins.append(
                        {"paper_id": source_id, "identity": identity, "occurrences": []}
                    )
                    pool_statuses[-1] = "incomplete"
                answer_links.append({"citation_id": citation_id, "paper_id": source_id})
            if record.get("answer") is None and not citations:
                continue
            answers.append(
                {
                    "answer_id": answer_id,
                    "text": record.get("answer"),
                    "citations": answer_links,
                }
            )
            answer_origins.append(
                {
                    "answer_id": answer_id,
                    "arm": record.get("arm"),
                    "route": record.get("route"),
                    "repetition": record.get("repetition"),
                    "search_queries": [
                        request.get("arguments", {}).get("query")
                        for request in record.get("tool_requests", [])
                        if isinstance(request, dict)
                        and isinstance(request.get("arguments"), dict)
                        and request.get("arguments", {}).get("query")
                    ],
                    "status": record.get("status"),
                    "started_at": record.get("started_at"),
                    "completed_at": record.get("completed_at"),
                }
            )
        review_sources.sort(key=lambda source: source["paper_id"])
        answers.sort(key=lambda answer: answer["answer_id"])
        packets.append(
            {
                "review_id": review_id,
                "question": question,
                "source_pool_status": (
                    "observed"
                    if all(status == "observed" for status in pool_statuses)
                    else "incomplete"
                    if "incomplete" in pool_statuses
                    else "unknown"
                ),
                "sources": review_sources,
                "answers": answers,
                "review": {
                    "source_relevance": [],
                    "claims": [],
                    "answer_quality": [],
                    "reviewer": None,
                    "review_date": None,
                },
            }
        )
        provenance["cases"].append(
            {
                "review_id": review_id,
                "case_id": case_id,
                "sources": source_origins,
                "answers": answer_origins,
            }
        )
    packets.sort(key=lambda packet: packet["review_id"])
    return packets, provenance


def _write_new_pair(
    output: Path, packet_text: str, provenance: Path, map_text: str
) -> None:
    """Create private files without overwriting existing data, including symlinks."""
    created: list[Path] = []
    try:
        for path, content in ((provenance, map_text), (output, packet_text)):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            created.append(path)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        required=True,
        type=Path,
        help="JSON list or dataset with a cases array",
    )
    parser.add_argument(
        "--records", required=True, type=Path, help="JSONL attempt records"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Blinded JSONL packet"
    )
    parser.add_argument(
        "--provenance",
        required=True,
        type=Path,
        help="Private origin map (keep separate)",
    )
    args = parser.parse_args()
    if args.output.resolve() == args.provenance.resolve():
        parser.error("Packet and provenance must be separate files")
    inputs = {args.cases.resolve(), args.records.resolve()}
    if args.output.resolve() in inputs or args.provenance.resolve() in inputs:
        parser.error("Outputs must not overwrite input files")
    payload = json.loads(args.cases.read_text())
    cases = payload["cases"] if isinstance(payload, dict) else payload
    records = [
        json.loads(line)
        for line in args.records.read_text().splitlines()
        if line.strip()
    ]
    packets, provenance = build_packets(cases, records)
    for path in (args.output, args.provenance):
        path.parent.mkdir(parents=True, exist_ok=True)
    _write_new_pair(
        args.output,
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in packets),
        args.provenance,
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
    )
    print(
        f"Prepared {len(packets)} unreviewed questions "
        f"from {len(records)} recorded attempts"
    )


if __name__ == "__main__":
    main()
