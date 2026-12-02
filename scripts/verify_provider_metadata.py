#!/usr/bin/env python3
"""Compare captured results with official metadata without judging relevance.

This queries only fixed PubMed ESummary and arXiv Atom endpoints. Missing IDs,
HTTP failures, and differing titles remain distinct outcomes; no retries are
performed. arXiv's latest version may legitimately differ from a captured one.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import httpx
from prepare_evaluation_review import _identity

PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
ARXIV = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"


def normalize_title(value: str) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", html.unescape(value)).casefold().split()
    ).rstrip(" .")


def parse_pubmed(payload: dict) -> dict[str, str]:
    result = payload.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("uids"), list):
        raise ValueError("unexpected PubMed response")
    return {
        f"pubmed:{uid}": result[uid]["title"]
        for uid in result["uids"]
        if isinstance(uid, str)
        and isinstance(result.get(uid), dict)
        and isinstance(result[uid].get("title"), str)
    }


def parse_arxiv(payload: str) -> dict[str, str]:
    root = ET.fromstring(payload)
    if root.tag != f"{ATOM}feed":
        raise ValueError("unexpected arXiv response")
    results = {}
    for entry in root.findall(f"{ATOM}entry"):
        url = entry.findtext(f"{ATOM}id", default="")
        title = entry.findtext(f"{ATOM}title", default="")
        identity = _identity({"url": url})
        if identity and identity.startswith("arxiv:") and title.strip():
            results[identity] = title
    return results


def verify(records: list[dict], fetch) -> dict:
    sources = []
    groups = {"pubmed": set(), "arxiv": set()}
    unobserved_attempts = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("attempt must be an object")
        retrieved = record.get("retrieved_sources")
        if (
            record.get("status") != "completed"
            or record.get("retrieved_sources_status") != "observed"
            or not isinstance(retrieved, list)
        ):
            unobserved_attempts += 1
            continue
        for source in retrieved:
            if not isinstance(source, dict):
                raise ValueError("source must be an object")
            identity = _identity(source)
            provider = record.get("provider")
            expected = "arxiv" if provider == "arxiv-web" else provider
            group = identity.split(":", 1)[0] if identity else None
            if expected not in groups or group != expected:
                sources.append((record, source, identity, None))
                continue
            groups[group].add(identity)
            sources.append((record, source, identity, group))
    official, failures = {}, {}
    for group, identities in groups.items():
        if identities:
            try:
                official[group] = fetch(group, sorted(identities))
            except (httpx.HTTPError, ValueError, ET.ParseError) as exc:
                failures[group] = type(exc).__name__
    results = []
    for record, source, identity, group in sources:
        captured = source.get("title")
        if group is None:
            status = "identity_or_provider_unknown"
        elif group in failures:
            status = "endpoint_unavailable"
        elif identity not in official[group]:
            status = "not_returned"
        elif not isinstance(captured, str) or not captured.strip():
            status = "captured_title_missing"
        elif normalize_title(captured) == normalize_title(official[group][identity]):
            status = "title_match"
        elif re.sub(r"\s*-\s*", "-", normalize_title(captured)) == re.sub(
            r"\s*-\s*", "-", normalize_title(official[group][identity])
        ):
            status = "title_hyphen_spacing_differs"
        else:
            status = "title_differs_review"
        results.append(
            {
                "case_id": record.get("case_id"),
                "attempt_id": record.get("attempt_id"),
                "rank": source.get("rank"),
                "identity": identity,
                "provider": record.get("provider"),
                "status": status,
            }
        )
    return {
        "counts": dict(Counter(item["status"] for item in results)),
        "source_occurrences": len(results),
        "unobserved_attempts": unobserved_attempts,
        "unique_recognized_ids": sum(map(len, groups.values())),
        "endpoint_failures": failures,
        "results": results,
        "limitations": (
            "Endpoint agreement does not establish relevance, full-text accuracy, "
            "claim support or completeness. Title differences require review; "
            "arXiv versions can change."
        ),
    }


def fetch_official(group: str, identities: list[str]) -> dict[str, str]:
    results = {}
    with httpx.Client(
        timeout=30,
        follow_redirects=False,
        headers={"User-Agent": "indic-research-agent-evaluation/1.0"},
    ) as client:
        for start in range(0, len(identities), 50):
            if start:
                time.sleep(3)
            ids = ",".join(
                identity.split(":", 1)[1] for identity in identities[start : start + 50]
            )
            if group == "pubmed":
                response = client.get(
                    PUBMED, params={"db": "pubmed", "id": ids, "retmode": "json"}
                )
                response.raise_for_status()
                results.update(parse_pubmed(response.json()))
            else:
                response = client.get(
                    ARXIV,
                    params={
                        "id_list": ids,
                        "max_results": min(50, len(identities) - start),
                    },
                )
                response.raise_for_status()
                results.update(parse_arxiv(response.text))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        records = [
            json.loads(line)
            for line in args.records.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result = verify(records, fetch_official)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
