#!/usr/bin/env python3
"""Score supplied relevance and claim judgments; this script does not judge them.

Input JSON has ``label_provenance`` and a ``cases`` list. Each case has a
unique ``id``, ranked ``retrieved`` stable identifiers, optional ``relevance``
map (identifier to {reviewed, label}), and optional ``claims`` list with
{citations, reviewed, support}. Labels are relevant/irrelevant and
supported/unsupported respectively; null or unreviewed means unscored.
Citation identifiers must use the same namespace as retrieved identifiers.
Labels and their provenance are declarations supplied by the caller, not
verified evidence of independent review. Store reviewer/rubric/evidence details
alongside the dataset before using these results to make quality claims.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _strings(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(x, str) or not x for x in value
    ):
        raise ValueError(f"{name} must be a list of nonempty identifiers")
    return value


def _label(value: object, key: str, allowed: set[str]) -> str | None:
    if not isinstance(value, dict):
        raise ValueError("a judgment must be an object")
    reviewed = value.get("reviewed", False)
    if not isinstance(reviewed, bool):
        raise ValueError("reviewed must be a boolean")
    label = value.get(key)
    if label is not None and (not isinstance(label, str) or label not in allowed):
        raise ValueError(f"invalid {key}: {label!r}")
    return label if reviewed else None


def _metrics(retrieval: dict, claims: dict, citations: dict) -> dict:
    retrieval["judged_precision_at_k"] = _ratio(
        retrieval["relevant"], retrieval["judged"]
    )
    claims["support_rate"] = _ratio(claims["supported"], claims["judged"])
    citations["identity_validity"] = _ratio(citations["valid"], citations["total"])
    return {"retrieval": retrieval, "claims": claims, "citations": citations}


def _empty() -> dict:
    return _metrics(
        dict(rank_slots=0, judged=0, relevant=0, unjudged=0, duplicates=0),
        dict(total=0, judged=0, supported=0, unsupported=0, unjudged=0),
        dict(total=0, valid=0, invalid=0),
    )


def evaluate(dataset: dict, k: int = 5) -> dict:
    """Return per-case and micro-aggregate counts and ratios, without pass claims."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if (
        not isinstance(dataset, dict)
        or not isinstance(dataset.get("label_provenance"), str)
        or not dataset["label_provenance"].strip()
    ):
        raise ValueError("label_provenance must be a nonempty string")
    cases = dataset.get("cases")
    if not isinstance(cases, list):
        raise ValueError("cases must be a list")
    aggregate, results, ids = _empty(), [], set()
    for case in cases:
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("id"), str)
            or not case["id"]
            or case["id"] in ids
        ):
            raise ValueError("case IDs must be unique nonempty strings")
        ids.add(case["id"])
        retrieved = _strings(case.get("retrieved", []), "retrieved")
        relevance = case.get("relevance", {})
        if not isinstance(relevance, dict):
            raise ValueError("relevance must be an object")
        # Validate even labels for papers not appearing in this particular run.
        labels = {
            identity: _label(judgment, "label", {"relevant", "irrelevant"})
            for identity, judgment in relevance.items()
        }
        claims = case.get("claims", [])
        if not isinstance(claims, list):
            raise ValueError("claims must be a list")
        metrics, seen = _empty(), set()
        retrieval, support, citations = (
            metrics[name] for name in ("retrieval", "claims", "citations")
        )
        for identity in retrieved[:k]:
            retrieval["rank_slots"] += 1
            if identity in seen:
                retrieval["duplicates"] += 1
                continue
            seen.add(identity)
            label = labels.get(identity)
            if label is None:
                retrieval["unjudged"] += 1
            else:
                retrieval["judged"] += 1
                retrieval["relevant"] += label == "relevant"
        for claim in claims:
            label = _label(claim, "support", {"supported", "unsupported"})
            cited = _strings(claim.get("citations", []), "citations")
            support["total"] += 1
            if label is None:
                support["unjudged"] += 1
            else:
                support["judged"] += 1
                support[label] += 1
            citations["total"] += len(cited)
            citations["valid"] += sum(identity in retrieved for identity in cited)
            citations["invalid"] += sum(identity not in retrieved for identity in cited)
        _metrics(retrieval, support, citations)
        results.append({"id": case["id"], **metrics})
        for group in aggregate:
            for field, value in metrics[group].items():
                if field not in {
                    "judged_precision_at_k",
                    "support_rate",
                    "identity_validity",
                }:
                    aggregate[group][field] += value
    _metrics(aggregate["retrieval"], aggregate["claims"], aggregate["citations"])
    return {
        "label_provenance": dataset["label_provenance"],
        "k": k,
        "interpretation": (
            "Supplied labels are not independently verified. "
            "Unjudged and duplicate rank slots are excluded from judged precision; "
            "citation identity does not establish claim support."
        ),
        "cases": results,
        "aggregate": aggregate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, help="JSON dataset containing supplied judgments"
    )
    parser.add_argument("--k", type=int, default=5, help="rank cutoff (default: 5)")
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    try:
        report = evaluate(json.loads(args.dataset.read_text(encoding="utf-8")), args.k)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
