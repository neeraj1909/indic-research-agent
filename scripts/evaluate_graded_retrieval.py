#!/usr/bin/env python3
"""Score graded retrieval against supplied pooled judgments, not the full literature.

A ranking with any unjudged unique item in the first k slots is unscored. The
ideal ranking is limited to the supplied judged pool and does not prove recall.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

GRADES = {"not_relevant": 0, "partially_relevant": 1, "relevant": 2}


def evaluate(dataset: dict, k: int = 5) -> dict:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(dataset.get("cases"), list):
        raise ValueError("cases must be a list")
    results = []
    seen_ids = set()
    for case in dataset["cases"]:
        case_id, retrieved, evidence = (
            case.get("id"),
            case.get("retrieved"),
            case.get("review_evidence"),
        )
        if not isinstance(case_id, str) or not case_id or case_id in seen_ids:
            raise ValueError("attempt IDs must be unique nonempty strings")
        seen_ids.add(case_id)
        if not isinstance(retrieved, list) or any(
            not isinstance(x, str) or not x for x in retrieved
        ):
            raise ValueError("retrieved must contain nonempty paper IDs")
        if not isinstance(evidence, dict):
            raise ValueError("review_evidence must be an object")
        labels = {}
        for paper_id, item in evidence.items():
            if (
                not isinstance(paper_id, str)
                or not paper_id
                or not isinstance(item, dict)
            ):
                raise ValueError("invalid paper judgment")
            label = item.get("label")
            if label not in {None, "uncertain", *GRADES}:
                raise ValueError(f"unknown relevance label: {label!r}")
            labels[paper_id] = GRADES.get(label)
        seen = set()
        gains, unjudged, duplicates = [], 0, 0
        for paper_id in retrieved[:k]:
            if paper_id in seen:
                duplicates += 1
                gains.append(0)
                continue
            seen.add(paper_id)
            grade = labels.get(paper_id)
            if grade is None:
                unjudged += 1
                gains.append(0)
            else:
                gains.append(grade)
        ideal = sorted(
            (grade for grade in labels.values() if grade is not None), reverse=True
        )[:k]
        dcg = sum(
            (2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(gains, 1)
        )
        idcg = sum(
            (2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ideal, 1)
        )
        score = dcg / idcg if not unjudged and idcg else None
        results.append(
            {
                "id": case_id,
                "ndcg_at_k": score,
                "rank_slots": len(gains),
                "unjudged_unique": unjudged,
                "duplicates": duplicates,
                "judged_pool_size": sum(grade is not None for grade in labels.values()),
                "unscored_reason": "unjudged_results"
                if unjudged
                else "zero_ideal_gain"
                if not idcg
                else None,
            }
        )
    scored = [row["ndcg_at_k"] for row in results if row["ndcg_at_k"] is not None]
    return {
        "k": k,
        "cases": results,
        "scored_attempts": len(scored),
        "total_attempts": len(results),
        "mean_ndcg_at_k": sum(scored) / len(scored) if scored else None,
        "interpretation": (
            "nDCG uses the supplied judged pool as its ideal; missing papers and "
            "unjudged pool items can bias it. Not full-literature recall "
            "or agent quality."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    try:
        result = evaluate(json.loads(args.dataset.read_text(encoding="utf-8")), args.k)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
