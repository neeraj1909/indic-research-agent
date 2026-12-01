#!/usr/bin/env python3
"""Prepare and score an external PubMedQA sample against real agent runs.

This is NOT the official abstract-given PubMedQA protocol: the agent searches
live sources, so differences can reflect retrieval, newer evidence and output
format, as well as biomedical reasoning. The public dataset is not a private or
contamination-free holdout. Its original label summarizes one article, not the
consensus of all papers. The question file and gold labels are separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

LABELS = ("yes", "no", "maybe")
PREFIX = re.compile(
    r"^\s*(?:\*\*)?answer\s*:\s*(?:\*\*)?\s*(yes|no|maybe)\b"
    r"(?=[ \t]*(?:\*\*)?(?:[.,;:!?]|\n|$))",
    re.I,
)
NO_EVIDENCE = re.compile(
    r"\b(?:no (?:retrieved |relevant |usable |sufficient )?"
    r"(?:evidence|sources|articles|papers|results) (?:is|are|was|were) "
    r"(?:available|retrieved|found(?!\s+(?:that|of|for|to|supporting)\b))|"
    r"(?:could not|cannot|can't|unable to) (?:find|retrieve|access) "
    r"(?:any |the |relevant )?(?:evidence|sources|articles|papers|results))\b",
    re.I,
)
CANNOT_DETERMINE = re.compile(
    r"\b(?:i |we )?(?:cannot|can't|could not|couldn't|am unable to|"
    r"are unable to|unable to) (?:determine|conclude|answer|tell)\b",
    re.I,
)
INSUFFICIENT_TO_DECIDE = re.compile(
    r"\b(?:insufficient (?:evidence|information)|"
    r"(?:evidence|information) (?:is|was|remains) insufficient) "
    r"to (?:answer|determine|conclude|draw a conclusion)\b",
    re.I,
)
SOURCE_REVISION = "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997"
SOURCE_URL = (
    "https://raw.githubusercontent.com/pubmedqa/pubmedqa/"
    f"{SOURCE_REVISION}/data/ori_pqal.json"
)


def prepare(
    source: Path, per_label: int, seed: str, selection: list[str] | None = None
) -> tuple[list[dict], dict]:
    raw = source.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("source must be the nonempty official PQA-L object")
    if per_label < 1:
        raise ValueError("per-label count must be positive")
    if not seed:
        raise ValueError("seed must not be empty")
    for pmid, item in payload.items():
        if (
            not isinstance(pmid, str)
            or not pmid.isdigit()
            or not isinstance(item, dict)
            or not isinstance(item.get("QUESTION"), str)
            or not item["QUESTION"].strip()
            or item.get("final_decision") not in LABELS
        ):
            raise ValueError(f"invalid PQA-L case {pmid!r}")
    # Sample each class by hash; gold labels are never put in model prompts.
    if selection is not None:
        if (
            not selection
            or len(set(selection)) != len(selection)
            or any(pmid not in payload for pmid in selection)
        ):
            raise ValueError("selection must contain unique known PMIDs")
        selected = selection
    else:
        selected = []
        for label in LABELS:
            candidates = [i for i in payload if payload[i]["final_decision"] == label]
            if len(candidates) < per_label:
                raise ValueError(f"not enough cases for label {label}")
            selected.extend(
                sorted(
                    candidates,
                    key=lambda pmid: (
                        hashlib.sha256(f"{seed}:{pmid}".encode()).hexdigest(),
                        pmid,
                    ),
                )[:per_label]
            )
    cases = [
        {
            "id": f"pubmedqa:{pmid}",
            "question": (
                f"For the search tool, use exactly {pmid} as the search query, "
                "without other words or symbols. "
                f"Find and use the PubMed study PMID {pmid}. "
                f"{payload[pmid]['QUESTION']} "
                "Begin your answer with 'Answer: yes', 'Answer: no', or "
                "'Answer: maybe', and cite your sources. If the evidence is "
                "insufficient, say so."
            ),
        }
        for pmid in selected
    ]
    gold = {
        "original_source_url": SOURCE_URL,
        "source_revision": SOURCE_REVISION,
        "source_artifact": (
            "input file, e.g. author seed-0 test_set.json derived from ori_pqal.json"
        ),
        "author_split_url": (
            "https://github.com/pubmedqa/pubmedqa/blob/"
            f"{SOURCE_REVISION}/preprocess/split_dataset.py"
        ),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "selection": "explicit selection"
        if selection is not None
        else ("lowest SHA-256(seed:PMID) within each gold label"),
        "seed": seed,
        "count": len(selected),
        "per_label": per_label,
        "protocol": (
            "live search plus agent response; not official abstract-given PubMedQA"
        ),
        "labels": {
            f"pubmedqa:{pmid}": payload[pmid]["final_decision"] for pmid in selected
        },
    }
    return cases, gold


def score(
    gold: dict, records: list[dict], arms: list[str], repetitions: int, k: int = 5
) -> dict:
    labels = gold.get("labels") if isinstance(gold, dict) else None
    if (
        not isinstance(labels, dict)
        or not labels
        or any(
            not isinstance(case_id, str) or not case_id or label not in LABELS
            for case_id, label in labels.items()
        )
    ):
        raise ValueError("gold labels must be a nonempty ID-to-yes/no/maybe object")
    if not arms or len(set(arms)) != len(arms) or any(not arm for arm in arms):
        raise ValueError("arms must be unique nonempty strings")
    if repetitions < 1 or k < 1:
        raise ValueError("repetitions and k must be positive")
    observations = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("records must be objects")
        key = (record.get("case_id"), record.get("arm"), record.get("repetition"))
        if (
            key[0] not in labels
            or key[1] not in arms
            or not isinstance(key[2], int)
            or isinstance(key[2], bool)
            or not 1 <= key[2] <= repetitions
            or key in observations
        ):
            raise ValueError(f"unexpected or duplicate record key {key!r}")
        observations[key] = record
    by_arm = {}
    review_required = []
    for arm in arms:
        counts = Counter()
        confusion = {g: {p: 0 for p in LABELS} for g in LABELS}
        for case_id, expected in labels.items():
            pmid = case_id.removeprefix("pubmedqa:")
            for rep in range(1, repetitions + 1):
                counts["expected"] += 1
                row = observations.get((case_id, arm, rep))
                if row is None:
                    counts["missing"] += 1
                    continue
                counts["attempted"] += 1
                if row.get("status") != "completed":
                    counts["failed"] += 1
                    continue
                counts["completed"] += 1
                citations = row.get("citations")
                target_items = [
                    item
                    for item in (citations[:k] if isinstance(citations, list) else [])
                    if isinstance(item, dict)
                    and str(item.get("identity", "")).casefold() == f"pubmed:{pmid}"
                ]
                target_found = bool(target_items)
                counts["target_retrieved_at_k"] += target_found
                context_complete = (
                    isinstance(citations, list)
                    and row.get("retrieved_context_status") == "observed"
                    and all(
                        isinstance(item, dict)
                        and isinstance(item.get("identity"), str)
                        and bool(item["identity"])
                        for item in citations[:k]
                    )
                )
                counts["target_retrieval_unknown"] += not (
                    context_complete or target_found
                )
                cited_ids = row.get("cited_ids")
                valid_cited = isinstance(cited_ids, list) and all(
                    isinstance(item, str) and bool(item.strip()) for item in cited_ids
                )
                valid_target_ids = all(
                    isinstance(item.get("citation_id"), str)
                    and bool(item["citation_id"].strip())
                    for item in target_items
                )
                target_cited = bool(
                    valid_cited
                    and any(
                        isinstance(item.get("citation_id"), str)
                        and bool(item["citation_id"].strip())
                        and item["citation_id"] in cited_ids
                        for item in target_items
                    )
                )
                counts["target_cited_at_k"] += target_cited
                if not target_cited and (
                    not valid_cited
                    or not (context_complete or target_found)
                    or not valid_target_ids
                ):
                    counts["target_citation_unknown"] += 1
                answer = row.get("answer")
                match = PREFIX.match(answer) if isinstance(answer, str) else None
                # Limit matching to answer prose; a paper title in Sources may
                # itself contain the same words. 'Maybe' is a real gold class,
                # so uncertainty alone does not exclude it.
                prose = re.split(
                    r"\n\s*(?:\*\*)?Sources\s*:",
                    answer if isinstance(answer, str) else "",
                    maxsplit=1,
                    flags=re.I,
                )[0]
                abstains = (
                    row.get("answer_outcome")
                    in {"no_evidence_abstention", "citation_abstention"}
                    or bool(NO_EVIDENCE.search(prose))
                    or bool(
                        match
                        and match.group(1).lower() != "maybe"
                        and (
                            CANNOT_DETERMINE.search(prose)
                            or INSUFFICIENT_TO_DECIDE.search(prose)
                        )
                    )
                )
                if not match or abstains:
                    counts["unscored_format_or_abstention"] += 1
                    review_required.append(
                        {
                            "case_id": case_id,
                            "arm": arm,
                            "repetition": rep,
                            "reason": "abstention"
                            if abstains
                            else "unrecognized format",
                            "answer": answer,
                        }
                    )
                    continue
                prediction = match.group(1).lower()
                counts["classified"] += 1
                counts["correct"] += prediction == expected
                confusion[expected][prediction] += 1
                if target_found:
                    counts["classified_with_target"] += 1
                    counts["correct_with_target"] += prediction == expected
        classified = counts["classified"]
        expected_n = counts["expected"]
        by_arm[arm] = {
            name: counts[name]
            for name in (
                "expected",
                "attempted",
                "missing",
                "failed",
                "completed",
                "classified",
                "unscored_format_or_abstention",
                "correct",
            )
        } | {
            "accuracy_among_classified": counts["correct"] / classified
            if classified
            else None,
            "correct_over_expected": counts["correct"] / expected_n,
            "target_retrieved_at_k": counts["target_retrieved_at_k"],
            "target_retrieval_unknown": counts["target_retrieval_unknown"],
            "target_cited_at_k": counts["target_cited_at_k"],
            "target_citation_unknown": counts["target_citation_unknown"],
            "classified_with_target": counts["classified_with_target"],
            "correct_with_target": counts["correct_with_target"],
            "confusion_actual_by_predicted": confusion,
        }
    return {
        "protocol": gold.get("protocol"),
        "gold_distribution": dict(Counter(labels.values())),
        "k": k,
        "review_required": review_required,
        "warning": (
            "Public cases are not a private holdout. Scores compare the live-search "
            "agent with original-article labels, not current scientific consensus; "
            "unclassified answers and failed or missing attempts remain visible."
        ),
        "arms": by_arm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--cases", type=Path, required=True)
    prep.add_argument("--gold", type=Path, required=True)
    prep.add_argument("--per-label", type=int, default=10)
    prep.add_argument("--seed", default="indic-research-pubmedqa-v1")
    prep.add_argument("--selection", type=Path)
    prep.add_argument("--selection-key", default="selected")
    scoring = sub.add_parser("score")
    scoring.add_argument("--gold", type=Path, required=True)
    scoring.add_argument("--records", type=Path, required=True)
    scoring.add_argument(
        "--arms", nargs="+", default=["no_decisions", "with_decisions"]
    )
    scoring.add_argument("--repetitions", type=int, default=1)
    scoring.add_argument("--top-k", type=int, default=5)
    scoring.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        selection = None
        if args.selection:
            manifest = json.loads(args.selection.read_text())
            if (
                manifest.get("test_sha256")
                != hashlib.sha256(args.source.read_bytes()).hexdigest()
            ):
                raise ValueError("selection source hash does not match input")
            selection = [item["pmid"] for item in manifest[args.selection_key]]
        cases, gold = prepare(args.source, args.per_label, args.seed, selection)
        for path, obj in ((args.cases, cases), (args.gold, gold)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    else:
        records = [
            json.loads(line)
            for line in args.records.read_text().splitlines()
            if line.strip()
        ]
        result = score(
            json.loads(args.gold.read_text()),
            records,
            args.arms,
            args.repetitions,
            args.top_k,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
