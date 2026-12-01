# Review packet instructions

`scripts/prepare_evaluation_review.py` prepares an **unreviewed** packet from
existing case questions and saved JSONL attempt records. It pools recognizable
PubMed, DOI and arXiv identities per question; unknown identities stay separate.
It does not fetch papers, verify metadata, determine relevance, or create human
labels. Source metadata is marked `metadata_only` even when a URL exists.

For example, prepare the existing Indic development records:

```bash
uv run python scripts/prepare_evaluation_review.py \
  --cases data/evaluations/scholarly/indic-live-2026-12-02/cases.json \
  --records data/evaluations/scholarly/indic-live-2026-12-02/records.jsonl \
  --output /tmp/indic-review/packet.jsonl \
  --provenance /tmp/indic-review/private-origin-map.json
```

Keep the origin map from reviewers until their independent assessments are
complete; it records original case IDs, run arms and source ranks. The packet
omits those fields and previous scores. It uses non-sequential source and answer
IDs and sorts by those IDs. A paper URL, title, or generated answer can itself
reveal its origin or model; inspect packets for identifying content before
sharing and report any incomplete blinding. Stable identifiers are normalized
only for explicitly recognized formats; unknown or conflicting identifiers
require manual investigation. Normalized identifiers are not proof that a
paper is relevant. The source pool includes only the recorded citations: if the
underlying record omits retrieved papers, those are not silently reconstructed.

For each question, knowledgeable reviewers should independently:

1. Open each source when available and record whether it is relevant,
   partially relevant, irrelevant, or cannot be judged. An inaccessible source
   is unjudged, not irrelevant. Record the evidence and whether it is an
   abstract or full text; do not infer full-text findings from an abstract.
2. Split each answer into atomic claims. Record the answer ID, claim text,
   linked citation ID, paper ID, supporting passage or pointer, source scope,
   and a label: supported, qualified, contradicted, insufficient, or unavailable.
   Unsupported and unjudged claims must remain distinguishable.
3. Assess answer responsiveness, completeness and appropriate uncertainty,
   including legitimate no-evidence or no-search cases. Record reviewer ID,
   qualifications, review date and any conflicts; use the blank fields in the
   packet or an equivalent versioned review file.
4. Review independently before discussing differences. An adjudicator records
   disagreements, final decisions and missing evidence separately. Report review
   coverage, double-review coverage and unjudged counts with any scores.

Review packets may contain user questions and generated answers. Protect them
and the origin map according to the project's privacy rules. Model judgments
are not human review; the script never generates or assumes human annotations.
See the [evaluation protocol](agent-evaluation-protocol.md) for the full rubric,
splitting rules and measurement limitations.
