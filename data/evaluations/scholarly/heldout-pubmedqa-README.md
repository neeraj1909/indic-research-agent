# Public PubMedQA test sample

The sample in `heldout-pubmedqa-selection.json` was selected from the authors'
public 500-case PQA-L test partition: `random.Random(20261202)` sampled ten
questions per gold label and shuffled them; three separate smoke questions are
excluded. It is a **balanced sample**, so its aggregate score does not estimate
performance at natural label prevalence. The original paper describes PQA-L as
expert annotated; its gold yes/no/maybe labels summarize individual papers.
The dataset and split are public and could have appeared in model training:
this is not a private, contamination-free holdout.

Sources: [PubMedQA paper](https://aclanthology.org/D19-1259/), [author repository](https://github.com/pubmedqa/pubmedqa/tree/1cbae8e92f72f20c8d3747cbb3bf5bc53554d997),
[author split script](https://github.com/pubmedqa/pubmedqa/blob/1cbae8e92f72f20c8d3747cbb3bf5bc53554d997/preprocess/split_dataset.py).
The repository declares MIT license; verify rights for any separately reused
underlying source texts. This project does not redistribute the full source data.

The original task gives a paper's abstract without its conclusion to the model.
Our experiment instead instructs the actual agent to search live PubMed using
only the numeric target PMID as the tool query; the recorded calls show whether
it follows that instruction. This is assisted known-target lookup,
not an autonomous discovery test. The model sees neither the benchmark label nor the provided
abstract in the input, but its provider may retrieve the paper's conclusion
or newer/other papers. A disagreement with the original label does not prove
that the agent's conclusion is wrong. The benchmark is biomedical and English,
so it does not establish Indic-language coverage or general scholarly quality.

To reconstruct the author split in an isolated temporary directory (the author
script creates and removes fold directories in its working tree):

```bash
PUBMEDQA_DIR=$(mktemp -d)
git clone https://github.com/pubmedqa/pubmedqa.git "$PUBMEDQA_DIR/pubmedqa"
git -C "$PUBMEDQA_DIR/pubmedqa" checkout 1cbae8e92f72f20c8d3747cbb3bf5bc53554d997
(cd "$PUBMEDQA_DIR/pubmedqa/preprocess" && python3 split_dataset.py pqal)
uv run python scripts/evaluate_scholarly_heldout.py prepare \
  --source "$PUBMEDQA_DIR/pubmedqa/data/test_set.json" \
  --selection data/evaluations/scholarly/heldout-pubmedqa-selection.json \
  --cases /tmp/pubmedqa-cases.json --gold /tmp/pubmedqa-gold.json
```

The scorer verifies the selected input's SHA-256 against the selection
manifest. Keep the gold file separate from the model input. To make the
three-case smoke set, use the same command with `--selection-key smoke` and
separate output paths. The actual live runner must emit JSONL records with
`case_id`, `arm`, `repetition`, `status`, `answer`, `citations`, `cited_ids`,
and `retrieved_context_status`; the existing comparison runner emits these.

```bash
uv run python scripts/evaluate_scholarly_heldout.py score \
  --gold /tmp/pubmedqa-gold.json --records /tmp/pubmedqa-run/records.jsonl \
  --arms no_decisions --repetitions 2 --output /tmp/pubmedqa-score.json
```

Scoring recognizes only a leading explicit `Answer: yes`, `Answer: no`, or
`Answer: maybe` label. Missing, failed, unparseable and abstaining attempts
remain in the expected denominator. Structured abstention outcomes and selected
explicit no-evidence phrases are unscored; ordinary uncertainty can still be a
valid `maybe` label. These phrase checks are imperfect and can miss or misread
an abstention: inspect `review_required` and the original response records.
Report conditional accuracy and classification
coverage together; use `correct_over_expected` only as a conservative operational
count, not a pure correctness measure. A confusion matrix exposes each class.
Target PMID presence among the first `k` returned items and target citation are
reported separately, including unknown identity/context counts. Absence of the
target PMID is not evidence that other papers are irrelevant or claims are
unsupported. Independent passage-level review is still needed for those claims.
