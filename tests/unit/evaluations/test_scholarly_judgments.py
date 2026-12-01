"""Judgment metrics must never silently score missing reviews as failures."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[3] / "scripts" / "evaluate_scholarly_judgments.py"
_SPEC = importlib.util.spec_from_file_location("evaluate_scholarly_judgments", _SCRIPT)
assert _SPEC and _SPEC.loader
_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_module)
evaluate = _module.evaluate
pytestmark = pytest.mark.unit


def test_judged_precision_and_claim_support_exclude_unreviewed():
    data = {
        "label_provenance": "synthetic example",
        "cases": [
            {
                "id": "q1",
                "retrieved": ["paper-a", "paper-b", "paper-c", "paper-a"],
                "relevance": {
                    "paper-a": {"reviewed": True, "label": "relevant"},
                    "paper-b": {"reviewed": True, "label": "irrelevant"},
                    "paper-c": {"reviewed": False, "label": "relevant"},
                },
                "claims": [
                    {
                        "citations": ["paper-a", "missing"],
                        "reviewed": True,
                        "support": "supported",
                    },
                    {
                        "citations": ["paper-b"],
                        "reviewed": True,
                        "support": "unsupported",
                    },
                    {"citations": [], "reviewed": False, "support": "supported"},
                    {"citations": [], "reviewed": True, "support": None},
                ],
            }
        ],
    }
    result = evaluate(data, k=4)
    metrics = result["cases"][0]
    assert metrics["retrieval"] == {
        "rank_slots": 4,
        "judged": 2,
        "relevant": 1,
        "unjudged": 1,
        "duplicates": 1,
        "judged_precision_at_k": 0.5,
    }
    assert metrics["claims"] == {
        "total": 4,
        "judged": 2,
        "supported": 1,
        "unsupported": 1,
        "unjudged": 2,
        "support_rate": 0.5,
    }
    assert metrics["citations"]["valid"] == 2
    assert metrics["citations"]["total"] == 3
    assert metrics["citations"]["identity_validity"] == pytest.approx(2 / 3)
    assert result["aggregate"]["retrieval"] == metrics["retrieval"]
    assert result["label_provenance"] == "synthetic example"


def test_no_judgments_or_citations_are_unscored():
    result = evaluate(
        {
            "label_provenance": "none",
            "cases": [{"id": "q", "retrieved": ["new"], "claims": [{}]}],
        },
        k=5,
    )
    metrics = result["aggregate"]
    assert metrics["retrieval"]["judged_precision_at_k"] is None
    assert metrics["retrieval"]["unjudged"] == 1
    assert metrics["claims"]["support_rate"] is None
    assert metrics["claims"]["unjudged"] == 1
    assert metrics["citations"]["identity_validity"] is None


@pytest.mark.parametrize(
    "data",
    [
        {
            "label_provenance": "x",
            "cases": [
                {
                    "id": "q",
                    "retrieved": ["a"],
                    "relevance": {"a": {"reviewed": True, "label": "maybe"}},
                }
            ],
        },
        {"label_provenance": "x", "cases": [{"id": "q"}, {"id": "q"}]},
        {
            "label_provenance": "x",
            "cases": [
                {"id": "q", "claims": [{"reviewed": "yes", "support": "supported"}]}
            ],
        },
    ],
)
def test_invalid_input_rejected(data):
    with pytest.raises(ValueError):
        evaluate(data, k=3)


def test_cli_emits_json_and_rejects_bad_k(tmp_path):
    dataset = tmp_path / "input.json"
    dataset.write_text(
        json.dumps({"label_provenance": "unreviewed", "cases": [{"id": "q"}]})
    )
    command = [sys.executable, "scripts/evaluate_scholarly_judgments.py", str(dataset)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["aggregate"]["claims"]["support_rate"] is None
    bad = subprocess.run([*command, "--k", "0"], capture_output=True, text=True)
    assert bad.returncode != 0
