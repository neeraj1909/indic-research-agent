import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[3] / "scripts" / "evaluate_scholarly_replay.py"
sys.path.insert(0, str(_SCRIPT.parent))
_SPEC = importlib.util.spec_from_file_location("evaluate_scholarly_replay", _SCRIPT)
assert _SPEC and _SPEC.loader
_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_module)
replay = _module.replay
pytestmark = pytest.mark.unit


def test_preserves_failures_and_unrun_without_inventing_judgments():
    records = [
        {
            "case_id": "one",
            "arm": "no_decisions",
            "repetition": 1,
            "status": "completed",
            "citations": [],
            "citations_present": False,
            "citation_identity": {"valid_occurrences": 0, "occurrences": 0},
            "citation_identity_status": "observed",
            "source_records_present": False,
            "retrieved_context_status": "observed",
        },
        {
            "case_id": "two",
            "arm": "no_decisions",
            "repetition": 1,
            "status": "failed",
            "failure_class": "timeout",
            "citations": [],
        },
    ]
    result = replay(records, requested_attempts=3)
    assert result["attempts"] == {"requested": 3, "recorded": 2, "unrun": 1}
    assert result["records"][1]["failure_class"] == "timeout"
    assert result["summary"]["claim_support"] == "unscored"
    assert result == replay(records, requested_attempts=3)


def test_rejects_duplicate_attempts_and_inconsistent_manifest():
    record = {"case_id": "x", "arm": "a", "repetition": 1, "status": "failed"}
    with pytest.raises(ValueError, match="duplicate"):
        replay([record, record])
    with pytest.raises(ValueError, match="requested"):
        replay([record], requested_attempts=0)


def test_missing_requested_count_is_unknown():
    result = replay([])
    assert result["attempts"]["unrun"] is None
