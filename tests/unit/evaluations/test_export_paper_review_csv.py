import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from export_paper_review_csv import paper_rows  # noqa: E402

pytestmark = pytest.mark.unit


def test_exports_only_paper_fields_and_rejects_duplicate_ids():
    packets = [
        {
            "review_id": "r",
            "question": "Q",
            "sources": [
                {
                    "paper_id": "p",
                    "title": "Paper",
                    "url": "https://example.org",
                    "rank": 1,
                }
            ],
            "answers": [{"text": "not shown"}],
        }
    ]
    rows = paper_rows(packets)
    assert rows == [
        {
            "review_id": "r",
            "question": "Q",
            "paper_id": "p",
            "title": "Paper",
            "url": "https://example.org",
        }
    ]
    packets[0]["sources"].append(packets[0]["sources"][0])
    with pytest.raises(ValueError, match="unique"):
        paper_rows(packets)


def test_untrusted_spreadsheet_fields_are_not_formula_cells():
    rows = paper_rows(
        [
            {
                "review_id": "r",
                "question": "Q",
                "sources": [{"paper_id": "p", "title": " =1+1", "url": "\t@danger"}],
            }
        ]
    )
    assert rows[0]["title"].startswith("'")
    assert rows[0]["url"].startswith("'")
