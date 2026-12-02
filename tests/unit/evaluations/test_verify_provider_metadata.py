"""Provider consistency checks distinguish disagreement from missing evidence."""

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from verify_provider_metadata import parse_arxiv, parse_pubmed, verify  # noqa: E402

pytestmark = pytest.mark.unit


def test_parses_official_shapes_and_normalizes_arxiv_versions():
    assert parse_pubmed({"result": {"uids": ["1"], "1": {"title": "A"}}}) == {
        "pubmed:1": "A"
    }
    atom = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
      <id>https://arxiv.org/abs/2301.12345v2</id><title> A title </title>
    </entry></feed>"""
    assert parse_arxiv(atom) == {"arxiv:2301.12345": " A title "}
    with pytest.raises(ValueError):
        parse_pubmed({"error": "failed"})


def test_reports_matches_differences_missing_and_endpoint_failure():
    records = [
        {
            "case_id": "q",
            "provider": "pubmed",
            "status": "completed",
            "retrieved_sources_status": "observed",
            "retrieved_sources": [
                {"url": "https://pubmed.ncbi.nlm.nih.gov/1/", "title": "A title."},
                {"url": "https://pubmed.ncbi.nlm.nih.gov/2/", "title": "Wrong"},
                {"url": "https://pubmed.ncbi.nlm.nih.gov/3/", "title": "Missing"},
                {"url": "javascript:unsafe", "title": "Unknown"},
            ],
        },
        {
            "case_id": "q",
            "provider": "arxiv-web",
            "status": "completed",
            "retrieved_sources_status": "observed",
            "retrieved_sources": [
                {"url": "https://arxiv.org/abs/2301.12345", "title": "Paper"}
            ],
        },
    ]

    def fetch(group, ids):
        if group == "arxiv":
            raise httpx.ConnectError("offline")
        assert ids == ["pubmed:1", "pubmed:2", "pubmed:3"]
        return {"pubmed:1": "A title", "pubmed:2": "Different"}

    report = verify(records + [{"status": "failed", "retrieved_sources": []}], fetch)
    assert report["counts"] == {
        "title_match": 1,
        "title_differs_review": 1,
        "not_returned": 1,
        "identity_or_provider_unknown": 1,
        "endpoint_unavailable": 1,
    }
    assert report["endpoint_failures"] == {"arxiv": "ConnectError"}
    assert report["unobserved_attempts"] == 1


def test_hyphen_spacing_is_reported_separately():
    records = [
        {
            "provider": "arxiv-web",
            "status": "completed",
            "retrieved_sources_status": "observed",
            "retrieved_sources": [
                {"url": "https://arxiv.org/abs/2301.12345", "title": "Code - Switched"}
            ],
        }
    ]
    report = verify(records, lambda group, ids: {"arxiv:2301.12345": "Code-Switched"})
    assert report["counts"] == {"title_hyphen_spacing_differs": 1}
