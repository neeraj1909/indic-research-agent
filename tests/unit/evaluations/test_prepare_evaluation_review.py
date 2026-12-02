import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "prepare_evaluation_review",
    Path(__file__).parents[3] / "scripts" / "prepare_evaluation_review.py",
)
assert _spec and _spec.loader
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
build_packets = _module.build_packets
pytestmark = pytest.mark.unit


def test_arxiv_versions_are_pooled_as_the_same_paper():
    cases = [{"id": "q", "question": "Find research"}]
    records = [
        {"case_id": "q", "citations": [{"url": "https://arxiv.org/abs/2301.12345v1"}]},
        {"case_id": "q", "citations": [{"url": "https://arxiv.org/abs/2301.12345v2"}]},
    ]
    packet, provenance = build_packets(cases, records)
    assert len(packet[0]["sources"]) == 1
    assert len(provenance["cases"][0]["sources"][0]["occurrences"]) == 2


def test_source_only_pool_does_not_invent_blank_answers():
    packet, provenance = build_packets(
        [{"id": "q", "question": "Find research"}],
        [
            {
                "case_id": "q",
                "retrieved_sources_status": "observed",
                "retrieved_sources": [{"url": "https://arxiv.org/abs/2301.12345"}],
            }
        ],
    )
    assert len(packet[0]["sources"]) == 1
    assert packet[0]["answers"] == []
    assert provenance["cases"][0]["answers"] == []


def test_pools_known_sources_and_keeps_unknown_separately():
    cases = [{"id": "q1", "question": "Find research"}]
    records = [
        {
            "case_id": "q1",
            "arm": "secret-a",
            "repetition": 1,
            "answer": "First [S1]",
            "score": 1,
            "citations": [
                {
                    "citation_id": "S1",
                    "identity": "pubmed:123",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/123/",
                    "title": "Paper",
                },
                {"citation_id": "S2", "title": "Unidentified"},
            ],
        },
        {
            "case_id": "q1",
            "arm": "secret-b",
            "repetition": 2,
            "answer": "Second [S1]",
            "claim_support": "supported",
            "citations": [
                {"citation_id": "S1", "identity": "pubmed:123", "title": "Paper"},
                {"citation_id": "S2", "title": "Unidentified"},
            ],
        },
    ]
    packet, provenance = build_packets(cases, records)
    assert len(packet[0]["sources"]) == 3
    assert sorted(
        len(source["occurrences"]) for source in provenance["cases"][0]["sources"]
    ) == [1, 1, 2]
    assert packet[0]["sources"][0]["source_scope"] == "metadata_only"
    assert packet[0]["review"]["source_relevance"] == []
    rendered = json.dumps(packet)
    assert "secret-a" not in rendered and "secret-b" not in rendered
    assert '"score"' not in rendered and '"claim_support"' not in rendered
    second_packet, _ = build_packets(cases, records)
    assert packet[0]["review_id"] != second_packet[0]["review_id"]
    assert (
        packet[0]["answers"][0]["answer_id"]
        != second_packet[0]["answers"][0]["answer_id"]
    )


def test_packet_outputs_are_private_and_never_overwrite(tmp_path, monkeypatch):
    cases = tmp_path / "cases.json"
    records = tmp_path / "records.jsonl"
    packet = tmp_path / "packet.jsonl"
    provenance = tmp_path / "origins.json"
    cases.write_text(json.dumps([{"id": "q", "question": "Question"}]))
    records.write_text(json.dumps({"case_id": "q", "answer": "Answer"}) + "\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "packet",
            "--cases",
            str(cases),
            "--records",
            str(records),
            "--output",
            str(packet),
            "--provenance",
            str(provenance),
        ],
    )
    _module.main()
    assert stat.S_IMODE(os.stat(provenance).st_mode) == 0o600
    contents = packet.read_text(), provenance.read_text()
    with pytest.raises(FileExistsError):
        _module.main()
    assert (packet.read_text(), provenance.read_text()) == contents


def test_existing_origin_map_does_not_leave_packet(tmp_path, monkeypatch):
    cases, records, packet, provenance = (
        tmp_path / name
        for name in ("cases.json", "records.jsonl", "packet.jsonl", "origins.json")
    )
    cases.write_text(json.dumps([{"id": "q", "question": "Question"}]))
    records.write_text(json.dumps({"case_id": "q"}) + "\n")
    provenance.write_text("existing")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "packet",
            "--cases",
            str(cases),
            "--records",
            str(records),
            "--output",
            str(packet),
            "--provenance",
            str(provenance),
        ],
    )
    with pytest.raises(FileExistsError):
        _module.main()
    assert provenance.read_text() == "existing"
    assert not packet.exists()


def test_missing_or_duplicate_case_ids_are_errors():
    with pytest.raises(ValueError):
        build_packets([{"id": "q1", "question": "one"}], [{"case_id": "missing"}])
    with pytest.raises(ValueError):
        build_packets(
            [{"id": "q1", "question": "one"}, {"id": "q1", "question": "two"}], []
        )


def test_empty_identity_never_dedupes():
    packet, _ = build_packets(
        [{"id": "q", "question": "Q"}],
        [{"case_id": "q", "citations": [{"identity": ""}, {"identity": ""}]}],
    )
    assert len(packet[0]["sources"]) == 2


def test_pools_all_retrieved_sources_and_preserves_citation_links():
    cases = [{"id": "q", "question": "Find research"}]
    cited = {"citation_id": "S1", "identity": "pubmed:123", "title": "Cited"}
    unlinked = {
        "citation_id": "S2",
        "identity": "pubmed:456",
        "title": "Uncited",
        "rank": 2,
        "snippet": "Untrusted abstract",
    }
    packet, provenance = build_packets(
        cases,
        [
            {
                "case_id": "q",
                "answer": "Result [S1]",
                "citations": [cited],
                "retrieved_sources": [cited, unlinked],
                "retrieved_sources_status": "observed",
            }
        ],
    )
    assert len(packet[0]["sources"]) == 2
    by_title = {item["title"]: item for item in packet[0]["sources"]}
    assert packet[0]["answers"][0]["citations"] == [
        {"citation_id": "S1", "paper_id": by_title["Cited"]["paper_id"]}
    ]
    assert all(item["source_scope"] == "metadata_only" for item in by_title.values())
    assert "Untrusted abstract" not in json.dumps(packet)
    assert packet[0]["source_pool_status"] == "observed"
    origins = {item["identity"]: item for item in provenance["cases"][0]["sources"]}
    assert origins["pubmed:456"]["occurrences"][0]["rank"] == 2


def test_legacy_citation_fallback_reports_unknown_pool():
    packet, _ = build_packets(
        [{"id": "q", "question": "Q"}],
        [{"case_id": "q", "citations": [{"citation_id": "S1", "title": "Unknown"}]}],
    )
    assert len(packet[0]["sources"]) == 1
    assert packet[0]["source_pool_status"] == "unknown"
    assert (
        packet[0]["answers"][0]["citations"][0]["paper_id"]
        == packet[0]["sources"][0]["paper_id"]
    )
