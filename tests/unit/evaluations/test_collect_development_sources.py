"""Development pooling must exclude holdout and forbidden providers."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from collect_development_sources import collect_one, make_plan  # noqa: E402

pytestmark = pytest.mark.unit


def case(**updates):
    return {
        "case_id": "dev",
        "split": "development",
        "expected_search": "required",
        "question": "Find papers",
        "allowed_providers": ["pubmed", "arxiv-web"],
        **updates,
    }


def test_plan_excludes_test_and_no_search_and_never_uses_forbidden_providers():
    cases = [
        case(),
        case(case_id="test", split="test"),
        case(case_id="no-search", expected_search="not_required"),
    ]
    plan = make_plan(cases, max_cases=10, repetitions=2)
    assert len(plan) == 4
    assert {item["case_id"] for item in plan} == {"dev"}
    assert {item["provider"] for item in plan} == {"pubmed", "arxiv-web"}
    assert len({item["attempt_id"] for item in plan}) == 4
    keyword_plan = make_plan(
        [case()], max_cases=1, repetitions=1, queries={"dev": "OCR"}
    )
    assert keyword_plan[0]["query"] == "OCR"
    assert keyword_plan[0]["query_origin"] == "query_file"
    with pytest.raises(ValueError, match="missing query"):
        make_plan([case()], max_cases=1, repetitions=1, queries={})
    with pytest.raises(ValueError, match="only pubmed"):
        make_plan(
            [case(allowed_providers=["semantic-scholar"])], max_cases=1, repetitions=1
        )


@pytest.mark.asyncio
async def test_records_single_provider_rank_and_failed_attempt_without_secrets():
    class Service:
        async def search(self, query, *, providers, limit):
            assert providers == ["pubmed"]
            assert query == "Find papers" and limit == 5
            return [
                SimpleNamespace(
                    title="A", source="https://example.org", snippet="S", metadata={}
                )
            ]

    attempt = {
        "attempt_id": "1",
        "case_id": "dev",
        "provider": "pubmed",
        "repetition": 1,
        "query": "Find papers",
    }
    result = await collect_one(Service(), case(), attempt, 5)
    assert result["retrieved_sources_status"] == "observed"
    assert result["retrieved_sources"][0]["rank"] == 1

    class Failure:
        async def search(self, *args, **kwargs):
            raise RuntimeError("credential that must not be recorded")

    failed = await collect_one(Failure(), case(), attempt, 5)
    assert failed["status"] == "failed" and failed["retrieved_sources"] is None
    assert "credential" not in str(failed)
    with pytest.raises(ValueError, match="not allowed"):
        await collect_one(
            Service(), case(), {**attempt, "provider": "semantic-scholar"}, 5
        )
