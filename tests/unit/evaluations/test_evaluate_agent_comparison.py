from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from indic_research_agent.agent.decision import DecisionRoute
from indic_research_agent.agent.decisions_live import LiveDecisionResult
from indic_research_agent.config import AppSettings
from indic_research_agent.services.agent_service import AgentService

_SCRIPT = Path(__file__).parents[3] / "scripts" / "evaluate_agent_comparison.py"
_SPEC = importlib.util.spec_from_file_location("evaluate_agent_comparison", _SCRIPT)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

Frame = _MODULE.Frame
load_frames = _MODULE.load_frames
normalized_em = _MODULE.normalized_em
normalized_reference_contains = _MODULE.normalized_reference_contains
run_comparison = _MODULE.run_comparison
summarize_records = _MODULE.summarize_records
live_decision_call = _MODULE._live_decision_call

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_live_evaluator_uses_direct_openai_transport(monkeypatch) -> None:
    calls: list[tuple[str, str, str]] = []

    async def fake_post(question, model, *, api_key, timeout_seconds):
        assert timeout_seconds == 5.0
        calls.append((question, model, api_key))
        return (
            LiveDecisionResult(
                DecisionRoute.RESEARCH,
                model,
                model,
                {"total_tokens": 2},
            ),
            1.5,
            200,
        )

    from pydantic import SecretStr

    monkeypatch.setattr(
        _MODULE,
        "get_settings",
        lambda: AppSettings(
            _env_file=None, decisions_api_key=SecretStr("explicit-test-key")
        ),
    )
    monkeypatch.setattr(_MODULE, "post_decision", fake_post)
    result = await live_decision_call("gpt-6-luna")("Find sources")

    assert result == {
        "status": "ok",
        "route": "research",
        "resolved_model": "gpt-6-luna",
        "elapsed_ms": 1.5,
        "usage": {"total_tokens": 2},
    }
    assert calls == [("Find sources", "gpt-6-luna", "explicit-test-key")]


class FakeGraph:
    def __init__(self, answer: str, *, fail: bool = False) -> None:
        self.answer = answer
        self.fail = fail

    async def astream(self, *_args, **_kwargs):
        if self.fail:
            raise RuntimeError("controlled graph failure")
        yield (
            "updates",
            {
                "final_answer": self.answer,
                "retrieved_context": [
                    json.dumps(
                        {"results": [{"document_id": "doc-1", "title": "Source"}]}
                    )
                ],
                "tool_call_count": 0,
            },
        )


def service_factory_with_real_decision_mode(modes: list[str], decisions: list[str]):
    def factory(mode: str) -> AgentService:
        modes.append(mode)
        settings = AppSettings(
            _env_file=None,
            decisions_mode="active" if mode == "with_decisions" else "off",
        )

        async def provider(request):
            decisions.append(request.text)
            return {
                "model": "test",
                "answers": [
                    {
                        "type": "choice",
                        "name": "route",
                        "choice": "research",
                        "probabilities": [],
                    }
                ],
            }

        recorder = _MODULE._RecordingDecisionProvider(
            lambda question: provider(type("Request", (), {"text": question})())
        )
        service = AgentService(
            FakeGraph("answer from " + mode),
            settings=settings,
            decisions_provider=recorder if mode == "with_decisions" else None,
        )
        if mode == "with_decisions":
            service._comparison_decision_recorder = recorder
        return service

    return factory


@pytest.mark.asyncio
async def test_pairs_real_agent_service_both_arms_and_preserves_nonidentical_answer():
    modes: list[str] = []
    decisions: list[str] = []

    records = await run_comparison(
        [Frame(0, {"id": "case-1", "question": "Find sources"})],
        service_factory=service_factory_with_real_decision_mode(modes, decisions),
        model="test-model",
        repetitions=1,
        limit=1,
    )

    assert modes == ["no_decisions", "with_decisions"] or modes == [
        "with_decisions",
        "no_decisions",
    ]
    assert decisions == ["Find sources"]
    assert {record["arm"] for record in records} == {"no_decisions", "with_decisions"}
    assert all(record["status"] == "completed" for record in records)
    assert all(record["source_records_present"] for record in records)
    assert all(not record["citations_present"] for record in records)
    assert all(record["normalized_arm_equivalence_em"] is False for record in records)
    assert all(
        record["decision_request_count"]
        == (1 if record["arm"] == "with_decisions" else 0)
        for record in records
    )
    assert all(record["needs_human_review"] for record in records)


@pytest.mark.asyncio
async def test_failure_and_missing_case_are_retained_without_breaking_pair() -> None:
    def factory(mode: str) -> AgentService:
        settings = AppSettings(
            _env_file=None,
            decisions_mode="active" if mode == "with_decisions" else "off",
        )

        async def decision(_question: str):
            return {"status": "ok", "route": "research", "resolved_model": "test"}

        recorder = _MODULE._RecordingDecisionProvider(decision)
        service = AgentService(
            FakeGraph("ok", fail=mode == "no_decisions"),
            settings=settings,
            decisions_provider=recorder if mode == "with_decisions" else None,
        )
        if mode == "with_decisions":
            service._comparison_decision_recorder = recorder
        return service

    records = await run_comparison(
        [
            Frame(0, {"id": "failed", "question": "Q"}),
            Frame(1, {"id": "missing"}),
        ],
        service_factory=factory,
        model="test-model",
        repetitions=1,
        limit=2,
    )

    by_key = {(record["case_id"], record["arm"]): record for record in records}
    assert by_key["failed", "no_decisions"]["failure_class"] == "agent_failed"
    assert by_key["failed", "with_decisions"]["status"] == "completed"
    assert by_key["missing", "no_decisions"]["failure_class"] == "missing_question"
    assert by_key["missing", "with_decisions"]["failure_class"] == "missing_question"
    assert summarize_records(records)["pairs"] == 2


def test_normalized_em_and_summary_denominators_are_conservative() -> None:
    assert normalized_em("A  B", "a b") is True
    assert normalized_em("A", "B") is False
    assert normalized_em("", "B") is None
    summary = summarize_records(
        [
            {
                "pair_id": "1",
                "arm": "no_decisions",
                "status": "completed",
                "citations_present": False,
                "normalized_arm_equivalence_em": True,
                "normalized_reference_exact_match": True,
                "normalized_reference_contained_in_answer": True,
                "needs_human_review": False,
            },
            {
                "pair_id": "1",
                "arm": "with_decisions",
                "status": "completed",
                "citations_present": True,
                "normalized_arm_equivalence_em": True,
                "normalized_reference_exact_match": False,
                "normalized_reference_contained_in_answer": False,
                "needs_human_review": False,
            },
            {
                "pair_id": "2",
                "arm": "no_decisions",
                "status": "failed",
                "citations_present": False,
                "normalized_arm_equivalence_em": None,
                "needs_human_review": True,
            },
            {
                "pair_id": "2",
                "arm": "with_decisions",
                "status": "completed",
                "citations_present": False,
                "normalized_arm_equivalence_em": None,
                "needs_human_review": True,
            },
        ]
    )
    assert summary["normalized_arm_equivalence_em_pairs"] == 1
    assert summary["normalized_arm_equivalence_em_denominator"] == 1
    assert summary["citation_absent_records"] == 2
    assert summary["citation_presence_denominator"] == 3
    assert summary["citation_presence_unknown_records"] == 1
    assert summary["needs_human_review_pairs"] == 1


def test_loader_rejects_missing_published_frames_without_inventing_cases(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="published FRAMES subset is missing"):
        load_frames(tmp_path / "frames")


def test_reference_metrics_use_gold_not_the_other_arm() -> None:
    assert (
        normalized_reference_contains("The answer is Jane Ballou.", "Jane Ballou")
        is True
    )
    assert normalized_reference_contains("Jane", "Jane Ballou") is False
    records = [
        {
            "pair_id": "1",
            "arm": "no_decisions",
            "status": "completed",
            "citations_present": True,
            "normalized_arm_equivalence_em": False,
            "normalized_reference_exact_match": True,
            "normalized_reference_contained_in_answer": True,
            "needs_human_review": False,
            "decision_request_count": 0,
        },
        {
            "pair_id": "1",
            "arm": "with_decisions",
            "status": "completed",
            "citations_present": True,
            "normalized_arm_equivalence_em": False,
            "normalized_reference_exact_match": False,
            "normalized_reference_contained_in_answer": True,
            "needs_human_review": False,
            "decision_request_count": 1,
        },
    ]
    summary = summarize_records(records)
    assert summary["by_arm"]["no_decisions"]["reference_exact_match"] == 1
    assert summary["by_arm"]["with_decisions"]["reference_exact_match"] == 0
    assert summary["by_arm"]["with_decisions"]["decision_request_count"] == 1


def test_live_factory_pins_selected_generation_key_and_separate_model(monkeypatch):
    from pydantic import SecretStr

    constructed = []
    configured = AppSettings(
        _env_file=None,
        openai_api_key=SecretStr("generation-test-key"),
        decisions_api_key=SecretStr("selected-test-key"),
    )
    monkeypatch.setattr(_MODULE, "get_settings", lambda: configured)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://inherited.invalid/v1")
    monkeypatch.setattr(_MODULE, "_live_decision_call", lambda *a, **kw: None)

    class CapturingService:
        def __init__(self, **kwargs):
            constructed.append(kwargs)

    monkeypatch.setattr(_MODULE, "AgentService", CapturingService)
    factory = _MODULE._build_service_factory(
        "gpt-6-luna",
        generation_model="gpt-4.1-mini",
    )
    factory("no_decisions")
    factory("with_decisions")
    for call in constructed:
        settings = call["settings"]
        assert settings.openai_model == "gpt-4.1-mini"
        assert settings.openai_api_key == SecretStr("generation-test-key")
        assert settings.decisions_api_key == SecretStr("selected-test-key")
    assert constructed[0]["settings"].decisions_mode == "off"
    assert constructed[1]["settings"].decisions_mode == "active"


@pytest.mark.asyncio
async def test_generation_count_is_unknown_when_service_has_no_counter():
    service = AgentService(FakeGraph("answer"), settings=AppSettings(_env_file=None))
    result = await _MODULE._collect(service, "Find sources")
    assert result["generation_invocations"] is None
    assert (
        result["generation_invocations_status"] == "unavailable_from_service_contract"
    )
    assert result["observed_graph_llm_starts"] == 0
    assert result["usage"] is None


@pytest.mark.asyncio
async def test_failed_pair_is_checkpointed_before_stopping():
    checkpoints = []
    decisions = []
    modes = []
    underlying = service_factory_with_real_decision_mode(modes, decisions)

    def factory(mode):
        service = underlying(mode)
        service._graph = FakeGraph("answer", fail=True)
        return service

    records = await run_comparison(
        [
            Frame(0, {"id": "first", "question": "Find sources"}),
            Frame(1, {"id": "second", "question": "Find more sources"}),
        ],
        service_factory=factory,
        model="test",
        repetitions=1,
        limit=2,
        checkpoint=lambda rows: checkpoints.append(list(rows)),
        stop_on_failure=True,
    )
    assert len(records) == 2
    assert len(checkpoints) == 1
    assert checkpoints[0] == records
    assert {row["case_id"] for row in records} == {"first"}


def test_source_identity_citation_integrity_and_drift_do_not_claim_quality():
    payload = json.dumps(
        [
            {
                "citation_id": "S1",
                "document_id": "local-hash",
                "metadata": {
                    "provider": "pubmed",
                    "url": "https://pubmed.ncbi.nlm.nih.gov/12345/?token=secret",
                },
            },
            {"citation_id": "S2", "source": "https://doi.org/10.1000/ABC"},
        ]
    )
    records = _MODULE._citation_records([payload])
    assert [r["identity"] for r in records] == ["pubmed:12345", "doi:10.1000/abc"]
    assert records[0]["provider"] == "pubmed"
    assert "secret" not in json.dumps(records)
    assert _MODULE._citation_ids("Answer [S1; S2] and [S99]") == ["S1", "S2", "S99"]
    summary = _MODULE._drift_summary(
        [
            {
                "case_id": "x",
                "arm": "no_decisions",
                "status": "completed",
                "citations": records,
            },
            {
                "case_id": "x",
                "arm": "no_decisions",
                "status": "completed",
                "citations": records[:1],
            },
        ]
    )
    assert summary["eligible_pairs"] == 1
    assert summary["mean_jaccard"] == 0.5
    assert "not retrieval or answer quality" in summary["interpretation"]
    unknown = _MODULE._drift_summary(
        [
            {
                "case_id": "x",
                "arm": "a",
                "status": "completed",
                "citations": [{"identity": None}],
            },
            {"case_id": "x", "arm": "a", "status": "completed", "citations": records},
        ]
    )
    assert unknown["unknown_identity_pairs"] == 1
    assert unknown["mean_jaccard"] is None


@pytest.mark.asyncio
async def test_collect_distinguishes_sources_from_actual_and_invalid_citations():
    class Events:
        async def stream_answer(self, question, *, persist):
            from indic_research_agent.services.agent_events import (
                AgentCompleted,
                AgentProgress,
            )

            yield AgentProgress(
                label="Query-kit provider failed", detail="provider=pubmed: failure"
            )
            yield AgentCompleted(
                answer="Claim [S1; S99]",
                retrieved_context=[
                    json.dumps(
                        [
                            {
                                "citation_id": "S1",
                                "metadata": {
                                    "provider": "pubmed",
                                    "url": "https://pubmed.ncbi.nlm.nih.gov/123/",
                                },
                            }
                        ]
                    )
                ],
                tool_call_count=1,
            )

    result = await _MODULE._collect(Events(), "q")
    assert result["source_records_present"] and result["citations_present"]
    assert result["invalid_cited_ids"] == ["S99"]
    assert result["citation_identity"] == {"valid_occurrences": 1, "occurrences": 2}
    assert result["provider_outcomes"] == [{"provider": "pubmed", "status": "failed"}]
    assert result["claim_support"] == "unscored"


@pytest.mark.asyncio
async def test_collect_classifies_empty_and_missing_completion():
    class Empty:
        async def stream_answer(self, question, *, persist):
            from indic_research_agent.services.agent_events import AgentCompleted

            yield AgentCompleted(answer=" ", retrieved_context=[], tool_call_count=0)

    class Missing:
        async def stream_answer(self, question, *, persist):
            if False:
                yield None

    assert (await _MODULE._collect(Empty(), "q"))["failure_class"] == "empty_answer"
    assert (await _MODULE._collect(Missing(), "q"))[
        "failure_class"
    ] == "missing_completion"


@pytest.mark.asyncio
async def test_reference_containment_does_not_exempt_contradictory_answer_from_review():
    def factory(mode):
        recorder = _MODULE._RecordingDecisionProvider(
            lambda question: decision(question)
        )
        service = AgentService(
            FakeGraph("There is no evidence X improves accuracy."),
            settings=AppSettings(
                _env_file=None,
                decisions_mode="active" if mode == "with_decisions" else "off",
            ),
            decisions_provider=recorder if mode == "with_decisions" else None,
        )
        if mode == "with_decisions":
            service._comparison_decision_recorder = recorder
        return service

    async def decision(_question):
        return {"status": "ok", "route": "research", "resolved_model": "test"}

    rows = await run_comparison(
        [
            Frame(
                0,
                {
                    "id": "contradiction",
                    "question": "Q",
                    "reference_answer": "X improves accuracy",
                },
            )
        ],
        service_factory=factory,
        model="test",
        repetitions=1,
        limit=1,
    )
    assert all(row["normalized_reference_contained_in_answer"] for row in rows)
    assert all(row["needs_human_review"] for row in rows)


@pytest.mark.asyncio
async def test_missing_active_decision_call_fails_even_if_service_completes():
    class SkipsDecision:
        def __init__(self):
            self._comparison_decision_recorder = _MODULE._RecordingDecisionProvider(
                None
            )

        async def stream_answer(self, question, *, persist):
            from indic_research_agent.services.agent_events import AgentCompleted

            yield AgentCompleted(
                answer="answer", retrieved_context=[], tool_call_count=0
            )

    rows = await run_comparison(
        [Frame(0, {"id": "skipped", "question": "Q"})],
        service_factory=lambda _: SkipsDecision(),
        model="test",
        repetitions=1,
        limit=1,
    )
    active = next(row for row in rows if row["arm"] == "with_decisions")
    assert active["decision_request_count"] == 0
    assert active["decision_call_count_valid"] is False
    assert active["status"] == "failed"
    assert active["failure_class"] == "decision_call_count_violation"


@pytest.mark.asyncio
async def test_malformed_context_is_unknown_not_empty_or_invalid_citation():
    class Events:
        async def stream_answer(self, question, *, persist):
            from indic_research_agent.services.agent_events import AgentCompleted

            yield AgentCompleted(
                answer="Claim [S1]",
                retrieved_context=['{"results":', "{}", "[null]"],
                tool_call_count=1,
            )

    result = await _MODULE._collect(Events(), "q")
    assert result["retrieved_context_status"] == "incomplete"
    assert result["malformed_context_entries"] == 3
    assert result["source_records_present"] is None
    assert result["invalid_cited_ids"] is None
    assert result["provider_failure_observed"] is None


@pytest.mark.asyncio
async def test_abstention_and_provider_failure_are_separate_from_completion():
    class Events:
        async def stream_answer(self, question, *, persist):
            from indic_research_agent.services.agent_events import (
                AgentCompleted,
                AgentProgress,
            )

            yield AgentProgress(
                label="Query-kit provider failed", detail="provider=pubmed: error"
            )
            yield AgentCompleted(
                answer=(
                    "No retrieved sources were available for this answer. "
                    "Sources: none retrieved"
                ),
                retrieved_context=[],
                tool_call_count=1,
            )

    result = await _MODULE._collect(Events(), "q")
    assert result["status"] == "completed"
    assert result["answer_outcome"] == "no_evidence_abstention"
    assert result["provider_failure_observed"] is True
    assert result["claim_support"] == "unscored"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "no cases"),
        (
            [
                {"id": "duplicate", "question": "First"},
                {"id": "duplicate", "question": "Second"},
            ],
            "duplicate",
        ),
        ([{"id": "missing", "question": "  "}], "no question"),
        ([{"id": "ok", "question": "Q"}, "not an object"], "expected objects"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_inputs_rejected_before_live_service_creation(
    tmp_path, monkeypatch, rows, message
):
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(rows))
    args = _MODULE._parser().parse_args(
        ["--frames", str(cases), "--output-dir", str(tmp_path / "out"), "--live"]
    )
    monkeypatch.setattr(
        _MODULE,
        "_build_service_factory",
        lambda *args, **kwargs: pytest.fail("live service must not be constructed"),
    )
    with pytest.raises(ValueError, match=message):
        await _MODULE._main_async(args)
    assert not (tmp_path / "out").exists()


@pytest.mark.asyncio
async def test_collect_preserves_all_retrieved_results_even_when_uncited():
    from indic_research_agent.services.agent_events import (
        AgentCompleted,
        AgentToolFinished,
    )

    class Events:
        async def stream_answer(self, question, *, persist):
            yield AgentToolFinished(name="search", arguments={"query": "q", "top_k": 2})
            yield AgentCompleted(
                answer="Summary [S1]",
                retrieved_context=[
                    json.dumps(
                        [
                            {
                                "citation_id": "S1",
                                "title": "First",
                                "snippet": "Abstract one",
                                "source": "https://arxiv.org/abs/2401.00001?secret=hidden",
                            },
                            {
                                "citation_id": "S2",
                                "title": "Second",
                                "snippet": "Abstract two",
                                "source": "https://arxiv.org/abs/2401.00002",
                            },
                        ]
                    )
                ],
                tool_call_count=1,
            )

    result = await _MODULE._collect(Events(), "q")
    assert [source["citation_id"] for source in result["retrieved_sources"]] == [
        "S1",
        "S2",
    ]
    assert [source["rank"] for source in result["retrieved_sources"]] == [1, 2]
    assert result["retrieved_sources"][1]["snippet"] == "Abstract two"
    assert (
        result["retrieved_sources"][0]["source"] == "https://arxiv.org/abs/2401.00001"
    )
    assert result["tool_calls"][0]["arguments"] == {"query": "q", "top_k": 2}
    assert result["retrieved_sources_status"] == "observed"


@pytest.mark.asyncio
async def test_attempt_identifiers_are_unique_and_correlated_with_run():
    records = await run_comparison(
        [Frame(0, {"id": "case-1", "question": "Find sources"})],
        service_factory=service_factory_with_real_decision_mode([], []),
        model="test-model",
        repetitions=2,
        limit=1,
        run_id="run-one",
    )
    assert len({record["attempt_id"] for record in records}) == 4
    assert {record["run_id"] for record in records} == {"run-one"}
