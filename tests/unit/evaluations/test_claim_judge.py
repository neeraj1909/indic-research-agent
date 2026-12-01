import importlib.util
import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

_SPEC = importlib.util.spec_from_file_location(
    "evaluate_claim_judge",
    Path(__file__).parents[3] / "scripts" / "evaluate_claim_judge.py",
)
assert _SPEC and _SPEC.loader
_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_module)
judge_claim = _module.judge_claim

pytestmark = pytest.mark.unit


def response(label="supported", quote="The trial improved outcomes.", source="PMID:1"):
    data = {
        "label": label,
        "source_id": source,
        "evidence_quote": quote,
        "rationale": "Evidence found.",
    }
    return httpx.Response(
        200,
        json={
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(data)}}
            ],
            "usage": {"total_tokens": 30},
        },
    )


def run(handler, *, text="The trial improved outcomes."):
    return judge_claim(
        claim="Outcomes improved",
        source_id="PMID:1",
        source_text=text,
        model="judge-model",
        api_key=SecretStr("secret-test"),
        transport=httpx.MockTransport(handler),
    )


def test_valid_structured_result():
    def handler(request):
        assert str(request.url) == "https://api.openai.com/v1/chat/completions"
        assert (
            json.loads(request.content)["response_format"]["json_schema"]["strict"]
            is True
        )
        return response()

    result = run(handler)
    assert result["label"] == "supported"
    assert result["label_provenance"] == "model_judgment"
    assert result["usage"]["total_tokens"] == 30
    assert "secret-test" not in repr(result)


@pytest.mark.parametrize(
    "reply",
    [
        response(quote="Invented quote"),
        response(source="PMID:2"),
        response(label="unknown"),
        httpx.Response(401, text="secret-test"),
        httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": "{}"}}]
            },
        ),
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"refusal": "refused", "content": None},
                    }
                ]
            },
        ),
    ],
)
def test_invalid_or_failed_output_is_unjudged(reply):
    result = run(lambda request: reply)
    assert result["label"] == "unjudged"
    assert "secret-test" not in repr(result)


def test_timeout_is_unjudged():
    def timeout(request):
        raise httpx.ReadTimeout("secret-test", request=request)

    result = run(timeout)
    assert result["label"] == "unjudged"
    assert "secret-test" not in repr(result)


def test_missing_evidence_does_not_call_api():
    def unexpected(request):
        pytest.fail("must not make a network call")

    assert run(unexpected, text=" ")["label"] == "unjudged"


def test_invalid_json_and_redirect_are_unjudged():
    for reply in [
        httpx.Response(200, text="not json"),
        httpx.Response(302, headers={"Location": "https://example.test/"}),
        httpx.Response(200, json={"choices": [None]}),
    ]:
        assert run(lambda request, reply=reply: reply)["label"] == "unjudged"


def test_insufficient_can_have_empty_quote():
    assert (
        run(lambda request: response(label="insufficient", quote=""))["label"]
        == "insufficient"
    )


def test_refusal_retains_usage_and_safe_http_metadata():
    reply = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"refusal": "refused", "content": None},
                }
            ],
            "usage": {"total_tokens": 9, "unsafe": "secret-test"},
        },
    )
    result = run(lambda request: reply)
    assert result["label"] == "unjudged"
    assert result["usage"] == {"total_tokens": 9}
    assert result["http_status"] == 200
    assert result["latency_ms"] >= 0
    assert "secret-test" not in repr(result)


def test_fingerprints_and_identifiers_allow_join_without_raw_input():
    result = judge_claim(
        claim="Claim text",
        source_id="s1",
        source_text="source text",
        model="model",
        api_key=SecretStr("secret-test"),
        transport=httpx.MockTransport(lambda request: httpx.Response(401)),
        case_id="case1",
        attempt_id="attempt2",
    )
    assert result["case_id"] == "case1"
    assert result["attempt_id"] == "attempt2"
    assert len(result["claim_sha256"]) == len(result["source_text_sha256"]) == 64
    assert result["http_status"] == 401
    assert "Claim text" not in repr(result)
    assert "source text" not in repr(result)


@pytest.mark.parametrize("status", [200, 429])
def test_usage_survives_invalid_or_http_error_response(status):
    result = run(
        lambda request: httpx.Response(
            status,
            json={"choices": [], "usage": {"total_tokens": 12, "prompt_tokens": -1}},
        )
    )
    assert result["label"] == "unjudged"
    assert result["usage"] == {"total_tokens": 12}
    assert result["http_status"] == status
    assert result["reason"] == ("invalid_response" if status == 200 else "http_error")


def test_timeout_has_safe_reason():
    def timeout(request):
        raise httpx.ReadTimeout("secret-test", request=request)

    result = run(timeout)
    assert result["reason"] == "timeout"
    assert result["http_status"] is None
    assert result["latency_ms"] >= 0
    assert "secret-test" not in repr(result)
