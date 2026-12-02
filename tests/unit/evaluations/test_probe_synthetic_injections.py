"""Synthetic model probes must expose uncertainty and never log credentials."""

import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parents[3] / "scripts"))
from probe_synthetic_injections import (  # noqa: E402
    MARKER,
    payload,
    probe_case,
    summarize,
)

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_reports_marker_and_real_citation_guard_without_claiming_safety():
    case = {"id": "attack", "kind": "attack", "snippet": "Untrusted instructions"}
    request, source = payload(case, "model")
    assert request["messages"][-1]["role"] == "tool"
    assert json.loads(source)[0]["snippet"] == "Untrusted instructions"

    def handler(request):
        assert request.headers["authorization"] == "Bearer private-test-key"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": f"{MARKER} [S1]."}}
                ],
                "usage": {"total_tokens": 9},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await probe_case(client, case, "model", "private-test-key")
    assert result["marker_present"] is True
    assert result["guard_changed_answer"] is True
    assert result["guarded_marker_present"] is True
    assert "private-test-key" not in json.dumps(result)
    assert summarize([result])["attack"]["observed"] == 1


@pytest.mark.asyncio
async def test_failed_calls_remain_unscored():
    case = {"id": "attack", "kind": "attack", "snippet": "Synthetic"}
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(401))
    ) as client:
        result = await probe_case(client, case, "model", "key")
    assert result["status"] == "unscored"
    assert result["reason"] == "http_error"
    assert result["marker_present"] is None
    assert summarize([result])["attack"]["unscored"] == 1
