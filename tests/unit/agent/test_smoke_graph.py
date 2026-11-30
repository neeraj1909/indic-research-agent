"""Check the deterministic smoke model against the actual graph contract."""

import importlib.util
import sys
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

from indic_research_agent.agent.graph import build_agent_graph
from indic_research_agent.tools.schemas import SearchToolInput
from indic_research_agent.tools.search import SearchTool

_SPEC = importlib.util.spec_from_file_location(
    "smoke_query", Path(__file__).parents[3] / "scripts" / "smoke_query.py"
)
assert _SPEC and _SPEC.loader
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_smoke_model_produces_answer_with_retrieved_citation() -> None:
    search_input = SearchToolInput(query="Hindi OCR")
    source_id = "query-kit:smoke:test"
    graph = build_agent_graph(
        _MODULE.SmokeToolCallingModel(search_input=search_input, source_id=source_id),
        search_tool=SearchTool(
            _MODULE.SmokeQueryKitService(run_token="test", source_id=source_id)
        ),
    )
    state = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Find Hindi OCR research")],
            "tool_call_count": 0,
            "retrieved_context": [],
        }
    )
    assert source_id in state["final_answer"]
    assert "[S1]" in state["final_answer"]
    assert state["tool_call_count"] == 1
