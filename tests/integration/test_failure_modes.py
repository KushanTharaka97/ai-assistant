"""Integration tests for all 7 T14 failure modes, circuit breakers, retries, and fault injection.

Why: proves that LLM outages, malformed structured output, Pinecone/VectorDB failures,
MCP failures, tool timeouts, partial RLM batch failures, and invalid requests degrade
gracefully without crashing the graph or leaking raw exceptions/secrets/over-clearance docs.

Task: T14  (see docs/todo/T14-*.md)
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ConfigDict, SecretStr

from cb_assistant.agents.graph import GraphDependencies, build_graph
from cb_assistant.agents.nodes.supervisor import make_supervisor_node
from cb_assistant.agents.rlm.budget import RLMBudget
from cb_assistant.agents.rlm.research_agent import make_research_node
from cb_assistant.agents.state import principal_to_state
from cb_assistant.api.main import AppContainer, create_app
from cb_assistant.auth.rbac import Permission
from cb_assistant.config import Settings, get_settings
from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal, Role
from cb_assistant.errors import LLMError, MCPError, VectorDBError
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.memory.short_term import open_checkpointer
from cb_assistant.resilience import (
    AsyncCircuitBreaker,
    BreakerState,
    check_fault_injection,
    retry_async,
)
from cb_assistant.retrieval.models import RetrievedChunk, ScoreBreakdown
from cb_assistant.tools.base import BaseTool, ToolRisk
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.knowledge_search import KnowledgeSearchTool
from cb_assistant.tools.mcp_client import MCPClientWrapper, MCPServiceCatalogTool
from cb_assistant.tools.registry import ToolRegistry


def _settings(
    *,
    app_env: str = "test",
    fail_llm: bool = False,
    fail_pinecone: bool = False,
    fail_mcp: bool = False,
) -> Settings:
    return Settings(
        google_api_key=SecretStr("test-google-key"),
        pinecone_api_key=SecretStr("test-pinecone-key"),
        jwt_secret=SecretStr("test-jwt-secret-key-at-least-32-bytes-long"),
        langsmith_tracing=False,
        langsmith_api_key=SecretStr(""),
        app_env=app_env,  # type: ignore[arg-type]
        fail_llm=fail_llm,
        fail_pinecone=fail_pinecone,
        fail_mcp=fail_mcp,
    )


async def test_circuit_breaker_and_retry_async_and_prod_fault_guard() -> None:
    # 1. Fault injection is a no-op in prod, raises domain errors in test/dev
    prod_cfg = _settings(app_env="prod", fail_llm=True, fail_pinecone=True, fail_mcp=True)
    check_fault_injection("llm", settings=prod_cfg)
    check_fault_injection("pinecone", settings=prod_cfg)
    check_fault_injection("mcp", settings=prod_cfg)

    with pytest.raises(LLMError):
        check_fault_injection("llm", settings=_settings(fail_llm=True))
    with pytest.raises(VectorDBError):
        check_fault_injection("pinecone", settings=_settings(fail_pinecone=True))
    with pytest.raises(MCPError):
        check_fault_injection("mcp", settings=_settings(fail_mcp=True))

    # 2. AsyncCircuitBreaker transitions: closed -> open -> half_open -> closed
    now = [100.0]
    breaker = AsyncCircuitBreaker(
        "pinecone",
        failure_threshold=2,
        recovery_timeout_seconds=10.0,
        error_cls=VectorDBError,
        clock=lambda: now[0],
    )

    async def _fail() -> str:
        raise VectorDBError("down")

    async def _ok() -> str:
        return "recovered"

    for _ in range(2):
        with pytest.raises(VectorDBError):
            await breaker.call(_fail)
    assert breaker.state == BreakerState.OPEN

    # Fast-fail while open (does not call _ok)
    with pytest.raises(VectorDBError, match="open"):
        await breaker.call(_ok)

    # After recovery timeout -> half_open -> success closes breaker
    now[0] += 15.0
    assert breaker.state == BreakerState.HALF_OPEN
    assert await breaker.call(_ok) == "recovered"
    assert breaker.state == BreakerState.CLOSED

    # 3. retry_async retries transient retryable CBError and succeeds on attempt 3
    attempts = 0

    async def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise LLMError("429 rate limited")
        return "ok"

    res = await retry_async(_flaky, attempts=3, initial_wait=0.01, max_wait=0.02, jitter=0.0)
    assert res == "ok"
    assert attempts == 3


async def test_row1_llm_failure_preserves_authorized_retrieved_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 1: FAIL_LLM=1 -> safe reasoning fallback + authorized retrieved sources only."""
    chunk_ok = RetrievedChunk(
        chunk_id="POL-001#0",
        doc_id="POL-001",
        title="Card SLA Policy",
        section="SLA",
        department=Department.CARDS,
        document_type=DocumentType.POLICY,
        access_level=AccessLevel.INTERNAL,
        created_date=date(2026, 6, 1),
        created_ts=1780272000,
        text="P1 incidents require 15-minute acknowledgement.",
        scores=ScoreBreakdown(hybrid=0.9),
    )

    class _Ret:
        async def search(
            self, query: str, principal: Principal, **kwargs: Any
        ) -> list[RetrievedChunk]:
            return [chunk_ok]

    monkeypatch.setenv("FAIL_LLM", "1")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-key")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-key-at-least-32-bytes-long")
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()

    viewer = Principal(user_id="v1", role=Role.VIEWER, department=Department.CARDS)
    gateway = ToolGateway(ToolRegistry([KnowledgeSearchTool(retriever=_Ret())]))

    async with LongTermMemoryStore(tmp_path / "memory.sqlite") as store:
        graph = build_graph(
            GraphDependencies(
                gateway=gateway,
                memory_store=store,
                supervisor_llm=RunnableLambda(lambda _: AIMessage(content="unused")),
                response_llm=RunnableLambda(lambda _: AIMessage(content="unused")),
            )
        )
        result = await graph.ainvoke(
            {
                "principal": principal_to_state(viewer),
                "messages": [HumanMessage(content="What is the card SLA?")],
            }
        )

    get_settings.cache_clear()
    assert "trouble reasoning right now" in result["final_answer"].lower()
    assert "[POL-001]" in result["final_answer"]
    assert result["citations"][0]["doc_id"] == "POL-001"


async def test_row2_supervisor_bad_structured_output_repair_and_fallback() -> None:
    """Row 2: malformed JSON triggers 1 repair retry; 2nd failure falls back to retrieval."""
    principal = Principal(user_id="v1", role=Role.VIEWER, department=Department.CARDS)

    # Case A: repair succeeds on attempt 2
    calls = 0

    def _repair_ok(_: object) -> BaseMessage:
        nonlocal calls
        calls += 1
        if calls == 1:
            return AIMessage(content="not valid json at all")
        return AIMessage(content=json.dumps({"intent": "Direct", "route": "direct"}))

    node_ok = make_supervisor_node(llm=RunnableLambda(_repair_ok))
    delta_ok = await node_ok({"principal": principal_to_state(principal), "query": "hello"})
    assert calls == 2
    assert delta_ok["route"] == "direct"

    # Case B: both attempts bad -> transparent fallback to retrieval
    node_fb = make_supervisor_node(llm=RunnableLambda(lambda _: AIMessage(content="still broken")))
    delta_fb = await node_fb({"principal": principal_to_state(principal), "query": "card SLA"})
    assert delta_fb["route"] == "retrieval"


async def test_row3_row4_row5_pinecone_mcp_and_timeout_degradation(tmp_path: Path) -> None:
    """Rows 3, 4, 5: Pinecone down, MCP down (FAIL_MCP), and ToolTimeoutError degrade cleanly."""
    analyst = Principal(user_id="a1", role=Role.ANALYST, department=Department.PAYMENTS)

    # Row 3: Pinecone down (VectorDBError)
    class _BrokenRetriever:
        async def search(
            self, query: str, principal: Principal, **kwargs: Any
        ) -> list[RetrievedChunk]:
            raise VectorDBError("Pinecone 503 unavailable")

    async with LongTermMemoryStore(tmp_path / "m1.sqlite") as store:
        gw_vec = ToolGateway(ToolRegistry([KnowledgeSearchTool(retriever=_BrokenRetriever())]))
        g_vec = build_graph(
            GraphDependencies(
                gateway=gw_vec,
                memory_store=store,
                supervisor_llm=RunnableLambda(
                    lambda _: AIMessage(
                        content=json.dumps({"intent": "Search", "route": "retrieval"})
                    )
                ),
                response_llm=RunnableLambda(
                    lambda _: AIMessage(content="Knowledge search is currently unavailable.")
                ),
            )
        )
        res_vec = await g_vec.ainvoke(
            {
                "principal": principal_to_state(analyst),
                "messages": [HumanMessage(content="Find card SLA")],
            }
        )
        assert res_vec["validation"]["degraded"] is True
        assert any("unavailable" in r.lower() for r in res_vec["validation"]["reasons"])

    # Row 4: MCP down via FAIL_MCP=1
    mcp_client = MCPClientWrapper(settings=_settings(fail_mcp=True))
    mcp_tool = MCPServiceCatalogTool(client=mcp_client)
    async with LongTermMemoryStore(tmp_path / "m2.sqlite") as store:
        gw_mcp = ToolGateway(ToolRegistry([mcp_tool]))
        g_mcp = build_graph(
            GraphDependencies(
                gateway=gw_mcp,
                memory_store=store,
                supervisor_llm=RunnableLambda(
                    lambda _: AIMessage(
                        content=json.dumps(
                            {
                                "intent": "Lookup service",
                                "route": "tool",
                                "needs_tools": [
                                    {"name": "mcp_service_catalog", "args": {"name": "payments"}}
                                ],
                            }
                        )
                    )
                ),
                response_llm=RunnableLambda(
                    lambda _: AIMessage(content="Live directory unavailable; using docs only.")
                ),
            )
        )
        res_mcp = await g_mcp.ainvoke(
            {
                "principal": principal_to_state(analyst),
                "messages": [HumanMessage(content="Who owns payments?")],
            }
        )
        assert res_mcp["validation"]["degraded"] is True
        assert any("live directory" in r.lower() for r in res_mcp["validation"]["reasons"])

    # Row 5: Tool timeout -> ToolTimeoutError recorded in state.errors
    class _SlowArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        name: str = "payments"

    class _SlowTool(BaseTool):
        name: ClassVar[str] = "mcp_service_catalog"
        description: ClassVar[str] = "Slow tool"
        args_schema: ClassVar[type[BaseModel]] = _SlowArgs
        required_permission: ClassVar[Permission] = Permission.MCP_TOOLS
        risk_level: ClassVar[ToolRisk] = ToolRisk.LOW
        timeout_seconds: ClassVar[float | None] = 0.02

        async def run(self, principal: Principal, args: BaseModel) -> dict[str, Any]:
            await asyncio.sleep(0.3)
            return {"ok": True}

    async with LongTermMemoryStore(tmp_path / "m3.sqlite") as store:
        gw_slow = ToolGateway(ToolRegistry([_SlowTool()]))
        g_slow = build_graph(
            GraphDependencies(
                gateway=gw_slow,
                memory_store=store,
                supervisor_llm=RunnableLambda(
                    lambda _: AIMessage(
                        content=json.dumps(
                            {
                                "intent": "Lookup",
                                "route": "tool",
                                "needs_tools": [
                                    {"name": "mcp_service_catalog", "args": {"name": "payments"}}
                                ],
                            }
                        )
                    )
                ),
                response_llm=RunnableLambda(lambda _: AIMessage(content="Partial answer.")),
            )
        )
        res_slow = await g_slow.ainvoke(
            {
                "principal": principal_to_state(analyst),
                "messages": [HumanMessage(content="Slow lookup")],
            }
        )
        assert any("tool_timeout" in err for err in res_slow["errors"])
        assert res_slow["validation"]["degraded"] is True


async def test_row6_rlm_partial_batch_failure_sets_incomplete() -> None:
    """Row 6: one RLM batch raises -> remainder aggregated with incomplete=True."""
    analyst = Principal(user_id="a1", role=Role.ANALYST, department=Department.PAYMENTS)
    plan = (
        'docs = list_docs(document_type="incident", department="payments", '
        'since="last_12_months")\n'
        'findings = [sub_agent("Extract causes", ids) for ids in batch([d.id for d in docs], 4)]\n'
        'result = aggregate(findings, group_by="root_cause_category")\n'
    )
    calls = 0

    def _flaky_batch(messages: list[BaseMessage]) -> BaseMessage:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("batch 1 crashed")
        return AIMessage(
            content=json.dumps(
                [
                    {
                        "doc_id": "INC-2026-118",
                        "root_cause_category": "connection_pool_exhaustion",
                        "impact": "Payments slowed",
                        "resolution": "Increased pool",
                    }
                ]
            )
        )

    node = make_research_node(
        planner_llm=RunnableLambda(lambda _: AIMessage(content=plan)),
        batch_llm=RunnableLambda(_flaky_batch),
        today=date(2026, 12, 12),
        budget_factory=lambda: RLMBudget(max_depth=2, max_subagent_calls=10, batch_size=4),
    )
    delta = await node({"principal": principal_to_state(analyst), "query": "outages"})
    assert delta["findings"]["incomplete"] is True
    assert delta["findings"]["failed_batches"] == 1
    assert delta["findings"]["total_documents"] >= 1


async def test_row7_invalid_request_returns_422_and_polite_refusal(tmp_path: Path) -> None:
    """Row 7: invalid schema returns HTTP 422; oversized/empty input gets polite refusal."""
    cfg = _settings()
    async with (
        LongTermMemoryStore(tmp_path / "m.sqlite") as store,
        open_checkpointer(tmp_path / "c.sqlite") as saver,
    ):
        gw = ToolGateway(ToolRegistry())
        graph = build_graph(
            GraphDependencies(
                gateway=gw,
                memory_store=store,
                supervisor_llm=RunnableLambda(
                    lambda _: AIMessage(content='{"intent":"x","route":"direct"}')
                ),
                response_llm=RunnableLambda(lambda _: AIMessage(content="ok")),
            ),
            checkpointer=saver,
        )
        container = AppContainer(settings=cfg, gateway=gw, memory_store=store, graph=graph)
        app = create_app(container=container, settings=cfg)
        app.state.container = container

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Missing required password -> FastAPI Pydantic 422
            bad = await client.post("/auth/login", json={"username": "viewer1"})
            assert bad.status_code == 422

        # Empty/blank message in graph -> polite refusal from input_guard
        viewer = Principal(user_id="v1", role=Role.VIEWER, department=Department.CARDS)
        res = await graph.ainvoke(
            {
                "principal": principal_to_state(viewer),
                "messages": [HumanMessage(content="   ")],
            },
            config={"configurable": {"thread_id": "invalid-1"}},
        )
        assert res["blocked"] is True
        assert "non-empty" in res["final_answer"].lower()
