"""Unit tests for RLM budget, aggregator, catalog/helpers, planner, and research agent."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from cb_assistant.agents.graph import GraphDependencies, build_graph
from cb_assistant.agents.rlm.aggregator import BatchFinding, aggregate_findings
from cb_assistant.agents.rlm.budget import RLMBudget, RLMBudgetExceeded
from cb_assistant.agents.rlm.helpers import DocumentCatalog, resolve_date_expr
from cb_assistant.agents.rlm.planner import generate_search_plan
from cb_assistant.agents.rlm.research_agent import make_research_node
from cb_assistant.agents.state import principal_to_state
from cb_assistant.domain import Department, Principal, Role
from cb_assistant.errors import AuthzError
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.registry import ToolRegistry


def test_rlm_budget_enforces_depth_calls_and_timeout() -> None:
    budget = RLMBudget(max_depth=2, max_subagent_calls=2, batch_size=4, timeout_seconds=10.0)
    assert budget.consume_subagent_call(depth=1) == 1
    assert budget.consume_subagent_call(depth=2) == 2

    with pytest.raises(RLMBudgetExceeded):
        budget.consume_subagent_call(depth=1)  # call cap reached

    budget_depth = RLMBudget(max_depth=1, max_subagent_calls=5, timeout_seconds=10.0)
    with pytest.raises(RLMBudgetExceeded):
        budget_depth.consume_subagent_call(depth=2)  # depth exceeded

    budget_expired = RLMBudget(max_depth=2, max_subagent_calls=5, timeout_seconds=0.0)
    budget_expired.started_at -= 1.0
    with pytest.raises(RLMBudgetExceeded):
        budget_expired.check_timeout()


def test_aggregate_findings_counts_recurring_and_marks_incomplete() -> None:
    findings = [
        BatchFinding(
            doc_id="INC-1",
            root_cause_category="Certificate Expiry",
            impact="Outage 1",
            resolution="Renewed cert",
        ),
        BatchFinding(
            doc_id="INC-2",
            root_cause_category="certificate-expiry",
            impact="Outage 2",
            resolution="Auto-renewed",
        ),
        BatchFinding(
            doc_id="INC-3",
            root_cause_category="connection_pool_exhaustion",
            impact="Outage 3",
            resolution="Rolled back",
        ),
        # Duplicate doc_id should be deduplicated
        BatchFinding(doc_id="INC-1", root_cause_category="certificate_expiry"),
    ]
    res = aggregate_findings(
        findings,
        incomplete=True,
        failed_batches=1,
        failure_reasons=["batch 2 timed out"],
    )
    assert res.total_documents == 3
    assert res.root_cause_counts == {
        "certificate_expiry": 2,
        "connection_pool_exhaustion": 1,
    }
    assert res.groups[0].category == "certificate_expiry"
    assert res.groups[0].doc_ids == ["INC-1", "INC-2"]
    assert res.incomplete is True
    assert res.failed_batches == 1
    assert "incomplete" in res.summary.lower()


async def test_document_catalog_date_window_and_rbac() -> None:
    today = date(2026, 12, 12)
    assert resolve_date_expr("last_12_months", today=today) == date(2025, 12, 12)
    assert resolve_date_expr("last_year", today=today) == date(2025, 12, 12)

    catalog = DocumentCatalog()
    await catalog.ensure_loaded()

    # Viewer is NOT authorized to run RLM research
    viewer = Principal(user_id="v1", role=Role.VIEWER, department=Department.PAYMENTS)
    with pytest.raises(AuthzError):
        catalog.list_docs(viewer, document_type="incident", department="payments", today=today)

    # Analyst sees the 7 payments incidents inside [2025-12-12, 2026-12-12], excluding INC-2025-031
    analyst = Principal(user_id="a1", role=Role.ANALYST, department=Department.PAYMENTS)
    docs = catalog.list_docs(
        analyst,
        document_type="incident",
        department="payments",
        since="last_12_months",
        today=today,
    )
    doc_ids = [d.id for d in docs]
    assert "INC-2025-031" not in doc_ids
    assert set(doc_ids) == {
        "INC-2025-142",
        "INC-2026-018",
        "INC-2026-071",
        "INC-2026-093",
        "INC-2026-118",
        "INC-2026-137",
        "INC-2026-152",
    }

    # Targeted section retrieval returns spotlighted Root Cause / Impact only
    sections = catalog.get_sections(analyst, "INC-2025-142", ["Root Cause", "Impact"])
    assert "Root Cause" in sections
    assert "Impact" in sections
    assert "<retrieved_document" in sections["Root Cause"]
    assert "Action Items" not in sections


_DOC_HEADER_RE = re.compile(r"### Document ([A-Z0-9-]+)\n(.*?)(?=\n### Document |\Z)", re.DOTALL)

_G04_PLAN = (
    'docs = list_docs(document_type="incident", department="payments", since="last_12_months")\n'
    'relevant = [d for d in docs if matches(d, "payment failure")]\n'
    'findings = [sub_agent("Extract root cause category, impact, resolution", ids) '
    "for ids in batch([d.id for d in relevant], 4)]\n"
    'result = aggregate(findings, group_by="root_cause_category")\n'
)


def _classify_incident_text(text: str) -> str:
    lower = text.lower()
    if "certificate" in lower and "expir" in lower:
        return "certificate_expiry"
    if "connection pool" in lower or "pool was exhausted" in lower or "pool exhaustion" in lower:
        return "connection_pool_exhaustion"
    if "failover" in lower or "stale connection" in lower:
        return "db_failover_stale_connections"
    if "idempoten" in lower:
        return "missing_idempotency"
    if "third-party" in lower or "third party" in lower or "latency" in lower:
        return "third_party_latency"
    return "other"


def _fake_batch_analyzer(messages: list[BaseMessage]) -> BaseMessage:
    prompt = str(messages[-1].content)
    items: list[dict[str, str]] = []
    for match in _DOC_HEADER_RE.finditer(prompt):
        doc_id = match.group(1).strip()
        body = match.group(2)
        category = _classify_incident_text(body)
        items.append(
            {
                "doc_id": doc_id,
                "root_cause_category": category,
                "impact": f"Payment failure documented in {doc_id}.",
                "resolution": f"Resolved per {doc_id}.",
                "evidence_quote": body.strip()[:120],
            }
        )
    return AIMessage(content=json.dumps(items))


async def test_planner_retries_once_on_sandbox_violation() -> None:
    attempts = 0
    events: list[dict[str, Any]] = []

    def _fake_planner(_: object) -> BaseMessage:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return AIMessage(content="```python\nimport os\nresult = os.listdir('.')\n```")
        return AIMessage(content=f"```python\n{_G04_PLAN}```")

    code = await generate_search_plan(
        "Summarize payment outages last year",
        today=date(2026, 12, 12),
        llm=RunnableLambda(_fake_planner),
        emit=events.append,
    )
    assert attempts == 2
    assert "list_docs" in code
    assert events[-1]["kind"] == "rlm.plan_generated"


async def test_research_node_recursion_partial_failure_and_rbac() -> None:
    # 1. Viewer is blocked before running planner
    viewer = Principal(user_id="v1", role=Role.VIEWER, department=Department.PAYMENTS)
    node_viewer = make_research_node(
        planner_llm=RunnableLambda(lambda _: AIMessage(content=_G04_PLAN)),
        batch_llm=RunnableLambda(_fake_batch_analyzer),
        today=date(2026, 12, 12),
    )
    res_viewer = await node_viewer(
        {"principal": principal_to_state(viewer), "query": "payments outage trends"}
    )
    assert "errors" in res_viewer
    assert "authz_error" in res_viewer["errors"][0]

    # 2. Oversized single batch triggers true depth=2 recursion + partial failure handling
    analyst = Principal(user_id="a1", role=Role.ANALYST, department=Department.PAYMENTS)
    unbatched_plan = (
        'docs = list_docs(document_type="incident", department="payments", '
        'since="last_12_months")\n'
        'result = aggregate([sub_agent("Analyze", [d.id for d in docs])], '
        'group_by="root_cause_category")\n'
    )
    batch_calls = 0
    events: list[dict[str, Any]] = []

    def _flaky_batch(messages: list[BaseMessage]) -> BaseMessage:
        nonlocal batch_calls
        batch_calls += 1
        if batch_calls == 1:
            raise RuntimeError("transient batch failure")
        return _fake_batch_analyzer(messages)

    node_rec = make_research_node(
        planner_llm=RunnableLambda(lambda _: AIMessage(content=unbatched_plan)),
        batch_llm=RunnableLambda(_flaky_batch),
        today=date(2026, 12, 12),
        budget_factory=lambda: RLMBudget(max_depth=2, max_subagent_calls=10, batch_size=3),
        emit=events.append,
    )
    delta = await node_rec(
        {"principal": principal_to_state(analyst), "query": "payments outage trends"}
    )
    # 7 docs split into chunks of 3 -> 3 recursive depth-2 sub-batches (1 failed, 2 succeeded)
    assert batch_calls == 3
    assert any(
        e["kind"] == "rlm.batch_started" and e["detail"].get("depth") == 2 for e in events
    )
    assert delta["findings"]["incomplete"] is True
    assert delta["findings"]["failed_batches"] == 1
    assert delta["findings"]["total_documents"] >= 4


async def test_golden_g04_end_to_end_via_build_graph(tmp_path: Path) -> None:
    """Golden test G04 plugged into T08's build_graph with fake LLMs and real incident corpus."""
    analyst = Principal(user_id="analyst-g04", role=Role.ANALYST, department=Department.PAYMENTS)

    research_node = make_research_node(
        planner_llm=RunnableLambda(lambda _: AIMessage(content=f"```python\n{_G04_PLAN}```")),
        batch_llm=RunnableLambda(_fake_batch_analyzer),
        today=date(2026, 12, 12),
        budget_factory=lambda: RLMBudget(max_depth=2, max_subagent_calls=12, batch_size=4),
    )

    supervisor_json = json.dumps(
        {
            "intent": "Summarize payment failure outages and recurring root causes",
            "sub_tasks": ["run RLM research on payments incidents"],
            "route": "research",
            "namespaces": ["incident"],
            "filters": {},
            "needs_tools": [],
            "alpha": 0.6,
        }
    )

    def _fake_response(_: object) -> BaseMessage:
        return AIMessage(
            content=(
                "Recurring payment outage root causes over the last 12 months: "
                "certificate_expiry (3: [INC-2025-142], [INC-2026-071], [INC-2026-137]) and "
                "connection_pool_exhaustion (2: [INC-2026-018], [INC-2026-118]). "
                "Other incidents: [INC-2026-093] and [INC-2026-152]."
            )
        )

    async with LongTermMemoryStore(tmp_path / "memory.sqlite") as store:
        deps = GraphDependencies(
            gateway=ToolGateway(ToolRegistry()),
            memory_store=store,
            supervisor_llm=RunnableLambda(lambda _: AIMessage(content=supervisor_json)),
            response_llm=RunnableLambda(_fake_response),
            research_node=research_node,
        )
        graph = build_graph(deps)

        custom_events: list[dict[str, Any]] = []
        final_state: dict[str, Any] = {}
        async for mode, payload in graph.astream(
            {
                "principal": principal_to_state(analyst),
                "messages": [
                    HumanMessage(
                        content=(
                            "Summarize all outage reports related to payment failures "
                            "during the last year and identify recurring root causes."
                        )
                    )
                ],
            },
            stream_mode=["updates", "custom"],
        ):
            if mode == "custom":
                custom_events.append(payload)
            elif mode == "updates" and isinstance(payload, dict):
                for delta in payload.values():
                    if isinstance(delta, dict):
                        final_state.update(delta)

    findings = final_state["findings"]
    assert findings["incomplete"] is False
    assert "INC-2025-031" not in findings["doc_ids"]
    assert set(findings["doc_ids"]) == {
        "INC-2025-142",
        "INC-2026-018",
        "INC-2026-071",
        "INC-2026-093",
        "INC-2026-118",
        "INC-2026-137",
        "INC-2026-152",
    }
    assert findings["root_cause_counts"]["certificate_expiry"] == 3
    assert findings["root_cause_counts"]["connection_pool_exhaustion"] == 2

    # Both findings AND evidence were returned, so validator passed and citations verified
    assert final_state["validation"]["passed"] is True
    assert len(final_state["citations"]) == 7

    event_kinds = [e["kind"] for e in custom_events]
    assert "rlm.plan_generated" in event_kinds
    assert "rlm.batch_started" in event_kinds
    assert "rlm.batch_finished" in event_kinds
    assert "rlm.aggregating" in event_kinds
