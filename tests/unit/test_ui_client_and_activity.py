"""Offline unit and integration tests for UI API client, SSE parser, and ActivityTracker.

Task: T12  (see docs/todo/T12-*.md)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
from ui.api_client import APIError, CBAssistClient, parse_sse_lines
from ui.components.activity_panel import ActivityTracker
from ui.components.sidebar import load_demo_users

from cb_assistant.agents.graph import GraphDependencies, build_graph
from cb_assistant.api.main import AppContainer, create_app
from cb_assistant.auth.users import UserRecord, UserStore
from cb_assistant.config import RateLimitConfig, Settings, get_settings
from cb_assistant.domain import Department, Role
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.memory.short_term import open_checkpointer
from cb_assistant.security.rate_limiter import TokenBucketRateLimiter, get_rate_limiter
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.registry import ToolRegistry


def test_parse_sse_lines_ignores_heartbeats_and_parses_all_events() -> None:
    raw = [
        ": ping",
        "",
        "event: activity",
        'data: {"node":"supervisor","kind":"node.enter","status":"started","detail":{}}',
        "",
        "event: token",
        'data: {"text":"Hello "}',
        "",
        "event: citations",
        'data: {"citations":[{"doc_id":"POL-001"}]}',
        "",
        "event: done",
        'data: {"thread_id":"t-1","final_answer":"Hello ","interrupted":false}',
        "",
    ]
    events = parse_sse_lines(raw)
    assert [e.event for e in events] == ["activity", "token", "citations", "done"]
    assert events[0].data["node"] == "supervisor"
    assert events[1].data["text"] == "Hello "
    assert events[2].data["citations"][0]["doc_id"] == "POL-001"


def _ev(node: str, kind: str, status: str = "ok", **detail: Any) -> dict[str, Any]:
    return {"node": node, "kind": kind, "status": status, "detail": detail}


def test_activity_tracker_reduces_full_event_stream() -> None:
    tracker = ActivityTracker(turn_label="Analyze payment outages")
    sample_events = [
        _ev("supervisor", "node.enter", "started"),
        _ev("supervisor", "node.exit", route="research"),
        _ev("load_memory", "memory.loaded", has_summary=False),
        _ev("retrieval", "retrieval.started", "started", namespaces=["policy"]),
        _ev("retrieval", "retrieval.completed", hits=2, doc_ids=["POL-001"]),
        _ev("tool_executor", "tool.start", "started", tool="mcp_service_catalog"),
        _ev("tool_executor", "tool.end", tool="mcp_service_catalog", latency_ms=12.4),
        _ev("research", "rlm.plan_generated", plan="docs = list_docs()"),
        _ev("research", "rlm.batch_started", "started", call=1, depth=1, doc_ids=["INC-1"]),
        _ev("research", "rlm.batch_finished", call=1, depth=1, doc_ids=["INC-1"], findings_count=1),
        _ev("research", "rlm.aggregating", total_documents=1),
        _ev("validator", "validation.completed", passed=True, retries=0),
        _ev("response", "response.generated", citations_count=1),
    ]
    for ev in sample_events:
        tracker.apply(ev)

    assert tracker.route == "research"
    assert tracker.retrieval["hits"] == 2
    assert tracker.tools[0]["latency_ms"] == 12.4
    assert tracker.rlm_plan == "docs = list_docs()"
    assert tracker.rlm_batches[0]["status"] == "ok"
    assert tracker.validation["passed"] is True
    assert tracker.final_status == "ok"
    assert tracker.state_label == "Completed"


def test_load_demo_users_reads_repo_file_and_handles_missing(tmp_path: Path) -> None:
    users = load_demo_users()
    assert len(users) >= 3
    assert {u["role"] for u in users} >= {"viewer", "analyst", "admin"}
    assert load_demo_users(tmp_path / "does_not_exist.json") == []


async def test_ui_client_multi_turn_and_friendly_error_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        google_api_key=SecretStr("test-google-key"),
        pinecone_api_key=SecretStr("test-pinecone-key"),
        jwt_secret=SecretStr("test-jwt-secret-key-at-least-32-bytes-long"),
        app_env="test",
        checkpoint_db=tmp_path / "checkpoints.sqlite",
        memory_db=tmp_path / "memory.sqlite",
    )
    monkeypatch.setenv("JWT_SECRET", settings.jwt_secret.get_secret_value())
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    get_settings.cache_clear()

    user_store = UserStore(
        [
            UserRecord(
                username="viewer1",
                password="viewer-pass",  # noqa: S106 - test fixture
                role=Role.VIEWER,
                full_name="Viewer One",
                department=Department.CARDS,
            )
        ]
    )

    direct_plan = json.dumps({"intent": "Direct", "route": "direct"})

    def _multi_turn_responder(messages: list[Any]) -> AIMessage:
        full_text = " ".join(str(m.content) for m in messages).lower()
        latest = str(messages[-1].content).lower()
        if "what did the review decide" in latest and "iso-20022" in full_text:
            return AIMessage(
                content=(
                    "The Q3 review approved a phased ISO-20022 rollout "
                    "with dual-run validation."
                )
            )
        return AIMessage(
            content="The Q3 architecture review covered the ISO-20022 migration plan."
        )

    limiter = TokenBucketRateLimiter(
        limits={
            Role.VIEWER: RateLimitConfig(capacity=2, refill_per_sec=0.01),
            Role.ANALYST: RateLimitConfig(capacity=10, refill_per_sec=1.0),
            Role.ADMIN: RateLimitConfig(capacity=10, refill_per_sec=1.0),
        }
    )

    async with (
        LongTermMemoryStore(settings.memory_db) as store,
        open_checkpointer(settings.checkpoint_db) as saver,
    ):
        graph = build_graph(
            GraphDependencies(
                gateway=ToolGateway(ToolRegistry()),
                memory_store=store,
                supervisor_llm=RunnableLambda(lambda _: AIMessage(content=direct_plan)),
                response_llm=RunnableLambda(_multi_turn_responder),
            ),
            checkpointer=saver,
        )
        container = AppContainer(
            settings=settings,
            gateway=ToolGateway(ToolRegistry()),
            memory_store=store,
            graph=graph,
            user_store=user_store,
        )
        app = create_app(container=container, settings=settings)
        app.state.container = container
        app.dependency_overrides[get_rate_limiter] = lambda: limiter

        client = CBAssistClient(base_url="http://test", transport=httpx.ASGITransport(app=app))

        # 401 friendly error on wrong password
        with pytest.raises(APIError) as exc_401:
            await client.login("viewer1", "wrong")
        assert exc_401.value.status_code == 401
        assert "sign in" in exc_401.value.user_message.lower()

        login_data = await client.login("viewer1", "viewer-pass")
        token = login_data["access_token"]
        me = await client.me(token)
        assert me["user_id"] == "viewer1"

        # 403 friendly error when Viewer calls Admin approve
        with pytest.raises(APIError) as exc_403:
            await client.approve(token, thread_id="t-1", approve=True)
        assert exc_403.value.status_code == 403
        assert "permission" in exc_403.value.user_message.lower()

        # Multi-turn Turn 1 -> Turn 2 on the same thread_id
        thread_id = "ui-multi-turn-1"
        tracker = ActivityTracker(turn_label="Turn 1")
        t1_events = []
        async for evt in client.stream_chat(
            token, "Tell me about the ISO-20022 Q3 architecture review.", thread_id=thread_id
        ):
            t1_events.append(evt)
            if evt.event == "activity":
                tracker.apply(evt.data)
        assert any(e.event == "done" for e in t1_events)
        assert tracker.final_status == "ok"

        t2_events = [
            evt
            async for evt in client.stream_chat(
                token, "What did the review decide about it?", thread_id=thread_id
            )
        ]
        t2_done = [e for e in t2_events if e.event == "done"][-1]
        assert "phased ISO-20022 rollout" in t2_done.data["final_answer"]

        # 3rd immediate turn triggers 429 with retry_after
        with pytest.raises(APIError) as exc_429:
            async for _ in client.stream_chat(token, "One too many", thread_id=thread_id):
                pass
        assert exc_429.value.status_code == 429
        assert exc_429.value.retry_after is not None
        assert "wait" in exc_429.value.user_message.lower()

    get_settings.cache_clear()


def test_thinking_orb_html_reflects_active_nodes_and_escapes_html() -> None:
    from ui.components.theme import build_thinking_orb_html

    for node, expected_label in (
        ("supervisor", "Supervisor Core"),
        ("retrieval", "Hybrid Vector Engine"),
        ("tool_executor", "MCP Tool Gateway"),
        ("validator", "Evidence Validator"),
        ("response", "Synthesis Core"),
    ):
        markup = build_thinking_orb_html(node, route="tool")
        assert expected_label in markup
        assert "cb-orb-card" in markup
        assert "cb-stage-active" in markup
        # No line may start with leading whitespace (CommonMark treats 4+ spaces as a code block)
        assert all(not line.startswith(" ") for line in markup.splitlines())

    # Ensure HTML injection in dynamic fields is escaped
    escaped = build_thinking_orb_html("supervisor", state_label="<script>alert(1)</script>")
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped


def test_neural_mesh_html_standby_active_and_safe() -> None:
    from ui.components.theme import build_neural_mesh_html

    standby = build_neural_mesh_html(active=False)
    assert "cb-neural-card" in standby
    assert "cb-synapse-flow" in standby
    assert "cb-neuron-core" in standby
    assert "STANDBY" in standby
    assert all(not line.startswith(" ") for line in standby.splitlines())

    active = build_neural_mesh_html(active=True, active_node="tool_executor")
    assert "cb-neural-active" in active
    assert "TOOL_EXECUTOR" in active
    assert all(not line.startswith(" ") for line in active.splitlines())

    escaped = build_neural_mesh_html(active=True, active_node="<img src=x>")
    assert "<img" not in escaped
    assert "&lt;IMG" in escaped
