"""Integration tests for FastAPI endpoints, SSE streaming, HITL approve, RBAC, and health.

Why: exercises the full HTTP stack (`httpx.AsyncClient` + `ASGITransport`, middleware,
JWT auth, token-bucket rate limiter, `ToolGateway`, LangGraph + `AsyncSqliteSaver`, and
`sse-starlette` event parsing) completely offline with fake LLMs and fake retrievers.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ConfigDict, SecretStr

from cb_assistant.agents.graph import GraphDependencies, build_graph
from cb_assistant.api.main import AppContainer, create_app
from cb_assistant.auth.rbac import Permission
from cb_assistant.auth.users import UserRecord, UserStore
from cb_assistant.config import RateLimitConfig, Settings
from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal, Role
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.memory.short_term import open_checkpointer
from cb_assistant.observability.audit import AuditLogger
from cb_assistant.retrieval.models import RetrievedChunk, ScoreBreakdown
from cb_assistant.security.rate_limiter import TokenBucketRateLimiter, get_rate_limiter
from cb_assistant.tools.admin_tools import GetAuditLogTool
from cb_assistant.tools.base import BaseTool, ToolRisk
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.knowledge_search import KnowledgeSearchTool
from cb_assistant.tools.registry import ToolRegistry


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        google_api_key=SecretStr("test-google-key"),
        pinecone_api_key=SecretStr("test-pinecone-key"),
        jwt_secret=SecretStr("test-jwt-secret-key-at-least-32-bytes-long"),
        langsmith_tracing=False,
        langsmith_api_key=SecretStr(""),
        app_env="test",
        checkpoint_db=tmp_path / "checkpoints.sqlite",
        memory_db=tmp_path / "memory.sqlite",
    )


def _test_user_store() -> UserStore:
    return UserStore(
        [
            UserRecord(
                username="viewer1",
                password="viewer-pass",  # noqa: S106 - test fixture credential
                role=Role.VIEWER,
                full_name="Viewer One",
                department=Department.CARDS,
            ),
            UserRecord(
                username="admin1",
                password="admin-pass",  # noqa: S106 - test fixture credential
                role=Role.ADMIN,
                full_name="Admin One",
                department=Department.INFRASTRUCTURE,
            ),
        ]
    )


class _FakeRetriever:
    async def search(self, query: str, principal: Principal, **kwargs: Any) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="POL-001#0",
                doc_id="POL-001",
                title="Card SLA Policy",
                section="SLA",
                department=Department.CARDS,
                document_type=DocumentType.POLICY,
                access_level=AccessLevel.INTERNAL,
                created_date=date(2026, 6, 1),
                created_ts=1780272000,
                text="P1 card incidents require 15-minute acknowledgement.",
                scores=ScoreBreakdown(hybrid=0.85, rerank=0.92),
            )
        ]


class _ReindexArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recreate: bool = False
    docs_dir: str | None = None


class _CountingReindexTool(BaseTool):
    name: ClassVar[str] = "reindex_documents"
    description: ClassVar[str] = "Fake reindex tool"
    args_schema: ClassVar[type[BaseModel]] = _ReindexArgs
    required_permission: ClassVar[Permission] = Permission.ADMIN_TOOLS
    risk_level: ClassVar[ToolRisk] = ToolRisk.HIGH
    requires_hitl: ClassVar[bool] = True

    def __init__(self) -> None:
        self.calls = 0

    async def run(self, principal: Principal, args: BaseModel) -> dict[str, Any]:
        self.calls += 1
        params = _ReindexArgs.model_validate(args)
        return {"reindexed": True, "recreate": params.recreate, "calls": self.calls}


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = "message"
    data_lines: list[str] = []

    for line in raw_text.splitlines():
        if line.startswith(":"):
            continue
        if not line.strip():
            if data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append((current_event, payload))
                current_event = "message"
                data_lines = []
            continue
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())

    if data_lines:
        events.append((current_event, json.loads("\n".join(data_lines))))
    return events


async def test_auth_search_feedback_admin_and_health_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _test_settings(tmp_path)
    monkeypatch.setenv("JWT_SECRET", settings.jwt_secret.get_secret_value())
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    from cb_assistant.config import get_settings

    get_settings.cache_clear()

    audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
    reindex_tool = _CountingReindexTool()
    gateway = ToolGateway(
        ToolRegistry(
            [
                KnowledgeSearchTool(retriever=_FakeRetriever()),
                reindex_tool,
                GetAuditLogTool(audit_logger=audit),
            ]
        ),
        audit_logger=audit,
        settings=settings,
    )
    recorded_feedback: list[dict[str, Any]] = []

    async def _capture_feedback(rec: dict[str, Any]) -> None:
        recorded_feedback.append(rec)

    async def _degraded_probe() -> str:
        return "degraded:mcp_unreachable"

    async with (
        LongTermMemoryStore(settings.memory_db) as store,
        open_checkpointer(settings.checkpoint_db) as saver,
    ):
        plan = json.dumps({"intent": "Direct", "route": "direct"})
        graph = build_graph(
            GraphDependencies(
                gateway=gateway,
                memory_store=store,
                supervisor_llm=RunnableLambda(lambda _: AIMessage(content=plan)),
                response_llm=RunnableLambda(lambda _: AIMessage(content="Hello!")),
            ),
            checkpointer=saver,
        )
        container = AppContainer(
            settings=settings,
            gateway=gateway,
            memory_store=store,
            graph=graph,
            user_store=_test_user_store(),
            feedback_handler=_capture_feedback,
            readiness_probes={"mcp": _degraded_probe},
        )
        app = create_app(container=container, settings=settings)
        app.state.container = container

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health & Ready (reports degraded probe)
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.headers.get("x-request-id")
            assert h.json()["status"] == "ok"

            r = await client.get("/ready")
            assert r.status_code == 200
            assert r.json()["status"] == "degraded"
            assert r.json()["checks"]["mcp"] == "degraded:mcp_unreachable"

            # 2. Auth login + /auth/me + 401 on bad creds/missing token
            bad = await client.post(
                "/auth/login", json={"username": "viewer1", "password": "wrong"}
            )
            assert bad.status_code == 401
            assert (await client.get("/auth/me")).status_code == 401

            v_login = await client.post(
                "/auth/login", json={"username": "viewer1", "password": "viewer-pass"}
            )
            assert v_login.status_code == 200
            viewer_headers = {"Authorization": f"Bearer {v_login.json()['access_token']}"}

            a_login = await client.post(
                "/auth/login", json={"username": "admin1", "password": "admin-pass"}
            )
            assert a_login.status_code == 200
            admin_headers = {"Authorization": f"Bearer {a_login.json()['access_token']}"}

            me_res = await client.get("/auth/me", headers=viewer_headers)
            assert me_res.status_code == 200
            assert me_res.json()["user_id"] == "viewer1"
            assert me_res.json()["role"] == "viewer"

            # 3. /search (Viewer+)
            s_res = await client.post(
                "/search", json={"query": "card SLA"}, headers=viewer_headers
            )
            assert s_res.status_code == 200
            assert s_res.json()["count"] == 1
            assert s_res.json()["hits"][0]["doc_id"] == "POL-001"

            # 4. /feedback (JWT user_id + PII redacted)
            f_res = await client.post(
                "/feedback",
                json={
                    "thread_id": "t-1",
                    "message_id": "m-1",
                    "run_id": "ls-run-42",
                    "rating": "up",
                    "comment": "Helpful! Contact me at user@bank.lk",
                },
                headers=viewer_headers,
            )
            assert f_res.status_code == 200
            assert f_res.json()["pii_redacted"] is True
            assert recorded_feedback[0]["user_id"] == "viewer1"
            assert "user@bank.lk" not in recorded_feedback[0]["comment"]
            assert recorded_feedback[0]["run_id"] == "ls-run-42"

            # 5. /admin/reindex & /admin/audit (Viewer -> 403, Admin -> 200)
            assert (
                await client.post(
                    "/admin/reindex", json={"recreate": False}, headers=viewer_headers
                )
            ).status_code == 403
            assert (
                await client.get("/admin/audit", headers=viewer_headers)
            ).status_code == 403

            ri = await client.post(
                "/admin/reindex", json={"recreate": True}, headers=admin_headers
            )
            assert ri.status_code == 200
            assert ri.json()["data"]["recreate"] is True
            assert reindex_tool.calls == 1

            au = await client.get("/admin/audit", headers=admin_headers)
            assert au.status_code == 200
            assert au.json()["count"] >= 1

    get_settings.cache_clear()


async def test_chat_stream_sse_rate_limit_and_hitl_approve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _test_settings(tmp_path)
    monkeypatch.setenv("JWT_SECRET", settings.jwt_secret.get_secret_value())
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    from cb_assistant.config import get_settings

    get_settings.cache_clear()

    audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
    reindex_tool = _CountingReindexTool()
    gateway = ToolGateway(
        ToolRegistry([KnowledgeSearchTool(retriever=_FakeRetriever()), reindex_tool]),
        audit_logger=audit,
        settings=settings,
    )

    retrieval_plan = json.dumps(
        {
            "intent": "Lookup SLA",
            "sub_tasks": ["search SLA"],
            "route": "retrieval",
            "namespaces": ["policy"],
            "filters": {},
            "needs_tools": [],
            "alpha": 0.6,
        }
    )
    hitl_plan = json.dumps(
        {
            "intent": "Reindex",
            "sub_tasks": ["reindex"],
            "route": "tool",
            "namespaces": [],
            "filters": {},
            "needs_tools": [{"name": "reindex_documents", "args": {"recreate": False}}],
            "alpha": 0.6,
        }
    )

    def _sup(messages: list[Any]) -> AIMessage:
        text = str(messages[-1].content).lower()
        return AIMessage(content=hitl_plan if "please reindex" in text else retrieval_plan)

    response_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="P1 card SLA is 15 minutes per [POL-001]."),
                AIMessage(content="Reindex finished after admin approval."),
            ]
        )
    )

    # Viewer gets capacity=1 to verify 429 rate limiting; Admin gets capacity=10
    limiter = TokenBucketRateLimiter(
        limits={
            Role.VIEWER: RateLimitConfig(capacity=1, refill_per_sec=0.01),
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
                gateway=gateway,
                memory_store=store,
                supervisor_llm=RunnableLambda(_sup),
                response_llm=response_llm,
            ),
            checkpointer=saver,
        )
        container = AppContainer(
            settings=settings,
            gateway=gateway,
            memory_store=store,
            graph=graph,
            user_store=_test_user_store(),
        )
        app = create_app(container=container, settings=settings)
        app.state.container = container
        app.dependency_overrides[get_rate_limiter] = lambda: limiter

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            v_tok = (
                await client.post(
                    "/auth/login", json={"username": "viewer1", "password": "viewer-pass"}
                )
            ).json()["access_token"]
            a_tok = (
                await client.post(
                    "/auth/login", json={"username": "admin1", "password": "admin-pass"}
                )
            ).json()["access_token"]
            viewer_headers = {"Authorization": f"Bearer {v_tok}"}
            admin_headers = {"Authorization": f"Bearer {a_tok}"}

            # 1. Viewer SSE stream emits activity, token, citations, done
            resp = await client.post(
                "/chat/stream",
                json={"message": "What is the card SLA?", "thread_id": "sse-t1"},
                headers=viewer_headers,
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            event_names = [name for name, _ in events]
            assert "activity" in event_names
            assert "token" in event_names
            assert "citations" in event_names
            assert event_names[-1] == "done"

            tokens_text = "".join(data["text"] for name, data in events if name == "token")
            assert "15 minutes" in tokens_text

            # 2. Second immediate Viewer request hits 429 rate limit with Retry-After
            limited = await client.post(
                "/chat/stream",
                json={"message": "Another question", "thread_id": "sse-t1"},
                headers=viewer_headers,
            )
            assert limited.status_code == 429
            assert int(limited.headers["retry-after"]) >= 1

            # 3. Admin triggers HITL tool -> SSE emits `approval_required`
            hitl_resp = await client.post(
                "/chat/stream",
                json={"message": "Please reindex all documents", "thread_id": "sse-hitl-1"},
                headers=admin_headers,
            )
            assert hitl_resp.status_code == 200
            hitl_events = _parse_sse(hitl_resp.text)
            assert any(name == "approval_required" for name, _ in hitl_events)
            assert reindex_tool.calls == 0

            # Viewer cannot approve -> 403
            forbidden = await client.post(
                "/chat/approve",
                json={"thread_id": "sse-hitl-1", "approve": True, "comment": "nope"},
                headers=viewer_headers,
            )
            assert forbidden.status_code == 403

            # Admin approves -> resumes thread and runs tool once
            approved = await client.post(
                "/chat/approve",
                json={"thread_id": "sse-hitl-1", "approve": True, "comment": "approved"},
                headers=admin_headers,
            )
            assert approved.status_code == 200
            assert approved.json()["approved"] is True
            assert reindex_tool.calls == 1
            assert "Reindex finished" in approved.json()["final_answer"]

    get_settings.cache_clear()
