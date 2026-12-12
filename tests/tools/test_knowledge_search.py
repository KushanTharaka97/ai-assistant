"""Unit tests for KnowledgeSearchTool with a fake HybridRetriever."""

from __future__ import annotations

from datetime import date
from typing import Any

from cb_assistant.domain import AccessLevel, Department, DocumentType, Principal, Role
from cb_assistant.retrieval.models import RetrievedChunk, ScoreBreakdown
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.knowledge_search import KnowledgeSearchTool
from cb_assistant.tools.registry import ToolRegistry


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls: list[dict[str, Any]] = []

    async def search(
        self,
        query: str,
        principal: Principal,
        **kwargs: Any,
    ) -> list[RetrievedChunk]:
        self.calls.append({"query": query, "principal": principal, **kwargs})
        return list(self._chunks)


async def test_knowledge_search_forwards_principal_and_serializes_hits() -> None:
    chunk = RetrievedChunk(
        chunk_id="INC-2026-118#0",
        doc_id="INC-2026-118",
        title="Payment Orchestrator Replay Incident",
        section="Root Cause",
        department=Department.PAYMENTS,
        document_type=DocumentType.INCIDENT,
        access_level=AccessLevel.INTERNAL,
        created_date=date(2026, 8, 15),
        created_ts=1786752000,
        tags=["payments", "sev1"],
        text="Missing idempotency check during failover replay.",
        scores=ScoreBreakdown(hybrid=0.81, rerank=0.95),
        namespace="incident",
    )
    fake_retriever = _FakeRetriever([chunk])
    gateway = ToolGateway(ToolRegistry([KnowledgeSearchTool(retriever=fake_retriever)]))
    viewer = Principal(user_id="u-viewer", role=Role.VIEWER, department=Department.PAYMENTS)

    result = await gateway.execute(
        viewer,
        "knowledge_search",
        {
            "query": "INC-2026-118 root cause",
            "top_n": 3,
            "departments": ["payments"],
            "document_types": ["incident"],
        },
    )

    assert result.ok is True
    assert result.data["count"] == 1
    assert result.data["hits"][0]["doc_id"] == "INC-2026-118"
    assert result.data["hits"][0]["score"] == 0.95
    assert fake_retriever.calls[0]["principal"] == viewer
    assert fake_retriever.calls[0]["top_n"] == 3
