"""Unit tests for admin tools (reindex_documents, get_audit_log) and AuditLogger."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cb_assistant.domain import Department, Principal, Role
from cb_assistant.errors import AuthzError
from cb_assistant.observability.audit import AuditEvent, AuditLogger
from cb_assistant.retrieval.models import IngestionReport
from cb_assistant.tools.admin_tools import GetAuditLogTool, ReindexDocumentsTool
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.registry import ToolRegistry

_ADMIN = Principal(user_id="u-admin", role=Role.ADMIN, department=Department.SECURITY)
_ANALYST = Principal(user_id="u-analyst", role=Role.ANALYST, department=Department.PAYMENTS)


async def test_audit_logger_persists_jsonl_and_redacts_pii(tmp_path: Path) -> None:
    log_file = tmp_path / "audit.jsonl"
    audit = AuditLogger(log_path=log_file)

    saved = await audit.record(
        AuditEvent(
            user_id="u-analyst",
            role="analyst",
            department="payments",
            tool_name="knowledge_search",
            outcome="allowed",
            latency_ms=12.5,
            args_summary={
                "query": "card 4532-1234-5678-9012 nic 912345678V",
                "api_key": "super-secret-key",
                "authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.abc.def",
            },
        )
    )

    assert saved.args_summary["api_key"] == "[REDACTED]"
    assert saved.args_summary["authorization"] == "[REDACTED]"
    assert "4532" not in saved.args_summary["query"]
    assert "912345678V" not in saved.args_summary["query"]
    assert log_file.exists()

    # Reload via a fresh AuditLogger pointing to the same file
    reader = AuditLogger(log_path=log_file)
    events = await reader.read_recent(limit=10)
    assert len(events) == 1
    assert events[0].tool_name == "knowledge_search"


async def test_admin_tools_require_admin_role_and_hitl(tmp_path: Path) -> None:
    called_with: list[dict[str, Any]] = []

    async def fake_ingest(*, docs_dir: Path, recreate: bool = False) -> IngestionReport:
        called_with.append({"docs_dir": docs_dir, "recreate": recreate})
        return IngestionReport(
            documents_count=5,
            chunks_count=20,
            namespace_counts={"policy": 12, "incident": 8},
            bm25_params_path=None,
        )

    audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
    registry = ToolRegistry(
        [
            ReindexDocumentsTool(ingest_fn=fake_ingest),
            GetAuditLogTool(audit_logger=audit),
        ]
    )
    gateway = ToolGateway(registry, audit_logger=audit)

    # Analyst cannot call admin tools even with hitl_approved=True
    with pytest.raises(AuthzError) as exc_analyst:
        await gateway.execute(_ANALYST, "reindex_documents", {}, hitl_approved=True)
    assert exc_analyst.value.code == "authz_error"

    # Admin without HITL approval is blocked with hitl_required
    with pytest.raises(AuthzError) as exc_hitl:
        await gateway.execute(_ADMIN, "reindex_documents", {"recreate": False})
    assert exc_hitl.value.code == "hitl_required"

    # Admin with HITL approval executes fake_ingest
    reindex_res = await gateway.execute(
        _ADMIN,
        "reindex_documents",
        {"recreate": True, "docs_dir": str(tmp_path)},
        hitl_approved=True,
    )
    assert reindex_res.ok is True
    assert reindex_res.data["documents_count"] == 5
    assert reindex_res.data["chunks_count"] == 20
    assert called_with[0]["recreate"] is True

    # Admin retrieves audit log (requires HITL too)
    log_res = await gateway.execute(_ADMIN, "get_audit_log", {"limit": 10}, hitl_approved=True)
    assert log_res.ok is True
    assert log_res.data["count"] >= 3
