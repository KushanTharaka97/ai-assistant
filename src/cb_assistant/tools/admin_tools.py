"""Admin-only tools: reindex_documents, get_audit_log (HITL required).

Why: exposes high-risk operational actions exclusively to `ADMIN` callers after explicit
human-in-the-loop (HITL) approval enforced by `ToolGateway`.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.auth.rbac import Permission
from cb_assistant.domain import Principal
from cb_assistant.observability.audit import AuditLogger, AuditOutcome
from cb_assistant.retrieval.ingest import DEFAULT_DOCS_DIR, ingest_documents
from cb_assistant.retrieval.models import IngestionReport
from cb_assistant.tools.base import BaseTool, ToolRisk

IngestCallable = Callable[..., Awaitable[IngestionReport]]


class ReindexDocumentsArgs(BaseModel):
    """Arguments for `reindex_documents`."""

    model_config = ConfigDict(extra="forbid")

    recreate: bool = False
    docs_dir: str | None = None


class GetAuditLogArgs(BaseModel):
    """Arguments for `get_audit_log`."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=50, ge=1, le=500)
    user_id: str | None = None
    tool_name: str | None = None
    outcome: AuditOutcome | None = None


class ReindexDocumentsTool(BaseTool):
    """Admin + HITL tool that triggers the document ingestion pipeline."""

    name: ClassVar[str] = "reindex_documents"
    description: ClassVar[str] = (
        "Re-parse, chunk, embed, and upsert enterprise documents into Pinecone (admin + HITL)."
    )
    args_schema: ClassVar[type[BaseModel]] = ReindexDocumentsArgs
    required_permission: ClassVar[Permission] = Permission.ADMIN_TOOLS
    risk_level: ClassVar[ToolRisk] = ToolRisk.HIGH
    requires_hitl: ClassVar[bool] = True

    def __init__(self, ingest_fn: IngestCallable | None = None) -> None:
        self._ingest_fn = ingest_fn or ingest_documents

    async def run(self, principal: Principal, args: BaseModel) -> dict[str, Any]:
        params = ReindexDocumentsArgs.model_validate(args)
        target_dir = Path(params.docs_dir) if params.docs_dir else DEFAULT_DOCS_DIR
        report = await self._ingest_fn(docs_dir=target_dir, recreate=params.recreate)
        return {
            "status": "completed",
            "recreate": params.recreate,
            "documents_count": report.documents_count,
            "chunks_count": report.chunks_count,
            "namespace_counts": dict(report.namespace_counts),
        }


class GetAuditLogTool(BaseTool):
    """Admin + HITL tool returning recent redacted audit log entries."""

    name: ClassVar[str] = "get_audit_log"
    description: ClassVar[str] = (
        "Retrieve recent tool execution and authorization audit log entries (admin + HITL)."
    )
    args_schema: ClassVar[type[BaseModel]] = GetAuditLogArgs
    required_permission: ClassVar[Permission] = Permission.ADMIN_TOOLS
    risk_level: ClassVar[ToolRisk] = ToolRisk.HIGH
    requires_hitl: ClassVar[bool] = True

    def __init__(self, audit_logger: AuditLogger) -> None:
        self._audit = audit_logger

    async def run(self, principal: Principal, args: BaseModel) -> dict[str, Any]:
        params = GetAuditLogArgs.model_validate(args)
        events = await self._audit.read_recent(
            limit=params.limit,
            user_id=params.user_id,
            tool_name=params.tool_name,
            outcome=params.outcome,
        )
        return {
            "count": len(events),
            "events": [event.model_dump(mode="json") for event in events],
        }
