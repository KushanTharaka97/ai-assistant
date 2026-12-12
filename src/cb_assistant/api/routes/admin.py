"""Admin routes: `POST /admin/reindex` and `GET /admin/audit` (Admin-only).

Why: guards administrative operations with `Permission.ADMIN_TOOLS` JWT RBAC and
executes them strictly through `ToolGateway` (`hitl_approved=True` since these are
explicit Admin REST actions) so schema validation, timeouts, and audit logging remain
centralized.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request

from cb_assistant.api.schemas import AuditResponse, ReindexRequest, ReindexResponse
from cb_assistant.auth.deps import enforce_rate_limit, require
from cb_assistant.auth.rbac import Permission
from cb_assistant.domain import Principal

router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/reindex", response_model=ReindexResponse)
async def admin_reindex(
    body: ReindexRequest,
    request: Request,
    principal: Annotated[Principal, Depends(require(Permission.ADMIN_TOOLS))],
    _rate_checked: Annotated[Principal, Depends(enforce_rate_limit)],
) -> ReindexResponse:
    """Trigger document reindexing through `ToolGateway` (Admin-only)."""
    container = request.app.state.container
    request_id = getattr(request.state, "request_id", None)
    args: dict[str, Any] = {"recreate": body.recreate}
    if body.docs_dir is not None:
        args["docs_dir"] = body.docs_dir

    result = await container.gateway.execute(
        principal,
        "reindex_documents",
        args,
        hitl_approved=True,
        request_id=request_id,
    )
    data = result.data if isinstance(result.data, dict) else {"result": result.data}
    return ReindexResponse(ok=result.ok, data=data)


@router.get("/audit", response_model=AuditResponse)
async def admin_audit(
    request: Request,
    principal: Annotated[Principal, Depends(require(Permission.ADMIN_TOOLS))],
    _rate_checked: Annotated[Principal, Depends(enforce_rate_limit)],
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    user_id: str | None = None,
    tool_name: str | None = None,
) -> AuditResponse:
    """Retrieve recent audit log entries through `ToolGateway` (Admin-only)."""
    container = request.app.state.container
    request_id = getattr(request.state, "request_id", None)
    args: dict[str, Any] = {"limit": limit}
    if user_id is not None:
        args["user_id"] = user_id
    if tool_name is not None:
        args["tool_name"] = tool_name

    result = await container.gateway.execute(
        principal,
        "get_audit_log",
        args,
        hitl_approved=True,
        request_id=request_id,
    )
    data = result.data if isinstance(result.data, dict) else {}
    events = list(data.get("events") or [])
    return AuditResponse(count=int(data.get("count", len(events))), events=events)
