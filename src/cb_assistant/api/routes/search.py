"""Knowledge search route: `POST /search` (Viewer+, rate-limited).

Why: exposes RBAC-filtered hybrid search exclusively through `ToolGateway`
(`knowledge_search`) so access levels, validation, timeouts, and audit logs remain
centralized.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request

from cb_assistant.api.schemas import SearchApiRequest, SearchApiResponse
from cb_assistant.auth.deps import enforce_rate_limit, require
from cb_assistant.auth.rbac import Permission
from cb_assistant.domain import Principal

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchApiResponse)
async def search(
    body: SearchApiRequest,
    request: Request,
    principal: Annotated[Principal, Depends(require(Permission.KNOWLEDGE_SEARCH))],
    _rate_checked: Annotated[Principal, Depends(enforce_rate_limit)],
) -> SearchApiResponse:
    """Execute RBAC-filtered hybrid search via `ToolGateway`."""
    container = request.app.state.container
    request_id = getattr(request.state, "request_id", None)
    args: dict[str, Any] = {
        k: v for k, v in body.model_dump(mode="json").items() if v is not None
    }
    result = await container.gateway.execute(
        principal,
        "knowledge_search",
        args,
        request_id=request_id,
    )
    data = result.data if isinstance(result.data, dict) else {}
    hits = list(data.get("hits") or [])
    return SearchApiResponse(
        query=str(data.get("query") or body.query),
        count=int(data.get("count", len(hits))),
        hits=hits,
    )
