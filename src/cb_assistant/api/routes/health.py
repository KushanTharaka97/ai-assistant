"""Health and readiness routes: `GET /health` and `GET /ready`.

Why: `/health` provides a fast liveness probe while `/ready` reports per-dependency
health (checkpointer, long-term memory store, graph, and optional custom probes) so
orchestrators and UIs detect degraded dependencies clearly.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request

from cb_assistant.api.schemas import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Liveness check returning process status."""
    container = getattr(request.app.state, "container", None)
    env = container.settings.app_env if container is not None else "dev"
    return HealthResponse(status="ok", env=env)


@router.get("/ready", response_model=ReadyResponse)
async def ready(request: Request) -> ReadyResponse:
    """Readiness check reporting `ok` or `degraded` across runtime dependencies."""
    container = getattr(request.app.state, "container", None)
    if container is None:
        return ReadyResponse(status="degraded", checks={"container": "uninitialized"})

    checks = await container.check_readiness()
    overall: Literal["ok", "degraded"] = (
        "ok" if all(val == "ok" for val in checks.values()) else "degraded"
    )
    return ReadyResponse(status=overall, checks=checks)
