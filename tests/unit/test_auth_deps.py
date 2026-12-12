"""FastAPI auth, RBAC, and rate-limit dependency tests (401 vs 403 vs 429).

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated

import httpx
import pytest
from fastapi import Depends, FastAPI

from cb_assistant.auth.deps import enforce_rate_limit, get_current_principal, require
from cb_assistant.auth.jwt import create_access_token
from cb_assistant.auth.rbac import Permission
from cb_assistant.config import RateLimitConfig, get_settings
from cb_assistant.domain import Department, Principal, Role
from cb_assistant.security.rate_limiter import TokenBucketRateLimiter, get_rate_limiter


@pytest.fixture(autouse=True)
def _env_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("JWT_SECRET", "deps-test-jwt-secret-key-32-bytes-min!!")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _build_app(limiter: TokenBucketRateLimiter | None = None) -> FastAPI:
    app = FastAPI()

    @app.get("/me")
    async def me(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> dict[str, str]:
        return {"user_id": principal.user_id, "role": principal.role.value}

    @app.get("/research")
    async def research(
        principal: Annotated[Principal, Depends(require(Permission.RESEARCH))],
    ) -> dict[str, str]:
        return {"user_id": principal.user_id, "allowed": "research"}

    @app.get("/admin")
    async def admin(
        principal: Annotated[Principal, Depends(require(Permission.ADMIN_TOOLS))],
    ) -> dict[str, str]:
        return {"user_id": principal.user_id, "allowed": "admin"}

    @app.get("/limited")
    async def limited(
        principal: Annotated[Principal, Depends(enforce_rate_limit)],
    ) -> dict[str, str]:
        return {"user_id": principal.user_id}

    if limiter is not None:
        app.dependency_overrides[get_rate_limiter] = lambda: limiter

    return app


def _token_for(
    user_id: str,
    role: Role,
    *,
    expired: bool = False,
) -> str:
    principal = Principal(user_id=user_id, role=role, department=Department.PAYMENTS)
    if expired:
        past = datetime.now(UTC) - timedelta(hours=2)
        return create_access_token(principal, ttl_minutes=5, now=past)
    return create_access_token(principal)


async def test_missing_or_invalid_token_returns_401() -> None:
    app = _build_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_missing = await client.get("/me")
        assert r_missing.status_code == 401
        assert r_missing.headers.get("www-authenticate") == "Bearer"

        r_bad = await client.get("/me", headers={"Authorization": "Bearer not-a-jwt"})
        assert r_bad.status_code == 401
        assert r_bad.json()["detail"]["code"] == "invalid_token"

        expired_token = _token_for("nimali.viewer", Role.VIEWER, expired=True)
        r_expired = await client.get("/me", headers={"Authorization": f"Bearer {expired_token}"})
        assert r_expired.status_code == 401
        assert r_expired.json()["detail"]["code"] == "token_expired"


async def test_permission_enforcement_403_vs_200() -> None:
    app = _build_app()
    transport = httpx.ASGITransport(app=app)
    viewer_token = _token_for("nimali.viewer", Role.VIEWER)
    analyst_token = _token_for("kasun.analyst", Role.ANALYST)
    admin_token = _token_for("admin.root", Role.ADMIN)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Viewer: /me ok, /research 403, /admin 403
        assert (
            await client.get("/me", headers={"Authorization": f"Bearer {viewer_token}"})
        ).status_code == 200
        r_viewer_research = await client.get(
            "/research", headers={"Authorization": f"Bearer {viewer_token}"}
        )
        assert r_viewer_research.status_code == 403
        assert r_viewer_research.json()["detail"]["code"] == "forbidden"

        # Analyst: /research 200, /admin 403
        assert (
            await client.get("/research", headers={"Authorization": f"Bearer {analyst_token}"})
        ).status_code == 200
        assert (
            await client.get("/admin", headers={"Authorization": f"Bearer {analyst_token}"})
        ).status_code == 403

        # Admin: /admin 200
        assert (
            await client.get("/admin", headers={"Authorization": f"Bearer {admin_token}"})
        ).status_code == 200


async def test_rate_limit_dependency_returns_429_with_retry_after_and_event() -> None:
    now = [500.0]
    limiter = TokenBucketRateLimiter(
        limits={
            Role.VIEWER: RateLimitConfig(capacity=1, refill_per_sec=0.25),
            Role.ANALYST: RateLimitConfig(capacity=2, refill_per_sec=0.5),
            Role.ADMIN: RateLimitConfig(capacity=5, refill_per_sec=1.0),
        },
        clock=lambda: now[0],
    )
    app = _build_app(limiter=limiter)
    transport = httpx.ASGITransport(app=app)
    viewer_token = _token_for("nimali.viewer", Role.VIEWER)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.get("/limited", headers={"Authorization": f"Bearer {viewer_token}"})
        assert first.status_code == 200

        second = await client.get("/limited", headers={"Authorization": f"Bearer {viewer_token}"})
        assert second.status_code == 429
        assert second.headers.get("retry-after") == "4"
        detail = second.json()["detail"]
        assert detail["type"] == "rate_limit"
        assert detail["code"] == "rate_limited"
        assert detail["user_id"] == "nimali.viewer"
        assert detail["retry_after"] == pytest.approx(4.0)

        # Advance clock past refill window -> allowed again.
        now[0] += 4.0
        third = await client.get("/limited", headers={"Authorization": f"Bearer {viewer_token}"})
        assert third.status_code == 200
