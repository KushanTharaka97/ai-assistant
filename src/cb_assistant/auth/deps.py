"""FastAPI dependencies for JWT authentication, RBAC permission checks, and rate limiting.

Why: enforce 401 (unauthenticated), 403 (unauthorized), and 429 (rate-limited with
`Retry-After` and UI-friendly event payload) consistently at the API boundary so
downstream graph nodes always receive a verified `Principal`.

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from typing import Annotated

import structlog
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from cb_assistant.auth.jwt import decode_access_token
from cb_assistant.auth.rbac import Permission, has_permission
from cb_assistant.domain import Principal
from cb_assistant.errors import AuthzError
from cb_assistant.security.rate_limiter import TokenBucketRateLimiter, get_rate_limiter

logger = structlog.get_logger(__name__)

bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_principal(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> Principal:
    """Extract and verify the Bearer JWT, returning an immutable `Principal` or HTTP 401."""
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "missing_token",
                "message": "Authentication required.",
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return decode_access_token(credentials.credentials)
    except AuthzError as exc:
        logger.info("auth.token_rejected", code=exc.code)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": exc.code,
                "message": exc.user_message,
            },
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def require(permission: Permission) -> Callable[[Principal], Awaitable[Principal]]:
    """Return a FastAPI dependency that enforces `permission` (401 if unauth, 403 if forbidden)."""

    async def _dependency(
        principal: Annotated[Principal, Depends(get_current_principal)],
    ) -> Principal:
        if not has_permission(principal.role, permission):
            logger.warning(
                "auth.permission_denied",
                user_id=principal.user_id,
                role=principal.role.value,
                permission=permission.value,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "forbidden",
                    "message": (
                        f"Role '{principal.role.value}' does not have "
                        f"'{permission.value}' permission."
                    ),
                },
            )
        return principal

    return _dependency


require_permission = require


async def enforce_rate_limit(
    principal: Annotated[Principal, Depends(get_current_principal)],
    limiter: Annotated[TokenBucketRateLimiter, Depends(get_rate_limiter)],
) -> Principal:
    """Enforce per-user token-bucket rate limiting; raise HTTP 429 + `Retry-After` on exhaustion."""
    decision = await limiter.check(principal)
    if not decision.allowed:
        retry_after_header = str(max(1, math.ceil(decision.retry_after)))
        detail = (
            decision.event.model_dump(mode="json")
            if decision.event is not None
            else {
                "type": "rate_limit",
                "code": "rate_limited",
                "retry_after": round(decision.retry_after, 3),
                "message": "Too many requests. Please wait before trying again.",
            }
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=detail,
            headers={"Retry-After": retry_after_header},
        )
    return principal
