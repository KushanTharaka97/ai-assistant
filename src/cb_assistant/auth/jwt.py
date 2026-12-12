"""Issue and verify short-lived HS256 JWT access tokens.

Why: caller identity (`user_id`, `role`, `department`) must come exclusively from a
cryptographically verified JWT so neither request payloads nor LLM outputs can
escalate privileges.

Task: T03  (see docs/todo/T03-*.md)
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from pydantic import ValidationError

from cb_assistant.config import Settings, get_settings
from cb_assistant.domain import Department, Principal, Role
from cb_assistant.errors import AuthzError

JWT_ALGORITHM = "HS256"
_REQUIRED_CLAIMS = ["sub", "role", "dept", "exp"]


def _get_signing_secret(settings: Settings) -> str:
    secret = settings.jwt_secret.get_secret_value()
    if not secret:
        raise AuthzError(
            "JWT signing secret is not configured.",
            code="jwt_misconfigured",
            user_message="Authentication service is not configured.",
        )
    return secret


def create_access_token(
    principal: Principal,
    *,
    settings: Settings | None = None,
    ttl_minutes: int | None = None,
    now: datetime | None = None,
) -> str:
    """Create a signed HS256 JWT carrying `sub`, `role`, `dept`, and `exp` claims."""
    cfg = settings or get_settings()
    secret = _get_signing_secret(cfg)
    issued_at = now if now is not None else datetime.now(UTC)
    effective_ttl = cfg.jwt_ttl_minutes if ttl_minutes is None else ttl_minutes
    expires_at = issued_at + timedelta(minutes=effective_ttl)

    payload: dict[str, Any] = {
        "sub": principal.user_id,
        "role": principal.role.value,
        "dept": principal.department.value,
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    return jwt.encode(payload, secret, algorithm=JWT_ALGORITHM)


def decode_access_token(
    token: str,
    *,
    settings: Settings | None = None,
) -> Principal:
    """Verify an HS256 JWT and construct an immutable `Principal` from its claims.

    Raises `AuthzError` if the token is expired, tampered, malformed, or missing claims.
    """
    cfg = settings or get_settings()
    secret = _get_signing_secret(cfg)

    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            secret,
            algorithms=[JWT_ALGORITHM],
            options={"require": _REQUIRED_CLAIMS},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthzError(
            "JWT access token has expired.",
            code="token_expired",
            user_message="Your session has expired. Please log in again.",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AuthzError(
            "JWT access token is invalid.",
            code="invalid_token",
            user_message="Invalid authentication credentials.",
        ) from exc

    try:
        return Principal(
            user_id=str(payload["sub"]),
            role=Role(payload["role"]),
            department=Department(payload["dept"]),
        )
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise AuthzError(
            "JWT claims failed Principal validation.",
            code="invalid_token_claims",
            user_message="Invalid authentication credentials.",
        ) from exc
