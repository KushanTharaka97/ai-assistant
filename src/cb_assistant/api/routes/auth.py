"""Authentication routes: `POST /auth/login` and `GET /auth/me`.

Why: issues HS256 JWT tokens backed by T03's `UserStore` and exposes the verified
caller identity so UI clients can display role/department without trusting client state.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from cb_assistant.api.schemas import LoginRequest, MeResponse, TokenResponse
from cb_assistant.auth.deps import get_current_principal
from cb_assistant.auth.jwt import create_access_token
from cb_assistant.auth.users import get_user_store
from cb_assistant.config import get_settings
from cb_assistant.domain import Principal

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
async def login(body: LoginRequest, request: Request) -> TokenResponse:
    """Authenticate credentials against `UserStore` and return a signed JWT."""
    container = getattr(request.app.state, "container", None)
    user_store = container.user_store if container is not None else get_user_store()
    settings = container.settings if container is not None else get_settings()

    principal = user_store.authenticate(body.username, body.password)
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "invalid_credentials", "message": "Invalid username or password."},
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(principal, settings=settings)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.jwt_ttl_minutes,
        user_id=principal.user_id,
        role=principal.role,
        department=principal.department,
    )


@router.get("/me", response_model=MeResponse)
async def me(
    request: Request,
    principal: Annotated[Principal, Depends(get_current_principal)],
) -> MeResponse:
    """Return the authenticated caller's identity derived strictly from the JWT."""
    container = getattr(request.app.state, "container", None)
    user_store = container.user_store if container is not None else get_user_store()
    record = user_store.get(principal.user_id)
    return MeResponse(
        user_id=principal.user_id,
        role=principal.role,
        department=principal.department,
        full_name=record.full_name if record is not None else "",
    )
