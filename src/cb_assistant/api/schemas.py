"""Pydantic v2 request and response schemas for the CB-Assist FastAPI service.

Why: enforces strict typed contracts at the HTTP boundary for auth, SSE chat, HITL
approval, search, feedback, admin operations, health/readiness, and error payloads.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.domain import Department, DocumentType, Role


class LoginRequest(BaseModel):
    """Credentials submitted to `POST /auth/login`."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    """JWT access token payload returned by `POST /auth/login`."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - OAuth2 token type, not a secret
    expires_in_minutes: int
    user_id: str
    role: Role
    department: Department


class MeResponse(BaseModel):
    """Authenticated caller identity returned by `GET /auth/me`."""

    user_id: str
    role: Role
    department: Department
    full_name: str = ""


class ChatStreamRequest(BaseModel):
    """Input payload for `POST /chat/stream` (SSE)."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=128)


class ChatApproveRequest(BaseModel):
    """Admin decision payload for `POST /chat/approve`."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(min_length=1, max_length=128)
    approve: bool
    comment: str = Field(default="", max_length=500)


class ChatApproveResponse(BaseModel):
    """Result of resuming a paused HITL thread via `POST /chat/approve`."""

    thread_id: str
    approved: bool
    final_answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    blocked: bool = False


class SearchApiRequest(BaseModel):
    """Search parameters for `POST /search` (RBAC is applied from verified JWT)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    top_n: int = Field(default=6, ge=1, le=20)
    top_k: int = Field(default=20, ge=1, le=50)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    departments: list[Department] | None = None
    document_types: list[DocumentType] | None = None
    created_after: date | None = None
    created_before: date | None = None
    tags: list[str] | None = None
    use_reranker: bool = True


class SearchApiResponse(BaseModel):
    """RBAC-filtered search hits returned by `POST /search`."""

    query: str
    count: int
    hits: list[dict[str, Any]] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    """User feedback payload for `POST /feedback` (`user_id` comes strictly from JWT)."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(min_length=1, max_length=128)
    message_id: str = Field(min_length=1, max_length=128)
    run_id: str | None = Field(default=None, max_length=128)
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=2000)


class FeedbackResponse(BaseModel):
    """Acknowledgement returned by `POST /feedback`."""

    status: Literal["recorded"] = "recorded"
    thread_id: str
    message_id: str
    rating: Literal["up", "down"]
    pii_redacted: bool = False


class ReindexRequest(BaseModel):
    """Admin payload for `POST /admin/reindex`."""

    model_config = ConfigDict(extra="forbid")

    recreate: bool = False
    docs_dir: str | None = None


class ReindexResponse(BaseModel):
    """Result returned by `POST /admin/reindex`."""

    ok: bool
    data: dict[str, Any] = Field(default_factory=dict)


class AuditResponse(BaseModel):
    """Recent audit log entries returned by `GET /admin/audit`."""

    count: int
    events: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Liveness response for `GET /health`."""

    status: Literal["ok"] = "ok"
    env: str = "dev"


class ReadyResponse(BaseModel):
    """Readiness response for `GET /ready` reporting per-dependency status."""

    status: Literal["ok", "degraded"]
    checks: dict[str, str] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Safe machine-readable error payload returned by global exception handlers."""

    code: str
    message: str
    request_id: str | None = None
