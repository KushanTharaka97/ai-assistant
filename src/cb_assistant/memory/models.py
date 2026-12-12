"""Pydantic models for memory state, long-term records, and memory stream events.

Why: keep typed, validated boundaries for user context, episodic interactions,
and `{ts, node, kind, status, detail}` stream events shared across the memory
package and LangGraph nodes.

Task: T07  (see docs/todo/T07-*.md)
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

from langgraph.config import get_stream_writer
from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.domain import AccessLevel, Department, Role
from cb_assistant.logging import get_logger

DetailLevel = Literal["concise", "standard", "detailed"]
MemoryEventKind = Literal["memory.loaded", "memory.updated"]
MemoryEventStatus = Literal["ok", "error", "skipped"]
EventEmitter = Callable[[dict[str, Any]], None]

_logger = get_logger(__name__)


def _utc_iso_now() -> str:
    return datetime.now(UTC).isoformat()


class UserContext(BaseModel):
    """Cross-session user profile and preferences keyed by `user_id`.

    Security note: `role` is stored purely as descriptive context and must NEVER
    be used for authorization; the verified JWT `Principal.role` is authoritative.
    """

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    name: str = ""
    role: Role | None = None
    department: Department | None = None
    preferred_detail_level: DetailLevel = "standard"
    topics_of_interest: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryRecord(BaseModel):
    """Episodic record of a past interaction partitioned by `user_id`.

    Stores only PII-redacted text and tracks `max_access_level` so records above
    a caller's clearance are never stored or returned.
    """

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    user_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer_summary: str = Field(min_length=1)
    doc_ids: list[str] = Field(default_factory=list)
    max_access_level: AccessLevel = AccessLevel.PUBLIC
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryEvent(BaseModel):
    """Stream event emitted by memory nodes via LangGraph's `get_stream_writer()`."""

    model_config = ConfigDict(frozen=True)

    ts: str = Field(default_factory=_utc_iso_now)
    node: str = Field(min_length=1)
    kind: MemoryEventKind
    status: MemoryEventStatus = "ok"
    detail: dict[str, Any] = Field(default_factory=dict)

    def to_stream_payload(self) -> dict[str, Any]:
        """Serialize to the `{ts, node, kind, status, detail}` dict expected by SSE."""
        return self.model_dump()


class MemoryLoadedEvent(MemoryEvent):
    """Stream event emitted when `load_memory` finishes loading context."""

    node: str = "load_memory"
    kind: MemoryEventKind = "memory.loaded"


class MemoryUpdateEvent(MemoryEvent):
    """Stream event emitted when `memory_update` finishes persisting memory."""

    node: str = "memory_update"
    kind: MemoryEventKind = "memory.updated"


def emit_memory_event(
    event: MemoryEvent,
    *,
    emit: EventEmitter | None = None,
) -> dict[str, Any]:
    """Emit a memory event to the LangGraph stream writer (or custom emitter) and structlog.

    Why: events are streamed live and never stored in checkpointed state. Outside a
    LangGraph run, `get_stream_writer()` raises `RuntimeError`/`KeyError`, so the
    default emitter degrades safely to a no-op while still logging via `structlog`.
    """
    payload = event.to_stream_payload()
    if emit is not None:
        emit(payload)
    else:
        try:
            writer = get_stream_writer()
        except (RuntimeError, KeyError):
            writer = None
        if writer is not None:
            writer(payload)

    _logger.info(
        event.kind,
        node=event.node,
        status=event.status,
        detail=event.detail,
    )
    return payload
