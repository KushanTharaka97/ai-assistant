"""ActivityEvent model and stream emitter (`get_stream_writer`) for the Agent Activity Panel.

Why: live agent progress events (node enter/exit, retrieval, tool calls, validation,
memory, final generation) are streamed via LangGraph's custom stream channel rather
than stored in checkpointed state, keeping checkpoints lean and SSE updates immediate.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

from langgraph.config import get_stream_writer
from pydantic import BaseModel, ConfigDict, Field

from cb_assistant.logging import get_logger

ActivityStatus = Literal["started", "ok", "error", "skipped", "blocked", "retry"]
EventEmitter = Callable[[dict[str, Any]], None]

_logger = get_logger(__name__)


def _utc_iso_now() -> str:
    return datetime.now(UTC).isoformat()


class ActivityEvent(BaseModel):
    """Typed activity event streamed to the UI Agent Activity Panel."""

    model_config = ConfigDict(frozen=True)

    ts: str = Field(default_factory=_utc_iso_now)
    node: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    status: ActivityStatus = "ok"
    detail: dict[str, Any] = Field(default_factory=dict)

    def to_stream_payload(self) -> dict[str, Any]:
        """Serialize to the `{ts, node, kind, status, detail}` dict expected by SSE."""
        return self.model_dump()


def emit_activity_event(
    node: str,
    kind: str,
    *,
    status: ActivityStatus = "ok",
    detail: dict[str, Any] | None = None,
    emit: EventEmitter | None = None,
) -> dict[str, Any]:
    """Emit an `ActivityEvent` via LangGraph's stream writer (or custom emitter) and structlog.

    Outside a LangGraph run, `get_stream_writer()` raises `RuntimeError`/`KeyError`;
    the default emitter degrades safely to a no-op while still logging via `structlog`.
    """
    event = ActivityEvent(node=node, kind=kind, status=status, detail=detail or {})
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
