"""Append-only audit log for tool executions and authz decisions.

Why: records every tool execution and authorization decision in a structured, PII-redacted
append-only format (JSONL file + structlog) so compliance reviews and `get_audit_log` can
inspect activity without leaking secrets or raw customer identifiers.

Task: T05  (see docs/todo/T05-*.md)
"""

from __future__ import annotations

import asyncio
import re
from collections import deque
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field

logger = structlog.get_logger("cb_assistant.audit")

AuditOutcome = Literal[
    "allowed",
    "denied",
    "hitl_required",
    "invalid_args",
    "timeout",
    "error",
]

_SENSITIVE_KEY_TOKENS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "jwt",
    "card_number",
    "pan",
    "cvv",
    "nic",
    "account_number",
)

_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SL_OLD_NIC_RE = re.compile(r"\b\d{9}[vVxX]\b")
_SL_NEW_NIC_RE = re.compile(r"\b\d{12}\b")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*")


def _redact_string(value: str, *, max_len: int = 200) -> str:
    redacted = _BEARER_RE.sub("Bearer [REDACTED]", value)
    redacted = _CARD_RE.sub("[REDACTED_NUMBER]", redacted)
    redacted = _SL_OLD_NIC_RE.sub("[REDACTED_NIC]", redacted)
    redacted = _SL_NEW_NIC_RE.sub("[REDACTED_NIC]", redacted)
    if len(redacted) > max_len:
        return f"{redacted[:max_len]}...[truncated]"
    return redacted


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(token in lowered for token in _SENSITIVE_KEY_TOKENS)


def redact_sensitive_data(value: Any, *, max_len: int = 200) -> Any:
    """Recursively redact secrets and raw PII from audit payloads."""
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = redact_sensitive_data(v, max_len=max_len)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item, max_len=max_len) for item in value[:50]]
    if isinstance(value, str):
        return _redact_string(value, max_len=max_len)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _redact_string(str(value), max_len=max_len)


class AuditEvent(BaseModel):
    """Immutable audit record for a single tool invocation or authorization check."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    event_type: Literal["tool_execution", "authz_decision"] = "tool_execution"
    user_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    department: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    outcome: AuditOutcome
    latency_ms: float | None = None
    args_summary: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    request_id: str | None = None


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


class AuditLogger:
    """Async-safe append-only audit logger with in-memory ring buffer and optional JSONL file."""

    def __init__(
        self,
        *,
        log_path: Path | None = None,
        max_memory_events: int = 1000,
    ) -> None:
        self._log_path = log_path
        self._events: deque[AuditEvent] = deque(maxlen=max_memory_events)
        self._lock = asyncio.Lock()

    @property
    def log_path(self) -> Path | None:
        return self._log_path

    async def record(self, event: AuditEvent) -> AuditEvent:
        """Persist an audit event (redacting `args_summary`) and emit a structlog entry."""
        safe_args = redact_sensitive_data(event.args_summary)
        safe_event = event.model_copy(
            update={"args_summary": safe_args if isinstance(safe_args, dict) else {}}
        )

        async with self._lock:
            self._events.append(safe_event)
            if self._log_path is not None:
                serialized = safe_event.model_dump_json()
                await asyncio.to_thread(_append_line, self._log_path, serialized)

        logger.info(
            "audit.tool_event",
            event_type=safe_event.event_type,
            user_id=safe_event.user_id,
            role=safe_event.role,
            department=safe_event.department,
            tool_name=safe_event.tool_name,
            outcome=safe_event.outcome,
            latency_ms=safe_event.latency_ms,
            error_code=safe_event.error_code,
            request_id=safe_event.request_id,
        )
        return safe_event

    async def read_recent(
        self,
        *,
        limit: int = 50,
        user_id: str | None = None,
        tool_name: str | None = None,
        outcome: AuditOutcome | None = None,
    ) -> list[AuditEvent]:
        """Return recent audit events (newest first), optionally filtered."""
        if limit < 1:
            return []

        async with self._lock:
            if self._log_path is not None and self._log_path.exists():
                raw_lines = await asyncio.to_thread(_read_lines, self._log_path)
                events = [AuditEvent.model_validate_json(line) for line in raw_lines]
            else:
                events = list(self._events)

        filtered: list[AuditEvent] = []
        for event in reversed(events):
            if user_id is not None and event.user_id != user_id:
                continue
            if tool_name is not None and event.tool_name != tool_name:
                continue
            if outcome is not None and event.outcome != outcome:
                continue
            filtered.append(event)
            if len(filtered) >= limit:
                break
        return filtered
