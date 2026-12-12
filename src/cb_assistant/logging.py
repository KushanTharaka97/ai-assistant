"""Structured JSON logging (structlog) with request context and secret/PII redaction.

Why: emit machine-parseable JSON logs carrying `request_id`, `user_id`, and `thread_id`
context vars while ensuring API keys, JWTs, card numbers, NICs, and account numbers
are scrubbed before any log line leaves the process. Importing this module has no
side effects; call `configure_logging()` at application startup.

Task: T01  (see docs/todo/T01-*.md)
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, MutableMapping
from typing import Any

import structlog
from pydantic import SecretStr

_SENSITIVE_KEY_PARTS = (
    "secret",
    "token",
    "api_key",
    "apikey",
    "password",
    "passwd",
    "authorization",
    "cookie",
    "jwt",
    "credential",
)

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Known vendor API keys and bearer tokens
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bpcsk_[0-9A-Za-z_-]{10,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\blsv2_[0-9A-Za-z_-]{10,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"), "Bearer [REDACTED_TOKEN]"),
    # Payment card numbers (13-19 digits, grouped by spaces or hyphens)
    (re.compile(r"\b(?:\d{4}[-\s]?){3}\d{1,7}\b"), "[REDACTED_CARD]"),
    # Sri Lankan NIC (old 9 digits + V/X or new 12-digit format starting with 19/20)
    (re.compile(r"\b\d{9}[VvXx]\b"), "[REDACTED_NIC]"),
    (re.compile(r"\b(?:19|20)\d{10}\b"), "[REDACTED_NIC]"),
    # Explicit account number mentions
    (re.compile(r"(?i)\b(acc(?:ount)?[\s#:_-]*)\d{8,16}\b"), r"\1[REDACTED_ACCOUNT]"),
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in _SENSITIVE_KEY_PARTS)


def _scrub_string(value: str) -> str:
    scrubbed = value
    for pattern, replacement in _REDACTION_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def _scrub_value(value: Any) -> Any:
    if isinstance(value, SecretStr):
        return "[REDACTED]"
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, Mapping):
        return {
            k: "[REDACTED]" if _is_sensitive_key(str(k)) else _scrub_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_value(item) for item in value)
    return value


def redact_sensitive_data(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Structlog processor that strips secret fields and masks PII/key patterns."""
    for key in list(event_dict.keys()):
        if _is_sensitive_key(str(key)):
            event_dict[key] = "[REDACTED]"
        else:
            event_dict[key] = _scrub_value(event_dict[key])
    return event_dict


def configure_logging(level: str = "INFO") -> None:
    """Configure stdlib + structlog to emit JSON logs with context vars and redaction."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", level=log_level, force=True)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            redact_sensitive_data,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> structlog.typing.FilteringBoundLogger:
    """Return a bound structlog logger."""
    logger: structlog.typing.FilteringBoundLogger = structlog.get_logger(name)
    return logger


def bind_log_context(
    *,
    request_id: str | None = None,
    user_id: str | None = None,
    thread_id: str | None = None,
) -> None:
    """Bind request/user/thread identifiers into structlog's async-safe contextvars."""
    payload: dict[str, str] = {}
    if request_id is not None:
        payload["request_id"] = request_id
    if user_id is not None:
        payload["user_id"] = user_id
    if thread_id is not None:
        payload["thread_id"] = thread_id
    if payload:
        structlog.contextvars.bind_contextvars(**payload)


def clear_log_context() -> None:
    """Clear all structlog contextvars for the current async task."""
    structlog.contextvars.clear_contextvars()
