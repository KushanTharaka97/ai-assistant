"""Observability package: structured audit logging and LangSmith tracing/feedback.

Task: T13  (see docs/todo/T13-*.md)
"""

from cb_assistant.observability.audit import AuditEvent, AuditLogger, AuditOutcome
from cb_assistant.observability.langsmith import (
    build_trace_config,
    configure_langsmith,
    format_retriever_outputs,
    is_langsmith_enabled,
    record_langsmith_feedback,
    redact_trace_payload,
)

__all__ = [
    "AuditEvent",
    "AuditLogger",
    "AuditOutcome",
    "build_trace_config",
    "configure_langsmith",
    "format_retriever_outputs",
    "is_langsmith_enabled",
    "record_langsmith_feedback",
    "redact_trace_payload",
]
