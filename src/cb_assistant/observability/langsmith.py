"""LangSmith tracing configuration, PII-redacting processors, thread metadata, and feedback.

Why: centralizes LangSmith setup so every conversation thread, retriever call, tool
execution, RLM plan/sandbox run, and guardrail check carries consistent metadata
(`thread_id`, `user_id`, `role`, `app_env`, `route`, `guardrail_outcome`) while
scrubbing raw PII and secrets before any trace payload leaves the process.

Task: T13  (see docs/todo/T13-*.md)
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Mapping
from typing import Any

from langsmith import Client
from pydantic import BaseModel, SecretStr

from cb_assistant.config import Settings, get_settings
from cb_assistant.domain import Principal
from cb_assistant.logging import get_logger
from cb_assistant.security.pii import redact_pii

_logger = get_logger(__name__)

_SENSITIVE_KEYS = (
    "secret",
    "token",
    "api_key",
    "apikey",
    "password",
    "passwd",
    "authorization",
    "jwt",
    "credential",
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED:SECRET]"),
    (re.compile(r"\bpcsk_[0-9A-Za-z_-]{10,}\b"), "[REDACTED:SECRET]"),
    (re.compile(r"\blsv2_[0-9A-Za-z_-]{10,}\b"), "[REDACTED:SECRET]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"), "Bearer [REDACTED:TOKEN]"),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        "[REDACTED:JWT]",
    ),
)


def _resolve_settings(settings: Settings | None) -> Settings | None:
    if settings is not None:
        return settings
    try:
        return get_settings()
    except Exception:
        return None


def is_langsmith_enabled(settings: Settings | None = None) -> bool:
    """Return `True` only when tracing is enabled and a non-empty LangSmith API key is set."""
    cfg = _resolve_settings(settings)
    if cfg is None:
        return False
    return bool(cfg.langsmith_tracing and cfg.langsmith_api_key.get_secret_value().strip())


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Apply LangSmith environment variables from `Settings` without logging secrets."""
    cfg = _resolve_settings(settings)
    if cfg is None or not is_langsmith_enabled(cfg):
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint
    _logger.info(
        "langsmith.configured",
        project=cfg.langsmith_project,
        endpoint=cfg.langsmith_endpoint,
        app_env=cfg.app_env,
    )
    return True


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in _SENSITIVE_KEYS)


def _scrub_text(text: str) -> str:
    cleaned = redact_pii(text).text
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def redact_trace_payload(value: Any) -> Any:
    """Recursively redact PII and secrets from inputs/outputs before LangSmith serialization."""
    if isinstance(value, SecretStr):
        return "[REDACTED]"
    if isinstance(value, str):
        return _scrub_text(value)
    if isinstance(value, BaseModel):
        return redact_trace_payload(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {
            str(k): "[REDACTED]" if _is_sensitive_key(str(k)) else redact_trace_payload(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_trace_payload(item) for item in value]
    if isinstance(value, tuple):
        return [redact_trace_payload(item) for item in value]
    return value


def format_retriever_outputs(chunks: Any) -> dict[str, Any]:
    """Convert `RetrievedChunk` sequences into LangSmith's standard `documents` format."""
    if not isinstance(chunks, (list, tuple)):
        return {"documents": redact_trace_payload(chunks)}

    docs: list[dict[str, Any]] = []
    for chunk in chunks:
        if isinstance(chunk, BaseModel):
            raw = chunk.model_dump(mode="json")
        elif isinstance(chunk, Mapping):
            raw = dict(chunk)
        else:
            docs.append({"page_content": _scrub_text(str(chunk)), "metadata": {}})
            continue

        text = _scrub_text(str(raw.get("text") or ""))
        metadata = {
            "doc_id": raw.get("doc_id"),
            "chunk_id": raw.get("chunk_id"),
            "title": raw.get("title"),
            "section": raw.get("section"),
            "department": raw.get("department"),
            "document_type": raw.get("document_type"),
            "access_level": raw.get("access_level"),
            "scores": raw.get("scores"),
        }
        docs.append({"page_content": text, "metadata": redact_trace_payload(metadata)})
    return {"documents": docs}


def build_trace_config(
    thread_id: str,
    principal: Principal,
    *,
    request_id: str | None = None,
    route: str | None = None,
    guardrail_outcome: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Build LangGraph/LangSmith runnable config grouping turns into a LangSmith Thread."""
    cfg = _resolve_settings(settings)
    app_env = cfg.app_env if cfg is not None else "dev"

    metadata: dict[str, Any] = {
        "thread_id": thread_id,
        "user_id": principal.user_id,
        "role": principal.role.value,
        "department": principal.department.value,
        "app_env": app_env,
    }
    if request_id:
        metadata["request_id"] = request_id
    if route:
        metadata["route"] = route
    if guardrail_outcome:
        metadata["guardrail_outcome"] = guardrail_outcome

    tags = [principal.role.value, f"env:{app_env}"]
    if route:
        tags.append(f"route:{route}")
    if guardrail_outcome:
        tags.append(f"guard:{guardrail_outcome}")

    return {
        "configurable": {"thread_id": thread_id},
        "metadata": metadata,
        "tags": tags,
    }


async def record_langsmith_feedback(
    run_id: str | None,
    *,
    rating: str | float,
    comment: str = "",
    user_id: str | None = None,
    client: Any | None = None,
    settings: Settings | None = None,
) -> bool:
    """Attach a `user_score` feedback record to a LangSmith run off the event loop.

    Degrades gracefully (logs a warning and returns `False`) when `run_id` is absent,
    LangSmith tracing is disabled, or the LangSmith API is unreachable.
    """
    if not run_id or not str(run_id).strip():
        return False

    active_client = client
    if active_client is None:
        cfg = _resolve_settings(settings)
        if not is_langsmith_enabled(cfg):
            return False
        assert cfg is not None
        active_client = Client(
            api_url=cfg.langsmith_endpoint,
            api_key=cfg.langsmith_api_key.get_secret_value(),
        )

    if isinstance(rating, (int, float)):
        score = float(rating)
    else:
        score = 1.0 if str(rating).strip().lower() == "up" else 0.0

    clean_comment = _scrub_text(comment.strip()) if comment else None
    source_info = {"user_id": user_id} if user_id else None

    try:
        await asyncio.to_thread(
            active_client.create_feedback,
            str(run_id).strip(),
            key="user_score",
            score=score,
            comment=clean_comment,
            source_info=source_info,
        )
        return True
    except Exception as exc:
        _logger.warning(
            "langsmith.feedback_failed",
            run_id=str(run_id),
            error_type=type(exc).__name__,
        )
        return False
