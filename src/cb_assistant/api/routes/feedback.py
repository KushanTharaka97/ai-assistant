"""User feedback route: `POST /feedback` (any authenticated role).

Why: captures thumbs-up/down ratings and PII-redacted comments tied strictly to the
verified JWT `Principal.user_id` (never trusting a user_id from the request body) and
forwards to an injectable sink (defaulting to an async-safe JSONL append).

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request

from cb_assistant.api.schemas import FeedbackRequest, FeedbackResponse
from cb_assistant.auth.deps import get_current_principal
from cb_assistant.domain import Principal
from cb_assistant.feedback.store import DEFAULT_FEEDBACK_DB, FeedbackStore
from cb_assistant.logging import get_logger
from cb_assistant.observability.langsmith import record_langsmith_feedback
from cb_assistant.security.pii import redact_pii

router = APIRouter(tags=["feedback"])
_logger = get_logger(__name__)


async def default_feedback_handler(
    record: dict[str, Any],
    *,
    db_path: Path = DEFAULT_FEEDBACK_DB,
) -> None:
    """Persist a feedback record into the async SQLite `FeedbackStore`."""
    async with FeedbackStore(db_path) as store:
        await store.add_feedback(
            user_id=str(record["user_id"]),
            role=str(record["role"]),
            department=str(record["department"]),
            thread_id=str(record["thread_id"]),
            message_id=str(record["message_id"]),
            rating="up" if record.get("rating") == "up" else "down",
            comment=str(record.get("comment") or ""),
            run_id=str(record["run_id"]) if record.get("run_id") else None,
        )


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    body: FeedbackRequest,
    request: Request,
    principal: Annotated[Principal, Depends(get_current_principal)],
) -> FeedbackResponse:
    """Record user feedback with JWT-verified `user_id` and PII-redacted comment."""
    redaction = redact_pii(body.comment)
    record: dict[str, Any] = {
        "ts": datetime.now(UTC).isoformat(),
        "user_id": principal.user_id,
        "role": principal.role.value,
        "department": principal.department.value,
        "thread_id": body.thread_id,
        "message_id": body.message_id,
        "run_id": body.run_id,
        "rating": body.rating,
        "comment": redaction.text,
        "pii_redacted": redaction.had_pii,
    }

    container = getattr(request.app.state, "container", None)
    handler = (
        container.feedback_handler
        if container is not None and container.feedback_handler is not None
        else default_feedback_handler
    )
    await handler(record)

    settings = container.settings if container is not None else None
    await record_langsmith_feedback(
        body.run_id,
        rating=body.rating,
        comment=redaction.text,
        user_id=principal.user_id,
        settings=settings,
    )

    _logger.info(
        "feedback.recorded",
        user_id=principal.user_id,
        thread_id=body.thread_id,
        message_id=body.message_id,
        rating=body.rating,
        pii_redacted=redaction.had_pii,
    )
    return FeedbackResponse(
        thread_id=body.thread_id,
        message_id=body.message_id,
        rating=body.rating,
        pii_redacted=redaction.had_pii,
    )
