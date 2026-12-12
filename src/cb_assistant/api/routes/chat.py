"""Chat routes: `POST /chat/stream` (SSE) and `POST /chat/approve` (Admin HITL resume).

Why: streams live agent progress (`activity`), answer tokens (`token`), `citations`,
`approval_required`, `error`, and `done` over Server-Sent Events with 15s heartbeats,
client-disconnect cancellation, and LangSmith metadata/tags, while keeping HITL
approval strictly gated to verified Admin JWT principals.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from sse_starlette.event import ServerSentEvent
from sse_starlette.sse import EventSourceResponse

from cb_assistant.agents.state import principal_to_state
from cb_assistant.api.schemas import (
    ChatApproveRequest,
    ChatApproveResponse,
    ChatStreamRequest,
)
from cb_assistant.auth.deps import enforce_rate_limit, require
from cb_assistant.auth.rbac import Permission
from cb_assistant.domain import Principal
from cb_assistant.errors import CBError
from cb_assistant.logging import bind_log_context, get_logger

router = APIRouter(prefix="/chat", tags=["chat"])
_logger = get_logger(__name__)

SSE_HEARTBEAT_SECONDS = 15


def _build_runnable_config(
    thread_id: str,
    principal: Principal,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Build LangGraph + LangSmith config carrying thread_id, metadata, and role tags."""
    metadata: dict[str, Any] = {
        "user_id": principal.user_id,
        "role": principal.role.value,
        "department": principal.department.value,
    }
    if request_id:
        metadata["request_id"] = request_id
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": metadata,
        "tags": [principal.role.value],
    }


def _sse(event: str, payload: dict[str, Any]) -> ServerSentEvent:
    return ServerSentEvent(event=event, data=json.dumps(payload, ensure_ascii=False, default=str))


@router.post("/stream")
async def chat_stream(
    body: ChatStreamRequest,
    request: Request,
    principal: Annotated[Principal, Depends(require(Permission.CHAT))],
    _rate_checked: Annotated[Principal, Depends(enforce_rate_limit)],
) -> EventSourceResponse:
    """Stream agent activity, tokens, citations, and HITL interrupts via SSE."""
    container = request.app.state.container
    request_id = getattr(request.state, "request_id", None)
    thread_id = (body.thread_id or "").strip() or str(uuid.uuid4())
    bind_log_context(user_id=principal.user_id, thread_id=thread_id)

    config = _build_runnable_config(thread_id, principal, request_id=request_id)
    initial_state: dict[str, Any] = {
        "principal": principal_to_state(principal),
        "messages": [HumanMessage(content=body.message)],
    }

    async def _event_generator() -> AsyncIterator[ServerSentEvent]:
        streamed_tokens = False
        approval_emitted = False
        interrupted = False
        final_answer = ""
        citations: list[dict[str, Any]] = []

        stream = container.graph.astream(
            initial_state,
            config=config,
            stream_mode=["updates", "messages", "custom"],
        )
        try:
            async for mode, payload in stream:
                if await request.is_disconnected():
                    _logger.info("chat.client_disconnected", thread_id=thread_id)
                    break

                if mode == "custom" and isinstance(payload, dict):
                    yield _sse("activity", payload)
                    if payload.get("kind") == "approval.required":
                        approval_emitted = True
                        interrupted = True
                        detail = payload.get("detail")
                        approval_data = (
                            {"thread_id": thread_id, **detail}
                            if isinstance(detail, dict)
                            else {"thread_id": thread_id}
                        )
                        yield _sse("approval_required", approval_data)

                elif mode == "messages":
                    msg_chunk, _meta = payload
                    text = getattr(msg_chunk, "content", "")
                    if isinstance(text, str) and text:
                        streamed_tokens = True
                        yield _sse("token", {"text": text})

                elif mode == "updates" and isinstance(payload, dict):
                    if "__interrupt__" in payload:
                        interrupted = True
                        if not approval_emitted:
                            interrupts = payload["__interrupt__"]
                            first_val = (
                                getattr(interrupts[0], "value", {})
                                if interrupts
                                else {}
                            )
                            approval_data = (
                                {"thread_id": thread_id, **first_val}
                                if isinstance(first_val, dict)
                                else {"thread_id": thread_id}
                            )
                            approval_emitted = True
                            yield _sse("approval_required", approval_data)
                        continue

                    for delta in payload.values():
                        if not isinstance(delta, dict):
                            continue
                        if isinstance(delta.get("final_answer"), str) and delta["final_answer"]:
                            final_answer = delta["final_answer"]
                        if isinstance(delta.get("citations"), list) and delta["citations"]:
                            citations = list(delta["citations"])

            if not interrupted and final_answer and not streamed_tokens:
                yield _sse("token", {"text": final_answer})

            if not interrupted and citations:
                yield _sse("citations", {"citations": citations})

            yield _sse(
                "done",
                {
                    "thread_id": thread_id,
                    "final_answer": final_answer,
                    "interrupted": interrupted,
                },
            )
        except asyncio.CancelledError:
            _logger.info("chat.stream_cancelled", thread_id=thread_id)
            raise
        except CBError as exc:
            _logger.warning("chat.stream_cb_error", code=exc.code, thread_id=thread_id)
            yield _sse("error", {"code": exc.code, "message": exc.user_message})
            yield _sse("done", {"thread_id": thread_id, "final_answer": "", "interrupted": False})
        except Exception as exc:
            _logger.error(
                "chat.stream_unexpected_error",
                error_type=type(exc).__name__,
                thread_id=thread_id,
            )
            yield _sse(
                "error",
                {
                    "code": "internal_error",
                    "message": "An unexpected error occurred while streaming the response.",
                },
            )
            yield _sse("done", {"thread_id": thread_id, "final_answer": "", "interrupted": False})
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                await aclose()

    return EventSourceResponse(
        _event_generator(),
        ping=SSE_HEARTBEAT_SECONDS,
    )


@router.post("/approve", response_model=ChatApproveResponse)
async def chat_approve(
    body: ChatApproveRequest,
    request: Request,
    principal: Annotated[Principal, Depends(require(Permission.ADMIN_TOOLS))],
    _rate_checked: Annotated[Principal, Depends(enforce_rate_limit)],
) -> ChatApproveResponse:
    """Resume a paused HITL thread using verified Admin JWT identity (Admin-only)."""
    container = request.app.state.container
    request_id = getattr(request.state, "request_id", None)
    bind_log_context(user_id=principal.user_id, thread_id=body.thread_id)

    config = _build_runnable_config(body.thread_id, principal, request_id=request_id)
    resume_payload = {
        "approve": body.approve,
        "approver_id": principal.user_id,
        "approver_role": principal.role.value,
        "comment": body.comment,
    }
    result = await container.graph.ainvoke(Command(resume=resume_payload), config=config)
    final_answer = str(result.get("final_answer") or "")
    citations = list(result.get("citations") or [])
    blocked = bool(result.get("blocked", False))
    return ChatApproveResponse(
        thread_id=body.thread_id,
        approved=bool(body.approve and not blocked),
        final_answer=final_answer,
        citations=citations,
        blocked=blocked,
    )
