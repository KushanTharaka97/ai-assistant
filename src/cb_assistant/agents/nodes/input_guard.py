"""Node: input guardrail (length, charset, PII redaction, prompt-injection detection).

Why: Layer 1 of defence in depth runs first in the StateGraph, resetting per-turn
transient state, redacting raw PII before any LLM call, and short-circuiting blocked
requests directly to `response`.

Task: T08  (see docs/todo/T08-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.state import extract_principal
from cb_assistant.errors import CBError
from cb_assistant.security.input_guard import InputGuard

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


def _latest_human_text(state: Mapping[str, Any]) -> str:
    messages = state.get("messages")
    if isinstance(messages, Sequence):
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return msg.content if isinstance(msg.content, str) else str(msg.content)
            if isinstance(msg, BaseMessage) and getattr(msg, "type", "") == "human":
                return str(msg.content)

    explicit = state.get("query")
    if isinstance(explicit, str) and explicit.strip():
        return explicit
    return ""


def make_input_guard_node(
    guard: InputGuard | None = None,
    *,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `input_guard` LangGraph node."""
    active_guard = guard or InputGuard()

    async def input_guard(state: Mapping[str, Any]) -> dict[str, Any]:
        emit_activity_event("input_guard", "node.enter", status="started", emit=emit)
        principal = extract_principal(state)
        raw_text = _latest_human_text(state)

        # Reset per-turn transient state so previous turns in the same thread never bleed over.
        base_reset: dict[str, Any] = {
            "blocked": False,
            "block_message": "",
            "evidence": None,
            "tool_results": [],
            "pending_hitl": None,
            "hitl_approved": False,
            "findings": None,
            "validation": {},
            "errors": None,
            "retries": 0,
            "citations": [],
            "content_access_level": "public",
            "final_answer": "",
        }

        try:
            result = await active_guard.inspect(raw_text, principal=principal)
        except CBError as exc:
            emit_activity_event(
                "input_guard",
                "node.exit",
                status="error",
                detail={"error_code": exc.code},
                emit=emit,
            )
            return {
                **base_reset,
                "blocked": True,
                "block_message": exc.user_message,
                "errors": [f"input_guard({exc.code}): {exc.user_message}"],
            }
        except Exception as exc:
            emit_activity_event(
                "input_guard",
                "node.exit",
                status="error",
                detail={"error_type": type(exc).__name__},
                emit=emit,
            )
            return {
                **base_reset,
                "blocked": True,
                "block_message": "Unable to validate your request right now. Please try again.",
                "errors": [f"input_guard: unexpected error ({type(exc).__name__})"],
            }

        if result.blocked:
            emit_activity_event(
                "input_guard",
                "guard.blocked",
                status="blocked",
                detail={
                    "threats": [t.value for t in result.threats],
                    "reasons": list(result.reasons),
                },
                emit=emit,
            )
            emit_activity_event(
                "input_guard",
                "node.exit",
                status="blocked",
                detail={"action": result.action.value},
                emit=emit,
            )
            return {
                **base_reset,
                "query": "",
                "blocked": True,
                "block_message": result.message or "Request blocked by security guardrails.",
            }

        emit_activity_event(
            "input_guard",
            "node.exit",
            status="ok",
            detail={
                "action": result.action.value,
                "pii_redacted": [k.value for k in result.pii_redacted],
            },
            emit=emit,
        )
        return {
            **base_reset,
            "query": result.sanitized_text,
            "blocked": False,
            "block_message": "",
        }

    return input_guard
