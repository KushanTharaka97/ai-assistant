"""Node: load user context, summary, and relevant past interactions.

Why: hydrate each turn with cross-session user preferences and relevant episodic
records partitioned by `principal.user_id` and bounded by `principal.role`
clearance, without ever letting stored memory modify `principal`.

Task: T07  (see docs/todo/T07-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage

from cb_assistant.auth.rbac import max_access_level
from cb_assistant.domain import Principal
from cb_assistant.errors import CBError
from cb_assistant.memory import (
    EventEmitter,
    LongTermMemoryStore,
    MemoryLoadedEvent,
    emit_memory_event,
)

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


def _extract_principal(state: Mapping[str, Any]) -> Principal | None:
    raw = state.get("principal")
    if isinstance(raw, Principal):
        return raw
    if isinstance(raw, Mapping):
        try:
            return Principal.model_validate(raw)
        except Exception:
            return None
    return None


def _latest_human_query(state: Mapping[str, Any]) -> str:
    explicit = state.get("query")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    messages = state.get("messages")
    if isinstance(messages, Sequence):
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                content = msg.content
                if isinstance(content, str) and content.strip():
                    return content.strip()
            elif isinstance(msg, BaseMessage) and getattr(msg, "type", "") == "human":
                text = str(msg.content).strip()
                if text:
                    return text
    return ""


def make_load_memory_node(
    store: LongTermMemoryStore,
    *,
    top_k: int = 3,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `load_memory` LangGraph node bound to `store`.

    Returns only state deltas (`user_context`, `past_interactions`, `summary`, or
    `errors` on failure) and streams a `memory.loaded` event via `emit` /
    `get_stream_writer()`.
    """

    async def load_memory(state: Mapping[str, Any]) -> dict[str, Any]:
        principal = _extract_principal(state)
        if principal is None:
            err_msg = "load_memory: missing or invalid principal in state"
            emit_memory_event(
                MemoryLoadedEvent(status="error", detail={"reason": "missing_principal"}),
                emit=emit,
            )
            return {"errors": [err_msg]}

        query = _latest_human_query(state)
        ceiling = max_access_level(principal.role)

        try:
            user_ctx = await store.get_user_context(principal.user_id)
            past_records = (
                await store.search_interactions(
                    principal.user_id,
                    query,
                    k=top_k,
                    max_level=ceiling,
                )
                if query
                else []
            )
        except CBError as exc:
            emit_memory_event(
                MemoryLoadedEvent(
                    status="error",
                    detail={"error_code": exc.code, "user_id": principal.user_id},
                ),
                emit=emit,
            )
            return {"errors": [f"load_memory({exc.code}): {exc.user_message}"]}
        except Exception as exc:
            emit_memory_event(
                MemoryLoadedEvent(
                    status="error",
                    detail={"error_type": type(exc).__name__, "user_id": principal.user_id},
                ),
                emit=emit,
            )
            return {"errors": [f"load_memory: failed to load memory ({type(exc).__name__})"]}

        existing_summary = state.get("summary")
        summary_str = existing_summary if isinstance(existing_summary, str) else ""

        emit_memory_event(
            MemoryLoadedEvent(
                status="ok",
                detail={
                    "user_id": principal.user_id,
                    "has_user_context": user_ctx is not None,
                    "has_summary": bool(summary_str),
                    "past_interactions_count": len(past_records),
                },
            ),
            emit=emit,
        )

        # Return JSON-safe dicts so LangGraph's msgpack checkpointer never warns on custom types.
        # Note: `principal` is never returned or modified; stored memory never overrides role.
        return {
            "user_context": user_ctx.model_dump(mode="json") if user_ctx is not None else None,
            "past_interactions": [rec.model_dump(mode="json") for rec in past_records],
            "summary": summary_str,
        }

    return load_memory
