"""Node: persist rolling summary, user context, and interaction record; emit memory events.

Why: runs after the final response is produced to fold older turns into a rolling
summary when >3k tokens, persist PII-redacted episodic history bounded by the
principal's clearance, and emit a `memory.updated` stream event.

Task: T07  (see docs/todo/T07-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import Runnable

from cb_assistant.domain import AccessLevel, Citation, Principal
from cb_assistant.errors import CBError
from cb_assistant.memory import (
    DEFAULT_KEEP_RECENT_MESSAGES,
    SUMMARY_TRIGGER_TOKENS,
    EventEmitter,
    LongTermMemoryStore,
    MemoryUpdateEvent,
    UserContext,
    build_remove_messages,
    emit_memory_event,
    maybe_summarize_messages,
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


def _extract_messages(state: Mapping[str, Any]) -> list[BaseMessage]:
    raw = state.get("messages")
    if isinstance(raw, Sequence):
        return [m for m in raw if isinstance(m, BaseMessage)]
    return []


def _extract_question_and_answer(
    state: Mapping[str, Any],
    messages: Sequence[BaseMessage],
) -> tuple[str, str]:
    question = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str) and msg.content.strip():
            question = msg.content.strip()
            break
    if not question and isinstance(state.get("query"), str):
        question = str(state["query"]).strip()

    answer = ""
    final_answer = state.get("final_answer")
    if isinstance(final_answer, str) and final_answer.strip():
        answer = final_answer.strip()
    else:
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and isinstance(msg.content, str) and msg.content.strip():
                answer = msg.content.strip()
                break
    return question, answer


def _extract_doc_ids(state: Mapping[str, Any]) -> list[str]:
    doc_ids: list[str] = []
    raw_ids = state.get("doc_ids")
    if isinstance(raw_ids, Sequence) and not isinstance(raw_ids, str | bytes):
        for item in raw_ids:
            if isinstance(item, str) and item.strip():
                doc_ids.append(item.strip())

    raw_citations = state.get("citations")
    if isinstance(raw_citations, Sequence) and not isinstance(raw_citations, str | bytes):
        for citation in raw_citations:
            if isinstance(citation, Citation):
                doc_ids.append(citation.doc_id)
            elif isinstance(citation, Mapping) and isinstance(citation.get("doc_id"), str):
                doc_ids.append(str(citation["doc_id"]).strip())

    return list(dict.fromkeys(d for d in doc_ids if d))


def _extract_content_access_level(state: Mapping[str, Any]) -> AccessLevel:
    raw = state.get("content_access_level")
    if isinstance(raw, AccessLevel):
        return raw
    if isinstance(raw, str):
        try:
            return AccessLevel(raw.lower())
        except ValueError:
            return AccessLevel.PUBLIC
    return AccessLevel.PUBLIC


def make_memory_update_node(
    store: LongTermMemoryStore,
    *,
    summarizer_llm: Runnable[Any, BaseMessage] | None = None,
    token_threshold: int = SUMMARY_TRIGGER_TOKENS,
    keep_recent: int = DEFAULT_KEEP_RECENT_MESSAGES,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `memory_update` LangGraph node bound to `store` and optional LLM.

    Returns only state deltas (`summary`, `messages` removals when summarized, or
    `errors` on failure) and streams a `memory.updated` event via `emit` /
    `get_stream_writer()`.
    """

    async def memory_update(state: Mapping[str, Any]) -> dict[str, Any]:
        principal = _extract_principal(state)
        if principal is None:
            emit_memory_event(
                MemoryUpdateEvent(status="error", detail={"reason": "missing_principal"}),
                emit=emit,
            )
            return {"errors": ["memory_update: missing or invalid principal in state"]}

        messages = _extract_messages(state)
        existing_summary = state.get("summary")
        summary_str = existing_summary if isinstance(existing_summary, str) else ""

        delta: dict[str, Any] = {}
        errors: list[str] = []
        summarized = False
        removed_count = 0
        interaction_saved = False

        # 1. Rolling summary when working memory exceeds token threshold (>3k tokens).
        try:
            summary_res = await maybe_summarize_messages(
                messages,
                existing_summary=summary_str,
                token_threshold=token_threshold,
                keep_recent=keep_recent,
                llm=summarizer_llm,
            )
            if summary_res.summarized:
                summarized = True
                delta["summary"] = summary_res.summary
                removals = build_remove_messages(summary_res.removed_message_ids)
                if removals:
                    removed_count = len(removals)
                    delta["messages"] = removals
        except CBError as exc:
            errors.append(f"memory_update.summarize({exc.code}): {exc.user_message}")
        except Exception as exc:
            errors.append(f"memory_update.summarize: failed ({type(exc).__name__})")

        # 2. Persist episodic interaction (PII-redacted + clearance-checked in store).
        question, answer = _extract_question_and_answer(state, messages)
        if question and answer:
            answer_summary = answer[:500]
            doc_ids = _extract_doc_ids(state)
            content_level = _extract_content_access_level(state)
            try:
                await store.add_interaction(
                    principal,
                    question,
                    answer_summary,
                    doc_ids=doc_ids,
                    content_access_level=content_level,
                )
                interaction_saved = True
            except CBError as exc:
                errors.append(f"memory_update.interaction({exc.code}): {exc.user_message}")
            except Exception as exc:
                errors.append(f"memory_update.interaction: failed ({type(exc).__name__})")

        # 3. Ensure baseline user context record exists without overwriting user preferences.
        try:
            existing_ctx = await store.get_user_context(principal.user_id)
            if existing_ctx is None:
                await store.upsert_user_context(
                    UserContext(
                        user_id=principal.user_id,
                        role=principal.role,
                        department=principal.department,
                    )
                )
        except CBError as exc:
            errors.append(f"memory_update.context({exc.code}): {exc.user_message}")
        except Exception as exc:
            errors.append(f"memory_update.context: failed ({type(exc).__name__})")

        if errors:
            delta["errors"] = errors

        status = "error" if errors else ("ok" if (summarized or interaction_saved) else "skipped")
        emit_memory_event(
            MemoryUpdateEvent(
                status=status,
                detail={
                    "user_id": principal.user_id,
                    "summarized": summarized,
                    "removed_messages": removed_count,
                    "interaction_saved": interaction_saved,
                    "error_count": len(errors),
                },
            ),
            emit=emit,
        )
        return delta

    return memory_update
