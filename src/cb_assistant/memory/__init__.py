"""Memory package (short-term checkpointer, rolling summary, long-term user store).

Why: exposes the 4-layer memory API (working memory, rolling summary, user context,
and episodic interactions) through a single import surface for graph nodes and API
startup wiring.

Task: T07  (see docs/todo/T07-*.md)
"""

from __future__ import annotations

from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.memory.models import (
    DetailLevel,
    EventEmitter,
    MemoryEvent,
    MemoryEventKind,
    MemoryEventStatus,
    MemoryLoadedEvent,
    MemoryRecord,
    MemoryUpdateEvent,
    UserContext,
    emit_memory_event,
)
from cb_assistant.memory.short_term import (
    DEFAULT_MAX_WORKING_TOKENS,
    open_checkpointer,
    thread_config,
    trim_conversation_messages,
)
from cb_assistant.memory.summarizer import (
    DEFAULT_KEEP_RECENT_MESSAGES,
    SUMMARY_TRIGGER_TOKENS,
    SummaryResult,
    build_remove_messages,
    estimate_message_tokens,
    maybe_summarize_messages,
)

__all__ = [
    "DEFAULT_KEEP_RECENT_MESSAGES",
    "DEFAULT_MAX_WORKING_TOKENS",
    "SUMMARY_TRIGGER_TOKENS",
    "DetailLevel",
    "EventEmitter",
    "LongTermMemoryStore",
    "MemoryEvent",
    "MemoryEventKind",
    "MemoryEventStatus",
    "MemoryLoadedEvent",
    "MemoryRecord",
    "MemoryUpdateEvent",
    "SummaryResult",
    "UserContext",
    "build_remove_messages",
    "emit_memory_event",
    "estimate_message_tokens",
    "maybe_summarize_messages",
    "open_checkpointer",
    "thread_config",
    "trim_conversation_messages",
]
