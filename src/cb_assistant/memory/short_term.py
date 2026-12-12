"""LangGraph checkpointer wiring (thread_id = session) and sliding-window trimming.

Why: short-term working memory must persist across turns in SQLite (supporting
multi-turn sessions and HITL `interrupt` resumes) while bounding prompt size via
`langchain_core.messages.trim_messages`.

Task: T07  (see docs/todo/T07-*.md)
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, trim_messages
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from cb_assistant.config import Settings, get_settings
from cb_assistant.errors import InvalidRequest

DEFAULT_MAX_WORKING_TOKENS = 2_000


def thread_config(thread_id: str) -> dict[str, dict[str, str]]:
    """Build a LangGraph runnable config dict keyed by `thread_id`."""
    cleaned = thread_id.strip()
    if not cleaned:
        raise InvalidRequest("thread_id must be a non-empty string.")
    return {"configurable": {"thread_id": cleaned}}


@asynccontextmanager
async def open_checkpointer(
    db_path: Path | str | None = None,
    *,
    settings: Settings | None = None,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open and initialize an `AsyncSqliteSaver` for LangGraph session persistence.

    Why: centralizes directory creation and schema `setup()` so API startup and
    tests share identical checkpointer lifecycle handling.
    """
    if db_path is None:
        cfg = settings if settings is not None else get_settings()
        target = str(cfg.checkpoint_db)
    else:
        target = str(db_path)

    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)

    async with AsyncSqliteSaver.from_conn_string(target) as saver:
        await saver.setup()
        yield saver


def trim_conversation_messages(
    messages: Sequence[BaseMessage],
    *,
    max_tokens: int = DEFAULT_MAX_WORKING_TOKENS,
    include_system: bool = True,
) -> list[BaseMessage]:
    """Trim conversation messages to fit within `max_tokens`, keeping the latest turns.

    Uses `langchain_core.messages.trim_messages` with the approximate token counter
    so trimming is fast, deterministic, and does not require a live tokenizer API call.
    """
    if max_tokens <= 0:
        raise InvalidRequest("max_tokens must be positive.")
    if not messages:
        return []

    msg_list = list(messages)
    has_human = any(isinstance(m, HumanMessage) for m in msg_list)
    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "token_counter": "approximate",
        "strategy": "last",
        "include_system": include_system,
        "allow_partial": False,
    }
    if has_human:
        kwargs["start_on"] = "human"

    trimmed: list[BaseMessage] = trim_messages(msg_list, **kwargs)
    return trimmed
