"""RLM planner: generates and AST-validates a restricted Python search plan.

Why: separates high-level search strategy (filtering metadata, batching IDs, choosing
aggregation grouping) from raw document text so the planner never stuffs full documents
into its prompt. Every generated plan is validated against `sandbox.py` before execution
and emitted via `rlm.plan_generated` for UI/LangSmith explainability.

Task: T09  (see docs/todo/T09-*.md)
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.constants import TAG_NOSTREAM
from langsmith import traceable

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.rlm.sandbox import SandboxViolation, validate_plan_ast
from cb_assistant.llm.gemini import ainvoke_chat, get_chat_model
from cb_assistant.observability.langsmith import redact_trace_payload

_PROMPT_PATH = Path(__file__).resolve().parents[2] / "llm" / "prompts" / "rlm_planner.md"
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL)

ALLOWED_PLAN_HELPERS: frozenset[str] = frozenset(
    {"list_docs", "matches", "batch", "get_sections", "sub_agent", "aggregate"}
)


def _load_planner_prompt() -> str:
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return (
            "Write a short pure-Python plan using list_docs, matches, batch, "
            "get_sections, sub_agent, aggregate and assign to `result`."
        )


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item["text"] if isinstance(item, dict) and "text" in item else str(item)
            for item in content
        ]
        return " ".join(parts)
    return str(content)


def extract_python_code(raw_text: str) -> str:
    """Extract Python code from a fenced markdown block or return stripped text."""
    text = raw_text.strip()
    match = _CODE_BLOCK_RE.search(text)
    return match.group(1).strip() if match else text


@traceable(
    run_type="chain",
    name="rlm_plan",
    process_inputs=redact_trace_payload,
    process_outputs=redact_trace_payload,
)
async def generate_search_plan(
    query: str,
    *,
    today: date,
    batch_size: int = 4,
    llm: Runnable[Any, BaseMessage] | None = None,
    timeout_seconds: float = 15.0,
    emit: EventEmitter | None = None,
) -> str:
    """Generate and AST-validate a Python search plan for `query` (with 1 repair retry)."""
    system_prompt = _load_planner_prompt()
    model = (llm if llm is not None else get_chat_model("fast")).with_config(tags=[TAG_NOSTREAM])

    user_prompt = (
        f"Reference today date (ASSUMED_TODAY): {today.isoformat()}\n"
        f"Recommended batch size: {batch_size}\n\n"
        f"<user_query>\n{query}\n</user_query>\n\n"
        "Generate the Python search plan."
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    last_error: SandboxViolation | None = None
    for attempt in range(2):
        response = await ainvoke_chat(model, messages, timeout_seconds=timeout_seconds)
        code = extract_python_code(_message_text(response))
        try:
            validate_plan_ast(code, allowed_helpers=ALLOWED_PLAN_HELPERS)
        except SandboxViolation as exc:
            last_error = exc
            if attempt == 0:
                messages.append(response)
                messages.append(
                    HumanMessage(
                        content=(
                            f"Your plan was rejected by the security sandbox: {exc}. "
                            "Rewrite using ONLY allowed helpers and pure Python."
                        )
                    )
                )
                continue
            raise

        emit_activity_event(
            "research",
            "rlm.plan_generated",
            status="ok",
            detail={"plan": code, "attempts": attempt + 1},
            emit=emit,
        )
        return code

    assert last_error is not None
    raise last_error
