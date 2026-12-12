"""Node: convert upstream node failures into graceful degraded state (butterfly-effect control).

Why: errors are stored as data in `state["errors"]` rather than uncaught exceptions
killing the graph. This node classifies degraded dependencies (LLM, VectorDB, MCP,
tool timeouts, RLM partial failures), emits a `failure.handled` activity event, marks
validation as `degraded=True`, and passes safe user-facing limitation notices to
`response` so downstream synthesis lowers confidence instead of hallucinating.

Task: T14  (see docs/todo/T14-*.md)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from cb_assistant.agents.events import EventEmitter, emit_activity_event
from cb_assistant.agents.state import ValidationResult

NodeCallable = Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]


def _classify_degradations(errors: list[str]) -> list[str]:
    notices: list[str] = []
    joined = " ".join(errors).lower()

    if "vector_db_error" in joined or "pinecone" in joined or "retrieval(" in joined:
        notices.append("Knowledge base search is temporarily unavailable.")
    if "mcp_error" in joined or "mcp_" in joined or "live directory" in joined:
        notices.append("Live directory unavailable; continuing with available information.")
    if "tool_timeout" in joined:
        notices.append("An enterprise tool timed out; showing partial results where available.")
    if "llm_error" in joined:
        notices.append("I'm having trouble reasoning right now, please try again.")
    if "authz_error" in joined:
        notices.append("One or more requested actions were not permitted for your role.")

    if not notices and errors:
        notices.append("Some upstream services were temporarily degraded.")
    return notices


def make_failure_handler_node(
    *,
    emit: EventEmitter | None = None,
) -> NodeCallable:
    """Build the async `failure_handler` LangGraph node."""

    async def failure_handler(state: Mapping[str, Any]) -> dict[str, Any]:
        errors = [str(e) for e in (state.get("errors") or []) if str(e).strip()]
        notices = _classify_degradations(errors)

        emit_activity_event(
            "failure_handler",
            "node.enter",
            status="error",
            detail={"error_count": len(errors), "notices": notices},
            emit=emit,
        )
        emit_activity_event(
            "failure_handler",
            "failure.handled",
            status="error",
            detail={"error_count": len(errors), "notices": notices},
            emit=emit,
        )
        emit_activity_event("failure_handler", "node.exit", status="ok", emit=emit)

        verdict = ValidationResult(
            passed=False,
            reasons=notices or ["Upstream failure degraded response."],
            degraded=True,
        )
        return {
            "validation": verdict.model_dump(mode="json"),
        }

    return failure_handler
